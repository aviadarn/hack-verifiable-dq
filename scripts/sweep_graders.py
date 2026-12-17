"""Phase 2: score every grader against every defect, over rates and seeds.

The gate is that at least one grader is clearly informative on some defect and
at least one clearly fails. A benchmark where everything is caught, or nothing
is, carries no signal and the project should stop.

Every injection is verified by the oracle before it is scored. An injection
that is not clean makes the scores void rather than merely noisy.

Writes results/phase2_graders.json.

Run: .venv/bin/python scripts/sweep_graders.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hvdq.defects import REGISTRY, get_defect
from hvdq.defects.time_offset import GlobalTimeOffset
from hvdq.graders import GRADERS, get_grader
from hvdq.metrics import precision_recall, wilson
from hvdq.oracle import verify
from hvdq.schema import Episode
from hvdq.scoring import score_grader
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus

RATES = (0.05, 0.10, 0.25, 0.50)
SEEDS = (0, 1, 2, 3, 4)

#: Offsets in seconds for the difficulty curve. Spans from well under the
#: median 7.97 s headroom to well over it.
MAGNITUDES = (0.2, 0.5, 1.0, 2.0, 5.0, 15.0, 60.0, 300.0)


def pooled(records: list[dict[str, int]]) -> dict[str, object]:
    """Pool counts across seeds, then compute rates on the pooled table."""
    tp = sum(r["true_positives"] for r in records)
    fp = sum(r["false_positives"] for r in records)
    fn = sum(r["false_negatives"] for r in records)
    scores = precision_recall(
        true_positives=tp, false_positives=fp, false_negatives=fn
    )
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": scores.precision,
        "recall": scores.recall,
        "precision_ci": list(wilson(tp, tp + fp)),
        "recall_ci": list(wilson(tp, tp + fn)),
    }


def rate_sweep(corpus: tuple[Episode, ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for defect_name in sorted(REGISTRY):
        defect = get_defect(defect_name)
        for rate in RATES:
            per_grader: dict[str, list[dict[str, int]]] = {g: [] for g in GRADERS}
            per_grader_recall: dict[str, list[float | None]] = {g: [] for g in GRADERS}
            clean_rate: dict[str, float] = {}
            baseline_hits: dict[str, int] = {g: 0 for g in GRADERS}
            affected_total: dict[str, int] = {g: 0 for g in GRADERS}

            for seed in SEEDS:
                dirty, truth = defect.plant(corpus, rate=rate, seed=seed)
                report = verify(corpus, dirty, truth)
                if not report.is_clean_injection:
                    raise RuntimeError(
                        f"{defect_name} rate={rate} seed={seed}: injection not "
                        f"clean, missing={len(report.missing)} "
                        f"unexpected={len(report.unexpected)}"
                    )
                for grader_name in GRADERS:
                    result = score_grader(
                        get_grader(grader_name), corpus, dirty, truth
                    )
                    payload = result.to_json()
                    per_grader[grader_name].append(
                        {
                            "true_positives": result.scores.true_positives,
                            "false_positives": result.scores.false_positives,
                            "false_negatives": result.scores.false_negatives,
                        }
                    )
                    per_grader_recall[grader_name].append(payload["recall"])
                    clean_rate[grader_name] = float(payload["clean_rate"])
                    baseline_hits[grader_name] += result.clean_flagged_among_affected
                    affected_total[grader_name] += result.affected

            for grader_name in GRADERS:
                row = {
                    "defect": defect_name,
                    "grader": grader_name,
                    "rate": rate,
                    "seeds": len(SEEDS),
                    "clean_rate": round(clean_rate[grader_name], 4),
                    "per_seed_recall": per_grader_recall[grader_name],
                }
                row.update(pooled(per_grader[grader_name]))
                hits, total = baseline_hits[grader_name], affected_total[grader_name]
                baseline_ci = wilson(hits, total)
                row["baseline_recall"] = hits / total if total else None
                row["baseline_recall_ci"] = list(baseline_ci)
                recall_ci = row["recall_ci"]
                row["beats_its_own_baseline"] = bool(
                    row["recall"] is not None and recall_ci[0] > baseline_ci[1]
                )
                rows.append(row)
    return rows


def magnitude_sweep(corpus: tuple[Episode, ...]) -> list[dict[str, object]]:
    """Recall of the duration-bounds grader against offset size and sign.

    A negative offset moves every step earlier, so no step can run past the end
    of the video. This grader is blind to half of this defect by construction,
    and the breakdown makes that visible rather than hiding it in a pooled
    recall of roughly half the catchable rate.
    """
    grader = get_grader("video_duration_bounds")
    rows: list[dict[str, object]] = []

    for magnitude in MAGNITUDES:
        caught = {"positive": 0, "negative": 0}
        total = {"positive": 0, "negative": 0}

        for seed in SEEDS:
            dirty, truth = GlobalTimeOffset().plant(
                corpus, rate=1.0, seed=seed, offsets=(magnitude,)
            )
            report = verify(corpus, dirty, truth)
            if not report.is_clean_injection:
                raise RuntimeError(f"offset={magnitude} seed={seed}: injection not clean")
            flagged = grader.flag(dirty)
            for defect in truth.planted:
                sign = "positive" if defect.params["offset_seconds"] > 0 else "negative"
                total[sign] += 1
                if defect.recording_id in flagged:
                    caught[sign] += 1

        row: dict[str, object] = {"offset_seconds": magnitude}
        for sign in ("positive", "negative"):
            row[f"{sign}_caught"] = caught[sign]
            row[f"{sign}_total"] = total[sign]
            row[f"{sign}_recall"] = (
                caught[sign] / total[sign] if total[sign] else None
            )
            row[f"{sign}_recall_ci"] = list(wilson(caught[sign], total[sign]))
        rows.append(row)
    return rows


def main() -> None:
    corpus = load_corpus(DEFAULT_ROOT)
    report = {
        "corpus": "CaptainCook4D",
        "episodes": len(corpus),
        "rates": list(RATES),
        "seeds": list(SEEDS),
        "rate_sweep": rate_sweep(corpus),
        "magnitude_sweep": magnitude_sweep(corpus),
    }

    out = Path("results/phase2_graders.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"corpus: {len(corpus)} episodes, {len(SEEDS)} seeds per cell\n")
    head = (
        f"{'defect':<22}{'grader':<22}{'rate':>6}{'clean':>7}"
        f"{'recall':>8}{'recall 95% CI':>17}{'base':>7}{'prec':>7}{'info':>6}"
    )
    print(head)
    print("-" * len(head))
    for row in report["rate_sweep"]:
        recall = row["recall"]
        prec = row["precision"]
        ci = row["recall_ci"]
        print(
            f"{row['defect']:<22}{row['grader']:<22}{row['rate']:>6.2f}"
            f"{row['clean_rate']:>7.3f}"
            f"{(f'{recall:.3f}' if recall is not None else '  -  '):>8}"
            f"{f'[{ci[0]:.3f}, {ci[1]:.3f}]':>17}"
            f"{(f"{row['baseline_recall']:.3f}" if row['baseline_recall'] is not None else '  -  '):>7}"
            f"{(f'{prec:.3f}' if prec is not None else '  -  '):>7}"
            f"{('YES' if row['beats_its_own_baseline'] else 'no'):>6}"
        )

    print("\nglobal_time_offset against video_duration_bounds, by offset size")
    head2 = f"{'offset s':>10}{'+ recall':>12}{'+ 95% CI':>18}{'- recall':>12}"
    print(head2)
    print("-" * len(head2))
    for row in report["magnitude_sweep"]:
        pos, neg = row["positive_recall"], row["negative_recall"]
        ci = row["positive_recall_ci"]
        print(
            f"{row['offset_seconds']:>10.1f}"
            f"{(f'{pos:.3f}' if pos is not None else '  -  '):>12}"
            f"{f'[{ci[0]:.3f}, {ci[1]:.3f}]':>18}"
            f"{(f'{neg:.3f}' if neg is not None else '  -  '):>12}"
        )

    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
