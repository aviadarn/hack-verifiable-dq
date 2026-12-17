"""Score the language-model grader against every defect, beside the cheap ones.

Reads results/phase6_verdicts.json, rebuilds the same corpora the batch was
generated from, and scores the model with the same machinery as Phase 2: the
matched baseline, the pristine false-positive rate, Wilson intervals.

Writes results/phase6_llm_scores.json.

Run: .venv/bin/python scripts/score_llm.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hvdq.defects import REGISTRY, get_defect
from hvdq.graders import get_grader
from hvdq.graders.llm import LLMGrader
from hvdq.metrics import precision_recall, wilson
from hvdq.oracle import verify
from hvdq.scoring import score_grader
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus

RATE = 0.5
SEEDS = (0, 1)
CHEAP = ("step_overlap", "chronology", "video_duration_bounds", "negative_time",
         "duplicate_annotation")


def main() -> None:
    payload = json.loads(Path("results/phase6_verdicts.json").read_text())
    llm = LLMGrader(payload["verdicts"])

    clean = load_corpus(DEFAULT_ROOT)
    coverage = llm.coverage(clean)
    clean_flagged = len(llm.flag(clean))

    rows: list[dict[str, object]] = []
    for name in sorted(REGISTRY):
        defect = get_defect(name)
        rate = min(RATE, defect.max_rate)
        pooled = {"tp": 0, "fp": 0, "fn": 0, "base": 0, "affected": 0}
        per_seed: list[float | None] = []

        for seed in SEEDS:
            dirty, truth = defect.plant(clean, rate=rate, seed=seed)
            report = verify(clean, dirty, truth)
            if not report.is_clean_injection:
                raise RuntimeError(f"{name} seed={seed}: injection not clean")
            result = score_grader(llm, clean, dirty, truth)
            pooled["tp"] += result.scores.true_positives
            pooled["fp"] += result.scores.false_positives
            pooled["fn"] += result.scores.false_negatives
            pooled["base"] += result.clean_flagged_among_affected
            pooled["affected"] += result.affected
            per_seed.append(result.scores.recall)

        scores = precision_recall(
            true_positives=pooled["tp"],
            false_positives=pooled["fp"],
            false_negatives=pooled["fn"],
        )
        recall_ci = wilson(pooled["tp"], pooled["tp"] + pooled["fn"])
        base_ci = wilson(pooled["base"], pooled["affected"])

        # The cheap checks, pooled the same way, for the side-by-side.
        cheap_best = None
        for cheap_name in CHEAP:
            cheap = get_grader(cheap_name)
            c = {"tp": 0, "fn": 0, "base": 0, "affected": 0}
            for seed in SEEDS:
                dirty, truth = defect.plant(clean, rate=rate, seed=seed)
                r = score_grader(cheap, clean, dirty, truth)
                c["tp"] += r.scores.true_positives
                c["fn"] += r.scores.false_negatives
                c["base"] += r.clean_flagged_among_affected
                c["affected"] += r.affected
            c_recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
            c_lo = wilson(c["tp"], c["tp"] + c["fn"])[0]
            c_hi = wilson(c["base"], c["affected"])[1]
            informative = c_lo > c_hi
            if informative and (cheap_best is None or c_recall > cheap_best[1]):
                cheap_best = (cheap_name, c_recall)

        rows.append(
            {
                "defect": name,
                "rate": rate,
                "per_seed_recall": per_seed,
                "recall": scores.recall,
                "recall_ci": list(recall_ci),
                "precision": scores.precision,
                "baseline_recall": pooled["base"] / pooled["affected"],
                "baseline_recall_ci": list(base_ci),
                "beats_its_own_baseline": bool(
                    scores.recall is not None and recall_ci[0] > base_ci[1]
                ),
                "best_cheap_grader": cheap_best[0] if cheap_best else None,
                "best_cheap_recall": cheap_best[1] if cheap_best else None,
            }
        )

    report = {
        "model": payload["model"],
        "effort": payload["effort"],
        "spend_usd": payload["spend_usd"],
        "verdicts": len(payload["verdicts"]),
        "unparsed": payload["unparsed"],
        "coverage_of_clean_corpus": coverage,
        "clean_flagged": clean_flagged,
        "clean_total": len(clean),
        "clean_rate": clean_flagged / len(clean),
        "clean_rate_ci": list(wilson(clean_flagged, len(clean))),
        "rows": rows,
    }
    out = Path("results/phase6_llm_scores.json")
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"model {payload['model']} at effort {payload['effort']}, "
          f"spend ${payload['spend_usd']}")
    print(f"clean false-positive rate: {clean_flagged}/{len(clean)} = "
          f"{clean_flagged / len(clean):.3f} "
          f"[{report['clean_rate_ci'][0]:.3f}, {report['clean_rate_ci'][1]:.3f}]")
    print(f"corpus coverage: {coverage:.3f}\n")

    head = (f"{'defect':<22}{'recall':>8}{'recall 95% CI':>18}{'base':>7}"
            f"{'prec':>7}{'info':>6}   best cheap check")
    print(head)
    print("-" * (len(head) + 8))
    for row in rows:
        recall = row["recall"]
        prec = row["precision"]
        ci = row["recall_ci"]
        cheap = (f"{row['best_cheap_grader']} {row['best_cheap_recall']:.3f}"
                 if row["best_cheap_grader"] else "none informative")
        print(
            f"{row['defect']:<22}"
            f"{(f'{recall:.3f}' if recall is not None else '  -  '):>8}"
            f"{f'[{ci[0]:.3f}, {ci[1]:.3f}]':>18}"
            f"{row['baseline_recall']:>7.3f}"
            f"{(f'{prec:.3f}' if prec is not None else '  -  '):>7}"
            f"{('YES' if row['beats_its_own_baseline'] else 'no'):>6}   {cheap}"
        )
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
