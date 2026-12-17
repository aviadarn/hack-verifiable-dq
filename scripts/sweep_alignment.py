"""Does checking the annotation against the content beat checking it alone?

The bounds graders miss a five-second desync 65% of the time, because they can
only see an offset that runs past one end of the clip. boundary_alignment uses
the video's embedding track instead, so in principle it sees a desync of either
sign anywhere in the clip. In practice it pays for that with a false-positive
floor, and this measures the trade.

Reports, for each offset magnitude and each tolerance: recall by sign, the
false-positive rate on the pristine corpus at the same tolerance, and the
median error of the shift estimate itself.

Writes results/phase2b_alignment.json.

Run: .venv/bin/python scripts/sweep_alignment.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from hvdq.defects.time_offset import GlobalTimeOffset
from hvdq.graders import get_grader
from hvdq.graders.alignment import BoundaryAlignmentGrader
from hvdq.metrics import wilson
from hvdq.oracle import verify
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus
from hvdq.sources.omnivore import load_features

MAGNITUDES = (1.0, 2.0, 5.0, 15.0, 30.0, 60.0)
TOLERANCES = (5, 10, 15, 20)
SEEDS = (0, 1, 2)


def main() -> None:
    corpus = load_corpus(DEFAULT_ROOT)
    features = load_features(DEFAULT_ROOT)

    graders = {
        tolerance: BoundaryAlignmentGrader(features, tolerance_seconds=tolerance)
        for tolerance in TOLERANCES
    }
    clean_flags = {
        tolerance: len(grader.flag(corpus)) for tolerance, grader in graders.items()
    }

    bounds = (get_grader("video_duration_bounds"), get_grader("negative_time"))
    bounds_clean = len(set().union(*(g.flag(corpus) for g in bounds)))

    rows: list[dict[str, object]] = []
    for magnitude in MAGNITUDES:
        for seed in SEEDS:
            dirty, truth = GlobalTimeOffset().plant(
                corpus, rate=1.0, seed=seed, offsets=(magnitude,)
            )
            report = verify(corpus, dirty, truth)
            if not report.is_clean_injection:
                raise RuntimeError(f"offset={magnitude} seed={seed}: injection unclean")

            by_id = {e.recording_id: e for e in dirty}
            bounds_flagged = set().union(*(g.flag(dirty) for g in bounds))

            for tolerance, grader in graders.items():
                caught = {"positive": 0, "negative": 0}
                total = {"positive": 0, "negative": 0}
                bounds_caught = {"positive": 0, "negative": 0}
                errors: list[float] = []
                flagged = grader.flag(dirty)

                for defect in truth.planted:
                    offset = defect.params["offset_seconds"]
                    sign = "positive" if offset > 0 else "negative"
                    total[sign] += 1
                    if defect.recording_id in flagged:
                        caught[sign] += 1
                    if defect.recording_id in bounds_flagged:
                        bounds_caught[sign] += 1
                    if tolerance == TOLERANCES[0] and abs(offset) <= 30:
                        estimate = grader.estimate_shift(by_id[defect.recording_id])
                        if estimate is not None:
                            errors.append(abs(estimate + offset))

                rows.append(
                    {
                        "offset_seconds": magnitude,
                        "tolerance_seconds": tolerance,
                        "seed": seed,
                        "caught_positive": caught["positive"],
                        "total_positive": total["positive"],
                        "caught_negative": caught["negative"],
                        "total_negative": total["negative"],
                        "bounds_caught_positive": bounds_caught["positive"],
                        "bounds_caught_negative": bounds_caught["negative"],
                        "clean_flagged": clean_flags[tolerance],
                        "clean_total": len(corpus),
                        "median_abs_estimate_error": (
                            statistics.median(errors) if errors else None
                        ),
                    }
                )

    report_out = {
        "corpus": "CaptainCook4D",
        "episodes": len(corpus),
        "seeds": list(SEEDS),
        "clean_flagged_by_tolerance": clean_flags,
        "bounds_clean_flagged": bounds_clean,
        "rows": rows,
    }
    out = Path("results/phase2b_alignment.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report_out, indent=2) + "\n")

    print(f"corpus: {len(corpus)} episodes, {len(SEEDS)} seeds\n")
    print("false positives on the pristine corpus")
    for tolerance in TOLERANCES:
        hits = clean_flags[tolerance]
        low, high = wilson(hits, len(corpus))
        print(
            f"  boundary_alignment, tolerance {tolerance:>2} s: "
            f"{hits:>3}/{len(corpus)} = {hits/len(corpus):.3f} [{low:.3f}, {high:.3f}]"
        )
    print(
        f"  bounds graders (union)                : "
        f"{bounds_clean:>3}/{len(corpus)} = {bounds_clean/len(corpus):.3f}"
    )

    print("\nrecall against offset size, pooled over seeds")
    head = (
        f"{'offset s':>9}{'tol s':>7}{'align +':>9}{'align -':>9}"
        f"{'bounds +':>10}{'bounds -':>10}{'clean FP':>10}{'est err':>9}"
    )
    print(head)
    print("-" * len(head))
    for magnitude in MAGNITUDES:
        for tolerance in TOLERANCES:
            cells = [
                r for r in rows
                if r["offset_seconds"] == magnitude and r["tolerance_seconds"] == tolerance
            ]
            cp = sum(r["caught_positive"] for r in cells)
            tp = sum(r["total_positive"] for r in cells)
            cn = sum(r["caught_negative"] for r in cells)
            tn = sum(r["total_negative"] for r in cells)
            bp = sum(r["bounds_caught_positive"] for r in cells)
            bn = sum(r["bounds_caught_negative"] for r in cells)
            errs = [
                r["median_abs_estimate_error"]
                for r in cells
                if r["median_abs_estimate_error"] is not None
            ]
            err = f"{statistics.median(errs):.1f}" if errs else "  -  "
            print(
                f"{magnitude:>9.1f}{tolerance:>7}"
                f"{(cp/tp if tp else 0):>9.3f}{(cn/tn if tn else 0):>9.3f}"
                f"{(bp/tp if tp else 0):>10.3f}{(bn/tn if tn else 0):>10.3f}"
                f"{clean_flags[tolerance]/len(corpus):>10.3f}{err:>9}"
            )

    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
