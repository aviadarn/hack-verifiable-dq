"""Phase 5: does a grader that passes on average fail for one group?

A pooled false-positive rate says what share of a delivery a check rejects. It
does not say whose. If a check fires on 61% of everything but 95% of one site's
recordings, any pipeline using it rejects that site's work wholesale, and the
pooled number will never show it.

Each grader's flag rate on the pristine corpus is broken out by operator, site
and task. Each group is tested against the rest, and because that is one test
per group the threshold is Bonferroni-corrected.

Writes results/phase5_subgroups.json.

Run: .venv/bin/python scripts/subgroup_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hvdq.disaggregate import by_subgroup, worst_group
from hvdq.graders import GRADERS, get_grader
from hvdq.graders.alignment import BoundaryAlignmentGrader
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus
from hvdq.sources.omnivore import load_features

KEYS = ("person_id", "environment_id", "activity_id")


def main() -> None:
    corpus = load_corpus(DEFAULT_ROOT)
    features = load_features(DEFAULT_ROOT)

    graders = {name: get_grader(name) for name in GRADERS}
    graders["boundary_alignment"] = BoundaryAlignmentGrader(
        features, tolerance_seconds=15
    )

    rows: list[dict[str, object]] = []
    detail: list[dict[str, object]] = []

    for name, grader in graders.items():
        pooled_flagged = len(grader.flag(corpus))
        for key in KEYS:
            rates = by_subgroup(grader, corpus, key=key)
            if len(rates) < 2:
                continue
            worst = worst_group(rates)
            row = {
                "grader": name,
                "grouped_by": key,
                "pooled_rate": pooled_flagged / len(corpus),
                "groups": len(rates),
            }
            row.update(worst.to_json())
            rows.append(row)

            for label, group in sorted(rates.items(), key=lambda kv: -kv[1].rate):
                detail.append(
                    {
                        "grader": name,
                        "grouped_by": key,
                        "label": label,
                        "flagged": group.flagged,
                        "total": group.total,
                        "rate": group.rate,
                        "ci": list(group.ci),
                    }
                )

    report = {
        "corpus": "CaptainCook4D",
        "episodes": len(corpus),
        "alpha_family": 0.05,
        "rows": rows,
        "per_group": detail,
    }
    out = Path("results/phase5_subgroups.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    head = (
        f"{'grader':<22}{'by':<16}{'pooled':>8}{'worst':>7}{'rate':>7}"
        f"{'rest':>7}{'spread':>8}{'p':>10}{'alpha':>8}{'holds':>7}"
    )
    print(f"corpus: {len(corpus)} pristine episodes\n")
    print(head)
    print("-" * len(head))
    for row in rows:
        print(
            f"{row['grader']:<22}{row['grouped_by']:<16}"
            f"{row['pooled_rate']:>8.3f}{str(row['label']):>7}"
            f"{row['rate']:>7.3f}{row['rest_rate']:>7.3f}"
            f"{row['spread']:>8.3f}{row['fisher_p']:>10.4f}"
            f"{row['alpha']:>8.4f}"
            f"{('YES' if row['survives_correction'] else 'no'):>7}"
        )

    print("\nper-group detail for the graders with any spread at all")
    for name in graders:
        interesting = [
            r for r in rows if r["grader"] == name and r["spread"] > 0.0
        ]
        if not interesting:
            continue
        for key in KEYS:
            groups = [
                d for d in detail if d["grader"] == name and d["grouped_by"] == key
            ]
            if not groups or max(g["rate"] for g in groups) == min(
                g["rate"] for g in groups
            ):
                continue
            print(f"\n  {name} by {key}")
            for g in groups:
                bar = "#" * round(g["rate"] * 34)
                print(
                    f"    {g['label']:>4}  {g['flagged']:>3}/{g['total']:<3} "
                    f"{g['rate']:.3f}  [{g['ci'][0]:.3f}, {g['ci'][1]:.3f}]  {bar}"
                )

    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
