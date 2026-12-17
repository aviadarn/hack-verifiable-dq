"""Measure how strongly real defects cluster, by operator and by site.

Phase 4's first measurement, on the natural defect channel: the errors
CaptainCook4D's participants actually made. If those cluster, an audit plan
that assumed independent draws under-samples, and by how much is the number
this prints.

Writes results/icc_captaincook4d.json and prints a summary.

Run: .venv/bin/python scripts/measure_icc.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hvdq.metrics import wilson
from hvdq.sampling import (
    audit_plan,
    bootstrap_icc,
    intraclass_correlation,
    wilson_clustered,
)
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus
from hvdq.subgroups import group_outcomes, recorded_error, tagged_with

TAGS = (
    "Order Error",
    "Technique Error",
    "Preparation Error",
    "Measurement Error",
    "Missing Step",
    "Timing Error",
    "Temperature Error",
)
GROUPINGS = ("person_id", "environment_id", "activity_id")

#: The bound an audit is planned to: defect rate known to within +-5 points.
HALF_WIDTH = 0.05

#: Cluster-bootstrap draws for the ICC interval. Fixed seed so the published
#: numbers are reproducible.
DRAWS = 2000
SEED = 20261217


def main() -> None:
    corpus = load_corpus(DEFAULT_ROOT)
    outcomes = {"any recorded error": recorded_error} | {
        tag: tagged_with(tag) for tag in TAGS
    }

    rows: list[dict[str, object]] = []
    report: dict[str, object] = {
        "corpus": "CaptainCook4D",
        "episodes": len(corpus),
        "half_width": HALF_WIDTH,
        "rows": rows,
    }

    for name, outcome in outcomes.items():
        for key in GROUPINGS:
            grouped = group_outcomes(corpus, key=key, outcome=outcome)
            clusters = list(grouped.values())
            estimate = intraclass_correlation(clusters)
            interval = bootstrap_icc(clusters, seed=SEED, draws=DRAWS)

            affected = int(sum(sum(c) for c in clusters))
            total = sum(len(c) for c in clusters)
            prevalence = affected / total

            deff = 1.0 + (estimate.mean_cluster_size - 1.0) * estimate.value
            naive = wilson(affected, total)
            adjusted = wilson_clustered(affected, total, deff=deff)
            plan = audit_plan(
                prevalence=max(prevalence, 1e-6),
                half_width=HALF_WIDTH,
                icc=estimate.value,
                cluster_size=estimate.mean_cluster_size,
            )

            rows.append(
                {
                    "outcome": name,
                    "grouped_by": key,
                    "clusters": estimate.clusters,
                    "mean_cluster_size": round(estimate.mean_cluster_size, 2),
                    "affected": affected,
                    "episodes": total,
                    "prevalence": round(prevalence, 4),
                    "icc": round(estimate.value, 4),
                    "icc_raw": round(estimate.raw, 4),
                    "icc_ci": [round(interval.low, 4), round(interval.high, 4)],
                    "icc_bootstrap_draws": interval.draws,
                    "design_effect": round(plan.design_effect, 3),
                    "naive_interval": [round(v, 4) for v in naive],
                    "clustered_interval": [round(v, 4) for v in adjusted],
                    "interval_widening": round(
                        (adjusted[1] - adjusted[0]) / (naive[1] - naive[0]), 3
                    ),
                    "audit_units_independent": plan.independent_units,
                    "audit_units_clustered": plan.units,
                    "audit_extra_units": plan.extra_units,
                }
            )

    out = Path("results/icc_captaincook4d.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    header = (
        f"{'outcome':<22}{'by':<16}{'prev':>7}{'ICC':>7}"
        f"{'ICC 95% CI':>16}{'DEff':>7}{'audit n':>9}{'extra':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['outcome']:<22}{row['grouped_by']:<16}"
            f"{row['prevalence']:>7.3f}{row['icc']:>7.3f}"
            f"   [{row['icc_ci'][0]:>5.3f},{row['icc_ci'][1]:>6.3f}]"
            f"{row['design_effect']:>7.2f}"
            f"{row['audit_units_clustered']:>9d}{row['audit_extra_units']:>7d}"
        )
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
