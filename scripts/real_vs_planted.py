"""Phase 3: do the graders that catch planted defects catch the real ones?

This is the validity question the whole method rests on. If planted defects are
detectable by checks that are blind to the real errors sitting in the same
corpus, the planted channel measures something other than data quality, and
every number from Phase 2 describes an artefact.

CaptainCook4D carries 220 recordings with real, deliberately-made human errors
across 7 tags. None of them has a clean counterpart, so each grader is scored
by its flag rate among tagged recordings against its rate among untagged ones,
with a two-sided Fisher exact test.

Writes results/phase3_real_vs_planted.json.

Run: .venv/bin/python scripts/real_vs_planted.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hvdq.graders import GRADERS, get_grader
from hvdq.graders.leakage import SkippedStepGrader
from hvdq.label_scoring import score_against_labels
from hvdq.schema import Episode
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus
from hvdq.subgroups import recorded_error, tagged_with

TAGS = (
    "Order Error",
    "Technique Error",
    "Preparation Error",
    "Measurement Error",
    "Missing Step",
    "Timing Error",
    "Temperature Error",
)

#: Which graders detected which planted defects, from Phase 2. A grader counts
#: as detecting a defect if its recall interval cleared its matched baseline at
#: any injected rate.
PLANTED = {
    "step_overlap": ("step_boundary_shift",),
    "chronology": (),
    "video_duration_bounds": ("global_time_offset",),
    "negative_time": (),
}


def rows_for(grader_name: str, corpus: tuple[Episode, ...], leak: bool) -> list[dict]:
    grader = SkippedStepGrader() if leak else get_grader(grader_name)
    labels = {"any recorded error": recorded_error} | {
        tag: tagged_with(tag) for tag in TAGS
    }
    out = []
    for label_name, outcome in labels.items():
        result = score_against_labels(
            grader,
            corpus,
            label=lambda e, fn=outcome: fn(e) > 0.0,
            label_name=label_name,
        )
        payload = result.to_json()
        payload["leak"] = leak
        out.append(payload)
    return out


def main() -> None:
    corpus = load_corpus(DEFAULT_ROOT)

    rows: list[dict] = []
    for grader_name in GRADERS:
        rows.extend(rows_for(grader_name, corpus, leak=False))
    rows.extend(rows_for(SkippedStepGrader.name, corpus, leak=True))

    agreement = []
    for grader_name in GRADERS:
        real = sorted(
            row["label"]
            for row in rows
            if row["grader"] == grader_name
            and row["discriminates"]
            and row["label"] != "any recorded error"
        )
        agreement.append(
            {
                "grader": grader_name,
                "planted_defects_detected": list(PLANTED[grader_name]),
                "real_tags_discriminated": real,
                "detects_planted": bool(PLANTED[grader_name]),
                "detects_real": bool(real),
            }
        )

    report = {
        "corpus": "CaptainCook4D",
        "episodes": len(corpus),
        "recordings_with_a_recorded_error": sum(
            1 for e in corpus if e.has_recorded_error
        ),
        "alpha": 0.05,
        "rows": rows,
        "agreement": agreement,
    }

    out = Path("results/phase3_real_vs_planted.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    head = (
        f"{'grader':<22}{'real label':<22}{'flag|err':>10}{'flag|ok':>10}"
        f"{'p':>10}{'signif':>8}"
    )
    print(f"corpus: {len(corpus)} episodes, {report['recordings_with_a_recorded_error']} with a recorded error\n")
    print(head)
    print("-" * len(head))
    for row in rows:
        pos, neg = row["rate_positive"], row["rate_negative"]
        mark = "YES" if row["discriminates"] else "no"
        if row["leak"]:
            mark += " *"
        print(
            f"{row['grader']:<22}{row['label']:<22}"
            f"{(f'{pos:.3f}' if pos is not None else '  -  '):>10}"
            f"{(f'{neg:.3f}' if neg is not None else '  -  '):>10}"
            f"{row['fisher_p']:>10.4f}{mark:>8}"
        )
    print("\n* reads the label out of its own input; not a scored grader")

    print("\nagreement between the planted channel and the real one")
    head2 = f"{'grader':<22}{'planted':<10}{'real':<8}{'real tags'}"
    print(head2)
    print("-" * 60)
    for entry in agreement:
        print(
            f"{entry['grader']:<22}"
            f"{('yes' if entry['detects_planted'] else 'no'):<10}"
            f"{('yes' if entry['detects_real'] else 'no'):<8}"
            f"{', '.join(entry['real_tags_discriminated']) or '-'}"
        )

    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
