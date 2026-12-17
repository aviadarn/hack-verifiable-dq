# Phase 5 findings: the useless check is not uniformly useless

A pooled false-positive rate says what share of a delivery a check rejects. It
does not say whose. Each grader's flag rate on the pristine corpus, broken out
by operator, site and task, each group tested against the rest with a
Bonferroni-corrected threshold because that is one test per group.
`results/phase5_subgroups.json` holds the table.

## One cell survives correction, and it is a large one

`step_overlap` fires on 61.2% of the pristine corpus overall. Broken out by
task, that single number hides a range from **0.150 to 1.000**.

| Activity | Flagged | Rate | 95% CI |
|---|---|---|---|
| 22 — Herb Omelet with Fried Tomatoes | 17 / 17 | **1.000** | [0.816, 1.000] |
| 23 — Broccoli Stir Fry | 16 / 16 | **1.000** | [0.806, 1.000] |
| 2 — Dressed Up Meatballs | 15 / 16 | 0.938 | [0.717, 0.989] |
| 9 — Microwave French Toast | 13 / 14 | 0.929 | [0.685, 0.987] |
| … 16 activities between … | | | |
| 29 — Caprese Bruschetta | 5 / 18 | 0.278 | [0.125, 0.509] |
| 12 — Tomato Mozzarella Salad | 4 / 18 | 0.222 | [0.090, 0.452] |
| 17 — Cucumber Raita | 3 / 20 | **0.150** | [0.052, 0.360] |

Worst group against the rest: 0.150 against 0.637, spread 0.487,
p < 0.0001 against a corrected threshold of 0.0021. **It survives.**

Four activities are flagged at 0.90 or above, covering 63 recordings. Three are
flagged at 0.35 or below, covering 56.

## Why this matters more than the pooled number

`step_overlap` carries **zero information** about the defect it is supposed to
detect — Phase 1 established that its recall equals its own baseline to three
decimals against a global time offset. Phase 5 adds what it does instead:

**A pipeline gating on this check removes two entire recipes from the dataset
and keeps 85% of another, while detecting nothing.** Not a uniform tax on review
budget, which is how a 61% false-positive rate reads when pooled. A structural
bias in which tasks survive curation.

The mechanism is plain once the groups are visible: a recipe whose steps run in
parallel — fry the tomatoes while the omelet sets — produces annotations whose
step intervals legitimately overlap. A recipe that is strictly sequential does
not. The check is measuring how parallel the cooking is, and rejecting
concurrency.

That is a dataset-quality analogue of a well-known failure in model evaluation:
a score that passes in aggregate while failing systematically for one slice. The
slice here is a task category rather than a demographic, but the shape and the
consequence are the same, and nothing in a pooled report surfaces it.

## What did not survive, stated as such

| Grader | Grouped by | Spread | p | Corrected threshold | Holds |
|---|---|---|---|---|---|
| step_overlap | task | 0.487 | <0.0001 | 0.0021 | **yes** |
| step_overlap | site | 0.395 | 0.0068 | 0.0050 | no |
| step_overlap | operator | 0.179 | 0.0292 | 0.0063 | no |
| chronology | task | 0.261 | 0.0168 | 0.0021 | no |
| chronology | site | 0.263 | 0.0677 | 0.0050 | no |
| boundary_alignment | operator | 0.156 | 0.0128 | 0.0063 | no |
| boundary_alignment | task | 0.179 | 0.0325 | 0.0021 | no |
| video_duration_bounds | any | 0.000 | 1.000 | — | no |
| negative_time | any | 0.000 | 1.000 | — | no |

The site result misses by a hair — 0.0068 against a 0.0050 threshold — and the
spread is driven by the smallest groups, three of which hold 9 to 13 recordings.
Uncorrected it would read as significant. It is reported here as not
established, because with ten sites one test in twenty clears 0.05 by chance.

**By operator nothing survives**, on any grader. Consistent with Phase 4, where
operator clustering was also undetectable while task clustering was real. On
this corpus the structure lives in the recipe, not in the person holding the
camera.

`video_duration_bounds` and `negative_time` have no spread to find: both flag 0
of 384 pristine recordings, so there is no variance to break out. Untestable
here rather than uniform.

## The caveat that bounds all of this

CaptainCook4D's participants were assigned recipes, and its errors were
deliberately induced per recording by the collection protocol rather than
produced by operator skill or rig state. A flat operator axis is therefore
consistent with both "operators do not differ" and "this protocol prevented
operators from differing". The task-axis finding does not depend on that
distinction — a parallel recipe produces overlapping step intervals whoever
cooks it — but the absence of an operator effect should not be read as evidence
that operator effects do not exist in collected data generally.

## What this adds to the method

Three of the five findings in this project are now versions of the same thing,
each found by a different instrument:

1. A check's recall can be its own firing rate (Phase 2, matched baseline).
2. A check's apparent skill can be the label leaking into its input (Phase 3,
   leakage screen).
3. A check's pooled rejection rate can hide which slice it rejects (Phase 5,
   disaggregation with correction).

None of the three is visible from a single reported number, and all three change
what a reasonable person would do with the grader. A quality report that gives
one number per grader is not a weak report; it is a report that cannot answer
the questions that decide whether to deploy the grader.
