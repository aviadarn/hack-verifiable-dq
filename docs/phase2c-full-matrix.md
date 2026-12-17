# The full grader × defect matrix

Four defect types against five graders, 4 rates, 5 seeds, all 384 recordings,
every injection oracle-verified. `results/phase2_graders.json` holds the table.

| | step_overlap | chronology | duration_bounds | negative_time | duplicate_annotation |
|---|---|---|---|---|---|
| **Clean false-positive rate** | 0.612 | 0.188 | 0.000 | 0.000 | 0.000 |
| global_time_offset | — | — | 0.07 | 0.10 | — |
| step_boundary_shift | 0.67 (weak) | — | — | — | — |
| annotator_drift | *below baseline* | — | **0.52** | — | — |
| near_duplicate | — | — | 0.47 | — | **1.00** |

Recall shown only where the interval cleared the grader's matched baseline; a
dash means the grader carries no information about that defect.

## 1. Perfect recall and 50% precision, both by construction

`duplicate_annotation` detects `near_duplicate` at **recall 1.000 at every
rate**, with a 0.000 false-positive rate on pristine data. It is the only
grader in the suite that compares episodes against each other, and duplication
is the only defect that cannot be seen any other way.

Its precision is **0.505 at a 5% rate**, rising to 0.620 at 50%. Not a flaw: it
flags both halves of every duplicated pair, and only one half is the planted
victim. The grader cannot know which of two identical annotations is the copy,
and guessing would be a detection presented on no evidence. The precision rises
with the rate because at higher rates donors get reused, so pairs become groups
and the ratio of victims to flagged episodes improves.

This is worth stating because it is the one place in the project where a low
precision figure is the right answer. A reviewer applying a precision threshold
mechanically would reject the only grader that works.

It also detects **nothing else**: 0.000 against all three other defect types, at
every rate. Perfectly specific, perfectly sensitive, and useless outside its own
defect.

## 2. A duration check catches duplication, for the wrong reason

`video_duration_bounds` catches **47% of duplicated annotations**, at precision
1.000. It is not detecting duplication. Borrowed timings belong to a different
recording of a different length, so they frequently run past the end of the clip
they were pasted into.

A side channel, and a reminder that a grader's recall on a defect does not imply
it is measuring that defect. Here the side channel is benign — the episodes it
flags really are defective. The same mechanism with the sign reversed is how a
grader earns credit it has not earned.

## 3. Drift is caught where a uniform offset is not

`annotator_drift` grows the offset across the session, so the error is largest
at the end, exactly where the trailing slack runs out.

| Defect | duration_bounds recall at rate 0.25 |
|---|---|
| global_time_offset | 0.069 |
| annotator_drift | **0.525** |

Roughly eight times the recall, at the same precision of 1.000. The module's
design note predicted this before the sweep ran, and the sweep confirmed it: a
defect that accumulates toward the end of a clip is far easier for an end-of-clip
check to see than a defect of similar average size spread uniformly.

## 4. Drift pushes step_overlap below its own baseline

| Rate | step_overlap recall on drift | Its matched baseline |
|---|---|---|
| 0.05 | 0.568 | 0.663 |
| 0.10 | 0.484 | 0.595 |
| 0.25 | 0.531 | 0.598 |
| 0.50 | 0.545 | 0.604 |

The grader fires **less** often on drifted episodes than on the same episodes
before they were drifted. A positive drift spreads successive steps further
apart, which removes overlaps that were there in the clean annotation.

So the corpus's most-used check does not merely fail to detect this defect. It
reports the defective version as *cleaner* than the original. A pipeline gating
on overlap would preferentially keep drifted annotations and discard sound ones.

Negative information is worse than none, and only the matched baseline makes it
visible: against the pooled clean rate of 0.612 these figures look like
unremarkable detection.

## 5. The shape of the matrix

Five graders, four defects, twenty cells, and **six carry information**. Of
those, one is near-perfect and specific, one is strong, two are weak, and one is
a side channel. Every remaining cell is either silence or noise, and one is
actively inverted.

The useful summary for anyone building such a suite: **each working check
detects exactly one defect family, and nothing generalises.** The duplication
check sees duplication and nothing else. The duration check sees anything that
accumulates toward the end of a clip, whatever caused it. The overlap and
chronology checks see nothing at all, at a 61% and 19% cost in rejected clean
data respectively.

A quality suite is therefore not a set of checks that each contribute a little
signal. It is a set of narrow instruments, each answering one question, and the
coverage of the suite is the union of those questions — not a blended score.
