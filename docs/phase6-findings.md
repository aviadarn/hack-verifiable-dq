# Phase 6 findings: the language model, on the same information

Claude Sonnet 5.5 at effort `low`, shown exactly what the deterministic checks
read — the step list and the length of the video — and nothing else. 1,894
distinct prompts, 1,894 succeeded, 0 unparsed, **$2.58** batched, $2.63 with the
pilot. `results/phase6_llm_scores.json` holds the table.

## The result

| Defect | LLM recall | 95% CI | Its baseline | Informative | Best cheap check |
|---|---|---|---|---|---|
| annotator_drift | **0.677** | [0.629, 0.722] | 0.367 | **yes** | video_duration_bounds 0.536 |
| near_duplicate | 0.646 | [0.597, 0.692] | 0.367 | yes | **duplicate_annotation 1.000** |
| global_time_offset | 0.406 | [0.358, 0.456] | 0.367 | no | negative_time 0.096 |
| step_boundary_shift | 0.310 | [0.266, 0.358] | 0.367 | no | none informative |

**False-positive rate on the pristine corpus: 0.362** — 139 of 384 untouched
recordings called defective. Corpus coverage 1.000; every episode got a verdict.

## 1. It wins on one defect, and the win does not survive the price

On `annotator_drift` the model genuinely beats every deterministic check: 0.677
against 0.536 for `video_duration_bounds`, and its interval clears its own
baseline. That is a real capability the cheap checks do not have — drift makes
durations grow in a way a reader can notice and an end-of-clip check only sees
once the drift runs past the video.

Then the comparison that decides it:

| | Recall on drift | False positives on clean data |
|---|---|---|
| Claude Sonnet 5.5 | 0.677 | **0.362** |
| video_duration_bounds | 0.536 | **0.000** |

Fourteen points of recall, bought by rejecting **36% of sound recordings**. On a
corpus of 384 that is 139 clips sent to human review that did not need it, to
catch 27 extra defective ones. At any realistic review cost the deterministic
check wins, and it is not close.

Worse, the model returns a verdict rather than a score, so there is **no
operating curve**. A threshold check can be tuned until its false positives fit
the budget; a binary verdict cannot. The 0.362 is not a setting, it is the
grader.

## 2. Two of the four predictions held exactly

Written down before the batch ran: near-zero information on
`global_time_offset` and `step_boundary_shift`, because nothing in the prompt
gives a reference to compare the timestamps against.

- `global_time_offset`: recall 0.406 against a 0.367 baseline. Not informative.
- `step_boundary_shift`: recall 0.310 against a 0.367 baseline — **below** it.

The second is the `step_overlap`-on-drift pathology again, now in the model:
shifting one step's bounds makes the model slightly *less* likely to call the
annotation defective than it was before the shift. Negative information,
visible only because the baseline shares recall's denominator.

Both are explained by the same thing, and it is not a failure of reasoning. A
uniform offset and a single-step shift leave every internal relationship intact.
With no external reference in the prompt there is nothing to notice, and the
model cannot reason its way past missing information. **Given the same inputs as
a two-line check, it inherits the same blind spots.**

## 3. The prediction that was wrong, and why the mechanism matters

`near_duplicate` was predicted at zero: the model sees one episode at a time and
cannot compare recordings, so it cannot detect duplication. It scored 0.646.

It is not detecting duplication. It is detecting the same side channel
`video_duration_bounds` finds — borrowed timings belong to a recording of a
different length, so they sit wrongly inside the borrower's clip. The model
notices that a step list ends far from the end of the video, or runs past it.
Correct flags, for a reason unrelated to the defect's name.

And the specific check still wins outright: `duplicate_annotation` gets **1.000
at a 0.000 false-positive rate**, because it is the only grader that compares
episodes against each other. The model cannot be given that view one episode at
a time, however capable it is.

## 4. What the comparison is actually worth

Across four defects: the model is informative on two, dominated on one of those,
and on the other it wins on recall while costing a third of the clean corpus.

That is not "the LLM is useless". It is more specific and more useful: **the
model's advantage shows up only where the information needed is already in the
prompt, and where it does, a cheap check usually has it too.** The two defects
no deterministic check can see — a uniform offset and a single-step shift — are
also the two the model cannot see, for the same reason: the reference is absent
from the input, not from the reasoner.

The practical reading for a quality pipeline:

- Spend on the **information** the grader sees, not on the grader. A timestamp
  from the capture rig beats any amount of reasoning over the delivered
  annotation.
- Where a specific check exists, it beats the general one on both axes.
  `duplicate_annotation` is 24 lines of Python and scores 1.000 at zero false
  positives against the model's 0.646 at 0.362.
- Judge a grader on its false-positive rate first. Ranked by recall alone the
  model places first on two of four defects and would be adopted.

## 5. Cost, and what the measurement cost

| | |
|---|---|
| Estimated before measuring | ~$6 |
| Dry run (free) | 1,894 distinct prompts, not 3,456 — 45% saved by deduplication |
| Pilot, 20 calls | 902 input / 77 output tokens per call, $0.0514 |
| Full batch | $2.5785, 1,894/1,894 succeeded, 0 unparsed |
| **Total** | **$2.63** |

Two things made it cheaper than estimated. Deduplicating on the prompt rather
than the episode: at a 50% injection rate, half of every corrupted corpus
renders identically to the clean corpus, so those annotations are graded once.
And `effort: "low"`, which held thinking to 77 output tokens where the default
`high` on this model would have multiplied the output bill several times over.

The rubric is 376 tokens, below the minimum cacheable prefix, so prompt caching
never triggered. The projection ignored it rather than claiming a saving, and
the measured spend came in at the projection.
