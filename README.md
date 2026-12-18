# Hack-verifiable data quality

Planted-defect benchmarks for egocentric manipulation data, and the statistics
needed to audit a delivery honestly.

The method is borrowed from
[Hack-Verifiable Environments](https://arxiv.org/abs/2605.20744), which plants
detectable reward hacks *into* RL environments so gaming can be checked
deterministically instead of eyeballed after the fact. The same move applies to
training data: you cannot claim a quality grader is hard to fool until you have
tried to fool it, so this plants defects of known type, rate and location, then
measures what each grader and each audit plan actually catches.

Status: Phases 0 through 7 complete. Seven findings, five of them negative,
each found by a different instrument. No dataset file, participant video or
model checkpoint is in this repository.

## Why these four things and not the obvious one

"Inject defects into robot data and score graders" is taken — see
[docs/prior-art.md](docs/prior-art.md), chiefly arXiv 2606.05588. What is not
taken, and what this leads with:

1. A **defect-rate sweep**. Existing injection studies fix one rate.
2. **Per-defect precision and recall**, with intervals. Existing work reports
   AUROC or a top-k rate at no stated operating point.
3. **Audit sampling under clustered defects.** The published acceptance-sampling
   work for annotation audits assumes independent draws.
4. **Subgroup disaggregation of a data-quality score** — a bar that passes on
   average and fails for one operator or one site.

On real egocentric human video, not a simulator.

## What is here

| Module | Does |
|---|---|
| `hvdq.schema` | Neutral `Episode` / `Step` model, `PlantedDefect`, `Truth` |
| `hvdq.defects` | The defect taxonomy and its registry |
| `hvdq.oracle` | Proves an injection did exactly what its truth file claims |
| `hvdq.metrics` | Wilson intervals, precision and recall with undefined cases kept undefined |
| `hvdq.sampling` | ICC, cluster bootstrap, design effect, cluster-widened Wilson, audit plans |
| `hvdq.subgroups` | Grouping by operator, site or task |
| `hvdq.sources.captaincook4d` | Loads the corpus without repairing it |
| `hvdq.label_scoring` | Scores a grader against the corpus's own real-error labels |
| `hvdq.disaggregate` | Worst-group rates with a Bonferroni correction per group |
| `hvdq.graders.llm` | A language-model grader, scored on the same footing as the cheap ones |

Four defects: `step_boundary_shift` (one step's bounds move, duration
preserved), `global_time_offset` (the whole annotation track slides, so order,
durations and gaps all survive), `near_duplicate` (a victim takes a donor's
timing) and `annotator_drift` (error grows with position in the episode).

## The oracle, and why it comes first

A grader score is only as good as the ground truth it is scored against. Before
any grader runs, `hvdq.oracle` compares the clean corpus, the corrupted corpus
and the truth file, and reports two failure classes separately:

- **missing** — a defect the truth file claims that is not present in the data.
  Inflates false negatives.
- **unexpected** — a change in the data no planted defect accounts for. Worse:
  it is a free signal a grader can fire on while being credited with detecting
  something else.

The Phase 1 gate sweeps every registered defect over 12 seeds and 5 rates and
requires a clean injection every time.

## Running it

```bash
uv venv --python 3.13 && uv pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/python scripts/measure_icc.py
```

Tests that need the CaptainCook4D release skip without it. Point them elsewhere
with `HVDQ_CC4D_ROOT`.

## Results so far

### Phase 2b: nothing cheap detects the desync band that matters

Written up in [docs/phase2b-findings.md](docs/phase2b-findings.md).

The obvious next move after Phase 2 was to compare the annotation against the
video rather than against itself, using the 1-second Omnivore embeddings the
release ships for all 384 recordings. `boundary_alignment` estimates the shift
that best aligns annotated boundaries with embedding change points.

**It does not help at any operating point that matters.** At 1 and 2 second
offsets its recall equals its own false-positive rate at every tolerance —
0.106 against 0.107 at a 15 s tolerance. A one-second feature stride cannot
resolve a one-second misalignment, and no amount of corpus fixes that. Where it
does carry information it is dominated: at 15 s it has more recall than the
bounds checks and pays a 31% false-positive rate for it, and at 60 s the bounds
checks beat it outright while reporting nothing on clean data.

Putting Phases 2 and 2b together, for an annotation-to-video time offset:

| Offset | Annotation-only checks | 1-fps content check |
|---|---|---|
| under 1 s | invisible | invisible (below resolution) |
| 1–2 s | 85–93% missed | **zero information** |
| 5 s | 65% missed | recall only at 31% false positives |
| 15 s and up | works, zero false positives | dominated |

An offset large enough for the cheap checks to catch is one obvious enough to be
caught in review anyway. **The band that silently damages a trained policy — a
fraction of a second to a few seconds, where state and action stop corresponding
— is invisible to every check measured here.** Closing it needs a finer temporal
stride, a different signal, or the capture rig's own clocks recorded at
collection time so the question never has to be inferred from the delivery.

### Phase 3: the real-error channel cannot validate a capture-defect grader

Written up in [docs/phase3-findings.md](docs/phase3-findings.md).

Four graders against the 220 recordings carrying real human errors, over 7 tags
plus any-error. **32 Fisher exact tests, zero significant** — chance alone would
have given about 1.6.

The reason is a category difference, not a failure. Planted defects are
annotation and capture defects: the timestamps are wrong relative to the
content. CaptainCook4D's real errors are task-execution errors: the timestamps
are right and the participant did the wrong thing. A timing grader reads
timestamps and cannot see the second kind.

**The lesson that generalises:** "does my grader also catch the real errors in
this dataset?" is not a well-posed validity check unless the real errors are the
same category as the planted ones. This corpus validates task-execution
detectors and cannot validate capture-defect detectors, however tempting its 220
labelled recordings look — and nothing in its documentation prompts that check.

The complement is the leak. `skipped_step`, deliberately kept out of the scored
registry, discriminates **every** label overwhelmingly — Missing Step at 0.971
against 0.020 — while inferring nothing, because the sentinel *is* the label.
Scored without a leakage check, this corpus ranks the circular grader first and
the working one last.

### Phase 2: the check most people write first carries no information

Full table in [`results/phase2_graders.json`](results/phase2_graders.json),
written up in [docs/phase2-findings.md](docs/phase2-findings.md).

`step_overlap` has the **highest recall in the sweep**, 0.60 to 0.74, and
carries **exactly zero information** on a global time offset: recall equals its
matched baseline to three decimals at every rate, because sliding every step by
one delta cannot create or remove an overlap. Its precision tracks the
injection rate and nothing else -- 0.054 at a 5% rate, 0.494 at 50% -- the
signature of a check firing at a fixed 61.2% whatever the data says.
`chronology` behaves identically.

`video_duration_bounds` has **precision 1.000 at every rate** and a 0.000
false-positive rate on pristine data, with recall 0.063 to 0.096. The exact
opposite profile, and invisible to anyone ranking graders by recall.

Its recall against offset size is the headroom distribution: 0.042 at 0.2 s,
0.318 at 5 s, 0.751 at 15 s, 1.000 at 300 s -- crossing one half between 5 and
15 seconds, against a median headroom of 7.97 s. And **negative offsets are
caught at a rate of exactly 0.000 at every magnitude**, since moving every step
earlier can never push one past the end of the video. Pooled over both signs,
recall caps near 0.5 however large the defect, a ceiling a pooled AUROC would
hide entirely.

### Phase 4 preview: how strongly real defects cluster

[`results/icc_captaincook4d.json`](results/icc_captaincook4d.json) — how
strongly the corpus's real, human-made errors cluster, by operator, site and
task, over all 384 recordings.

**Most of it is null, and the one axis that survives is not the expected one.**
23 of 24 bootstrap intervals include zero. Only two do not:

| Outcome | Grouped by | ICC | 95% CI | Design effect | Audit clips |
|---|---|---|---|---|---|
| Timing Error | task | 0.113 | [0.021, 0.198] | 2.70 | 901 vs 334 |
| Temperature Error | task | 0.107 | [0.039, 0.174] | 2.60 | 515 vs 198 |

Clustering **by operator is not detectable** on this corpus — every one of the
eight-operator intervals includes zero, most pinned at [0.000, 0.000]. Clustering
**by site is not established** either, despite point estimates up to 0.054:
every interval includes zero. The plan for this project asserted that defects
cluster by operator and session. On this corpus they cluster by *recipe*, and
only for the two error types a recipe would plausibly induce — a step that says
"microwave for 30 seconds" invites a timing error from anyone.

Read against a necessary caveat: CaptainCook4D's errors are **deliberately
induced task-execution errors assigned per recording by the collection
protocol**, not capture defects produced by operator skill or rig state. Low
operator clustering may therefore be an artifact of how the errors got there.
That is a limitation, not a refutation — and it is the reason both the planted
channel and, eventually, a real vendor corpus are still needed.

What stands regardless: where clustering is real, ignoring it under-samples an
audit badly. Bounding the Timing Error rate to within five points needs 901
clips under task clustering against 334 if the draws were independent.

### Phase 5: a score that passes on average and fails for one recipe

Written up in [docs/phase5-findings.md](docs/phase5-findings.md).

`step_overlap` flags 61.2% of the corpus. Disaggregated by task, that single
number hides a **0.150 to 1.000 range**: two recipes are flagged in full (17/17
and 16/16), Cucumber Raita 3 of 20. p < 0.0001 against a Bonferroni threshold of
0.0021.

An aggregate data-quality score is an average over groups that do not behave
alike, and the delivery that passes it can still be unusable for one site, one
operator or one recipe. Nothing about the aggregate reveals this; only the
disaggregation does.

### Phase 6: a language model on the same information, and what it costs

Written up in [docs/phase6-findings.md](docs/phase6-findings.md), verdicts in
[`results/phase6_llm_scores.json`](results/phase6_llm_scores.json).

The LLM grader sees exactly what the cheap checks see -- the video length and the
step list, with recording id, person, environment and activity withheld -- so the
comparison is like for like. 1,894 deduplicated prompts, $2.63.

It wins on exactly one defect and loses on price. On `annotator_drift` it reaches
0.677 recall against a 0.536 matched baseline, the one place it beats a cheap
check -- but at a 36.2% false-positive rate on pristine data, where
`video_duration_bounds` reports nothing. On `step_boundary_shift` it scores
**below** its own matched baseline. Its apparent 0.646 on `near_duplicate` comes
from the duration side channel, not from noticing duplication.

### Phase 7: the exchange rate is not measurable on this corpus

Written up in [docs/phase7-findings.md](docs/phase7-findings.md), numbers in
[`results/phase7_act_rollout.json`](results/phase7_act_rollout.json).

The question Phase 7 asks -- what does a defect at a known rate cost a trained
policy? -- needs a clean baseline a defect can measurably lower. This measured
the baseline and found none.

An ACT policy trained from scratch on a simulated manipulation corpus scores
**8/450 = 1.8%** on held-out layouts, 95% CI [0.9%, 3.5%], against a scripted
expert at 92-100% per step on the same simulator and success monitors. It is not
significantly better than the SmolVLA baseline (Fisher p = 0.22) and matches an
independently trained ACT on separate hardware (p = 0.81), so neither the policy
class nor the training budget is the cause.

A defect that halved policy competence would move 8/450 to about 4/450, which
this eval cannot separate from noise (p = 0.38). **Injecting defects against a
1.8% baseline would produce a null caused by the floor, not by the defect** --
the same matched-baseline confound Phase 2 exists to catch. The phase is blocked
on the corpus, not on effort or compute.

One method note worth carrying: the checkpoint was selected by held-out reach
rather than step count, and held-out reach peaked at 80k while the trained split
kept improving. It still scored 1.8%. **Reach correlation is not a cheap proxy
for task success**, and a policy that looks trained by that measure can be on
the floor.

## Data

Not in this repository and never committed. See
[docs/phase0-findings.md](docs/phase0-findings.md) for what the release
contains, which of its properties are genuine invariants and which are already
violated by the pristine data, and the unresolved MIT-versus-Apache-2.0 licence
contradiction inside the release itself.
