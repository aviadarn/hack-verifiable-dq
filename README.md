# Hack-verifiable data quality

**Can you tell whether the training data you just bought is any good?**
This repository tries to answer that honestly, by breaking data on purpose and
measuring what the automated checks actually catch.

Status: Phases 0 through 7 complete. Seven findings, five of them negative, each
found by a different instrument. No dataset file, participant video or model
checkpoint is in this repository.

---

## The problem, in plain terms

Teams training robots and video models buy recorded human activity: someone
wearing a head camera cooks a meal, and the delivery comes with *annotations* —
a list of steps with a start and end time for each ("add cucumber, 14.2s to
19.8s").

Those annotations can be wrong in boring ways. Every timestamp slides two
seconds late. One step's boundaries drift. Two recordings are accidentally the
same clip. The video looks fine, so nobody notices, and the model trains on
video that does not match its labels.

So teams write automated **checks** that scan a delivery and flag suspicious
recordings. The question nobody answers: *do those checks work?* You cannot
find out from a real delivery, because you do not know which recordings are
actually broken — that is the thing you were trying to learn.

## The idea

Break the data yourself, in ways you record exactly.

You do not test a smoke detector by waiting for a fire. You light a candle under
it, because you know there is smoke, you know how much, and you know precisely
when. Same move here: take a clean corpus, plant defects of a known **type**, at
a known **rate**, in known **locations**, write all of that to a truth file, then
score each check against it. Now "this check catches 60% of time-offset defects"
is a measurement, not an opinion.

The method is borrowed from
[Hack-Verifiable Environments](https://arxiv.org/abs/2605.20744), which plants
detectable reward hacks *into* RL environments so gaming can be checked
deterministically instead of eyeballed after the fact. The same move applies to
training data: you cannot claim a quality check is hard to fool until you have
tried to fool it.

## The one trick that makes the numbers mean anything

A check that flags 61% of *everything* will look like it catches 61% of your
planted defects. It caught nothing — it just flags a lot.

So every score here is compared against its **matched baseline**: what that same
check flagged on *those same recordings* before they were corrupted. If recall
equals the matched baseline, the check learned nothing from the defect, however
impressive the raw number. This single comparison is what turns five of the
seven findings negative, and it is the thing most easily left out.

## What the eight findings say

| # | In plain terms | The number |
|---|---|---|
| 1 | The check almost everyone writes first — "do two steps overlap?" — has the **highest catch rate in the sweep and carries no information at all**. Sliding every timestamp by the same amount cannot create an overlap. | recall 0.60–0.74, equal to its matched baseline to three decimals at every rate |
| 2 | The misalignment size that actually hurts a trained model is **the one nothing detects**. Big, obvious offsets are caught; the small ones that silently corrupt training are not. | 93% missed at 0.2s, 85% at 2s, 7% at 60s |
| 3 | "Does my check also catch the real errors in this dataset?" is **not a valid test** unless the real errors are the same kind as the planted ones. Here they were not: planted = wrong timestamps, real = the person did the wrong thing. | 32 statistical tests, 0 significant (chance alone ≈ 1.6) |
| 4 | One check scored near-perfectly by **reading the answer key out of its own input**. Left unscreened, a benchmark ranks the circular check first and the working one last. | 0.971 vs 0.020 on Missing Step |
| 5 | A quality score that **passes on average can fail completely for one subgroup**. The 61% corpus-wide flag rate hides a per-recipe range of 15% to 100%. | two recipes flagged in full (17/17, 16/16); another 3/20; p < 0.0001 |
| 6 | A language model given the same information as the cheap checks **beats them on one defect out of four and is worse on another**, while costing money the cheap checks do not. Its best-looking score came from a side channel, not from detecting the defect it was credited with. | $2.63; wins on drift 0.677 vs 0.536 baseline, but 36% false alarms on clean data, and scores *below* baseline on boundary shift |
| 7 | A policy can **look trained by a cheap proxy and be on the floor at the real task**. Held-out reach correlation peaked at 80k steps and chose the checkpoint; that checkpoint still scored under 2% on rollouts. This ran on a **private** corpus, so it cannot be audited; re-scoring the same checkpoint at the shorter re-plan interval finding 8 showed to matter returned 2/450, so the floor is not an artifact of that setting. | held-out reach 0.839 at the selected checkpoint, rollout success 8/450 = 1.8%; 2/450 at `n_action_steps = 20` |
| 8 | Moved to a corpus with room to fall, the headline question **has an answer**: a half-second timing error costs a linear, measurable amount of robot competence — and at a realistic 10% corruption rate that cost is still **smaller than the noise between two training runs**. So the defect nothing detects is not harmless; it is just cheap enough, at low rates, to hide inside the measurement. | −0.136 coverage per unit defect rate, 95% CI [−0.233, −0.038], p = 0.014 across 8 trained policies |

Seven of these are negative results. That is the point: each one is a check,
a benchmark design, or a validity argument that looks reasonable and does not
survive measurement. The eighth is the positive one the other seven were
clearing the ground for.

## Terms, briefly

Enough to read the rest without a statistics background.

| Term | Means |
|---|---|
| **corpus** | the set of recordings in a delivery |
| **episode / recording** | one video plus its list of annotated steps |
| **defect** | something wrong with the annotation (timestamps shifted, a step's bounds moved, a duplicated clip) |
| **grader / check** | an automated test that reads a recording and flags it as suspicious or not |
| **recall** | of the recordings that really were broken, the fraction the check flagged |
| **precision** | of the recordings the check flagged, the fraction that really were broken |
| **false-positive rate** | how often the check flags clean, untouched data — its cry-wolf rate |
| **matched baseline** | what the check flagged on those same recordings *before* they were broken; the control recall must beat |
| **confidence interval** | the range the true rate plausibly sits in, given how few samples there are |
| **clustering (ICC)** | whether defects bunch up — all from one camera operator, one site, one recipe — rather than scattering at random. If they bunch, a random spot-check audit needs far more samples than the textbook formula says |
| **oracle** | a step that verifies the corruption did exactly what the truth file claims, before any check is scored |
| **policy** | a trained robot controller; Phase 7 asks what a data defect costs one |

---

## What is new here

Everything below this line is the detail: what is in the repository, how to run
it, and the full numbers behind each finding.

Injecting defects into robot data and scoring checks against them is not a new
idea — see
[docs/prior-art.md](docs/prior-art.md), chiefly arXiv 2606.05588. What is not
taken, and what this leads with:

1. A **defect-rate sweep.** Existing studies corrupt one fixed fraction of the
   data. Rate changes the answer, so this sweeps it.
2. **Precision and recall per defect type, with confidence intervals.** Existing
   work reports a single summary score (AUROC) that hides which operating point
   you would actually ship at, and hides ceilings — such as a defect that is
   never caught when it points one direction.
3. **Audit sampling when defects cluster.** The textbook formula for "how many
   clips must I spot-check?" assumes defects scatter at random. They do not, and
   the correction is large: 901 clips instead of 334 for one outcome here.
4. **Subgroup breakdown of a quality score** — a bar that passes on average and
   fails completely for one operator, one site or one recipe.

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

*Plainly: before scoring any check, prove the corruption actually happened the
way the truth file says. If the truth file claims a defect that is not in the
data, every check gets blamed for missing it. If the data changed in a way no
planted defect accounts for, a check can fire on that free signal and be
credited with catching something else. Both inflate or deflate every number
downstream, so this runs first.*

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

## The findings in full

Each section states the measurement and what it rules out. The one-line versions
are in the table near the top.

### Phase 2: the check most people write first carries no information

*Plainly: the most natural check — "do any two steps overlap in time?" — has the
best catch rate in the sweep and tells you nothing, because the defect it is
being credited with catching cannot produce an overlap. The matched baseline is
what exposes this.*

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

### Phase 2b: nothing cheap detects the desync band that matters

*Plainly: comparing the annotation against the video itself, rather than against
its own internal consistency, should be the stronger test. It is not — the
misalignments small enough to hurt a model are smaller than the resolution of
the signal available to check them.*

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

Putting Phases 2 and 2b together — how much of a given time offset each family
of check actually catches:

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

### Phase 4 preview: how strongly real defects cluster

*Plainly: if bad recordings bunch together — all from one operator, one site,
one recipe — then a random spot-check audit sees far fewer independent pieces of
evidence than it thinks, and needs to be much bigger. This measures whether they
bunch, and the expected answer was wrong.*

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

### Phase 7: a baseline on a private corpus, and why the question moved

Written up in [docs/phase7-findings.md](docs/phase7-findings.md), numbers in
[`results/phase7_act_rollout.json`](results/phase7_act_rollout.json) and the
re-plan-interval re-check in
[`results/phase7_nact20_recheck.json`](results/phase7_nact20_recheck.json).

**Read this one knowing it cannot be checked.** The corpus behind it is a private
simulated cooking dataset, not a public release, so every number here is an
observation you are asked to take on trust. Phase 8 runs on `lerobot/pusht` at a
pinned snapshot with its scripts in this repository, and can be reproduced end to
end. Where the two disagree, prefer Phase 8.

The durable finding is about a proxy. The checkpoint was selected by held-out
reach correlation rather than step count; held-out reach peaked at 80k steps while
the trained split kept improving, and a second machine's independently trained run
peaked at the same step. That checkpoint still scored **8/450 = 1.8%** on held-out
rollouts, against a scripted expert at 92-100% per step on the same simulator and
success monitors. **Reach correlation is not a cheap proxy for task success**, and a
policy that looks trained by that measure can be on the floor. The reach probes
never touched the re-plan interval, so this part is independent of the check below.

That 1.8% was also the basis for closing the phase -- a defect that halved
competence would move 8/450 to about 4/450, inseparable from noise (p = 0.38). After
Phase 8 found that ACT's default `n_action_steps = 100` was worth 0/200 versus 20/200
on identical weights, that basis was re-checked: the same checkpoint, re-scored on
the same 450 episodes at `n_action_steps = 20`, returned **2/450**. Exact McNemar on
the paired outcomes gives p = 0.109, so the drop itself is not significant — but a
rescue large enough to overturn the phase would have needed about 19/450, and the
floor is not explained by that setting. Only one alternative value was tried. The
phase's *other* reason for moving corpora never depended on it: success here is
all-or-nothing, and Phase 8's write-up is explicit that switching to a **graded**
endpoint is what made the effect measurable at all.

The lasting lesson is the one Phase 8 learned again: on this kind of work, most
apparent findings are measurement bugs until proven otherwise. Phase 7 caught two
-- a harness that would have scored a blind policy, and a timing estimate wrong by
47x. A third was suspected after Phase 8 and the re-check above did not find it.

### Phase 8: the exchange rate, measured

Written up in [docs/phase8-findings.md](docs/phase8-findings.md), numbers in
[`results/phase8_analysis.json`](results/phase8_analysis.json) and the
per-arm files beside it.

![Phase 8 dose-response](assets/phase8-dose-response.png)

Phase 7's question, asked again on PushT -- 206 episodes with a *graded* outcome
(how much of the target area the block covers) instead of a binary success that
floors out. Eight ACT policies, 20,000 steps each, 500 evaluation episodes each,
19 hours on one laptop, $0.

The defect is the same sub-second action/observation desync Phase 2b proved
invisible to every cheap check: the action track slid 5 frames (0.5 s) against
its own observations, planted in 10%, 25% or 50% of episodes, with observations
left bit-identical and every corpus oracle-verified before training.

**The cost is linear and measurable: −0.136 coverage per unit defect rate**, 95%
CI [−0.233, −0.038], p = 0.014 -- computed across the 8 trained policies, which
is the honest unit, not across the 4,000 individual rollouts.

The caveat is the interesting part. At a 10% defect rate the measured effect is
−0.011 and the two replicates straddle zero (+0.022 and −0.044), because *which*
episodes got corrupted moves the result more than the corruption rate does. Two
clean arms trained with different seeds landed 0.002 apart, so that spread is
not training noise. **For this defect at this rate, neither the cheap checks nor
the trained policy's own outcome can see it** -- the cost only becomes legible
at 25-50%.

Two measurement bugs were found and fixed before any of this was believed, both
of which would have produced a confident wrong answer. The larger one: ACT's
default `n_action_steps = 100` makes the policy drive a third of every episode
open-loop, which alone was the difference between **0/200 and 20/200 successes
on identical weights**. The first headroom gate failed because of it, and so, as
far as this setting reaches, did Phase 7 -- that phase's 450-episode evaluation
used the same default, and [docs/phase7-findings.md](docs/phase7-findings.md) has
been rewritten around what survives the correction and what does not.

## Data

Not in this repository and never committed. See
[docs/phase0-findings.md](docs/phase0-findings.md) for what the release
contains, which of its properties are genuine invariants and which are already
violated by the pristine data, and the unresolved MIT-versus-Apache-2.0 licence
contradiction inside the release itself.
