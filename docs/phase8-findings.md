# Phase 8: the exchange rate, measured

*Plain version: Phase 7 asked "how much does a data defect cost the trained robot?" and got
no answer, because the policy it trained almost never succeeded — you cannot measure a drop
from a number that is already on the floor. Phase 8 redoes the experiment on a corpus with
room to fall, and this time the answer is a number: corrupting a fraction f of the training
episodes with a half-second timing error costs about `0.136 × f` of task coverage, against a
clean baseline of 0.641. At f = 0.1 that cost is smaller than the noise between two runs, so
it is invisible. At f = 0.5 it is roughly a tenth of the robot's competence.*

## The question

Phase 2b established that a sub-second action/observation desync is invisible to every cheap
dataset check: the matched baseline for `step_overlap` recall was identical to its corrupted
recall at every rate tested. That is a statement about *detection*. It says nothing about
whether the defect matters. A defect no check can see and that costs nothing is a
non-problem; a defect no check can see and that halves the policy is the whole reason this
repository exists.

Phase 7 tried to settle that on a private cooking corpus and could not: the clean policy
succeeded 8 times in 450 episodes, so a defect that halved its competence would have moved the
count to 4, which is indistinguishable from noise (Fisher p = 0.38). That phase read the
failure as a property of the corpus, and the `n_action_steps` bug below put that reading in
question -- so the same checkpoint was re-scored at `n_action_steps = 20` and returned 2/450,
which leaves the floor unexplained by that setting (see
[phase7-findings.md](phase7-findings.md), "The interval, tested"). What was never in doubt is
the endpoint: binary success on an eight-step recipe is a weak instrument at any baseline, and
a corpus nobody outside can download is a weak place to publish from.

## The corpus

PushT (`lerobot/pusht`): 206 episodes, 25,650 frames, 10 fps, 7.7 MB. Chosen over ALOHA
because ALOHA's 50 episodes make a 5% defect rate 2.5 episodes — a rate you cannot plant
without rounding it into something else.

PushT also supplies a **graded** outcome. Its reward is the fraction of the target area the
block covers, so `avg_max_reward` (mean best coverage per episode) measures partial
competence. Binary success requires 95% coverage and floors out exactly the way Phase 7 did.
This distinction turns out to be the whole experiment: see "What the endpoint choice bought"
below.

## The defect

`scripts/inject_desync.py` plants an action/observation time desync: the action track slides
5 frames (0.5 s at 10 fps) later against its own observations, holding the edge value. This
is the per-frame analogue of the `global_time_offset` defect from Phase 2b, and deliberately
sits in the sub-second band that phase proved invisible.

Observations are untouched — `videos/` is symlinked, not copied. A defect that also perturbed
the observations could be detected by noticing the perturbation, which would measure the
injector rather than the defect.

Victims are drawn in **count space, not rate space**: `floor(rate × n_episodes + 0.5)`
episodes are chosen by a seeded PCG64 draw, so the achieved rate is recorded rather than
assumed (0.1019, 0.2524, 0.5000 for the three nominal rates).

## Oracle verification, before any number was believed

`scripts/verify_desync.py` compares each corrupted corpus against its source and its own
`truth.json`, reporting `missing` (claimed changed, actually unchanged) and `unexpected`
(changed, never claimed) separately, and checking that the shift is exactly k frames
edge-held and that every non-`action` column is bit-identical.

All six corpora pass: 0 missing, 0 unexpected, 0 wrong shift, non-action columns identical,
row counts matching truth exactly.

A verifier that only ever prints PASS proves nothing, so it was given a negative control: fed
`r25_s1`'s data against `r25_s2`'s truth file it reports **41 missing and 41 unexpected** —
exactly 52 − 11 shared, where 11 is the overlap between the two seeded draws computed
independently. The verifier can fail, so its passes carry information.

The two independent draws at each rate overlap at hypergeometric expectation (21²/206 = 2.1
expected, 2 observed; 52²/206 = 13.1 expected, 11 observed; 103²/206 = 51.5 expected, 52
observed), which is the check that the "seeded draw" is actually drawing.

## Two measurement bugs, found before the sweep ran

Both would have produced a confident, wrong answer. Neither announced itself.

**1. The clean baseline was being scored blind.** ACT's default configuration sets
`n_action_steps = 100`: the policy emits 100 actions per forward pass and executes all of
them open-loop. A PushT episode is 300 steps, so the robot was driving a third of every
episode with no feedback at all. On identical weights, changing only how often the policy
re-plans:

| `n_action_steps` | eval seed | episodes | success | `avg_max_reward` |
|---|---|---|---|---|
| **100** (library default) | 8000 (held out) | 200 | **0/200** | 0.373 |
| 32 | 8000 (held out) | 200 | 17/200 | 0.641 |
| **20** | 8000 (held out) | 200 | **20/200** | **0.650** |
| 12 | 8000 (held out) | 200 | 16/200 | 0.566 |
| 8 | 7000 (selection) | 50 | 3/50 | 0.462 |
| 4 | 7000 (selection) | 50 | 0/50 | 0.173 |
| 1 | 7000 (selection) | 50 | 0/50 | 0.087 |

The optimum is interior: too long is blind, too short starves ACT of the action chunk it was
trained to emit. The setting was selected on seed 7000 by `avg_max_reward` and confirmed on a
held-out seed 8000 with 200 episodes, where a flashy "24% at `n=12`" from the selection seed
came back as 8.0% — selection noise, exactly as its ±15-point confidence interval predicted.
The sweep's eval seed (9000) is held out from both.

Without this, the headroom gate reported 4%, 0%, 0%, 2% across checkpoints 5k→20k: flat and
low, which is the signature of *wrong policy for this corpus* and would have sent this phase
to a rented GPU. At `n_action_steps = 20` the same four checkpoints give a rising curve
(2.0% → 4.5% → 9.5% → 10.0% success; 0.454 → 0.604 → 0.621 → 0.650 coverage), which is the
signature of a policy still learning. Same weights. Same data. A knob.

**2. The evaluation harness crashed, then ran 23× faster.** `lerobot-eval` spawns env worker
processes, and on this machine numpy dies inside them (`Could not parse python long as
longdouble`). Running the envs in the main process (`--eval.use_async_envs=false`) both fixes
the crash and drops the cost from 17.5 s/episode to **0.34 s/episode**. The 17.5 s figure,
measured during a Phase 7 probe and used to budget this phase, was almost entirely subprocess
overhead.

## The design

8 arms, 20,000 ACT steps each, 500 evaluation episodes each, all on one Mac, 19h22m, $0.

| | injection seed 1 / train seed 1000 | injection seed 2 / train seed 1001 |
|---|---|---|
| **clean** | `clean_s1000` | `clean_s1001` |
| **rate 0.1** | `r10_s1` | `r10_s2` |
| **rate 0.25** | `r25_s1` | `r25_s2` |
| **rate 0.5** | `r50_s1` | `r50_s2` |

Every defect arm is compared against **the clean arm that shares its training seed** — the
matched-baseline discipline from Phase 2, applied to training noise rather than to detection.
The two clean arms exist precisely to measure what a seed change alone moves, so that any
per-rate spread can be read against it.

Arms run in an order (whole seed-1 ladder, then a clean arm, then seed-2) that leaves a
usable experiment if the machine is interrupted.

## Results

| arm | rate | train seed | `avg_max_reward` | SEM | median | success | ≥0.8 coverage |
|---|---|---|---|---|---|---|---|
| `clean_s1000` | 0 | 1000 | 0.641 | 0.015 | 0.704 | 48/500 (9.6%) | 228/500 |
| `clean_s1001` | 0 | 1001 | 0.643 | 0.015 | 0.709 | 49/500 (9.8%) | 231/500 |
| `r10_s1` | 0.1 | 1000 | 0.663 | 0.015 | 0.778 | 51/500 (10.2%) | 247/500 |
| `r10_s2` | 0.1 | 1001 | 0.599 | 0.015 | 0.654 | 36/500 (7.2%) | 196/500 |
| `r25_s1` | 0.25 | 1000 | 0.589 | 0.015 | 0.631 | 38/500 (7.6%) | 187/500 |
| `r25_s2` | 0.25 | 1001 | 0.610 | 0.015 | 0.641 | 37/500 (7.4%) | 201/500 |
| `r50_s1` | 0.5 | 1000 | 0.588 | 0.016 | 0.633 | 34/500 (6.8%) | 195/500 |
| `r50_s2` | 0.5 | 1001 | 0.564 | 0.015 | 0.614 | 20/500 (4.0%) | 167/500 |

### Matched pairs

| rate | mean Δ coverage | the two pairs | spread |
|---|---|---|---|
| 0.1 | **−0.011** | +0.022, −0.044 | 0.066 |
| 0.25 | **−0.043** | −0.052, −0.033 | 0.018 |
| 0.5 | **−0.066** | −0.053, −0.078 | 0.026 |

**Clean vs clean, training seed alone: 0.002.** Two independently seeded training runs on the
same data landed within 0.002 coverage of each other. Training stochasticity is not the
limiting noise here — which means the 0.066 spread between the two rate-0.1 arms is
attributable to *which episodes were corrupted*, not to how the policy trained. At low rates,
the identity of the victims matters more than anything else in the pipeline.

### Dose-response, at the arm level

Treating each trained policy as one observation (8 arms, 6 degrees of freedom):

```
slope      -0.1357 coverage per unit defect rate
95% CI     [-0.2331, -0.0382]
t / df / p  -3.41 / 6 / 0.0144
intercept   0.641  (clean)
```

**This is the exchange rate.** A fraction f of episodes carrying a 0.5 s desync costs about
`0.136 × f` of mean coverage: 0.014 at f = 0.1, 0.034 at f = 0.25, 0.068 at f = 0.5, against a
clean baseline of 0.641.

### How much the episode-level p-values are worth

| rate | pooled n | coverage | diff | SE | t | p (Welch) | p (Fisher, success) |
|---|---|---|---|---|---|---|---|
| 0.1 | 1000 | 0.631 | −0.011 | 0.015 | −0.72 | 0.47 | 0.49 |
| 0.25 | 1000 | 0.599 | −0.043 | 0.015 | −2.86 | 0.0043 | 0.094 |
| 0.5 | 1000 | 0.576 | −0.066 | 0.015 | −4.37 | 1.3 × 10⁻⁵ | 3.5 × 10⁻⁴ |

Those p-values treat 500 rollouts from one trained policy as 500 independent observations.
They are not. ICC across the 8 arms is 0.0079 — small, but with 500 episodes per cluster the
design effect is **5.0**, so every episode-level standard error above is understated by about
**2.2×**. Corrected, rate 0.5 sits near t ≈ 2.0 rather than 4.4.

At the arm level, clean vs rate-0.5 differ by +0.066 with an exact permutation p of 0.333 —
which is **the smallest value two arms per cell can produce** (6 possible splits of 4 arms).
That is the design's floor, not evidence against the effect. The regression across all 8 arms
is what carries the finding, because it uses the dose rather than a single contrast.

## What the endpoint choice bought

The same sweep, scored on binary success instead of coverage: clean 97/1000, rate-0.5
54/1000. Nominally p = 3.5 × 10⁻⁴, but the two rate-0.5 arms are 34/500 and 20/500 — a 70%
relative disagreement between replicates. Coverage gave 0.588 and 0.564, a 4% disagreement.
Both describe the same two policies.

Binary success threw away every episode that got the block 80% of the way there, and 195 and
167 of those episodes respectively cleared 0.8 coverage. Choosing the graded endpoint is what
made 500 episodes per arm sufficient; on success alone this phase would have reproduced
Phase 7's shrug on a corpus that had the headroom all along.

## What this says about the 10% regime

At rate 0.1 the mean matched-pair effect is −0.011 and the two pairs straddle zero. The
predicted cost from the dose-response line is −0.014. Both are below the 0.066 spread between
the two arms at that rate.

So for this defect, at this rate, on this corpus:

- the cheap dataset checks cannot see it (Phase 2b, matched baseline identical at every rate)
- the trained policy's outcome cannot see it either, at the scale a careful experiment can
  afford

The cost only becomes legible at 25–50% corruption. This is a narrower and more useful claim
than either "the check is broken" or "the defect doesn't matter": the defect has a real,
linear, measurable cost, and at realistic corruption rates that cost is smaller than the
measurement noise of an eight-arm, 4,000-episode experiment.

## Limits

- **One defect type, one shift magnitude.** 0.5 s at 10 fps. Whether the slope is linear in
  shift magnitude as well as in rate is untested.
- **Two arms per cell.** Enough for a dose-response regression across 8 arms, not enough for a
  per-cell contrast. The permutation floor of 1/3 is a design limit.
- **One policy, one step budget.** ACT at 20,000 steps, where the checkpoint curve is still
  rising (0.621 → 0.650 between 15k and 20k, ~1.3 SEM). A saturated policy might absorb the
  defect differently.
- **Simulation.** PushT initial states are i.i.d. draws, so there is no cluster structure in
  the evaluation beyond the arm itself. Real deployments have more.
- **The exchange rate is for outcome, not for detection.** It says what the defect costs, not
  what any check would catch.

## Reproducing

```bash
scripts/headroom_gate.sh 20000 5000 50     # train clean, evaluate every checkpoint
scripts/sweep.sh                            # all 8 arms, ~19 h on an M-series Mac
scripts/verify_desync.py <src> <corpus>     # oracle check, per corpus
scripts/analyze_sweep.py                    # tables above + results/phase8_analysis.json
```

Per-episode coverage for all 4,000 rollouts is in `results/arm_*.json`, so every number above
can be recomputed without re-running anything.
