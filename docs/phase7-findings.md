# Phase 7: the exchange rate is not measurable on this corpus

Phase 7 asks what a data defect costs a trained policy: inject a defect at a known rate,
retrain, and read the drop in task success. That requires a clean baseline with headroom.
This phase measured the baseline and found there is none. No defect was injected.

> **Correction pending re-measurement (2026-12-19).** Phase 8 found that ACT's default
> `n_action_steps = 100` makes the policy execute 100 actions open-loop per forward pass, and
> that on PushT this alone was the difference between 0/200 and 20/200 successes *on identical
> weights* (see `phase8-findings.md`, "Two measurement bugs"). The 450-episode evaluation
> below used that default. The 8/450 figure is therefore a lower bound on what this
> checkpoint can do, and the conclusion that the corpus has no headroom may be an artifact of
> the inference setting rather than a property of the corpus or the policy. The 80,000-step
> checkpoint is still on disk; re-evaluating it at a shorter re-plan interval would settle
> this, and has not been run. Nothing else in this document has been retracted: the
> checkpoint-selection result and the two measurement notes stand on their own.

## What was measured

An ACT policy trained from scratch on the so101-cook salad corpus (1,800 episodes,
707,399 frames, 1,440 used for training and 360 held out), then evaluated on 450 held-out
layouts with the same harness and the same eval seeds that produced
`so101-cook/reports/eval.json`.

| test | success |
|---|---|
| place_cucumber | 2/50 |
| place_tomato | 1/50 |
| place_onion | 0/50 |
| pour_parsley | 0/50 |
| pour_olive_oil | 2/50 |
| pour_lemon_juice | 0/50 |
| add_salt | 1/50 |
| stir | 2/50 |
| recipe (oracle switch) | 0/50 |
| **total** | **8/450 = 1.8%** |

95% Wilson interval [0.9%, 3.5%]. Training: 100,000 steps, 7h37m on one Mac, $0.

## Why this closes the phase

| policy | success | 95% CI |
|---|---|---|
| ACT 80k (this run) | 8/450 = 1.8% | [0.9%, 3.5%] |
| SmolVLA 20k (so101-cook) | 3/450 = 0.7% | [0.2%, 1.9%] |
| ACT v1 (second machine) | 10/450 = 2.2% | [1.2%, 4.0%] |
| scripted expert (control) | 46-50 of 50 per step | ~0.92-1.00 |

ACT is not significantly better than SmolVLA (two-sided Fisher p = 0.22), and this run does
not differ from the independently trained ACT on the second machine (p = 0.81). The policy
change was not the problem, and neither was the training budget.

The measurement Phase 7 wants needs a baseline high enough that a defect can push it down
detectably. At 1.8%, with an upper confidence bound of 3.5%, there is nothing to push. A
defect that halved policy competence would move 8/450 to about 4/450, which this eval cannot
distinguish from noise (Fisher p = 0.38 for that contrast). Injecting defects here would buy
a null result caused by the floor, not by the defect -- the same confound the matched-baseline
work in Phase 2 exists to prevent.

The expert control rules out the obvious alternative explanation: the simulator, the success
monitors, and the task itself are all satisfiable, at 92-100% per step. The gap is between
the recorded corpus and what a policy learns from it, and it is not a defect-sized gap.

## What the checkpoint sweep showed

`run_act.sh` evaluated held-out reach at every 20k steps. The checkpoint was selected by
held-out performance, not by step count.

| ckpt | held-out corr (5 probes) | gate | trained corr |
|---|---|---|---|
| 20k | 0.764 0.382 0.340 0.360 0.242 | fail | 0.837 |
| 40k | 0.766 0.430 0.421 0.294 -0.004 | fail | 0.847 |
| 60k | 0.770 0.516 0.499 0.365 0.238 | fail | 0.863 |
| **80k** | **0.839 0.534 0.527 0.395 0.233** | **pass** | 0.878 |
| 100k | 0.822 0.480 0.489 0.397 0.211 | fail | 0.902 |

Held-out reach peaks at 80k and declines by 100k while the trained split keeps improving
(0.878 -> 0.902): the last 20k steps are memorisation. The second machine's run peaked at the
same step, so this is a property of the corpus and the recipe, not of one machine or one copy
of the data.

Held-out reach did not, however, predict rollout success: the checkpoint that passed the reach
gate still scores 1.8%. Reach correlation and task success are different quantities, and the
first is not a cheap proxy for the second. That is worth stating plainly, because the earlier
reading of the second machine's ACT run -- "trained, correlations look reasonable" -- was not
evidence of a working policy, and this eval is what shows the difference.

Evaluating 100k in rollout as well would not add information: both checkpoints sit on the
floor, and 8/450 against any plausible 100k result is not separable at this sample size.

## Two measurement notes

**The stock harness would have scored a blind policy.** `policy_act_fn` passes the instruction
text to the model and never builds `observation.environment_state`. ACT has no text input, so
the step identity reaches it only through that one-hot; without it the policy is asked to
perform an unspecified step and fails for the wrong reason. The 72 instruction strings across
`PARAPHRASES` and `RECIPE_TEXTS` map to step codes with no collisions, so the step code is
recoverable exactly from the text the harness already passes, and `run_policy_episode` runs
unmodified. `eval_act.py` refuses to evaluate a checkpoint whose config lacks an 8-wide
`observation.environment_state`, so a future run cannot fail silently this way.

**The first timing measurement was wrong by 47x.** One episode appeared to take 995 s, which
would have made 450 episodes a 124-hour job and killed the phase on cost. The first log line
of that run is stamped 16 minutes after the run began: macOS was validating a freshly
installed virtual environment's libraries on first import. Profiled separately, the simulator
costs 25 ms per frame, the success monitors ~0 ms, and the policy 0.27 s per 100-frame action
chunk and 1 ms per queued pop. Re-run warm, an episode takes 21 s. The full eval took 1.96 h
of wall time in three lanes.

## Status

Phase 7 is blocked on the corpus, not on effort or money. Measuring what a defect costs a
policy needs a corpus on which a policy can be trained to meaningful competence first.
Reporting the cost of a defect against a 1.8% baseline would be reporting noise.
