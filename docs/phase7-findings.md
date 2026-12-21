# Phase 7: a baseline on a private corpus, and why the question moved

Phase 7 asks what a data defect costs a trained policy: inject a defect at a known rate,
retrain, and read the drop in task success. That requires a clean baseline with headroom.
This phase measured the baseline on a simulated cooking corpus, concluded there was none,
and moved the question to a public corpus. **Phase 8 is where that question gets answered**
-- see [phase8-findings.md](phase8-findings.md).

This document is kept for the method notes and the corpus-selection record. Two things
about it are weaker than the original write-up implied, and both are stated before the
numbers rather than after.

## What is and is not checkable here

**The corpus behind this phase is private.** It is a 1,800-episode simulated cooking
dataset of mine, not a public release, so nothing below can be reproduced or audited by a
reader of this repository. Every number in this document is an observation you are being
asked to take on trust.

Phase 8 does not have that property. It runs on `lerobot/pusht`, pinned to an exact
snapshot, and its scripts are in this repository: anyone can download the corpus, plant the
defect, verify the corruption, train the eight policies and reproduce the result. When the
two phases disagree, prefer Phase 8 -- not because its corpus is better, but because its
answer can be checked.

**The evaluation below used ACT's default re-plan interval.** Phase 8 found that
`n_action_steps = 100` makes the policy execute 100 actions open-loop per forward pass, and
that on PushT this alone was the difference between 0/200 and 20/200 successes *on identical
weights* (see [phase8-findings.md](phase8-findings.md), "Two measurement bugs"). The 450
episodes below ran at that default, with eight recipe steps per episode and a 750-frame
budget, so each recipe step was driven by roughly one action chunk. The headline figure is
therefore a lower bound on what this checkpoint can do.

## What was measured

An ACT policy trained from scratch on the salad corpus (1,800 episodes, 707,399 frames,
1,440 used for training and 360 held out), then evaluated on 450 held-out layouts with the
same harness and eval seeds that produced `so101-cook/reports/eval.json`.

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

95% Wilson interval [0.9%, 3.5%]. Training: 100,000 steps, 7h37m on one Mac, $0. Re-plan
interval: ACT's default, `n_action_steps = 100`.

Against the same simulator and the same success monitors, a scripted expert scores 46-50 of
50 per step. That control rules out the obvious alternative explanation: the simulator, the
monitors and the task are all satisfiable. Whatever the gap is, it is between the recorded
corpus and what a policy learns from it.

### Settling it

The 80,000-step checkpoint is still on disk, so the correction is testable rather than
permanent: the same 450 episodes, the same harness and the same eval seeds, re-run with a
shorter re-plan interval, give a matched comparison in which only that setting differs.
`eval_act.py` takes an `--n-action-steps` override for exactly this. The result will be added
here when it lands; until then the 1.8% above should be read as a lower bound and not as a
measurement of the corpus.

## Why the question moved

Two reasons, and only one of them is in doubt.

**The binary endpoint.** The measurement Phase 7 wants needs a baseline a defect can push
down detectably. A defect that halved policy competence would move 8/450 to about 4/450,
which this eval cannot distinguish from noise (Fisher p = 0.38 for that contrast). Even a
baseline several times higher would still be a weak instrument, because success here is
all-or-nothing: an episode that does almost everything right scores exactly the same as one
that does nothing. Phase 8's write-up is explicit that switching to a **graded** endpoint --
the fraction of the target area covered, rather than a 95%-coverage threshold -- is what made
the effect measurable at all. That reason stands regardless of the re-plan interval.

**The floor.** The claim that this corpus had no headroom rests on 8/450, and 8/450 was
measured at the default re-plan interval. This is the part the correction above puts in
question.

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
(0.878 -> 0.902): the last 20k steps are memorisation. A second machine's independently
trained run peaked at the same step, so this is a property of the corpus and the recipe, not
of one machine or one copy of the data.

Held-out reach did not, however, predict rollout success: the checkpoint that passed the
reach gate still scored 1.8%. **Reach correlation and task success are different quantities,
and the first is not a cheap proxy for the second.** This holds whatever the re-plan interval
turns out to be worth -- the reach probes never involved it. It is worth stating plainly,
because the earlier reading of the second machine's run -- "trained, correlations look
reasonable" -- was not evidence of a working policy.

## Two measurement notes

Both are independent of the corpus and of the re-plan interval, and both are the durable
content of this phase.

**The stock harness would have scored a blind policy.** `policy_act_fn` passes the
instruction text to the model and never builds `observation.environment_state`. ACT has no
text input, so the step identity reaches it only through that one-hot; without it the policy
is asked to perform an unspecified step and fails for the wrong reason. The 72 instruction
strings across `PARAPHRASES` and `RECIPE_TEXTS` map to step codes with no collisions, so the
step code is recoverable exactly from the text the harness already passes, and
`run_policy_episode` runs unmodified. `eval_act.py` now refuses to evaluate a checkpoint
whose config lacks an 8-wide `observation.environment_state`, so a future run cannot fail
silently this way.

**The first timing measurement was wrong by 47x.** One episode appeared to take 995 s, which
would have made 450 episodes a 124-hour job and killed the phase on cost. The first log line
of that run is stamped 16 minutes after the run began: macOS was validating a freshly
installed virtual environment's libraries on first import. Profiled separately, the simulator
costs 25 ms per frame, the success monitors ~0 ms, and the policy 0.27 s per 100-frame action
chunk and 1 ms per queued pop. Re-run warm, an episode takes 21 s.

Together these are the phase's real lesson, and it is the same one Phase 8 learned again the
hard way: **on this kind of work, most of the apparent findings are measurement bugs until
proven otherwise.** Phase 7 caught two and shipped with a third.

## Status

Closed. The question Phase 7 could not answer on a private corpus with a binary endpoint is
answered in [phase8-findings.md](phase8-findings.md) on a public one with a graded endpoint:
a 0.5 s action/observation desync costs 0.136 of task coverage per unit defect rate, and at a
realistic 10% rate neither the cheap checks nor the policy's own outcome can see it.
