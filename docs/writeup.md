# Planted defects in egocentric manipulation data: four measurements

What a quality check on robot training data actually catches, measured by
planting defects whose type, size and location are known, then scoring the
checks against both the planted defects and the real ones the corpus already
carries.

Five checks, four planted defect types, twenty cells, six of which carry
information.

All work is on CaptainCook4D: 384 egocentric cooking recordings, 94.5 hours,
5,700 annotated steps, 8 participants, 10 sites, and 2,574 annotations of real
mistakes the participants were asked to make. Every number below was measured on
this machine at no compute cost. Code and result files are in this repository.

## Why plant defects

A quality grader's score can be earned in ways that have nothing to do with
detecting the defect. It can fire constantly and collect recall as a base rate.
It can read the answer out of its own input. It can appear to work at one defect
size and carry no information at another. None of those are visible from a
single reported number.

Planting defects of known type, size and location makes each of them
measurable: the grader is blind, the ground truth is exact, and the same grader
can be run on the pristine corpus to establish what it does when there is
nothing to find. The approach is taken directly from
[Hack-Verifiable Environments](https://arxiv.org/abs/2605.20744), which plants
detectable reward hacks inside RL environments so gaming can be checked
deterministically rather than inspected after the fact.

Three measurement choices do most of the work, and each one changed a result:

1. **The false-positive rate on pristine data is measured, never assumed.**
2. **The control for recall shares recall's denominator** — how often the grader
   fired on *those same episodes* before they were corrupted.
3. **Defect size is swept**, and the sweep is split by sign.

## What was built

| Piece | Does |
|---|---|
| Defect generators | Plant a defect of known type and size, seeded and reproducible, recording every change |
| Oracle | Proves an injection did exactly what its truth file claims, and nothing else |
| Graders | Five checks, four scored and one kept deliberately out of the registry |
| Scoring | Precision, recall and the matched baseline, all with Wilson intervals |
| Audit sampling | Intraclass correlation with a cluster bootstrap, design effect, cluster-widened intervals, and a sample-size calculator |

The oracle runs before any grader is scored. It reports two failure classes
separately: a defect the truth file claims that is not present, and a change in
the data no planted defect accounts for. The second is the dangerous one — an
unrecorded side effect is a free signal a grader can fire on while being
credited with detecting something else.

Phase 1's gate is that the oracle recovers every planted defect and finds
nothing unaccounted, swept over 12 seeds and 5 rates for every registered defect
type.

## Finding 1: the check most people write first carries no information

`step_overlap` flags an episode where one step starts before the previous one
ends. It has the **highest recall of any grader measured**, 0.60 to 0.74.

Against a global annotation time offset:

| Rate | Recall | Matched baseline | Precision |
|---|---|---|---|
| 0.05 | 0.663 | 0.663 | 0.054 |
| 0.10 | 0.595 | 0.595 | 0.096 |
| 0.25 | 0.598 | 0.598 | 0.244 |
| 0.50 | 0.604 | 0.604 | 0.494 |

Recall equals the baseline to three decimals at every rate. Not approximately —
exactly. Sliding every step by one delta cannot create or remove an overlap, so
the grader flags precisely the same recordings before and after corruption.
`chronology` behaves identically.

Precision tracks the injection rate and nothing else, which is what a check
firing at a fixed 61.2% regardless of the data produces. That 61.2% is not a
property of the defect: **235 of the 384 pristine recordings already contain
overlapping adjacent steps**, along with 72 whose steps are out of chronological
order. Scored without measuring that, `step_overlap` reports precision 0.494 at
a 50% injection rate and looks like a working check.

Meanwhile `video_duration_bounds` — the only check comparing the annotation
against anything outside itself — has **precision 1.000 at every rate** and a
0.000 false-positive rate, with recall 0.063 to 0.096.

**Ranking graders by recall ships both useless checks and bins the one that
works.**

### It can be worse than uninformative

Against `annotator_drift` — an offset that grows across the session, so the
first step does not move and the last moves furthest — the same check fires
*less* often on the defective version than on the sound one:

| Rate | Recall on drift | Its own baseline |
|---|---|---|
| 0.05 | 0.568 | 0.663 |
| 0.10 | 0.484 | 0.595 |
| 0.25 | 0.531 | 0.598 |
| 0.50 | 0.545 | 0.604 |

Drift spreads successive steps apart, removing overlaps the clean annotation
had, so the check reports the defective annotation as *cleaner* than the
original. A pipeline gating on overlap would preferentially keep drifted
annotations and discard sound ones. Negative information is worse than none,
and only the matched baseline makes it visible: against the pooled clean rate
of 0.612 these figures read as unremarkable detection.

### And it does not reject clips evenly

A pooled false-positive rate says what share of a delivery a check rejects. It
does not say whose. Broken out by task, that single 61.2% hides a range from
**0.150 to 1.000**: two recipes have every recording flagged (17/17 and 16/16),
while Cucumber Raita has 3 of 20. Worst group against the rest is 0.150 against
0.637, p < 0.0001 against a Bonferroni-corrected threshold of 0.0021.

The mechanism is plain once the groups are visible. A recipe whose steps run in
parallel — fry the tomatoes while the omelet sets — produces annotations whose
intervals legitimately overlap; a strictly sequential recipe does not. The check
is measuring how parallel the cooking is, and rejecting concurrency.

So a pipeline gating on it **removes two entire recipes from the dataset and
keeps 85% of another, while detecting nothing**. Not a uniform tax on review
budget, which is how 61% reads when pooled, but a structural bias in which tasks
survive curation. By operator, nothing survives correction on any grader, which
is consistent with Finding 5.

## Finding 2: nothing cheap detects the desync band that matters

Detectability of a global offset is set by the slack at each end of the clip. A
positive offset shows up once it exceeds the trailing slack, median 7.97 s. A
negative one shows up once it exceeds the lead-in, median 7.11 s, and drives a
timestamp below zero. The two checks are exact complements: each catches the
opposite sign at a rate of precisely 0.000.

| Offset | Caught by annotation-only checks | **Missed** |
|---|---|---|
| 0.2 s | 0.072 | **0.928** |
| 2 s | 0.151 | **0.849** |
| 5 s | 0.352 | **0.648** |
| 15 s | 0.715 | **0.285** |
| 60 s | 0.928 | **0.072** |

The obvious next move is to compare the annotation against the video itself.
The release ships 1-second Omnivore embeddings for all 384 recordings, so a
grader that aligns annotated step boundaries against embedding change points
costs nothing to build.

**It does not help at any operating point that matters.** At 1 and 2 second
offsets its recall equals its own false-positive rate at every tolerance —
0.106 against 0.107 at a 15 s tolerance. A one-second feature stride cannot
resolve a one-second misalignment, and no amount of corpus changes that. Where
it does carry information it is dominated: at 15 s it has more recall than the
bounds checks and pays a 31% false-positive rate for it; at 60 s the bounds
checks beat it outright while reporting nothing on clean data. Its shift
estimate carries a 3.5 to 5.0 s median absolute error, so it cannot measure the
desync either.

An offset large enough for the cheap checks to catch is one obvious enough to be
caught in review. **The band that silently damages a trained policy — a fraction
of a second to a few seconds, where state and action stop corresponding — is
invisible to every check measured here.**

The practical corollary is not about graders. The cheapest reliable detector of
a capture desync is recording the clocks at capture time, so the question never
has to be recovered from the delivery. A pipeline inferring desync from
delivered annotations has already lost the information it needs.

## Finding 3: a real-error channel cannot validate a capture-defect grader

CaptainCook4D carries 220 recordings with real human errors across 7 tags, which
makes it tempting as a validity check on the planted channel: do the graders that
catch planted defects also catch real ones?

**32 Fisher exact tests, zero significant.** At alpha 0.05 across 32 tests,
chance alone would have produced about 1.6.

| Grader | Flag rate given a real error | Given none | p |
|---|---|---|---|
| step_overlap | 0.623 | 0.598 | 0.672 |
| chronology | 0.173 | 0.207 | 0.429 |
| video_duration_bounds | 0.000 | 0.000 | 1.000 |
| negative_time | 0.000 | 0.000 | 1.000 |

The reason is a category difference, not a failure. Planted defects are
annotation and capture defects: the timestamps are wrong relative to the content.
CaptainCook4D's real errors are task-execution errors: the timestamps are right
and the participant did the wrong thing. A timing grader reads timestamps and
cannot see the second kind.

Two details kept straight. `chronology` points the **wrong way**, firing less
often on error recordings than clean ones, and its two closest-to-significant
cells are both backwards. `video_duration_bounds` and `negative_time` are
**untestable here rather than negative**: both flag 0 of 384 pristine
recordings, so neither has any variance to test.

**The lesson that generalises:** "does my grader also catch the real errors in
this dataset?" is not a well-posed validity check unless the real errors belong
to the same category as the planted ones. Nothing in a dataset's documentation
prompts that check.

## Finding 4: the only check that detects real errors reads the answer key

`skipped_step` flags an episode containing a step whose time bounds are both
-1.0, which is how CaptainCook4D records a step the participant skipped.

| Label | Flag rate given the tag | Given none | p |
|---|---|---|---|
| Missing Step | **0.971** | 0.020 | < 0.0001 |
| Technique Error | 0.704 | 0.073 | < 0.0001 |
| Measurement Error | 0.701 | 0.160 | < 0.0001 |
| any recorded error | 0.636 | 0.006 | < 0.0001 |

It discriminates every label, overwhelmingly, while inferring nothing. The
Missing Step row is near-identity by construction: the sentinel *is* the label.
The other rows follow because a recording where someone skipped a step is a
recording where things went wrong generally.

So on this corpus every honest grader is flat against real errors, and the one
that separates them is reading the answer key. **A benchmark reporting detection
rates against dataset-supplied labels without a leakage check ranks the circular
check first and the working one last** — the same inversion as Finding 1,
reached by a different route. The grader is kept in the repository and out of the
scored registry.

## Finding 5: on this corpus, defects cluster by task, not by operator

An audit bound computed as though samples were independent is narrower than
clustered data supports, which reports a delivery as safer than it is. The
correction needs an intraclass correlation, and nobody publishes one for this
kind of data, so it was measured: 8 operators, 10 sites, 24 tasks, with a
cluster bootstrap.

**23 of 24 intervals include zero.** Two survive:

| Outcome | Grouped by | ICC | 95% CI | Design effect | Clips to audit |
|---|---|---|---|---|---|
| Timing Error | task | 0.113 | [0.021, 0.198] | 2.70 | **901** vs 334 |
| Temperature Error | task | 0.107 | [0.039, 0.174] | 2.60 | **515** vs 198 |

Clustering **by operator is not detectable** — every eight-operator interval
includes zero, most pinned at [0.000, 0.000]. **By site it is not established**
either, despite point estimates up to 0.054. The project plan had asserted that
defects cluster by operator and session. On this corpus they cluster by recipe,
and only for the two error types a recipe would plausibly induce: a step reading
"microwave for 30 seconds" invites a timing error from anyone.

Read against a necessary caveat: these errors were deliberately induced and
assigned per recording by the collection protocol, not produced by operator skill
or rig state, so low operator clustering may be an artifact of how they got
there. Where clustering is real, though, ignoring it under-samples badly:
bounding the Timing Error rate to within five points needs 901 clips under task
clustering against 334 if the draws were independent.

## Finding 6: the one check that works has 50% precision, correctly

`duplicate_annotation` is the only check that compares recordings against each
other. It detects a duplicated annotation — one recording carrying another's
timings, which is what a pipeline produces when the same take is submitted twice
— at **recall 1.000 at every rate**, with no false positives on pristine data.

Its precision is 0.505, rising to 0.620 at a 50% rate. It flags both halves of
every duplicated pair and only one half is the planted copy; the check cannot
know which of two identical annotations is the duplicate, and guessing would be
a detection presented on no evidence. **A reviewer applying a precision
threshold mechanically would reject the only grader that works.**

| Defect | overlap | chronology | duration | negative time | duplicate |
|---|---|---|---|---|---|
| *clean false-positive rate* | 0.612 | 0.188 | 0.000 | 0.000 | 0.000 |
| global time offset | – | – | 0.07 | 0.10 | – |
| step boundary shift | 0.67 weak | – | – | – | – |
| annotator drift | *below baseline* | – | **0.52** | – | – |
| near duplicate | – | – | 0.47 | – | **1.00** |

Recall is shown only where the interval cleared the grader's own baseline; a
dash means the check carries no information about that defect.

Two readings of the matrix. The duration check catches 47% of duplicates, but
it is not detecting duplication: borrowed timings belong to a clip of a
different length and run past the end of the one they were pasted into. A
benign side channel, and a reminder that recall on a defect does not imply the
grader measures that defect. And it catches drift at 0.52 against 0.07 for a
uniform offset at the same rate, because drift accumulates exactly where the
trailing slack runs out — a prediction written into the drift module before the
sweep ran.

**Each working check detects one defect family and nothing generalises.** A
quality suite is not a set of checks each contributing a little signal. It is a
set of narrow instruments, and the coverage of the suite is the union of the
questions they answer, never a blended score.

## Finding 7: a language model wins on one defect and loses on price

Claude Sonnet 5.5 at effort `low`, shown exactly what the deterministic checks
read — the step list and the length of the video, and nothing else. 1,894
distinct prompts, all parsed, **$2.63** including the pilot.

| Defect | Model recall | 95% CI | Its baseline | Informative | Best cheap check |
|---|---|---|---|---|---|
| annotator_drift | **0.677** | [0.629, 0.722] | 0.367 | yes | video_duration_bounds 0.536 |
| near_duplicate | 0.646 | [0.597, 0.692] | 0.367 | yes | **duplicate_annotation 1.000** |
| global_time_offset | 0.406 | [0.358, 0.456] | 0.367 | no | negative_time 0.096 |
| step_boundary_shift | 0.310 | [0.266, 0.358] | 0.367 | no | none informative |

It flags **36.2%** of the pristine corpus — 139 of 384 untouched recordings.

On drift it genuinely beats every deterministic check, 0.677 against 0.536. Then
the comparison that settles it: that 14-point gain costs 139 sound recordings
sent to human review, to catch 27 more defective ones, where the cheap check
reports nothing on clean data. And the model returns a verdict rather than a
score, so there is no operating curve to tune — 0.362 is not a setting, it is
the grader.

Two predictions written before the run held exactly. A uniform offset and a
single-step shift leave every internal relationship intact, so with no external
reference in the prompt there is nothing to notice. `step_boundary_shift` came
in at 0.310, *below* its own baseline — Finding 1's negative-information
pathology, now inside the model. **Given the same inputs as a two-line check, it
inherits the same blind spots.**

One prediction was wrong, and the mechanism is the finding. `near_duplicate` was
predicted at zero, since the model sees one episode at a time. It scored 0.646,
but it is not detecting duplication: it is finding the same side channel
`video_duration_bounds` does, because borrowed timings sit wrongly inside the
borrower's clip. The specific check still wins outright at 1.000 and zero false
positives, being the only grader that compares episodes against each other.

**Spend on the information the grader sees, not on the grader.** The model's
advantage appears only where what it needs is already in the prompt, and where
it is, a cheap check usually has it too.

## Corrections made during the work

Listed because the method's whole claim is that measurement overturns plausible
expectations, including the author's.

| What was claimed | What measurement showed |
|---|---|
| Negative offsets are invisible to every check, so recall caps near 0.5 | An artifact of the generator, which flipped a negative offset's sign rather than produce a negative timestamp. Fixed; the defect is symmetric. |
| A grader that fires identically on clean and corrupted data would be caught by comparing recall to the clean rate | It was not. Recall is conditioned on affected episodes and the clean rate spans every episode, so a grader flagging a fixed half scored as informative. The control now shares recall's denominator. |
| 192 videos are downloaded | 96. The other 96 files are zero-byte completion markers. |
| 35 GB of disk is free, so the full corpus will not fit | 41.77 GB. It fits with 11 GB to spare. |
| No step ends after its video does | 9 of 384 overrun by up to 0.0048 s, because the duration column is rounded to two decimals. That slack sets the grader's tolerance floor. |
| Boundary alignment should peak at zero shift | The aggregate peaks at +2 s, which ruled out the design that assumed zero. |
| Near-duplicate is invisible to a model shown one episode at a time | It scored 0.646, via a side channel: borrowed timings sit wrongly inside the borrower's clip. |
| Any defect can be planted at any rate | Not duplication: every overwritten episode needs a donor that is not itself overwritten, so the rate caps at one half. The Phase 1 gate caught the generator planting fewer than requested in silence. |

Each correction is pinned by a test, so a later change that quietly restores the
wrong behaviour fails the suite rather than the reader.

## What this cannot answer, and what would

The validity check that matters most cannot be run on public data. Comparing
planted capture defects against *real* capture defects needs a corpus carrying
real desync, pose dropout, frame loss and duplicate submissions. Public
egocentric datasets do not carry these by construction: a dataset released with
its sync broken would not have been released. The only corpora that hold them are
the internal ones at the organisations doing the collecting.

The harness here is built, tested and ready to run that comparison. Running it
needs data this project does not have.

Two more things are open and cheap on any corpus: the exchange rate between
defect rate and trained-policy success, which no published work gives as a curve;
and the audit calculator applied to real operator clustering, which needs a
corpus where operators actually introduce the defects.

## Notes on the data

The release contradicts itself on licence: `LICENSE` is MIT, `README.md` states
Apache 2.0. Both permit derivatives, so the contradiction does not block the work,
but it does block restating either as the licence of a redistribution. No
participant video or frames are republished here — the injector ships as code
that regenerates defects locally.

Two defects were found in the release itself. `person_id` disagrees between
`complete_step_annotations.json` and `metadata/video_information.csv` on 19 of
384 recordings; the release's own person split is disjoint under the first and
not the second, which settles which is authoritative. And `ANNOTATIONS.md`
misdescribes `complete_step_annotations.json`: the shipped file is a dict rather
than a list, its field is `person_id` rather than `person`, and it carries
neither `is_error` nor any step-level error detail.
