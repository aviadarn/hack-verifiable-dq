# Phase 3 findings: real errors against planted ones

The validity question the whole method rests on. If planted defects are
detectable by checks that are blind to the real errors sitting in the same
corpus, the planted channel measures something other than data quality.

Four scored graders against the 220 recordings carrying real, deliberately-made
human errors, over 7 error tags plus the any-error label. 32 cells, each a
two-sided Fisher exact test on the flag rate among tagged recordings against
the rate among untagged ones. `results/phase3_real_vs_planted.json` holds the
table.

## The answer: not on this corpus, and the reason matters more than the result

**Zero of the 32 cells is significant.** At alpha 0.05 across 32 tests, chance
alone would have produced about 1.6. The planted channel and the real channel do
not agree here at all.

| Grader | Flag rate given an error | Given none | p | Detects planted defects |
|---|---|---|---|---|
| step_overlap | 0.623 | 0.598 | 0.672 | yes (boundary shift) |
| chronology | 0.173 | **0.207** | 0.429 | no |
| video_duration_bounds | 0.000 | 0.000 | 1.000 | yes (time offset) |
| negative_time | 0.000 | 0.000 | 1.000 | no |

Three readings, and only the first is a finding about the graders.

**`chronology` points the wrong way.** It fires *less* often on recordings with
a real error than on clean ones, at every tag but two. Its two closest-to-
significant cells, Preparation Error at p = 0.083 and Measurement Error at
p = 0.082, are both backwards. Reported as noise, which at 32 tests is what they
are.

**`video_duration_bounds` and `negative_time` are untestable here, not
negative.** Both flag exactly 0 of 384 pristine recordings, which Phase 2
measured and the test suite pins. A check with no variance on the corpus has no
power against any label on it. Saying they "fail to detect real errors" would
be wrong; they were never given the chance.

**`step_overlap` is flat.** 0.623 against 0.598, p = 0.672. The grader that
Phase 2 showed to be firing at a fixed 61.2% regardless of injected defects
fires at the same fixed rate regardless of real ones. Consistent, and
consistently uninformative.

## Why the two channels do not agree: they are different defect categories

The planted defects are **annotation and capture defects**: the timestamps are
wrong relative to the content they describe. The real CaptainCook4D errors are
**task-execution errors**: the timestamps are right, and the participant did the
wrong thing — used the wrong quantity, worked in the wrong order, overheated the
pan.

A timing grader reads timestamps. It therefore cannot see a task-execution
error, and this is a category difference rather than a shortcoming. The 32 null
cells are the measurement of that difference, not a refutation of the planted
channel.

**The generalisable lesson, which is the part worth publishing:** "does my
grader also catch the real errors in this dataset?" is not a well-posed validity
check unless the real errors belong to the same category as the planted ones.
CaptainCook4D's real channel validates task-execution detectors. It cannot
validate capture-defect detectors, however tempting its 220 labelled recordings
look. Anyone reaching for a dataset with real errors to validate a data-quality
pipeline has to check the category first, and nothing in the dataset's own
documentation prompts that check.

## The complement: the only thing that detects real errors reads the answer key

`skipped_step` is not in the scored registry. It flags an episode containing a
step whose time bounds are both -1.0, which is how CaptainCook4D records a step
the participant skipped.

| Label | Flag rate given the tag | Given none | p |
|---|---|---|---|
| Missing Step | **0.971** | 0.020 | < 0.0001 |
| Technique Error | 0.704 | 0.073 | < 0.0001 |
| Measurement Error | 0.701 | 0.160 | < 0.0001 |
| Temperature Error | 0.741 | 0.301 | < 0.0001 |
| Timing Error | 0.689 | 0.218 | < 0.0001 |
| any recorded error | 0.636 | 0.006 | < 0.0001 |

It discriminates every label, overwhelmingly, while inferring nothing at all.
The Missing Step row is near-identity by construction: the sentinel *is* the
label. The other rows follow because a recording where someone skipped a step is
a recording where things went wrong generally.

So on this corpus the complete picture is: every honest grader is flat against
real errors, and the one grader that separates them is reading the answer key.
A benchmark that reported detection rates against these labels without a
leakage check would rank the circular check first and the working one last —
the same inversion Phase 2 found between recall and information, arriving by a
different route.

## What this changes

1. **The real-versus-planted comparison needs a corpus carrying real *capture*
   defects**: time desync between streams, pose dropout, frame loss, duplicate
   submissions. Public egocentric datasets ship curated annotations and do not
   carry these, by construction — a dataset that shipped with its sync broken
   would not have been released. The only corpora that hold them are the
   internal ones at the companies collecting the data. The harness here is ready
   to run that check the moment such a corpus is available; it cannot be run on
   public data.
2. **Leakage screening is not optional, it is a first-class result.** Every
   grader scored against a dataset-supplied label gets checked for whether the
   label is recoverable from the input. That check is cheap and it changes the
   ranking.
3. **Phase 2's numbers stand.** Nothing here undermines them: they were measured
   against planted defects with a matched baseline, which is a comparison the
   real channel cannot offer and does not contradict.

## Open

- A first-step-start against video-start check would give `video_duration_bounds`
  its missing counterpart and some variance on pristine data, making it
  testable against real labels rather than merely silent.
- Nothing here touches the 1-second Omnivore embeddings, which are on disk for
  all 384 recordings and would give the first graders with real variance on
  clean data.
