# Phase 2 findings: the deterministic graders

Four timing graders against two planted defects, over 4 rates and 5 seeds, on
all 384 CaptainCook4D recordings. Every injection was verified clean by the
oracle before it was scored. `results/phase2_graders.json` holds the full table.

**Gate: passed.** One grader is clearly informative, two are proven to carry
exactly zero information on one of the defects, and the control is silent
throughout. The benchmark separates graders rather than catching everything or
nothing.

## 1. The check most people write first carries no information

`step_overlap` flags an episode where a step starts before the previous one
ends. Across the sweep it has the **highest recall of any grader** — 0.60 to
0.74. It is also worthless on one of the two defects, and the matched baseline
shows it exactly:

| Defect | Rate | Recall | Baseline recall | Precision |
|---|---|---|---|---|
| global_time_offset | 0.05 | 0.663 | **0.663** | 0.054 |
| global_time_offset | 0.10 | 0.595 | **0.595** | 0.096 |
| global_time_offset | 0.25 | 0.598 | **0.598** | 0.244 |
| global_time_offset | 0.50 | 0.604 | **0.604** | 0.494 |

Recall equals the baseline to three decimals at every rate — not approximately,
exactly. A global offset slides every step by one delta, so it cannot create or
remove an overlap: the grader flags precisely the same recordings before and
after corruption. `chronology` behaves identically (0.232/0.232, 0.137/0.137,
0.183/0.183, 0.182/0.182).

Two things make this worth stating plainly:

- **Recall alone would have ranked these two graders first.** A reviewer
  reading only recall would ship the useless check and bin the useful one.
- **Precision tracks the injection rate, nothing else.** 0.054 at a 5% rate,
  0.494 at a 50% rate. That is the signature of a grader firing at a fixed
  61.2% regardless of the data, which is exactly what it does.

On `step_boundary_shift` the same grader does carry a little real signal —
recall 0.737 against a 0.663 baseline at a 5% rate — because moving one step
can open or close an overlap with its neighbour. Seven points on top of a 61%
base rate, and the interval clears the baseline only at the largest rate, where
the sample is biggest. Real, and nearly useless.

## 2. The only informative grader has perfect precision and poor recall

`video_duration_bounds` compares the annotation against something outside
itself: the recorded length of the video. It is the only check here that can
see a global offset.

| Defect | Rate | Recall | Baseline | Precision | Clean FP rate | Informative |
|---|---|---|---|---|---|---|
| global_time_offset | 0.05 | 0.063 | 0.000 | **1.000** | 0.000 | no (power) |
| global_time_offset | 0.10 | 0.079 | 0.000 | **1.000** | 0.000 | **yes** |
| global_time_offset | 0.25 | 0.096 | 0.000 | **1.000** | 0.000 | **yes** |
| global_time_offset | 0.50 | 0.086 | 0.000 | **1.000** | 0.000 | **yes** |

Precision 1.000 at every rate and a 0.000 false-positive rate on pristine data.
It never fires without cause. The "no" at a 5% rate is a power limit, not a
failure: the recall interval [0.029, 0.131] overlaps the baseline interval
[0.000, 0.039] because 19 affected episodes is too few to separate them.

The exact opposite profile to `step_overlap`, and invisible to anyone ranking
graders by recall.

## 3. Recall against difficulty, at both ends of the clip

> **Corrected 2026-12-17.** The first version of this section reported that
> negative offsets are caught at a rate of exactly 0.000 at every magnitude, and
> concluded that pooled recall caps near 0.5 however large the defect. That was
> an artefact of the generator, not a property of the defect: the generator
> flipped a negative offset's sign rather than produce a negative timestamp, so
> negative offsets were never really tested. A clock that disagrees does not
> politely change sign. The generator now allows timestamps below zero by
> default and records in the truth file which regime was used. The numbers below
> replace the earlier ones.

Detectability is governed symmetrically by the slack at each end of the clip.
A positive offset shows up once it exceeds the **trailing slack**, which
`video_duration_bounds` sees. A negative one shows up once it exceeds the
**lead-in** and drives a timestamp below zero, which `negative_time` sees. In
this release the median trailing slack is 7.97 s and the median lead-in 7.11 s.

Offsets swept with the rate held at 1.0, so recall is over all 384 recordings:

| Offset | duration_bounds, + | negative_time, − | Either, + | Either, − | **Missed overall** |
|---|---|---|---|---|---|
| 0.2 s | 0.035 | 0.109 | 0.035 | 0.109 | **0.928** |
| 0.5 s | 0.046 | 0.113 | 0.046 | 0.113 | **0.920** |
| 1 s | 0.065 | 0.148 | 0.065 | 0.148 | **0.893** |
| 2 s | 0.100 | 0.201 | 0.100 | 0.201 | **0.849** |
| 5 s | 0.291 | 0.413 | 0.291 | 0.413 | **0.648** |
| 15 s | 0.731 | 0.698 | 0.731 | 0.698 | **0.285** |
| 60 s | 0.921 | 0.936 | 0.921 | 0.936 | **0.072** |
| 300 s | 1.000 | 0.999 | 1.000 | 0.999 | **0.001** |

Each grader is caught at exactly 0.000 on the opposite sign — `duration_bounds`
never sees a negative offset and `negative_time` never sees a positive one. They
are complements, and a pipeline needs both.

Three readings.

**The curve is the slack distribution, not the grader's skill.** Recall at
offset *m* is the share of recordings whose slack at the relevant end is under
*m*. No bounds check can beat the slack the camera was left running for.

**Small negative offsets are easier than small positive ones.** 0.109 against
0.035 at 0.2 s, because 38 of 384 recordings have a first step starting at
exactly 0.000 — any negative offset at all pushes those below zero. The lead-in
distribution has more mass at zero than the trailing one does.

**The number that matters to a QC pipeline is the last column.** A sub-second
desync is missed 93% of the time by every bounds check in the suite, and a
five-second desync is missed 65% of the time. Detecting a desync small enough to
matter needs a check that compares the annotation against the content, which
nothing in this suite does yet.

## 4. What this says about the method

The three results above are only visible because of three choices, each of
which a conventional evaluation skips:

1. **The false-positive rate on pristine data is measured, not assumed.** Phase
   0 found 235 of 384 clean recordings already contain overlapping steps. Scored
   without that, `step_overlap` reports precision 0.494 at a 50% injection rate
   and looks like a working check.
2. **The baseline shares recall's denominator.** The first version of the
   scorer compared recall against the corpus-wide clean rate, which credited a
   grader flagging a fixed subset. Asking instead "did corrupting *these*
   episodes make the grader more likely to flag them" turns the
   `global_time_offset` result from a plausible-looking 0.60 recall into an
   exact identity.
3. **Difficulty is swept, and the sweep is split by sign.** A single rate and a
   pooled recall would have reported "duration bounds catches about half of
   large offsets" and missed that it catches none of half of them.

## 5. Open

- `negative_time` fires on nothing, clean or corrupted, as designed. It confirms
  the generators are not leaking an artefact any check would catch, and it will
  stay in the suite as that control.
- No grader in the suite can see a negative global offset. A check comparing the
  first step's start against the start of the video is the obvious counterpart
  and is not written yet.
- Nothing here touches pixels or embeddings. The 1-second Omnivore features for
  all 384 recordings are on disk and unused so far.
- The real-versus-planted comparison (Phase 3) has not run. These numbers are
  all against planted defects.
