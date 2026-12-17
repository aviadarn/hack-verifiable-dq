# Phase 2b: does comparing the annotation to the content help?

Phase 2 found that every annotation-only check misses a five-second desync 65%
of the time, because each can only see an offset that runs past one end of the
clip. The obvious next move is to compare the annotation against the video
itself. The release ships 1-second Omnivore embeddings for all 384 recordings,
so this costs nothing to try.

`boundary_alignment` searches for the time shift that best lines the annotated
step boundaries up with the points where consecutive-second embeddings change
most, then flags an episode whose best shift is far from zero. Swept against
offsets of 1 to 60 seconds at four tolerances, 3 seeds, all 384 recordings.
`results/phase2b_alignment.json` holds the table.

**Verdict: it does not help, at any operating point that matters.** The premise
that motivated it is refuted for this feature track.

## 1. At the offsets that matter, it carries exactly zero information

| Offset | Tolerance | Recall, + | Recall, − | **False positives on clean data** |
|---|---|---|---|---|
| 1 s | 5 s | 0.328 | 0.325 | **0.312** |
| 1 s | 15 s | 0.106 | 0.105 | **0.107** |
| 2 s | 5 s | 0.355 | 0.361 | **0.312** |
| 2 s | 15 s | 0.101 | 0.104 | **0.107** |

Recall equals the false-positive rate at every tolerance. Since the sweep runs
at rate 1.0, every episode is affected, so the clean flag rate over those same
episodes *is* the matched baseline — the comparison Phase 2 established as the
honest one. The grader flags the same share of episodes whether or not they were
desynced by one or two seconds.

This is the `step_overlap` pathology again, reached by a completely different
route: an apparent recall that is nothing but the grader's own firing rate.

The cause is resolution, and it is not fixable by more data. The features are
one per second. A one- or two-second misalignment is below what a one-second
track can resolve, so no amount of corpus makes it visible.

## 2. Where it does carry information, it is dominated by the cheap checks

| Offset | Alignment recall (tol 5 s) | Alignment clean FP | Bounds recall | Bounds clean FP |
|---|---|---|---|---|
| 5 s | 0.594 / 0.524 | **0.312** | 0.298 / 0.423 | **0.000** |
| 15 s | 0.941 / 0.973 | **0.312** | 0.736 / 0.696 | **0.000** |
| 30 s | 0.943 / 0.930 | **0.312** | 0.872 / 0.840 | **0.000** |
| 60 s | 0.856 / 0.840 | **0.312** | 0.918 / 0.939 | **0.000** |

At 5 and 15 seconds the alignment grader has more recall — and buys it at a 31%
false-positive rate on untouched data. Tighten the tolerance until the false
positives are tolerable and the recall collapses to the false-positive rate
(section 1). At 30 and 60 seconds the two annotation-only checks beat it
outright on recall *and* report nothing on clean data.

There is no tolerance at which this grader is the one to deploy.

## 3. It cannot measure the desync either

Median absolute error of the shift estimate is 3.5 to 5.0 seconds across every
magnitude inside the search window. So even on an episode it correctly flags,
the number it reports is not usable as a correction.

Recall also *falls* from 30 s to 60 s, from 0.943 to 0.856. The shift search
spans ±30 s, so a 60-second offset lies outside it and the argmax saturates at
the edge. An honest artefact of the configuration rather than a property of the
method, and the reason the 60 s row should not be read as "harder than 30 s".

## 4. What this actually establishes

The useful conclusion is not about this grader. It is about the gap it failed to
close.

**Nothing cheap detects the desync band that matters.** Putting Phase 2 and this
together, for a global annotation-to-video time offset:

| Offset | Annotation-only checks | 1-fps content check |
|---|---|---|
| under 1 s | invisible | invisible (below resolution) |
| 1-2 s | 85-93% missed | **zero information** |
| 5 s | 65% missed | recall only at 31% false positives |
| 15 s+ | works, zero false positives | dominated |

A desync large enough for the cheap checks to catch is a desync obvious enough
that it would likely be caught in review anyway. The band that silently damages
a trained policy — a fraction of a second to a few seconds, where state and
action stop corresponding — is invisible to every check measured here.

Closing it needs one of: features at a finer temporal stride than one second,
a signal other than scene change (hand or object motion against the action
label), or a reference stream the annotation can be differenced against
directly, which is what a capture rig's own timestamps are for.

**That last point is the practical one.** The cheapest reliable detector of a
capture desync is not a clever check over the delivered data; it is recording
the clocks at capture time so the question never has to be inferred. A QC
pipeline that has to recover desync from delivered annotations has already lost
the information it needs.

## 5. Kept, not deleted

`boundary_alignment` stays in the repository, out of the default registry. A
measured negative result is the reason nobody needs to build it again, and the
estimator is the right starting point for a finer-grained version should the
features ever arrive at a shorter stride.
