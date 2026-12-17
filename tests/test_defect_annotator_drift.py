"""Annotator drift: the offset grows across the session.

A global offset moves every step by the same amount. Drift moves the first step
a little and the last step a lot, which is what an annotator falling
progressively behind produces. Durations change, gaps change, and the error is
largest exactly where the video runs out -- a different detection profile from
either existing defect.
"""

import pytest

from hvdq.defects.annotator_drift import AnnotatorDrift
from hvdq.oracle import verify
from hvdq.schema import Episode, Step, corpus_fingerprint


def corpus(size: int = 20, steps: int = 8) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"1_{i}",
            activity_id=1,
            has_recorded_error=False,
            steps=tuple(
                Step(step_id=s, description=f"step {s}", start=float(20 + s * 30), end=float(20 + s * 30 + 18))
                for s in range(steps)
            ),
            duration_seconds=400.0,
        )
        for i in range(size)
    )


def test_the_shift_grows_with_the_step_index():
    clean = corpus()
    dirty, truth = AnnotatorDrift().plant(clean, rate=1.0, seed=1, slopes=(2.0,))
    by_id = {e.recording_id: e for e in dirty}

    for defect in truth.planted:
        slope = defect.params["slope_seconds_per_step"]
        before = next(e for e in clean if e.recording_id == defect.recording_id)
        after = by_id[defect.recording_id]
        shifts = [
            round(a.start - b.start, 6)
            for b, a in zip(before.steps, after.steps)
            if not b.is_skipped
        ]
        assert shifts[0] == pytest.approx(0.0)
        assert shifts == sorted(shifts) if slope > 0 else shifts == sorted(shifts, reverse=True)
        assert shifts[-1] == pytest.approx(slope * (len(shifts) - 1))


def test_the_first_step_never_moves():
    # The drift is anchored at the start of the session, which is what makes it
    # different from a global offset and invisible to a lead-in check.
    clean = corpus()
    dirty, _ = AnnotatorDrift().plant(clean, rate=1.0, seed=2, slopes=(3.0,))
    clean_by_id = {e.recording_id: e for e in clean}
    for episode in dirty:
        assert episode.steps[0].start == clean_by_id[episode.recording_id].steps[0].start


def test_drift_changes_the_gaps_between_steps():
    # A global offset preserves every gap. Drift does not, which is the handle
    # a within-annotation check could in principle grab.
    clean = corpus(size=4)
    dirty, truth = AnnotatorDrift().plant(clean, rate=1.0, seed=3, slopes=(4.0,))
    by_id = {e.recording_id: e for e in dirty}
    before = clean[0]
    after = by_id[before.recording_id]
    gaps_before = [b.start - a.end for a, b in zip(before.steps, before.steps[1:])]
    gaps_after = [b.start - a.end for a, b in zip(after.steps, after.steps[1:])]
    assert gaps_after != pytest.approx(gaps_before)


def test_skipped_steps_keep_the_sentinel():
    episodes = tuple(
        Episode(
            recording_id=f"3_{i}",
            activity_id=3,
            has_recorded_error=True,
            steps=(
                Step(0, "a", 10.0, 20.0),
                Step(1, "skipped", -1.0, -1.0),
                Step(2, "c", 40.0, 50.0),
            ),
            duration_seconds=200.0,
        )
        for i in range(10)
    )
    dirty, _ = AnnotatorDrift().plant(episodes, rate=1.0, seed=4, slopes=(5.0,))
    for episode in dirty:
        assert episode.steps[1].is_skipped


def test_the_clean_corpus_is_untouched():
    clean = corpus()
    before = corpus_fingerprint(clean)
    AnnotatorDrift().plant(clean, rate=1.0, seed=5)
    assert corpus_fingerprint(clean) == before


def test_the_oracle_accepts_the_injection():
    clean = corpus(size=24)
    dirty, truth = AnnotatorDrift().plant(clean, rate=0.5, seed=6)
    report = verify(clean, dirty, truth)
    assert report.is_clean_injection
    assert report.recovered == len(truth.planted)


def test_an_episode_with_one_live_step_cannot_drift():
    # With nothing after the anchor there is no drift to apply, so the
    # generator must skip it rather than record a defect it did not plant.
    episodes = tuple(
        Episode(f"4_{i}", 4, False, (Step(0, "only", 10.0, 20.0),), duration_seconds=100.0)
        for i in range(10)
    )
    with pytest.raises(ValueError, match="no driftable"):
        AnnotatorDrift().plant(episodes, rate=1.0, seed=7)
