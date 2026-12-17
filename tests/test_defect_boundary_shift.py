"""The first defect generator and the oracle that proves it worked.

Phase 1's gate is that the oracle recovers 100% of planted defects and finds
no change the truth file does not account for. A generator with a side effect
would otherwise contaminate every grader score that follows, in a direction
that flatters the graders.
"""

import numpy as np
import pytest

from hvdq.defects.boundary_shift import StepBoundaryShift
from hvdq.oracle import verify
from hvdq.schema import Episode, Step, corpus_fingerprint


def corpus(size: int = 20, steps: int = 6) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"1_{i}",
            activity_id=1,
            has_recorded_error=False,
            steps=tuple(
                Step(step_id=s, description=f"step {s}", start=float(s * 10), end=float(s * 10 + 6))
                for s in range(steps)
            ),
        )
        for i in range(size)
    )


def test_planting_nothing_changes_nothing():
    clean = corpus()
    shifted, truth = StepBoundaryShift().plant(clean, rate=0.0, seed=1)
    assert shifted == clean
    assert truth.planted == ()
    assert truth.rate_is_honoured()


def test_planting_at_full_rate_touches_every_episode():
    clean = corpus()
    _, truth = StepBoundaryShift().plant(clean, rate=1.0, seed=1)
    assert truth.affected_episodes == len(clean)
    assert truth.rate_is_honoured()


def test_the_same_seed_produces_the_same_corpus():
    clean = corpus()
    first, first_truth = StepBoundaryShift().plant(clean, rate=0.5, seed=42)
    second, second_truth = StepBoundaryShift().plant(clean, rate=0.5, seed=42)
    assert first == second
    assert first_truth == second_truth


def test_a_different_seed_selects_different_episodes():
    clean = corpus(size=40)
    _, a = StepBoundaryShift().plant(clean, rate=0.25, seed=1)
    _, b = StepBoundaryShift().plant(clean, rate=0.25, seed=2)
    assert {d.recording_id for d in a.planted} != {d.recording_id for d in b.planted}


def test_the_clean_corpus_is_not_mutated_by_planting():
    clean = corpus()
    before = corpus_fingerprint(clean)
    StepBoundaryShift().plant(clean, rate=1.0, seed=3)
    assert corpus_fingerprint(clean) == before


def test_the_oracle_recovers_every_planted_defect_and_finds_nothing_else():
    clean = corpus(size=30)
    dirty, truth = StepBoundaryShift().plant(clean, rate=0.4, seed=11)
    report = verify(clean, dirty, truth)
    assert report.missing == ()
    assert report.unexpected == ()
    assert report.recovered == len(truth.planted)
    assert report.is_clean_injection


def test_the_oracle_reports_a_defect_the_generator_failed_to_apply():
    # Hand the oracle the clean corpus while claiming defects were planted.
    clean = corpus(size=10)
    _, truth = StepBoundaryShift().plant(clean, rate=0.5, seed=5)
    report = verify(clean, clean, truth)
    assert len(report.missing) == len(truth.planted)
    assert not report.is_clean_injection


def test_the_oracle_reports_a_change_the_truth_file_does_not_account_for():
    clean = corpus(size=10)
    dirty, truth = StepBoundaryShift().plant(clean, rate=0.2, seed=5)
    # Simulate a generator side effect: nudge an episode nobody recorded.
    untouched = {d.recording_id for d in truth.planted}
    victim_index = next(i for i, e in enumerate(dirty) if e.recording_id not in untouched)
    victim = dirty[victim_index]
    sabotaged = list(dirty)
    sabotaged[victim_index] = victim.with_steps(
        (Step(victim.steps[0].step_id, victim.steps[0].description, 99.0, 105.0),)
        + victim.steps[1:]
    )
    report = verify(clean, tuple(sabotaged), truth)
    assert len(report.unexpected) == 1
    assert not report.is_clean_injection


def test_a_shift_moves_both_bounds_so_the_step_keeps_its_duration():
    clean = corpus(size=5, steps=4)
    dirty, truth = StepBoundaryShift().plant(clean, rate=1.0, seed=9)
    by_id = {e.recording_id: e for e in dirty}
    for defect in truth.planted:
        index = defect.locus["step_index"]
        original = next(e for e in clean if e.recording_id == defect.recording_id).steps[index]
        moved = by_id[defect.recording_id].steps[index]
        assert moved.start != original.start
        assert moved.duration == pytest.approx(original.duration)


def test_a_skipped_step_is_never_chosen_for_a_shift():
    # Shifting the -1.0 sentinel would produce a timestamp that means nothing.
    episodes = tuple(
        Episode(
            recording_id=f"2_{i}",
            activity_id=2,
            has_recorded_error=True,
            steps=(
                Step(0, "skipped", -1.0, -1.0),
                Step(1, "real", 10.0, 20.0),
            ),
        )
        for i in range(12)
    )
    _, truth = StepBoundaryShift().plant(episodes, rate=1.0, seed=4)
    assert truth.planted
    assert all(d.locus["step_index"] == 1 for d in truth.planted)


def test_the_generator_refuses_a_corpus_with_no_shiftable_step():
    episodes = (
        Episode(
            recording_id="3_1",
            activity_id=3,
            has_recorded_error=True,
            steps=(Step(0, "skipped", -1.0, -1.0),),
        ),
    )
    with pytest.raises(ValueError, match="no shiftable"):
        StepBoundaryShift().plant(episodes, rate=1.0, seed=1)
