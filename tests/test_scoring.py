"""Scoring a grader, with the pristine false-positive rate always included.

Phase 0 found that several properties a grader would naturally check are
already violated by the clean release -- 235 of 384 recordings hold overlapping
steps. A grader scored only against injected data is therefore credited with
precision it does not have, so score_grader takes the clean corpus too and
cannot be called without it.
"""

import pytest

from hvdq.defects.boundary_shift import StepBoundaryShift
from hvdq.graders.base import Grader
from hvdq.schema import Episode, Step, corpus_fingerprint
from hvdq.scoring import score_grader


def corpus(size: int = 20, steps: int = 5) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"1_{i}",
            activity_id=1,
            has_recorded_error=False,
            steps=tuple(
                Step(step_id=s, description=f"step {s}", start=float(s * 20), end=float(s * 20 + 9))
                for s in range(steps)
            ),
        )
        for i in range(size)
    )


class FlagsNothing(Grader):
    name = "flags_nothing"

    def flag(self, episodes):
        return set()


class FlagsEverything(Grader):
    name = "flags_everything"

    def flag(self, episodes):
        return {e.recording_id for e in episodes}


class FlagsNamed(Grader):
    """Flags a fixed set of recording ids, whatever the data says."""

    name = "flags_named"

    def __init__(self, ids: set[str]) -> None:
        self.ids = ids

    def flag(self, episodes):
        return {e.recording_id for e in episodes if e.recording_id in self.ids}


def planted(rate: float = 0.5, seed: int = 1):
    clean = corpus()
    dirty, truth = StepBoundaryShift().plant(clean, rate=rate, seed=seed)
    return clean, dirty, truth


def test_a_grader_that_never_fires_has_undefined_precision_and_no_recall():
    clean, dirty, truth = planted()
    result = score_grader(FlagsNothing(), clean, dirty, truth)
    assert result.scores.precision is None
    assert result.scores.recall == pytest.approx(0.0)
    assert result.clean_flagged == 0


def test_a_grader_that_always_fires_has_full_recall_and_prevalence_precision():
    clean, dirty, truth = planted(rate=0.5)
    result = score_grader(FlagsEverything(), clean, dirty, truth)
    assert result.scores.recall == pytest.approx(1.0)
    assert result.scores.precision == pytest.approx(0.5)
    # And it fires on every pristine episode too, which is the whole point of
    # reporting the clean baseline beside the precision.
    assert result.clean_flagged == len(clean)
    assert result.clean_rate == pytest.approx(1.0)


def test_a_perfect_grader_scores_one_and_one():
    clean, dirty, truth = planted()
    affected = {d.recording_id for d in truth.planted}
    result = score_grader(FlagsNamed(affected), clean, dirty, truth)
    assert result.scores.precision == pytest.approx(1.0)
    assert result.scores.recall == pytest.approx(1.0)
    assert result.clean_flagged == len(affected)


def test_the_clean_baseline_is_reported_separately_from_precision():
    # A grader that fires on the same recordings whether or not they were
    # corrupted looks perfect on the injected corpus and is worthless.
    clean, dirty, truth = planted()
    affected = {d.recording_id for d in truth.planted}
    result = score_grader(FlagsNamed(affected), clean, dirty, truth)
    assert result.scores.precision == pytest.approx(1.0)
    assert result.clean_rate > 0.0
    assert not result.beats_its_own_baseline


def test_a_grader_silent_on_clean_data_beats_its_baseline():
    clean, dirty, truth = planted()
    affected = {d.recording_id for d in truth.planted}

    class OnlyWhenShifted(Grader):
        name = "only_when_shifted"

        def flag(self, episodes):
            flagged = set()
            for episode in episodes:
                starts = [s.start for s in episode.steps]
                if any(start % 20 != 0 for start in starts):
                    flagged.add(episode.recording_id)
            return flagged

    result = score_grader(OnlyWhenShifted(), clean, dirty, truth)
    assert result.clean_flagged == 0
    assert result.scores.recall == pytest.approx(1.0)
    assert result.beats_its_own_baseline
    assert set(affected) == set(affected)


def test_every_reported_rate_carries_an_interval():
    clean, dirty, truth = planted()
    result = score_grader(FlagsEverything(), clean, dirty, truth)
    for low, high in (result.precision_ci, result.recall_ci, result.clean_rate_ci):
        assert 0.0 <= low <= high <= 1.0


def test_scoring_refuses_a_truth_file_from_a_different_corpus():
    # The numbers would look entirely reasonable and mean nothing.
    clean, dirty, truth = planted()
    other = corpus(size=20, steps=6)
    with pytest.raises(ValueError, match="fingerprint"):
        score_grader(FlagsEverything(), other, dirty, truth)
    assert corpus_fingerprint(other) != truth.corpus_fingerprint


def test_scoring_refuses_corpora_that_hold_different_recordings():
    clean, dirty, truth = planted()
    with pytest.raises(ValueError, match="different recordings"):
        score_grader(FlagsEverything(), clean, dirty[:-1], truth)
