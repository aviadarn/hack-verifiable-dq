"""Scoring a grader against labels that came with the data, not planted.

The real errors in CaptainCook4D have no clean counterpart -- there is no
version of the recording where the participant did not make the mistake. So the
matched baseline that Phase 2 relies on does not exist here, and the honest
statistic is the flag rate among labelled episodes against the flag rate among
unlabelled ones, with an exact test on the difference.
"""

import pytest

from hvdq.graders.base import Grader
from hvdq.label_scoring import score_against_labels
from hvdq.schema import Episode, Step


def episode(recording_id: str, labelled: bool, start: float = 0.0) -> Episode:
    return Episode(
        recording_id=recording_id,
        activity_id=1,
        has_recorded_error=labelled,
        steps=(Step(0, "a", start, start + 10.0),),
    )


class FlagsByStart(Grader):
    """Flags any episode whose first step starts after a threshold."""

    name = "flags_by_start"

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def flag(self, episodes):
        return {e.recording_id for e in episodes if e.steps[0].start > self.threshold}


def labelled_corpus() -> tuple[Episode, ...]:
    # 10 labelled episodes starting late, 10 unlabelled starting early.
    return tuple(
        [episode(f"1_{i}", True, start=100.0) for i in range(10)]
        + [episode(f"2_{i}", False, start=0.0) for i in range(10)]
    )


def test_a_grader_aligned_with_the_label_separates_the_two_rates():
    result = score_against_labels(
        FlagsByStart(50.0), labelled_corpus(), label=lambda e: e.has_recorded_error
    )
    assert result.positives == 10
    assert result.negatives == 10
    assert result.rate_positive == pytest.approx(1.0)
    assert result.rate_negative == pytest.approx(0.0)
    assert result.fisher_p < 0.001
    assert result.discriminates


def test_a_grader_blind_to_the_label_does_not_separate():
    # Fires on everything: the same rate in both groups, so no information.
    result = score_against_labels(
        FlagsByStart(-1.0), labelled_corpus(), label=lambda e: e.has_recorded_error
    )
    assert result.rate_positive == pytest.approx(1.0)
    assert result.rate_negative == pytest.approx(1.0)
    assert result.fisher_p == pytest.approx(1.0)
    assert not result.discriminates


def test_a_grader_that_fires_backwards_does_not_count_as_discriminating():
    # Significant, but in the wrong direction: it flags the clean episodes.
    flipped = tuple(
        [episode(f"1_{i}", True, start=0.0) for i in range(10)]
        + [episode(f"2_{i}", False, start=100.0) for i in range(10)]
    )
    result = score_against_labels(
        FlagsByStart(50.0), flipped, label=lambda e: e.has_recorded_error
    )
    assert result.fisher_p < 0.001
    assert result.rate_positive < result.rate_negative
    assert not result.discriminates


def test_both_rates_carry_intervals():
    result = score_against_labels(
        FlagsByStart(50.0), labelled_corpus(), label=lambda e: e.has_recorded_error
    )
    for low, high in (result.rate_positive_ci, result.rate_negative_ci):
        assert 0.0 <= low <= high <= 1.0


def test_precision_and_recall_are_reported_against_the_label():
    result = score_against_labels(
        FlagsByStart(50.0), labelled_corpus(), label=lambda e: e.has_recorded_error
    )
    assert result.scores.precision == pytest.approx(1.0)
    assert result.scores.recall == pytest.approx(1.0)


def test_a_label_matching_nothing_is_reported_rather_than_tested():
    corpus = tuple(episode(f"2_{i}", False) for i in range(10))
    result = score_against_labels(
        FlagsByStart(50.0), corpus, label=lambda e: e.has_recorded_error
    )
    assert result.positives == 0
    assert result.rate_positive is None
    assert result.fisher_p == pytest.approx(1.0)
    assert not result.discriminates


def test_an_empty_corpus_is_refused():
    with pytest.raises(ValueError, match="empty corpus"):
        score_against_labels(FlagsByStart(0.0), (), label=lambda e: True)
