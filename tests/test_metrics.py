"""Interval and rate arithmetic used by every phase of the benchmark.

These tests pin values a naive implementation gets wrong: the normal
approximation returns (0.0, 0.0) for zero successes, where Wilson returns a
real upper bound. Every reported defect rate depends on that difference.
"""

import pytest

from hvdq.metrics import precision_recall, wilson


def test_wilson_gives_a_real_upper_bound_for_zero_successes():
    # The normal approximation collapses to (0.0, 0.0) here; Wilson does not.
    low, high = wilson(0, 10)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high == pytest.approx(0.2775, abs=5e-4)


def test_wilson_is_symmetric_at_one_half():
    low, high = wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=5e-4)
    assert high == pytest.approx(0.7634, abs=5e-4)


def test_wilson_narrows_as_the_sample_grows():
    narrow = wilson(50, 100)
    wide = wilson(5, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_wilson_of_an_empty_sample_is_the_whole_unit_interval():
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_rejects_more_successes_than_trials():
    with pytest.raises(ValueError):
        wilson(11, 10)


def test_precision_and_recall_are_none_when_undefined():
    # No positive predictions: precision has no denominator. Reporting 0.0
    # would understate a grader that simply never fired.
    scores = precision_recall(true_positives=0, false_positives=0, false_negatives=7)
    assert scores.precision is None
    assert scores.recall == pytest.approx(0.0)


def test_precision_and_recall_on_a_worked_example():
    scores = precision_recall(true_positives=8, false_positives=2, false_negatives=4)
    assert scores.precision == pytest.approx(0.8)
    assert scores.recall == pytest.approx(8 / 12)
    assert scores.f1 == pytest.approx(2 * 0.8 * (8 / 12) / (0.8 + 8 / 12))
