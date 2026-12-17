"""The deterministic graders, and their false-positive rate on pristine data.

Phase 2's gate is that at least one grader is clearly informative and at least
one clearly fails. The clean-baseline numbers pinned here are the reason the
gate is meaningful: two of these graders fire on a large share of the
untouched release, and a benchmark that did not measure that would report their
precision as though it were earned.
"""

import os
from pathlib import Path

import pytest

from hvdq.graders import GRADERS, get_grader
from hvdq.graders.leakage import SkippedStepGrader
from hvdq.graders.timing import (
    ChronologyGrader,
    NegativeTimeGrader,
    StepOverlapGrader,
    VideoDurationBoundsGrader,
)
from hvdq.schema import Episode, Step
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus

ROOT = Path(os.environ.get("HVDQ_CC4D_ROOT", DEFAULT_ROOT))
needs_release = pytest.mark.skipif(
    not (ROOT / "annotations/annotation_json/error_annotations.json").exists(),
    reason=f"CaptainCook4D release not found under {ROOT}",
)


def episode(steps: tuple[Step, ...], duration: float | None = 1000.0) -> Episode:
    return Episode(
        recording_id="1_1",
        activity_id=1,
        has_recorded_error=False,
        steps=steps,
        duration_seconds=duration,
    )


ORDERLY = (
    Step(0, "a", 0.0, 10.0),
    Step(1, "b", 20.0, 30.0),
    Step(2, "c", 40.0, 50.0),
)


def test_every_registered_grader_resolves_to_its_own_name():
    assert GRADERS
    for name in GRADERS:
        assert get_grader(name).name == name


def test_an_unknown_grader_is_refused_by_name():
    with pytest.raises(KeyError, match="no_such_grader"):
        get_grader("no_such_grader")


def test_no_grader_fires_on_an_orderly_episode():
    clean = (episode(ORDERLY),)
    for name in GRADERS:
        assert get_grader(name).flag(clean) == set(), name


def test_overlap_fires_when_a_step_starts_before_the_last_one_ends():
    overlapping = (
        Step(0, "a", 0.0, 10.0),
        Step(1, "b", 9.0, 20.0),
    )
    assert StepOverlapGrader().flag((episode(overlapping),)) == {"1_1"}


def test_overlap_ignores_skipped_steps():
    # A skipped step carries -1.0 in both bounds. Reading it as a time would
    # make every episode containing one look overlapping.
    with_skip = (
        Step(0, "a", 0.0, 10.0),
        Step(1, "skipped", -1.0, -1.0),
        Step(2, "c", 20.0, 30.0),
    )
    assert StepOverlapGrader().flag((episode(with_skip),)) == set()


def test_chronology_fires_when_a_step_starts_before_its_predecessor():
    out_of_order = (
        Step(0, "a", 30.0, 40.0),
        Step(1, "b", 10.0, 20.0),
    )
    assert ChronologyGrader().flag((episode(out_of_order),)) == {"1_1"}


def test_chronology_ignores_a_mere_overlap():
    overlapping = (
        Step(0, "a", 0.0, 10.0),
        Step(1, "b", 9.0, 20.0),
    )
    assert ChronologyGrader().flag((episode(overlapping),)) == set()


def test_duration_bounds_fires_when_a_step_outlasts_the_video():
    past_the_end = (Step(0, "a", 90.0, 120.0),)
    assert VideoDurationBoundsGrader().flag((episode(past_the_end, duration=100.0),)) == {
        "1_1"
    }


def test_duration_bounds_tolerates_the_release_rounding():
    # The release's duration column is rounded to two decimals, so pristine
    # recordings overrun it by up to 0.0048 s. The default tolerance must
    # absorb that.
    rounded = (Step(0, "a", 90.0, 100.004),)
    assert VideoDurationBoundsGrader().flag((episode(rounded, duration=100.0),)) == set()
    assert VideoDurationBoundsGrader(tolerance=0.0).flag(
        (episode(rounded, duration=100.0),)
    ) == {"1_1"}


def test_duration_bounds_cannot_judge_an_episode_with_no_duration():
    past_the_end = (Step(0, "a", 90.0, 120.0),)
    assert VideoDurationBoundsGrader().flag((episode(past_the_end, duration=None),)) == set()


def test_negative_time_fires_on_a_start_below_zero():
    negative = (Step(0, "a", -5.0, 10.0),)
    assert NegativeTimeGrader().flag((episode(negative),)) == {"1_1"}


def test_negative_time_does_not_fire_on_the_skipped_sentinel():
    assert NegativeTimeGrader().flag((episode((Step(0, "a", -1.0, -1.0),)),)) == set()


@needs_release
def test_the_measured_false_positive_rate_on_the_pristine_release():
    # These are the Phase 2 baselines. Two graders fire on a large share of
    # untouched data; two are silent. Any change here is a change to every
    # precision figure the project reports.
    corpus = load_corpus(ROOT)
    assert len(corpus) == 384
    assert len(StepOverlapGrader().flag(corpus)) == 235
    assert len(ChronologyGrader().flag(corpus)) == 72
    assert len(VideoDurationBoundsGrader().flag(corpus)) == 0
    assert len(VideoDurationBoundsGrader(tolerance=0.0).flag(corpus)) == 9
    assert len(NegativeTimeGrader().flag(corpus)) == 0


def test_the_sentinel_grader_fires_on_a_skipped_step():
    with_skip = (
        Step(0, "a", 0.0, 10.0),
        Step(1, "skipped", -1.0, -1.0),
    )
    assert SkippedStepGrader().flag((episode(with_skip),)) == {"1_1"}
    assert SkippedStepGrader().flag((episode(ORDERLY),)) == set()


def test_the_sentinel_grader_is_not_in_the_scored_registry():
    # It reads the label out of the input rather than inferring anything. Were
    # it registered, every sweep would report a near-perfect grader.
    assert "skipped_step" not in GRADERS


@needs_release
def test_the_sentinel_grader_all_but_reproduces_the_missing_step_label():
    # The point of this grader: the annotation encodes this error directly, so
    # a check reading the sentinel scores near-perfectly without inferring
    # anything. 141 recordings carry a sentinel, 140 carry the tag, 136 both.
    corpus = load_corpus(ROOT)
    flagged = SkippedStepGrader().flag(corpus)
    tagged = {
        e.recording_id
        for e in corpus
        if any("Missing Step" in s.error_tags for s in e.steps)
    }
    assert len(flagged) == 141
    assert len(tagged) == 140
    assert len(flagged & tagged) == 136
