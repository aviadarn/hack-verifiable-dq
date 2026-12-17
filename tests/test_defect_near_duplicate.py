"""Near-duplicate: one recording's annotation is really another's.

The defect a collection pipeline produces when the same take is submitted
twice, or when an annotator copies a previous entry. It leaves every
within-episode invariant intact -- the timings are a real recording's timings,
just not this recording's -- so no single-episode check can see it. Only a
comparison across episodes can.
"""

import pytest

from hvdq.defects.near_duplicate import NearDuplicate
from hvdq.graders.duplication import DuplicateAnnotationGrader
from hvdq.oracle import verify
from hvdq.schema import Episode, Step, corpus_fingerprint


def corpus(size: int = 20, steps: int = 5) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"1_{i}",
            activity_id=1,
            has_recorded_error=False,
            steps=tuple(
                Step(
                    step_id=s,
                    description=f"step {s}",
                    start=float(i * 3 + s * 20),
                    end=float(i * 3 + s * 20 + 9),
                )
                for s in range(steps)
            ),
            duration_seconds=400.0,
        )
        for i in range(size)
    )


def test_a_duplicated_episode_carries_another_episodes_timings():
    clean = corpus()
    dirty, truth = NearDuplicate().plant(clean, rate=0.25, seed=1)
    by_id = {e.recording_id: e for e in dirty}
    clean_by_id = {e.recording_id: e for e in clean}

    assert truth.planted
    for defect in truth.planted:
        donor = defect.params["copied_from"]
        assert donor != defect.recording_id
        victim_steps = by_id[defect.recording_id].steps
        assert victim_steps == clean_by_id[donor].steps
        assert victim_steps != clean_by_id[defect.recording_id].steps


def test_a_donor_is_never_itself_a_victim():
    # Copying from an already-overwritten episode would make the truth file's
    # account of what came from where untrue.
    clean = corpus(size=30)
    _, truth = NearDuplicate().plant(clean, rate=0.5, seed=4)
    victims = {d.recording_id for d in truth.planted}
    donors = {d.params["copied_from"] for d in truth.planted}
    assert not (victims & donors)


def test_the_clean_corpus_is_untouched():
    clean = corpus()
    before = corpus_fingerprint(clean)
    NearDuplicate().plant(clean, rate=0.5, seed=2)
    assert corpus_fingerprint(clean) == before


def test_the_oracle_accepts_the_injection():
    clean = corpus(size=24)
    dirty, truth = NearDuplicate().plant(clean, rate=0.25, seed=3)
    report = verify(clean, dirty, truth)
    assert report.is_clean_injection
    assert report.recovered == len(truth.planted)


def test_a_corpus_with_one_episode_cannot_be_duplicated():
    with pytest.raises(ValueError, match="at least two"):
        NearDuplicate().plant(corpus(size=1), rate=1.0, seed=1)


def test_the_duplicate_grader_is_silent_on_a_corpus_of_distinct_annotations():
    assert DuplicateAnnotationGrader().flag(corpus()) == set()


def test_the_duplicate_grader_finds_both_sides_of_a_duplicated_pair():
    # It cannot know which of the pair is the copy, and saying so is the honest
    # answer: both go to review.
    clean = corpus(size=20)
    dirty, truth = NearDuplicate().plant(clean, rate=0.1, seed=5)
    flagged = DuplicateAnnotationGrader().flag(dirty)
    for defect in truth.planted:
        assert defect.recording_id in flagged
        assert defect.params["copied_from"] in flagged


def test_the_duplicate_grader_ignores_episodes_with_no_live_steps():
    skipped_only = (
        Episode("2_1", 2, True, (Step(0, "s", -1.0, -1.0),)),
        Episode("2_2", 2, True, (Step(0, "s", -1.0, -1.0),)),
    )
    # Two episodes whose only steps are sentinels are not duplicates of each
    # other in any meaningful sense; flagging them would measure skipping.
    assert DuplicateAnnotationGrader().flag(skipped_only) == set()


def test_duplication_cannot_honour_a_rate_above_one_half():
    # Every victim needs a donor that is not itself a victim, so at most half
    # the corpus can be overwritten. Planting fewer and reporting the requested
    # rate would be the generator lying about what it did.
    with pytest.raises(ValueError, match="at most 0.5"):
        NearDuplicate().plant(corpus(size=20), rate=0.75, seed=1)


def test_duplication_at_exactly_one_half_is_honoured():
    clean = corpus(size=20)
    _, truth = NearDuplicate().plant(clean, rate=0.5, seed=6)
    assert truth.rate_is_honoured()
    assert truth.affected_episodes == 10


def test_a_corpus_of_identical_annotations_cannot_carry_the_defect():
    # Copying between episodes that already match changes nothing, so there is
    # no defect to plant and the generator must say so.
    identical = tuple(
        Episode(
            recording_id=f"9_{i}",
            activity_id=9,
            has_recorded_error=False,
            steps=(Step(0, "a", 0.0, 10.0), Step(1, "b", 20.0, 30.0)),
            duration_seconds=100.0,
        )
        for i in range(10)
    )
    with pytest.raises(ValueError, match="distinct"):
        NearDuplicate().plant(identical, rate=0.5, seed=1)
