"""Global time offset: the whole annotation track slides against the video.

This is the defect a capture pipeline produces when two clocks disagree -- the
camera and the glove, or the annotation tool and the recording. Every step
moves by the same amount, so every within-annotation consistency check passes:
order is preserved, durations are preserved, gaps are preserved. Only a check
that compares the annotation against the content can see it.

It is also the first defect whose locus is episode-scoped rather than a single
step, so it exercises the other branch of the oracle.
"""

import pytest

from hvdq.defects.time_offset import GlobalTimeOffset
from hvdq.oracle import EPISODE_SCOPE, claimed_positions, verify
from hvdq.schema import Episode, Step


def corpus(size: int = 16, steps: int = 5) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"1_{i}",
            activity_id=1,
            has_recorded_error=False,
            steps=tuple(
                Step(step_id=s, description=f"step {s}", start=float(20 + s * 15), end=float(20 + s * 15 + 9))
                for s in range(steps)
            ),
        )
        for i in range(size)
    )


def test_every_step_moves_by_the_same_offset():
    clean = corpus()
    dirty, truth = GlobalTimeOffset().plant(clean, rate=1.0, seed=2)
    dirty_by_id = {e.recording_id: e for e in dirty}

    for defect in truth.planted:
        offset = defect.params["offset_seconds"]
        before = next(e for e in clean if e.recording_id == defect.recording_id)
        after = dirty_by_id[defect.recording_id]
        for original, moved in zip(before.steps, after.steps):
            assert moved.start == pytest.approx(original.start + offset)
            assert moved.end == pytest.approx(original.end + offset)


def test_order_durations_and_gaps_all_survive_the_offset():
    # The point of this defect: every within-annotation invariant holds.
    clean = corpus()
    dirty, truth = GlobalTimeOffset().plant(clean, rate=1.0, seed=3)
    dirty_by_id = {e.recording_id: e for e in dirty}

    for defect in truth.planted:
        before = next(e for e in clean if e.recording_id == defect.recording_id)
        after = dirty_by_id[defect.recording_id]
        assert [s.duration for s in after.steps] == pytest.approx(
            [s.duration for s in before.steps]
        )
        starts = [s.start for s in after.steps]
        assert starts == sorted(starts)
        gaps_before = [
            b.start - a.end for a, b in zip(before.steps, before.steps[1:])
        ]
        gaps_after = [b.start - a.end for a, b in zip(after.steps, after.steps[1:])]
        assert gaps_after == pytest.approx(gaps_before)


def test_the_locus_is_episode_scoped_and_claims_every_step():
    clean = corpus(size=4, steps=5)
    _, truth = GlobalTimeOffset().plant(clean, rate=1.0, seed=1)
    defect = truth.planted[0]
    assert defect.locus == {"scope": EPISODE_SCOPE}

    episode = next(e for e in clean if e.recording_id == defect.recording_id)
    claimed = claimed_positions(defect, episode)
    assert (defect.recording_id, EPISODE_SCOPE) in claimed
    assert all((defect.recording_id, i) in claimed for i in range(5))


def test_the_oracle_accepts_an_episode_scoped_injection():
    clean = corpus(size=20)
    dirty, truth = GlobalTimeOffset().plant(clean, rate=0.5, seed=8)
    report = verify(clean, dirty, truth)
    assert report.is_clean_injection
    assert report.recovered == len(truth.planted)


def test_a_skipped_step_keeps_its_sentinel_through_an_offset():
    # The sentinel denotes "did not happen". Sliding it would turn a skipped
    # step into a step that happened at a nonsense time.
    episodes = tuple(
        Episode(
            recording_id=f"5_{i}",
            activity_id=5,
            has_recorded_error=True,
            steps=(
                Step(0, "real", 10.0, 20.0),
                Step(1, "skipped", -1.0, -1.0),
                Step(2, "real", 30.0, 40.0),
            ),
        )
        for i in range(8)
    )
    dirty, _ = GlobalTimeOffset().plant(episodes, rate=1.0, seed=6)
    for episode in dirty:
        assert episode.steps[1].is_skipped


def test_the_offset_is_never_zero():
    # A zero offset is a defect the truth file claims and the data does not
    # carry, which the oracle would correctly report as missing.
    clean = corpus(size=32)
    for seed in range(20):
        _, truth = GlobalTimeOffset().plant(clean, rate=1.0, seed=seed)
        assert all(d.params["offset_seconds"] != 0.0 for d in truth.planted)


def test_an_episode_scoped_defect_verifies_when_some_claimed_steps_cannot_move():
    # The locus claims the whole episode, but a skipped step correctly stays
    # put. Requiring every claimed position to have changed would report this
    # correct injection as a missing defect.
    episodes = tuple(
        Episode(
            recording_id=f"7_{i}",
            activity_id=7,
            has_recorded_error=True,
            steps=(
                Step(0, "real", 10.0, 20.0),
                Step(1, "skipped", -1.0, -1.0),
                Step(2, "real", 30.0, 40.0),
            ),
        )
        for i in range(10)
    )
    dirty, truth = GlobalTimeOffset().plant(episodes, rate=1.0, seed=12)
    report = verify(episodes, dirty, truth)
    assert report.is_clean_injection
    assert report.recovered == len(truth.planted)


def test_by_default_a_negative_offset_is_allowed_to_go_below_zero():
    # A clock that disagrees does not politely change sign to keep timestamps
    # positive. Suppressing that made negative offsets undetectable by
    # construction, which was an artefact of the generator rather than a
    # property of the defect.
    episodes = tuple(
        Episode(
            recording_id=f"8_{i}",
            activity_id=8,
            has_recorded_error=False,
            steps=(Step(0, "a", 1.0, 11.0), Step(1, "b", 20.0, 30.0)),
        )
        for i in range(40)
    )
    _, truth = GlobalTimeOffset().plant(episodes, rate=1.0, seed=1, offsets=(5.0,))
    signs = {d.params["offset_seconds"] for d in truth.planted}
    assert -5.0 in signs, "no negative offset was produced at all"
    assert 5.0 in signs


def test_a_negative_offset_below_zero_shows_up_as_a_negative_timestamp():
    episodes = tuple(
        Episode(
            recording_id=f"9_{i}",
            activity_id=9,
            has_recorded_error=False,
            steps=(Step(0, "a", 1.0, 11.0),),
        )
        for i in range(40)
    )
    dirty, truth = GlobalTimeOffset().plant(episodes, rate=1.0, seed=2, offsets=(5.0,))
    by_id = {e.recording_id: e for e in dirty}
    negatives = [d for d in truth.planted if d.params["offset_seconds"] < 0]
    assert negatives
    for defect in negatives:
        assert by_id[defect.recording_id].steps[0].start < 0.0


def test_a_shifted_step_never_lands_exactly_on_the_skipped_sentinel():
    # start == end == -1.0 means "did not happen". A shift that produced it
    # would turn a real step into a skipped one and break the oracle.
    episodes = tuple(
        Episode(
            recording_id=f"11_{i}",
            activity_id=11,
            has_recorded_error=False,
            steps=(Step(0, "a", 1.0, 1.0 + 0.0),),
        )
        for i in range(20)
    )
    dirty, _ = GlobalTimeOffset().plant(episodes, rate=1.0, seed=3, offsets=(2.0,))
    for episode in dirty:
        for step in episode.steps:
            assert not (step.start == -1.0 and step.end == -1.0)


def test_clamping_can_be_asked_for_explicitly():
    episodes = tuple(
        Episode(
            recording_id=f"12_{i}",
            activity_id=12,
            has_recorded_error=False,
            steps=(Step(0, "a", 1.0, 11.0),),
        )
        for i in range(40)
    )
    _, truth = GlobalTimeOffset().plant(
        episodes, rate=1.0, seed=4, offsets=(5.0,), clamp_to_zero=True
    )
    assert all(d.params["offset_seconds"] > 0 for d in truth.planted)
    assert all(d.params["clamped"] for d in truth.planted)


def test_the_truth_file_records_whether_clamping_was_used():
    episodes = tuple(
        Episode(
            recording_id=f"13_{i}",
            activity_id=13,
            has_recorded_error=False,
            steps=(Step(0, "a", 50.0, 60.0),),
        )
        for i in range(10)
    )
    _, truth = GlobalTimeOffset().plant(episodes, rate=1.0, seed=5, offsets=(5.0,))
    assert all(d.params["clamped"] is False for d in truth.planted)
