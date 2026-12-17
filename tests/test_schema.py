"""The neutral episode model and the truth file.

The truth file is the entire basis of deterministic verification: if it
round-trips lossily, or if it can be paired with the wrong corpus, every
measurement downstream is silently wrong rather than loudly broken.
"""

import json

import pytest

from hvdq.schema import Episode, PlantedDefect, Step, Truth


def clean_episode(recording_id: str = "1_20", steps: int = 3) -> Episode:
    return Episode(
        recording_id=recording_id,
        activity_id=1,
        has_recorded_error=False,
        steps=tuple(
            Step(
                step_id=i,
                description=f"step {i}",
                start=float(i * 10),
                end=float(i * 10 + 5),
            )
            for i in range(steps)
        ),
    )


def test_a_step_with_the_sentinel_timestamps_reads_as_skipped():
    # CaptainCook4D writes start == end == -1.0 for a step the person skipped.
    skipped = Step(step_id=4, description="Microwave", start=-1.0, end=-1.0)
    assert skipped.is_skipped
    assert skipped.duration is None
    assert not clean_episode().steps[0].is_skipped


def test_an_episode_cannot_be_mutated_in_place():
    # A defect must return a new episode. Mutating would corrupt the clean
    # corpus that later defect types are generated from.
    episode = clean_episode()
    with pytest.raises(Exception):
        episode.activity_id = 99


def test_episode_fingerprint_changes_when_any_timestamp_changes():
    original = clean_episode()
    shifted = original.with_steps(
        tuple(
            step if i != 1 else Step(step.step_id, step.description, step.start + 0.5, step.end)
            for i, step in enumerate(original.steps)
        )
    )
    assert original.fingerprint() != shifted.fingerprint()


def test_a_truth_file_round_trips_through_json_without_loss():
    truth = Truth(
        defect_type="step_boundary_shift",
        seed=7,
        requested_rate=0.25,
        corpus_fingerprint="abc123",
        planted=(
            PlantedDefect(
                recording_id="1_20",
                defect_type="step_boundary_shift",
                locus={"step_index": 1},
                params={"shift_seconds": 0.5},
            ),
        ),
        corpus_size=4,
    )
    restored = Truth.from_json(json.loads(json.dumps(truth.to_json())))
    assert restored == truth


def test_observed_rate_exposes_an_injector_that_planted_too_few():
    # Asked for 50% of 4 episodes, planted 1. The gap must be visible, not
    # absorbed into the reported rate.
    truth = Truth(
        defect_type="frame_drop",
        seed=0,
        requested_rate=0.5,
        corpus_fingerprint="abc123",
        corpus_size=4,
        planted=(
            PlantedDefect(
                recording_id="1_20", defect_type="frame_drop", locus={}, params={}
            ),
        ),
    )
    assert truth.observed_rate == pytest.approx(0.25)
    assert not truth.rate_is_honoured()


def test_a_truth_file_whose_counts_match_the_request_is_honoured():
    truth = Truth(
        defect_type="frame_drop",
        seed=0,
        requested_rate=0.5,
        corpus_fingerprint="abc123",
        corpus_size=4,
        planted=tuple(
            PlantedDefect(
                recording_id=rid, defect_type="frame_drop", locus={}, params={}
            )
            for rid in ("1_20", "1_25")
        ),
    )
    assert truth.rate_is_honoured()


def test_a_truth_file_refuses_two_defects_on_the_same_locus():
    # Two defects at one locus make the oracle's job ambiguous: a detection
    # cannot be attributed to either one.
    duplicate = PlantedDefect(
        recording_id="1_20", defect_type="frame_drop", locus={"step_index": 1}, params={}
    )
    with pytest.raises(ValueError, match="same locus"):
        Truth(
            defect_type="frame_drop",
            seed=0,
            requested_rate=0.5,
            corpus_fingerprint="abc123",
            corpus_size=4,
            planted=(duplicate, duplicate),
        )
