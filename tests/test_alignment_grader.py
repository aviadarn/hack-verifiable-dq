"""The first grader that compares the annotation against the content.

Every other grader in the suite reads only the annotation, so none of them can
see a desync small enough to stay inside the clip's slack. This one estimates,
per episode, the time shift that best aligns the annotated step boundaries with
the points where the video's embedding actually changes, and flags an episode
whose estimate is far from zero.

The features describe the video, which an annotation defect does not touch, so
the comparison is between a corrupted annotation and unchanged content -- which
is the whole point.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from hvdq.graders.alignment import BoundaryAlignmentGrader, change_magnitude
from hvdq.schema import Episode, Step
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus
from hvdq.sources.omnivore import load_features

ROOT = Path(os.environ.get("HVDQ_CC4D_ROOT", DEFAULT_ROOT))
needs_features = pytest.mark.skipif(
    not (ROOT / "features/omnivore").is_dir(),
    reason=f"Omnivore features not found under {ROOT}",
)


def spiky_features(length: int, spikes: list[int], dim: int = 8) -> np.ndarray:
    """A feature track that changes only at the named second boundaries.

    Second t holds a constant vector; the vector flips at each spike, so the
    consecutive-second distance is large exactly at the spikes and zero
    elsewhere.
    """
    track = np.zeros((length, dim), dtype=np.float32)
    state = np.zeros(dim, dtype=np.float32)
    state[0] = 1.0
    flip = 0
    for t in range(length):
        if t in spikes:
            flip = (flip + 1) % dim
            state = np.zeros(dim, dtype=np.float32)
            state[flip] = 1.0
        track[t] = state
    return track


def episode_with_boundaries(boundaries: list[float], recording_id: str = "1_1") -> Episode:
    """An episode whose step boundaries sit at the given midpoints."""
    steps = []
    previous = 0.0
    for index, boundary in enumerate(boundaries):
        steps.append(Step(index, f"step {index}", previous, boundary - 0.5))
        previous = boundary + 0.5
    steps.append(Step(len(boundaries), "last", previous, previous + 10.0))
    return Episode(
        recording_id=recording_id,
        activity_id=1,
        has_recorded_error=False,
        steps=tuple(steps),
        duration_seconds=float(previous + 20.0),
    )


def test_change_magnitude_is_one_shorter_than_the_track():
    track = spiky_features(10, [3, 6])
    assert change_magnitude(track).shape == (9,)


def test_change_magnitude_peaks_where_the_track_flips():
    track = spiky_features(20, [5, 12])
    d = change_magnitude(track)
    assert d[4] == pytest.approx(1.0, abs=1e-5)
    assert d[11] == pytest.approx(1.0, abs=1e-5)
    assert d[7] == pytest.approx(0.0, abs=1e-5)


def test_an_aligned_annotation_is_not_flagged():
    spikes = [20, 40, 60, 80]
    episode = episode_with_boundaries([float(s) for s in spikes])
    features = {episode.recording_id: spiky_features(120, spikes)}
    grader = BoundaryAlignmentGrader(features, tolerance_seconds=5)
    assert grader.flag((episode,)) == set()


def test_a_shifted_annotation_is_flagged():
    spikes = [20, 40, 60, 80]
    shift = 12.0
    episode = episode_with_boundaries([s + shift for s in spikes])
    features = {episode.recording_id: spiky_features(140, spikes)}
    grader = BoundaryAlignmentGrader(features, tolerance_seconds=5)
    assert grader.flag((episode,)) == {"1_1"}


def test_the_estimated_shift_recovers_the_injected_one():
    spikes = [20, 40, 60, 80]
    shift = 9.0
    episode = episode_with_boundaries([s + shift for s in spikes])
    features = {episode.recording_id: spiky_features(140, spikes)}
    grader = BoundaryAlignmentGrader(features, tolerance_seconds=5)
    estimate = grader.estimate_shift(episode)
    assert estimate is not None
    # The annotation sits `shift` later than the content, so the content is
    # recovered by moving the annotation back.
    assert estimate == pytest.approx(-shift, abs=1.5)


def test_an_episode_with_no_features_is_not_judged():
    episode = episode_with_boundaries([20.0, 40.0, 60.0, 80.0])
    grader = BoundaryAlignmentGrader({}, tolerance_seconds=5)
    assert grader.flag((episode,)) == set()
    assert grader.estimate_shift(episode) is None


def test_an_episode_with_too_few_boundaries_is_not_judged():
    # Two boundaries cannot distinguish a shift from noise.
    episode = episode_with_boundaries([20.0])
    features = {episode.recording_id: spiky_features(120, [20])}
    grader = BoundaryAlignmentGrader(features, tolerance_seconds=5)
    assert grader.estimate_shift(episode) is None


def test_a_negative_tolerance_is_refused():
    with pytest.raises(ValueError, match="tolerance"):
        BoundaryAlignmentGrader({}, tolerance_seconds=-1)


@needs_features
def test_the_release_ships_features_for_every_recording():
    features = load_features(ROOT)
    assert len(features) == 384
    sample = features["1_20"]
    assert sample.ndim == 2
    assert sample.shape[1] == 1024
    assert sample.dtype == np.float32
    # One row per second of video; 1_20 runs 681.15 s.
    assert 670 <= sample.shape[0] <= 695


@needs_features
def test_the_measured_false_positive_rate_on_the_pristine_release():
    # The per-episode estimator is noisy, and this is how noisy: at a 15 s
    # tolerance it calls 41 of 384 untouched recordings desynced. Any grader
    # built on it inherits that floor, and a tighter tolerance makes it worse.
    corpus = load_corpus(ROOT)
    features = load_features(ROOT)
    grader = BoundaryAlignmentGrader(features, tolerance_seconds=15)
    assert len(grader.flag(corpus)) == 41
