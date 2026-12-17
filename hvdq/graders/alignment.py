"""Check the annotation against the content it annotates.

Every other grader in the suite reads only the annotation, so none can see a
desync that stays inside the clip's slack -- and the Phase 2 sweep found that a
five-second desync is missed 65% of the time by all of them together.

This one uses the video's own embedding track as an independent reference. At a
real step boundary the scene changes, so the distance between consecutive
one-second embeddings is larger there than inside a step. The grader searches
for the time shift that best lines the annotated boundaries up with those
change points, and flags an episode whose best shift is far from zero.

Two limits are inherent and worth stating before any result is read:

  Resolution. The features are one per second, so a sub-second desync cannot be
  seen at all, however large the corpus.

  Per-episode noise. The estimate is an argmax over a noisy score curve from a
  handful of boundaries. On the untouched release it lands outside +-15 s for 41
  of 384 recordings, and that is the grader's false-positive floor.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from hvdq.graders.base import Grader
from hvdq.schema import Episode

#: Boundaries needed before an estimate means anything. Two cannot separate a
#: shift from noise.
MIN_BOUNDARIES = 4

#: Half-width of the shift search, in seconds.
SEARCH_SECONDS = 30


def change_magnitude(track: np.ndarray) -> np.ndarray:
    """Cosine distance between each pair of consecutive seconds.

    Cosine rather than Euclidean because these embeddings are not normalised
    and their magnitude varies with scene brightness, which is not the signal.
    """
    if track.ndim != 2 or track.shape[0] < 2:
        return np.zeros(0, dtype=np.float32)
    before, after = track[:-1], track[1:]
    numerator = (before * after).sum(axis=1)
    denominator = (
        np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1) + 1e-9
    )
    return (1.0 - numerator / denominator).astype(np.float32)


def _boundaries(episode: Episode) -> list[float]:
    """Midpoints between consecutive steps that really happened."""
    live = [step for step in episode.steps if not step.is_skipped]
    return [
        (before.end + after.start) / 2.0 for before, after in zip(live, live[1:])
    ]


class BoundaryAlignmentGrader(Grader):
    """Flags an episode whose annotation does not line up with its video."""

    name = "boundary_alignment"

    def __init__(
        self,
        features: Mapping[str, np.ndarray],
        *,
        tolerance_seconds: int = 15,
        search_seconds: int = SEARCH_SECONDS,
    ) -> None:
        if tolerance_seconds < 0:
            raise ValueError(f"tolerance must not be negative: {tolerance_seconds}")
        if search_seconds <= 0:
            raise ValueError(f"search half-width must be positive: {search_seconds}")
        self.features = features
        self.tolerance_seconds = tolerance_seconds
        self.search_seconds = search_seconds
        # The distance track depends only on the video, which no annotation
        # defect touches, so it is computed once per recording and reused
        # across every corrupted copy of the corpus.
        self._distances: dict[str, np.ndarray] = {}

    def estimate_shift(self, episode: Episode) -> float | None:
        """Seconds the annotation must move by to fit the video, or None.

        Returns None when the episode cannot be judged at all: no feature track,
        too few boundaries, or a track too short to search.
        """
        distance = self._distances.get(episode.recording_id)
        if distance is None:
            track = self.features.get(episode.recording_id)
            if track is None:
                return None
            distance = change_magnitude(np.asarray(track))
            self._distances[episode.recording_id] = distance
        if distance.size < 2 * self.search_seconds:
            return None

        boundaries = _boundaries(episode)
        if len(boundaries) < MIN_BOUNDARIES:
            return None

        mean = float(distance.mean())
        deviation = float(distance.std()) + 1e-9

        best_shift: int | None = None
        best_score = -np.inf
        for shift in range(-self.search_seconds, self.search_seconds + 1):
            indices = [
                int(round(boundary + shift))
                for boundary in boundaries
                if 0 <= int(round(boundary + shift)) < distance.size
            ]
            if len(indices) < MIN_BOUNDARIES:
                continue
            score = float((distance[indices] - mean).mean() / deviation)
            if score > best_score:
                best_score = score
                best_shift = shift

        return None if best_shift is None else float(best_shift)

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        flagged = set()
        for episode in episodes:
            shift = self.estimate_shift(episode)
            if shift is None:
                # No reference, or not enough of one. Staying silent is the
                # honest answer; flagging would measure missing features.
                continue
            if abs(shift) > self.tolerance_seconds:
                flagged.add(episode.recording_id)
        return flagged
