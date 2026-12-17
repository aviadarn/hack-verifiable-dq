"""Deterministic graders that read only the annotation's timestamps.

Four checks, costing nothing but a pass over the step list. Two of them fire
constantly on the untouched CaptainCook4D release and two are silent on it,
which is exactly the contrast Phase 2 exists to measure: a grader is only worth
its recall if its false-positive rate on clean data is known.
"""

from __future__ import annotations

from hvdq.graders.base import Grader
from hvdq.schema import Episode

#: Seconds of slack allowed against the recorded video length. The release
#: rounds its duration column to two decimals, so pristine recordings overrun
#: it by up to 0.0048 s; a tighter tolerance flags 9 clean recordings.
DURATION_TOLERANCE = 0.01


def _live_steps(episode: Episode) -> list:
    """Steps whose timestamps denote a real moment.

    A skipped step carries -1.0 in both bounds. Reading that as a time makes
    every episode containing one look both overlapping and out of order, which
    would be a bug in the grader rather than a defect in the data.
    """
    return [step for step in episode.steps if not step.is_skipped]


class StepOverlapGrader(Grader):
    """Flags an episode where a step starts before the previous one ends.

    Fires on 235 of the 384 pristine recordings. Kept deliberately: it is the
    clearest demonstration of why a clean baseline is mandatory, and it is the
    check most people write first.
    """

    name = "step_overlap"

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        flagged = set()
        for episode in episodes:
            steps = _live_steps(episode)
            for before, after in zip(steps, steps[1:]):
                if after.start < before.end:
                    flagged.add(episode.recording_id)
                    break
        return flagged


class ChronologyGrader(Grader):
    """Flags an episode whose steps are not in order of start time.

    Strictly weaker than overlap -- a step may overlap its predecessor while
    still starting after it -- and fires on 72 of the 384 pristine recordings.
    """

    name = "chronology"

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        flagged = set()
        for episode in episodes:
            steps = _live_steps(episode)
            for before, after in zip(steps, steps[1:]):
                if after.start < before.start:
                    flagged.add(episode.recording_id)
                    break
        return flagged


class VideoDurationBoundsGrader(Grader):
    """Flags an episode whose last step ends after the video does.

    The one check here that compares the annotation against something outside
    itself, and therefore the only one that can see a global time offset. Its
    recall is bounded by each episode's headroom: an offset smaller than the
    slack between the last step and the end of the video cannot push anything
    past it, and the median headroom in this release is 7.97 s.

    Silent on the pristine release at the default tolerance.
    """

    name = "video_duration_bounds"

    def __init__(self, tolerance: float = DURATION_TOLERANCE) -> None:
        if tolerance < 0.0:
            raise ValueError(f"tolerance must not be negative: {tolerance}")
        self.tolerance = tolerance

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        flagged = set()
        for episode in episodes:
            if episode.duration_seconds is None:
                # No reference to compare against. Staying silent is the honest
                # answer; flagging would measure missing metadata, not a defect.
                continue
            steps = _live_steps(episode)
            if not steps:
                continue
            if max(step.end for step in steps) > episode.duration_seconds + self.tolerance:
                flagged.add(episode.recording_id)
        return flagged


class NegativeTimeGrader(Grader):
    """Flags an episode holding a negative timestamp that is not the sentinel.

    Silent on the pristine release, and silent on every defect in the current
    taxonomy, since both generators flip a shift that would cross zero. It is
    kept as a control: a grader that fires on nothing proves the taxonomy is not
    leaking an artefact that any check at all would catch.
    """

    name = "negative_time"

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        flagged = set()
        for episode in episodes:
            for step in _live_steps(episode):
                if step.start < 0.0 or step.end < 0.0:
                    flagged.add(episode.recording_id)
                    break
        return flagged
