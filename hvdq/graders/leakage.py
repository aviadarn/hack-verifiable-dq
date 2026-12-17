"""Graders that read the answer out of their own input.

Kept deliberately, and kept out of the scored registry.

A planted-defect benchmark exists because a grader's score can be earned in
ways that have nothing to do with detecting the defect. The clearest such way
is for the label to be present in the input. CaptainCook4D records a step the
participant skipped by writing -1.0 into both of its time bounds, so a check
that looks for that sentinel reproduces the "Missing Step" label almost
exactly -- 136 of 140 tagged recordings, with 141 flagged in total -- while
inferring nothing whatever.

This is the data-quality form of the problem that hack-verifiable environments
were built for: a benchmark that does not check for leakage will report a
grader as excellent when it is reading the answer key.

Anything in this module is a demonstration, never a baseline, and never a
candidate for production use.
"""

from __future__ import annotations

from hvdq.graders.base import Grader
from hvdq.schema import Episode


class SkippedStepGrader(Grader):
    """Flags an episode containing a step marked with the skipped sentinel.

    Scores near-perfectly against the Missing Step label, because the sentinel
    *is* how that label is written down. Reported as a leak, not a result.
    """

    name = "skipped_step"

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        return {
            episode.recording_id
            for episode in episodes
            if any(step.is_skipped for step in episode.steps)
        }
