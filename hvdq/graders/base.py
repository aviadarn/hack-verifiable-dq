"""Shared contract for every quality grader.

A grader sees episodes and nothing else. It may not read the truth file, the
clean corpus, or which defect type is being tested -- the whole point of a
planted-defect benchmark is that the grader is as blind as it would be in
production.

Graders decide at episode granularity, because that is the granularity of the
decision they inform: a clip is accepted or sent to a human. Per-step
localisation is a refinement, not the primary score.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from hvdq.schema import Episode


class Grader(ABC):
    """One automated check that flags episodes it believes are defective."""

    #: Stable identifier used in result tables and report columns.
    name: str

    @abstractmethod
    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        """Recording ids this grader considers defective."""
