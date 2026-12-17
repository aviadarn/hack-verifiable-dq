"""The grader suite.

Registered by stable name so a sweep covers every grader, and so a grader added
without registration is one no result table reports.
"""

from __future__ import annotations

from hvdq.graders.base import Grader
from hvdq.graders.duplication import DuplicateAnnotationGrader
from hvdq.graders.timing import (
    ChronologyGrader,
    NegativeTimeGrader,
    StepOverlapGrader,
    VideoDurationBoundsGrader,
)

GRADERS: dict[str, type[Grader]] = {
    StepOverlapGrader.name: StepOverlapGrader,
    ChronologyGrader.name: ChronologyGrader,
    VideoDurationBoundsGrader.name: VideoDurationBoundsGrader,
    NegativeTimeGrader.name: NegativeTimeGrader,
    DuplicateAnnotationGrader.name: DuplicateAnnotationGrader,
}


def get_grader(name: str) -> Grader:
    """Build the registered grader called ``name``, with its defaults."""
    try:
        factory = GRADERS[name]
    except KeyError:
        known = ", ".join(sorted(GRADERS)) or "(none registered)"
        raise KeyError(f"{name}: no such grader. Registered: {known}") from None
    return factory()


__all__ = [
    "ChronologyGrader",
    "DuplicateAnnotationGrader",
    "GRADERS",
    "Grader",
    "NegativeTimeGrader",
    "StepOverlapGrader",
    "VideoDurationBoundsGrader",
    "get_grader",
]
