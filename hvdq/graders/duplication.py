"""Cross-episode checks: the ones that need more than one recording at a time.

Every other grader in the suite judges an episode on its own contents. A
duplicate annotation is invisible that way, because the timings it carries are a
real recording's timings and satisfy every single-episode invariant. Only a
comparison across the corpus can see it.
"""

from __future__ import annotations

from collections import defaultdict

from hvdq.graders.base import Grader
from hvdq.schema import Episode


def timing_signature(episode: Episode) -> tuple[tuple[float, float], ...] | None:
    """The episode's live step intervals, or None if it has none.

    Timings only. Two recordings of the same recipe share their step
    descriptions by design, so a signature over text would flag the whole
    corpus.
    """
    live = tuple(
        (step.start, step.end) for step in episode.steps if not step.is_skipped
    )
    return live or None


class DuplicateAnnotationGrader(Grader):
    """Flags every episode sharing its exact step timings with another.

    Both sides of a duplicated pair are flagged. The grader cannot know which
    one is the copy, and pretending otherwise would be a guess presented as a
    detection; in practice both belong in review anyway.
    """

    name = "duplicate_annotation"

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        groups: dict[tuple, list[str]] = defaultdict(list)
        for episode in episodes:
            signature = timing_signature(episode)
            if signature is None:
                continue
            groups[signature].append(episode.recording_id)

        flagged = set()
        for members in groups.values():
            if len(members) > 1:
                flagged.update(members)
        return flagged
