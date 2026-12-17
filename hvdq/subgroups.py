"""Group episodes by operator or site, and read a per-episode outcome.

Both open pillars of this project run through here. The clustering that widens
an audit bound and the check for a quality score that passes in aggregate while
failing for one operator read the same grouped indicators, so they share one
tested path rather than two similar ones.

A grouping label is required, not optional. An episode with no operator label
silently dropped into an "unknown" bucket is the exact failure these pillars
exist to catch, so a missing label raises instead.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from hvdq.schema import Episode

#: Episode fields that name a subgroup.
GROUPING_KEYS = ("person_id", "environment_id", "activity_id", "recording_id")

Outcome = Callable[[Episode], float]


def recorded_error(episode: Episode) -> float:
    """1.0 if the source dataset recorded a real human error in this episode."""
    return 1.0 if episode.has_recorded_error else 0.0


def tagged_with(tag: str) -> Outcome:
    """An indicator for one specific error tag appearing anywhere in an episode."""

    def outcome(episode: Episode) -> float:
        return 1.0 if any(tag in step.error_tags for step in episode.steps) else 0.0

    return outcome


def group_outcomes(
    episodes: Iterable[Episode], *, key: str, outcome: Outcome
) -> dict[str, list[float]]:
    """Per-episode outcomes, bucketed by a subgroup label.

    Buckets come back in first-seen order, and the episodes within each bucket
    keep their corpus order, so a seeded draw over the result is reproducible.
    """
    if key not in GROUPING_KEYS:
        raise ValueError(
            f"{key}: not a grouping key. Available: {', '.join(GROUPING_KEYS)}"
        )

    grouped: dict[str, list[float]] = {}
    for episode in episodes:
        label = getattr(episode, key)
        if label is None:
            raise ValueError(
                f"{episode.recording_id} has no {key}; grouping would silently "
                f"drop it into an unknown bucket"
            )
        grouped.setdefault(str(label), []).append(outcome(episode))
    return grouped
