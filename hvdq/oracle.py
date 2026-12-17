"""Verification that a defect generator did exactly what it recorded.

The oracle is not a grader. It may read the truth file and the clean corpus,
which no grader may do. Its only job is to establish that the benchmark's
ground truth is sound before any grader is scored against it:

  missing     a defect the truth file claims, with no corresponding change
  unexpected  a change in the data that no planted defect accounts for

Either one invalidates every grader score computed from that corpus. A missing
defect inflates false negatives. An unexpected change is a free signal a grader
can fire on without detecting the defect it is credited with detecting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hvdq.schema import Episode, PlantedDefect, Truth

#: Marks an episode-level position, as opposed to a numbered step.
EPISODE_SCOPE = "episode"

Position = tuple[str, Any]


@dataclass(frozen=True)
class OracleReport:
    """What the oracle found when it compared clean against corrupted."""

    recovered: int
    missing: tuple[PlantedDefect, ...]
    unexpected: tuple[Position, ...]

    @property
    def is_clean_injection(self) -> bool:
        return not self.missing and not self.unexpected


def changed_positions(clean: Episode, dirty: Episode) -> set[Position]:
    """Every position at which two versions of one recording differ."""
    if clean.recording_id != dirty.recording_id:
        raise ValueError(
            f"comparing different recordings: {clean.recording_id} "
            f"against {dirty.recording_id}"
        )

    changed: set[Position] = set()

    clean_header = {k: v for k, v in clean.to_json().items() if k != "steps"}
    dirty_header = {k: v for k, v in dirty.to_json().items() if k != "steps"}
    if clean_header != dirty_header:
        changed.add((clean.recording_id, EPISODE_SCOPE))

    if len(clean.steps) != len(dirty.steps):
        changed.add((clean.recording_id, EPISODE_SCOPE))

    for index, (before, after) in enumerate(zip(clean.steps, dirty.steps)):
        if before != after:
            changed.add((clean.recording_id, index))

    return changed


def claimed_positions(defect: PlantedDefect, episode: Episode) -> set[Position]:
    """The positions a planted defect says it may have changed.

    Episode-scoped loci claim the header and every step; see
    ``requires_every_claimed_position`` for why that is a weaker claim than it
    looks.
    """
    locus = defect.locus
    rid = defect.recording_id

    if "step_index" in locus:
        return {(rid, int(locus["step_index"]))}
    if "step_indices" in locus:
        return {(rid, int(i)) for i in locus["step_indices"]}
    if locus.get("scope") == EPISODE_SCOPE:
        return {(rid, EPISODE_SCOPE)} | {
            (rid, index) for index in range(len(episode.steps))
        }
    raise ValueError(f"locus names no position: {locus}")


def requires_every_claimed_position(defect: PlantedDefect) -> bool:
    """Whether every claimed position must show a change, or merely one.

    A locus that names its steps is making an exact claim: those steps changed,
    and a step that did not change is a generator that failed.

    An episode-scoped locus is making a bounded claim: the change is somewhere
    inside this recording and nowhere else. It cannot be exact, because some
    claimed positions legitimately do not move -- a global time offset leaves
    the episode header untouched and leaves a skipped step on its -1.0
    sentinel. Demanding every claimed position would report a correct
    injection as a missing defect. The containment half of the claim is still
    enforced: anything that changed outside the claim is reported as
    unexpected.
    """
    return defect.locus.get("scope") != EPISODE_SCOPE


def verify(
    clean: tuple[Episode, ...], dirty: tuple[Episode, ...], truth: Truth
) -> OracleReport:
    """Compare a corrupted corpus against its source and its truth file."""
    clean_by_id = {episode.recording_id: episode for episode in clean}
    dirty_by_id = {episode.recording_id: episode for episode in dirty}

    if set(clean_by_id) != set(dirty_by_id):
        raise ValueError("clean and corrupted corpora hold different recordings")

    observed: set[Position] = set()
    for recording_id, before in clean_by_id.items():
        observed |= changed_positions(before, dirty_by_id[recording_id])

    recovered = 0
    missing: list[PlantedDefect] = []
    accounted: set[Position] = set()

    for defect in truth.planted:
        episode = clean_by_id.get(defect.recording_id)
        if episode is None:
            missing.append(defect)
            continue
        claimed = claimed_positions(defect, episode)
        accounted |= claimed
        if requires_every_claimed_position(defect):
            satisfied = claimed <= observed
        else:
            satisfied = bool(claimed & observed)
        if satisfied:
            recovered += 1
        else:
            missing.append(defect)

    return OracleReport(
        recovered=recovered,
        missing=tuple(missing),
        unexpected=tuple(sorted(observed - accounted, key=repr)),
    )
