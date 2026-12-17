"""Neutral episode model, planted-defect record, and truth file.

The corpus loader maps a source dataset into these types, every defect
generator consumes and returns them, and every grader is scored against the
truth file. Keeping the model neutral is what lets the same defect taxonomy
and the same graders run on a second corpus later.

Nothing here is mutable. A defect returns a new episode; it cannot reach back
into the clean corpus that the next defect type will be generated from.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from typing import Any

# CaptainCook4D marks a step the participant skipped with this timestamp in
# both bounds, rather than omitting the step.
SKIPPED_SENTINEL = -1.0


@dataclass(frozen=True, slots=True)
class Step:
    """One labelled step of a procedure, with its time bounds in seconds."""

    step_id: int
    description: str
    start: float
    end: float
    error_tags: tuple[str, ...] = ()

    @property
    def is_skipped(self) -> bool:
        return self.start == SKIPPED_SENTINEL and self.end == SKIPPED_SENTINEL

    @property
    def duration(self) -> float | None:
        """Seconds the step occupies, or None if it never happened."""
        if self.is_skipped:
            return None
        return self.end - self.start

    def to_json(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "description": self.description,
            "start": self.start,
            "end": self.end,
            "error_tags": list(self.error_tags),
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Step:
        return cls(
            step_id=int(payload["step_id"]),
            description=str(payload["description"]),
            start=float(payload["start"]),
            end=float(payload["end"]),
            error_tags=tuple(payload.get("error_tags", ())),
        )


@dataclass(frozen=True, slots=True)
class Episode:
    """One recording of one procedure.

    ``has_recorded_error`` is the source dataset's own flag for a real human
    mistake during capture. It is deliberately not called ``is_error``: a
    planted defect is a different thing, and conflating the two would let the
    benchmark score itself.

    ``person_id`` and ``environment_id`` are the subgroup axes. They are
    optional because not every corpus labels them.
    """

    recording_id: str
    activity_id: int
    has_recorded_error: bool
    steps: tuple[Step, ...]
    person_id: str | None = None
    environment_id: str | None = None
    frame_count: int | None = None
    fps: float | None = None
    duration_seconds: float | None = None

    def with_steps(self, steps: tuple[Step, ...]) -> Episode:
        """A copy carrying different steps. The original is untouched."""
        return replace(self, steps=steps)

    def fingerprint(self) -> str:
        """Content hash over everything a defect could change."""
        payload = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_json(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "activity_id": self.activity_id,
            "has_recorded_error": self.has_recorded_error,
            "person_id": self.person_id,
            "environment_id": self.environment_id,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "duration_seconds": self.duration_seconds,
            "steps": [step.to_json() for step in self.steps],
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Episode:
        return cls(
            recording_id=str(payload["recording_id"]),
            activity_id=int(payload["activity_id"]),
            has_recorded_error=bool(payload["has_recorded_error"]),
            steps=tuple(Step.from_json(s) for s in payload["steps"]),
            person_id=payload.get("person_id"),
            environment_id=payload.get("environment_id"),
            frame_count=payload.get("frame_count"),
            fps=payload.get("fps"),
            duration_seconds=payload.get("duration_seconds"),
        )


@dataclass(frozen=True, slots=True)
class PlantedDefect:
    """One defect put into one episode on purpose.

    ``locus`` says exactly where it was put, precisely enough for an oracle to
    look there and confirm it. ``params`` records the magnitude, so detection
    can be scored against difficulty rather than only against type.
    """

    recording_id: str
    defect_type: str
    locus: dict[str, Any]
    params: dict[str, Any]

    def locus_key(self) -> str:
        """Identity of the place this defect occupies, for collision checks."""
        return json.dumps(
            [self.recording_id, self.locus], sort_keys=True, separators=(",", ":")
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "defect_type": self.defect_type,
            "locus": self.locus,
            "params": self.params,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> PlantedDefect:
        return cls(
            recording_id=str(payload["recording_id"]),
            defect_type=str(payload["defect_type"]),
            locus=dict(payload["locus"]),
            params=dict(payload["params"]),
        )


@dataclass(frozen=True, slots=True)
class Truth:
    """What was planted into one generated corpus, and under what settings.

    ``corpus_fingerprint`` pins this file to the clean corpus it was generated
    from. Scoring a grader against a truth file built from different inputs
    produces numbers that look fine and mean nothing.
    """

    defect_type: str
    seed: int
    requested_rate: float
    corpus_fingerprint: str
    corpus_size: int
    planted: tuple[PlantedDefect, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not 0.0 <= self.requested_rate <= 1.0:
            raise ValueError(f"rate outside [0, 1]: {self.requested_rate}")
        if self.corpus_size < 0:
            raise ValueError(f"negative corpus size: {self.corpus_size}")
        seen: set[str] = set()
        for defect in self.planted:
            key = defect.locus_key()
            if key in seen:
                raise ValueError(
                    f"two defects at the same locus, which the oracle cannot "
                    f"attribute: {key}"
                )
            seen.add(key)

    @property
    def affected_episodes(self) -> int:
        return len({defect.recording_id for defect in self.planted})

    @property
    def observed_rate(self) -> float:
        """Fraction of the corpus that actually carries a defect."""
        if self.corpus_size == 0:
            return 0.0
        return self.affected_episodes / self.corpus_size

    def rate_is_honoured(self) -> bool:
        """True when the injector planted what it was asked for.

        Checked in count space, not rate space. A request of 50% over 7
        episodes cannot be met exactly, so either 3 or 4 is correct; a request
        of 50% over 4 episodes can be met exactly, so only 2 is. A tolerance
        expressed as a rate would let that second case pass at 1 of 4, which
        is a halved injection reported as honoured.
        """
        if self.corpus_size == 0:
            return self.requested_rate == 0.0
        target = self.requested_rate * self.corpus_size
        return self.affected_episodes in (math.floor(target), math.ceil(target))

    def to_json(self) -> dict[str, Any]:
        return {
            "defect_type": self.defect_type,
            "seed": self.seed,
            "requested_rate": self.requested_rate,
            "corpus_fingerprint": self.corpus_fingerprint,
            "corpus_size": self.corpus_size,
            "planted": [defect.to_json() for defect in self.planted],
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Truth:
        return cls(
            defect_type=str(payload["defect_type"]),
            seed=int(payload["seed"]),
            requested_rate=float(payload["requested_rate"]),
            corpus_fingerprint=str(payload["corpus_fingerprint"]),
            corpus_size=int(payload["corpus_size"]),
            planted=tuple(PlantedDefect.from_json(d) for d in payload["planted"]),
        )


def corpus_fingerprint(episodes: tuple[Episode, ...]) -> str:
    """Content hash over a whole clean corpus, order-independent."""
    digests = sorted(episode.fingerprint() for episode in episodes)
    joined = "".join(digests).encode()
    return hashlib.sha256(joined).hexdigest()[:16]
