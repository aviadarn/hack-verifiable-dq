"""Step boundary shift: a labelled step's time bounds move, its content does not.

This is the cheapest realistic annotation defect. An annotator marks a step a
second or two early or late, which leaves the label text correct and the
duration correct, so any check that reads only labels or only durations passes
it. Catching it needs the bounds compared against the content they bound.

Both bounds move by the same amount, so duration is preserved. A defect that
changed duration would be a different defect, and a grader could separate the
two on duration alone.
"""

from __future__ import annotations

from hvdq.defects.base import Defect, choose_episodes, generator
from hvdq.schema import Episode, PlantedDefect, Step, Truth, corpus_fingerprint

#: Shift magnitudes in seconds. Spread over an order of magnitude so detection
#: can be reported against difficulty, not only against defect type.
DEFAULT_MAGNITUDES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)


class StepBoundaryShift(Defect):
    name = "step_boundary_shift"

    def plant(
        self,
        episodes: tuple[Episode, ...],
        rate: float,
        seed: int,
        magnitudes: tuple[float, ...] = DEFAULT_MAGNITUDES,
        **_: object,
    ) -> tuple[tuple[Episode, ...], Truth]:
        if any(magnitude <= 0.0 for magnitude in magnitudes):
            raise ValueError(f"magnitudes must be positive: {magnitudes}")

        fingerprint = corpus_fingerprint(episodes)
        rng = generator(seed)
        chosen = choose_episodes(episodes, rate, rng)

        if chosen and not any(
            self._shiftable(episodes[index]) for index in chosen
        ):
            raise ValueError(
                "no shiftable step in any chosen episode: every step is skipped"
            )

        output = list(episodes)
        planted: list[PlantedDefect] = []

        for index in chosen:
            episode = episodes[index]
            shiftable = self._shiftable(episode)
            if not shiftable:
                continue

            step_index = int(rng.choice(shiftable))
            magnitude = float(rng.choice(magnitudes))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            delta = magnitude * sign

            step = episode.steps[step_index]
            if step.start + delta < 0.0:
                delta = -delta

            moved = Step(
                step_id=step.step_id,
                description=step.description,
                start=step.start + delta,
                end=step.end + delta,
                error_tags=step.error_tags,
            )
            steps = list(episode.steps)
            steps[step_index] = moved
            output[index] = episode.with_steps(tuple(steps))

            planted.append(
                PlantedDefect(
                    recording_id=episode.recording_id,
                    defect_type=self.name,
                    locus={"step_index": step_index},
                    params={"shift_seconds": delta},
                )
            )

        truth = Truth(
            defect_type=self.name,
            seed=seed,
            requested_rate=rate,
            corpus_fingerprint=fingerprint,
            corpus_size=len(episodes),
            planted=tuple(planted),
        )
        return tuple(output), truth

    @staticmethod
    def _shiftable(episode: Episode) -> tuple[int, ...]:
        """Indices of steps whose bounds mean something.

        A skipped step carries the -1.0 sentinel in both bounds. Shifting it
        would produce a timestamp that denotes nothing and an oracle check that
        cannot distinguish the defect from the sentinel.
        """
        return tuple(
            index for index, step in enumerate(episode.steps) if not step.is_skipped
        )
