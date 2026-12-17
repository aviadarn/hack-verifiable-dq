"""Annotator drift: the offset grows across the session.

A global offset moves every step by the same amount. Drift moves the first step
not at all and the last step a lot, which is what an annotator falling
progressively behind produces, or a clock running at the wrong rate.

Durations change, the gaps between steps change, and the error is largest
exactly where the video runs out. That is a different detection profile from
either of the other timing defects: a lead-in check cannot see it, because the
anchor does not move, while a duration-bounds check sees it sooner than it sees
a uniform offset of the same average size.
"""

from __future__ import annotations

from hvdq.defects.base import Defect, choose_episodes, generator
from hvdq.oracle import EPISODE_SCOPE
from hvdq.schema import Episode, PlantedDefect, Step, Truth, corpus_fingerprint

#: Seconds of additional offset per step. The small end is under a second a
#: step, which over a 15-step recipe still accumulates past the median 7.97 s
#: of trailing slack.
DEFAULT_SLOPES: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


class AnnotatorDrift(Defect):
    name = "annotator_drift"

    def plant(
        self,
        episodes: tuple[Episode, ...],
        rate: float,
        seed: int,
        slopes: tuple[float, ...] = DEFAULT_SLOPES,
        **_: object,
    ) -> tuple[tuple[Episode, ...], Truth]:
        if any(slope <= 0.0 for slope in slopes):
            raise ValueError(f"slopes must be positive: {slopes}")

        fingerprint = corpus_fingerprint(episodes)
        rng = generator(seed)
        chosen = choose_episodes(episodes, rate, rng)

        if chosen and not any(len(self._live(episodes[i])) >= 2 for i in chosen):
            raise ValueError(
                "no driftable episode among those chosen: drift needs at least "
                "two live steps, an anchor and something after it"
            )

        output = list(episodes)
        planted: list[PlantedDefect] = []

        for index in chosen:
            episode = episodes[index]
            live = self._live(episode)
            if len(live) < 2:
                continue

            magnitude = float(rng.choice(slopes))
            slope = magnitude if rng.random() < 0.5 else -magnitude

            # Position counts live steps only, so a skipped step in the middle
            # does not create a jump in the accumulated drift.
            position = {step_index: rank for rank, step_index in enumerate(live)}
            earliest = min(episode.steps[i].start for i in live)
            shifts = [slope * position[i] for i in live]
            if earliest + min(shifts) < 0.0:
                slope = -slope

            steps = tuple(
                step
                if step.is_skipped
                else Step(
                    step_id=step.step_id,
                    description=step.description,
                    start=step.start + slope * position[step_index],
                    end=step.end + slope * position[step_index],
                    error_tags=step.error_tags,
                )
                for step_index, step in enumerate(episode.steps)
            )
            output[index] = episode.with_steps(steps)

            planted.append(
                PlantedDefect(
                    recording_id=episode.recording_id,
                    defect_type=self.name,
                    locus={"scope": EPISODE_SCOPE},
                    params={
                        "slope_seconds_per_step": slope,
                        "live_steps": len(live),
                        "total_drift_seconds": slope * (len(live) - 1),
                    },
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
    def _live(episode: Episode) -> tuple[int, ...]:
        return tuple(
            index for index, step in enumerate(episode.steps) if not step.is_skipped
        )
