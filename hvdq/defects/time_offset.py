"""Global time offset: the whole annotation track slides against the video.

This is the defect a capture pipeline produces when two clocks disagree -- the
camera against the glove, or the annotation tool against the recording. Every
step moves by the same amount, so every within-annotation invariant survives:
order, duration, and the gaps between steps are all preserved exactly. Only a
check that compares the annotation against the content it annotates can see it.

Steps the participant skipped keep the -1.0 sentinel. Sliding that would turn
"did not happen" into "happened at a nonsense time", which is a different
defect and one a trivial range check would catch.

Negative offsets are allowed to push timestamps below zero, because that is
what a clock disagreement actually does. An earlier version flipped the sign
rather than produce a negative time, which made negative offsets undetectable
by construction -- an artefact of the generator reported as a property of the
defect. Detectability is now governed symmetrically by the slack at each end:
a positive offset shows up when it exceeds the trailing slack (median 7.97 s in
this release) and a negative one when it exceeds the lead-in (median 7.11 s).

clamp_to_zero restores the old behaviour for anyone who needs non-negative
timestamps, and the truth file records which was used, so a result can never be
read without knowing which regime produced it.
"""

from __future__ import annotations

from hvdq.defects.base import Defect, choose_episodes, generator
from hvdq.oracle import EPISODE_SCOPE
from hvdq.schema import Episode, PlantedDefect, Step, Truth, corpus_fingerprint

#: Offsets in seconds. The small end is below one annotated step's typical
#: duration (median 35 s in CaptainCook4D), the large end well inside it, so
#: detection can be reported against difficulty rather than only against type.
DEFAULT_OFFSETS: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)


class GlobalTimeOffset(Defect):
    name = "global_time_offset"

    def plant(
        self,
        episodes: tuple[Episode, ...],
        rate: float,
        seed: int,
        offsets: tuple[float, ...] = DEFAULT_OFFSETS,
        clamp_to_zero: bool = False,
        **_: object,
    ) -> tuple[tuple[Episode, ...], Truth]:
        if any(offset <= 0.0 for offset in offsets):
            raise ValueError(f"offsets must be positive: {offsets}")

        fingerprint = corpus_fingerprint(episodes)
        rng = generator(seed)
        chosen = choose_episodes(episodes, rate, rng)

        if chosen and not any(self._offsettable(episodes[i]) for i in chosen):
            raise ValueError(
                "no offsettable step in any chosen episode: every step is skipped"
            )

        output = list(episodes)
        planted: list[PlantedDefect] = []

        for index in chosen:
            episode = episodes[index]
            live = self._offsettable(episode)
            if not live:
                continue

            magnitude = float(rng.choice(offsets))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            offset = magnitude * sign

            earliest = min(episode.steps[i].start for i in live)
            if clamp_to_zero and earliest + offset < 0.0:
                offset = -offset

            steps = tuple(
                step
                if step.is_skipped
                else _moved(step, offset)
                for step in episode.steps
            )
            output[index] = episode.with_steps(steps)

            planted.append(
                PlantedDefect(
                    recording_id=episode.recording_id,
                    defect_type=self.name,
                    locus={"scope": EPISODE_SCOPE},
                    params={"offset_seconds": offset, "clamped": clamp_to_zero},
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
    def _offsettable(episode: Episode) -> tuple[int, ...]:
        return tuple(
            index for index, step in enumerate(episode.steps) if not step.is_skipped
        )


def _moved(step: Step, offset: float) -> Step:
    """One step slid by ``offset``, never landing on the skipped sentinel.

    A real step whose bounds both became -1.0 would read as skipped, which
    would hide the defect from the oracle and from every grader.
    """
    start = step.start + offset
    end = step.end + offset
    if start == -1.0 and end == -1.0:
        start = end = -1.0 - 1e-6
    return Step(
        step_id=step.step_id,
        description=step.description,
        start=start,
        end=end,
        error_tags=step.error_tags,
    )
