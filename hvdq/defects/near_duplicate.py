"""Near-duplicate: one recording's annotation is really another's.

What a collection pipeline produces when the same take is submitted twice, or
when an annotator copies a previous entry rather than watching the clip.

It leaves every within-episode invariant intact. The timings are a real
recording's timings, the order is right, the durations are plausible, nothing
runs past the end. They simply belong to a different recording. No check that
looks at one episode at a time can see it; only a comparison across episodes
can, which makes it the one defect in this taxonomy that is invisible by
construction to every other grader in the suite.
"""

from __future__ import annotations

from hvdq.defects.base import Defect, choose_episodes, generator
from hvdq.oracle import EPISODE_SCOPE
from hvdq.schema import Episode, PlantedDefect, Truth, corpus_fingerprint


class NearDuplicate(Defect):
    name = "near_duplicate"

    #: Every victim needs a donor that is not itself a victim.
    max_rate = 0.5

    def plant(
        self, episodes: tuple[Episode, ...], rate: float, seed: int, **_: object
    ) -> tuple[tuple[Episode, ...], Truth]:
        if len(episodes) < 2:
            raise ValueError(
                f"need at least two episodes to duplicate between, got {len(episodes)}"
            )
        if rate > self.max_rate:
            raise ValueError(
                f"near_duplicate can honour a rate of at most {self.max_rate}: "
                f"every overwritten episode needs a donor that is not itself "
                f"overwritten, and {rate} leaves none"
            )
        if len({episode.steps for episode in episodes}) < 2:
            raise ValueError(
                "every episode in this corpus carries identical step timings, "
                "so there are no distinct annotations to duplicate between"
            )

        fingerprint = corpus_fingerprint(episodes)
        rng = generator(seed)
        chosen = choose_episodes(episodes, rate, rng)
        victims = set(chosen)

        output = list(episodes)
        planted: list[PlantedDefect] = []

        for index in chosen:
            victim = episodes[index]
            # Donors are drawn from episodes that are not themselves being
            # overwritten, so the truth file's account of what came from where
            # stays true whatever order the copies happen in.
            candidates = [
                other
                for other in range(len(episodes))
                if other not in victims
                and episodes[other].steps != victim.steps
            ]
            if not candidates:
                continue

            donor_index = int(rng.choice(candidates))
            donor = episodes[donor_index]
            output[index] = victim.with_steps(donor.steps)

            planted.append(
                PlantedDefect(
                    recording_id=victim.recording_id,
                    defect_type=self.name,
                    locus={"scope": EPISODE_SCOPE},
                    params={
                        "copied_from": donor.recording_id,
                        "donor_steps": len(donor.steps),
                        "victim_steps": len(victim.steps),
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
