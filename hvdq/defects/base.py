"""Shared contract for every defect generator.

A generator takes a clean corpus and returns a corrupted copy plus a truth
file recording exactly what it put where. The contract is deliberately narrow:
generators may not mutate their input, must be reproducible from a seed, and
must record every change they make. The oracle enforces all three.

Locus conventions, read by hvdq.oracle:
  {"step_index": int}       one step of one recording changed
  {"step_indices": [int]}   several named steps changed
  {"scope": "episode"}      episode-level fields, or every step, changed
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from hvdq.schema import Episode, Truth


class Defect(ABC):
    """One kind of data defect that can be planted and then verified."""

    #: Stable identifier used in truth files, result tables and report columns.
    name: str

    #: The highest rate this defect can actually honour. Most defects can
    #: affect the whole corpus; a defect that needs an unaffected episode for
    #: every affected one cannot exceed one half, and saying so here is what
    #: keeps the Phase 1 gate from asking for something impossible and what
    #: stops a generator from planting fewer than requested in silence.
    max_rate: float = 1.0

    @abstractmethod
    def plant(
        self, episodes: tuple[Episode, ...], rate: float, seed: int, **params: object
    ) -> tuple[tuple[Episode, ...], Truth]:
        """Return a corrupted copy of the corpus and the truth file for it."""


def target_count(rate: float, size: int) -> int:
    """How many episodes to affect for a requested rate.

    Rounds half up so the count is a pure function of the inputs; the
    honoured-rate check in Truth accepts either side of a half.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate outside [0, 1]: {rate}")
    return int(math.floor(rate * size + 0.5))


def choose_episodes(
    episodes: tuple[Episode, ...], rate: float, rng: np.random.Generator
) -> tuple[int, ...]:
    """Indices of the episodes to affect, drawn without replacement."""
    count = target_count(rate, len(episodes))
    if count == 0:
        return ()
    chosen = rng.choice(len(episodes), size=count, replace=False)
    return tuple(sorted(int(i) for i in chosen))


def generator(seed: int) -> np.random.Generator:
    """The one place a random generator is built, so seeding stays uniform."""
    return np.random.default_rng(np.random.PCG64(seed))
