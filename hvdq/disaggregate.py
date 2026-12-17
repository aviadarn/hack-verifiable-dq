"""Break a grader's behaviour out by operator, site or task.

A quality bar that passes on average can still reject one operator's work
almost entirely. Pooled precision cannot show that: the group that suffers is a
minority of the corpus, and its failures average away against everyone else's.

The comparison that matters is each group against the rest, and running it for
every group is a multiple comparison. So this module reports every group and
marks which survive a Bonferroni correction, rather than quoting the worst
group's p as though one test had been run. With eight operators, a p of 0.02 is
not a finding.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from hvdq.graders.base import Grader
from hvdq.metrics import fisher_exact, wilson
from hvdq.schema import Episode
from hvdq.subgroups import GROUPING_KEYS

#: Family-wise error rate the per-group tests are corrected to.
ALPHA = 0.05


@dataclass(frozen=True)
class GroupRate:
    """How often a grader fired within one subgroup."""

    label: str
    flagged: int
    total: int

    @property
    def rate(self) -> float:
        return self.flagged / self.total if self.total else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return wilson(self.flagged, self.total)


@dataclass(frozen=True)
class WorstGroup:
    """The group furthest from the rest, with its test already corrected."""

    label: str
    flagged: int
    total: int
    rest_flagged: int
    rest_total: int
    fisher_p: float
    groups: int

    @property
    def rate(self) -> float:
        return self.flagged / self.total if self.total else 0.0

    @property
    def rest_rate(self) -> float:
        return self.rest_flagged / self.rest_total if self.rest_total else 0.0

    @property
    def spread(self) -> float:
        """How far this group sits from everyone else, in rate."""
        return abs(self.rate - self.rest_rate)

    @property
    def alpha(self) -> float:
        """The threshold this group's p is judged against."""
        return ALPHA / self.groups

    @property
    def survives_correction(self) -> bool:
        return self.fisher_p < self.alpha

    def to_json(self) -> dict[str, object]:
        return {
            "label": self.label,
            "flagged": self.flagged,
            "total": self.total,
            "rate": self.rate,
            "rest_rate": self.rest_rate,
            "spread": self.spread,
            "fisher_p": self.fisher_p,
            "groups": self.groups,
            "alpha": self.alpha,
            "survives_correction": self.survives_correction,
        }


def by_subgroup(
    grader: Grader, episodes: Iterable[Episode], *, key: str
) -> dict[str, GroupRate]:
    """A grader's flag rate within each subgroup."""
    if key not in GROUPING_KEYS:
        raise ValueError(
            f"{key}: not a grouping key. Available: {', '.join(GROUPING_KEYS)}"
        )

    corpus = tuple(episodes)
    flagged = grader.flag(corpus)

    counts: dict[str, list[int]] = {}
    for episode in corpus:
        label = getattr(episode, key)
        if label is None:
            raise ValueError(
                f"{episode.recording_id} has no {key}; the group it belongs to "
                f"would silently vanish from the comparison"
            )
        bucket = counts.setdefault(str(label), [0, 0])
        bucket[1] += 1
        if episode.recording_id in flagged:
            bucket[0] += 1

    return {
        label: GroupRate(label=label, flagged=hit, total=total)
        for label, (hit, total) in counts.items()
    }


def worst_group(rates: Mapping[str, GroupRate]) -> WorstGroup:
    """The group whose rate is furthest from the rest, tested against them.

    Furthest in either direction: a grader that fires far *less* often on one
    operator is as much a finding as one that fires far more, since it means
    that operator's defects go unexamined.
    """
    if len(rates) < 2:
        raise ValueError(f"need at least two groups, got {len(rates)}")

    total_flagged = sum(r.flagged for r in rates.values())
    total_count = sum(r.total for r in rates.values())

    chosen: WorstGroup | None = None
    for label, group in rates.items():
        rest_flagged = total_flagged - group.flagged
        rest_total = total_count - group.total
        candidate = WorstGroup(
            label=label,
            flagged=group.flagged,
            total=group.total,
            rest_flagged=rest_flagged,
            rest_total=rest_total,
            fisher_p=fisher_exact(
                group.flagged, group.total, rest_flagged, rest_total
            ),
            groups=len(rates),
        )
        if chosen is None or candidate.spread > chosen.spread:
            chosen = candidate

    assert chosen is not None
    return chosen
