"""Audit sampling when defects cluster within an operator or a session.

A human audit answers one question: having reviewed n clips and found k
defects, what can be said about the whole delivery? The published acceptance
sampling work for annotation audits answers it for independent draws.

Capture defects are not independent. A rig calibrated wrong spoils every clip
in the session. An annotator who misreads a guideline misreads it all day.
Within a cluster the defect indicator is correlated, so each extra clip from
the same session carries less new information than the first, and an interval
computed as though the draws were independent is narrower than the data
supports -- the one direction an audit must never err in, because it reports a
delivery as safer than it is.

The correction is textbook outside machine learning: the design effect
``1 + (m - 1) * rho`` inflates the required sample and widens the interval,
where ``m`` is the mean cluster size and ``rho`` the intraclass correlation.
What is not textbook is ``rho`` for this kind of data, which has to be
estimated from the corpus rather than assumed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from hvdq.metrics import Z95, wilson


@dataclass(frozen=True)
class IccEstimate:
    """A one-way random-effects estimate of the intraclass correlation.

    ``value`` is clamped at zero for use in a sample-size calculation: a
    negative correlation means less variance between clusters than within one,
    which is a real finding but cannot justify auditing fewer clips than the
    independent case. ``raw`` keeps the unclamped number so the finding is not
    lost.
    """

    value: float
    raw: float
    clusters: int
    units: int
    mean_cluster_size: float


def intraclass_correlation(clusters: Sequence[Sequence[float]]) -> IccEstimate:
    """Estimate how strongly an outcome clusters, from grouped observations.

    Each inner sequence is one cluster -- one operator, one session, one site --
    holding that cluster's per-unit outcomes, typically a 0/1 defect indicator.

    Uses the ANOVA estimator with the standard unequal-cluster-size correction,
    so sessions of different lengths do not have to be trimmed to match.
    """
    if len(clusters) < 2:
        raise ValueError(f"need at least two clusters, got {len(clusters)}")
    for index, cluster in enumerate(clusters):
        if len(cluster) == 0:
            raise ValueError(f"empty cluster at index {index}")

    sizes = [len(cluster) for cluster in clusters]
    k = len(clusters)
    total = sum(sizes)
    grand_mean = sum(sum(cluster) for cluster in clusters) / total

    between = sum(
        size * (sum(cluster) / size - grand_mean) ** 2
        for size, cluster in zip(sizes, clusters)
    ) / (k - 1)

    within_df = total - k
    if within_df == 0:
        # One unit per cluster: there is no within-cluster variance to compare
        # against, so the design is already independent.
        return IccEstimate(0.0, 0.0, k, total, total / k)

    within = sum(
        (value - sum(cluster) / len(cluster)) ** 2
        for cluster in clusters
        for value in cluster
    ) / within_df

    # Effective cluster size for unequal sizes.
    n0 = (total - sum(size * size for size in sizes) / total) / (k - 1)

    denominator = between + (n0 - 1.0) * within
    raw = 0.0 if denominator == 0.0 else (between - within) / denominator
    return IccEstimate(
        value=max(0.0, min(1.0, raw)),
        raw=raw,
        clusters=k,
        units=total,
        mean_cluster_size=total / k,
    )


def design_effect(*, mean_cluster_size: float, icc: float) -> float:
    """How many clustered observations buy one independent observation."""
    if mean_cluster_size < 1.0:
        raise ValueError(f"mean cluster size below one: {mean_cluster_size}")
    if not 0.0 <= icc <= 1.0:
        raise ValueError(f"icc outside [0, 1]: {icc}")
    return 1.0 + (mean_cluster_size - 1.0) * icc


def effective_sample_size(*, trials: int, deff: float) -> float:
    """The independent-sample size a clustered sample is worth."""
    if deff < 1.0:
        raise ValueError(f"design effect below one: {deff}")
    return trials / deff


def wilson_clustered(
    successes: int, trials: int, deff: float, z: float = Z95
) -> tuple[float, float]:
    """A Wilson interval widened for clustering.

    Implemented by shrinking the sample to its effective size rather than by
    scaling the half width, so the interval stays inside [0, 1] and keeps
    Wilson's behaviour at zero and at full counts -- the ends of the range where
    an audit most needs a usable bound.
    """
    if deff < 1.0:
        raise ValueError(f"design effect below one: {deff}")
    if trials == 0:
        return (0.0, 1.0)
    if deff == 1.0:
        return wilson(successes, trials, z)

    effective_trials = trials / deff
    effective_successes = successes / deff
    n = effective_trials
    p = effective_successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    halfwidth = (z / denominator) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (max(0.0, center - halfwidth), min(1.0, center + halfwidth))


@dataclass(frozen=True)
class AuditPlan:
    """How much human review a stated bound costs, with and without clustering."""

    units: int
    clusters: int
    independent_units: int
    design_effect: float
    prevalence: float
    half_width: float

    @property
    def extra_units(self) -> int:
        """Clips the clustering costs over an independent plan."""
        return self.units - self.independent_units


def audit_plan(
    *, prevalence: float, half_width: float, icc: float, cluster_size: float
) -> AuditPlan:
    """How many clips a person must review to bound the defect rate.

    ``prevalence`` is the defect rate being planned for; use the highest rate
    still considered acceptable, since the requirement peaks at one half and a
    plan built on an optimistic rate under-samples.
    """
    if not 0.0 <= prevalence <= 1.0:
        raise ValueError(f"prevalence outside [0, 1]: {prevalence}")
    if half_width <= 0.0 or half_width >= 1.0:
        raise ValueError(f"half width outside (0, 1): {half_width}")

    independent = math.ceil(
        Z95 * Z95 * prevalence * (1.0 - prevalence) / (half_width * half_width)
    )
    deff = design_effect(mean_cluster_size=cluster_size, icc=icc)
    units = math.ceil(independent * deff)
    return AuditPlan(
        units=units,
        clusters=math.ceil(units / cluster_size),
        independent_units=independent,
        design_effect=deff,
        prevalence=prevalence,
        half_width=half_width,
    )
