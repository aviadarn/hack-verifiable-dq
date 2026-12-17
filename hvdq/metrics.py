"""Interval and rate arithmetic for the benchmark.

Every number this project reports is a proportion estimated from a finite
sample, so every number carries an interval. Wilson is used rather than the
normal approximation because the interesting cases sit at the ends of the
range: a grader that catches nothing, or catches everything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Two-sided 95% normal quantile.
Z95 = 1.959963984540054


def wilson(successes: int, trials: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns the whole unit interval for an empty sample, because an empty
    sample bounds nothing.
    """
    if successes < 0 or trials < 0:
        raise ValueError(f"negative counts: {successes} of {trials}")
    if successes > trials:
        raise ValueError(f"{successes} successes in only {trials} trials")
    if trials == 0:
        return (0.0, 1.0)

    n = float(trials)
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    halfwidth = (z / denominator) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (max(0.0, center - halfwidth), min(1.0, center + halfwidth))


@dataclass(frozen=True)
class Scores:
    """Detection scores for one grader against one defect type.

    precision and recall are None when their denominator is zero. A grader
    that never fires has undefined precision, not zero precision, and
    reporting zero would hide the difference.
    """

    precision: float | None
    recall: float | None
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def f1(self) -> float | None:
        if self.precision is None or self.recall is None:
            return None
        if self.precision + self.recall == 0.0:
            return 0.0
        return 2.0 * self.precision * self.recall / (self.precision + self.recall)


def precision_recall(
    *, true_positives: int, false_positives: int, false_negatives: int
) -> Scores:
    """Precision and recall from raw counts, with undefined cases kept undefined."""
    for name, value in (
        ("true_positives", true_positives),
        ("false_positives", false_positives),
        ("false_negatives", false_negatives),
    ):
        if value < 0:
            raise ValueError(f"{name} is negative: {value}")

    predicted = true_positives + false_positives
    actual = true_positives + false_negatives
    return Scores(
        precision=(true_positives / predicted) if predicted else None,
        recall=(true_positives / actual) if actual else None,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )
