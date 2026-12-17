"""Score a grader against labels the dataset already carries.

Phase 2 scores a grader by differencing against the same episodes uncorrupted.
Real errors admit no such comparison: there is no version of the recording in
which the participant did not make the mistake. The honest statistic is then
the flag rate among labelled episodes against the rate among unlabelled ones,
tested exactly.

Direction matters. A grader that fires significantly more often on the *clean*
episodes has found something, but not the thing it was asked for, so
``discriminates`` requires the difference to point the right way as well as to
be significant.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hvdq.graders.base import Grader
from hvdq.metrics import Scores, fisher_exact, precision_recall, wilson
from hvdq.schema import Episode

Label = Callable[[Episode], bool]

#: Significance threshold for the exact test. Fixed here so no result is
#: reported against a threshold chosen after seeing it.
ALPHA = 0.05


@dataclass(frozen=True)
class LabelResult:
    """One grader against one label that came with the data."""

    grader: str
    label: str
    flagged_positive: int
    positives: int
    flagged_negative: int
    negatives: int
    fisher_p: float
    scores: Scores
    rate_positive_ci: tuple[float, float]
    rate_negative_ci: tuple[float, float]

    @property
    def rate_positive(self) -> float | None:
        """Flag rate among labelled episodes, or None if there are none."""
        if self.positives == 0:
            return None
        return self.flagged_positive / self.positives

    @property
    def rate_negative(self) -> float | None:
        if self.negatives == 0:
            return None
        return self.flagged_negative / self.negatives

    @property
    def discriminates(self) -> bool:
        """Significantly more likely to fire on a labelled episode."""
        if self.rate_positive is None or self.rate_negative is None:
            return False
        if self.rate_positive <= self.rate_negative:
            return False
        return self.fisher_p < ALPHA

    def to_json(self) -> dict[str, object]:
        return {
            "grader": self.grader,
            "label": self.label,
            "flagged_positive": self.flagged_positive,
            "positives": self.positives,
            "flagged_negative": self.flagged_negative,
            "negatives": self.negatives,
            "rate_positive": self.rate_positive,
            "rate_negative": self.rate_negative,
            "rate_positive_ci": list(self.rate_positive_ci),
            "rate_negative_ci": list(self.rate_negative_ci),
            "fisher_p": self.fisher_p,
            "precision": self.scores.precision,
            "recall": self.scores.recall,
            "discriminates": self.discriminates,
        }


def score_against_labels(
    grader: Grader,
    episodes: Sequence[Episode],
    *,
    label: Label,
    label_name: str = "label",
) -> LabelResult:
    """Run a grader on a corpus and test it against a label it carries."""
    if not episodes:
        raise ValueError("empty corpus: nothing to score")

    corpus = tuple(episodes)
    flagged = grader.flag(corpus)
    unknown = flagged - {e.recording_id for e in corpus}
    if unknown:
        raise ValueError(f"{grader.name} flagged recordings not in the corpus: {unknown}")

    positive_ids = {e.recording_id for e in corpus if label(e)}
    negative_ids = {e.recording_id for e in corpus} - positive_ids

    flagged_positive = len(flagged & positive_ids)
    flagged_negative = len(flagged & negative_ids)

    return LabelResult(
        grader=grader.name,
        label=label_name,
        flagged_positive=flagged_positive,
        positives=len(positive_ids),
        flagged_negative=flagged_negative,
        negatives=len(negative_ids),
        fisher_p=fisher_exact(
            flagged_positive, len(positive_ids), flagged_negative, len(negative_ids)
        ),
        scores=precision_recall(
            true_positives=flagged_positive,
            false_positives=flagged_negative,
            false_negatives=len(positive_ids) - flagged_positive,
        ),
        rate_positive_ci=wilson(flagged_positive, len(positive_ids)),
        rate_negative_ci=wilson(flagged_negative, len(negative_ids)),
    )
