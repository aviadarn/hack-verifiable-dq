"""Score a grader against a planted-defect corpus and its pristine source.

Precision alone is not interpretable on a corpus whose clean version already
violates the properties a grader checks. On CaptainCook4D, 235 of 384 pristine
recordings hold overlapping adjacent steps, so an overlap check scored only
against injected data is credited with precision it does not have.

score_grader therefore takes the clean corpus as well, runs the grader on it,
and reports that false-positive rate beside the precision. It cannot be called
without the clean corpus, which is the point.
"""

from __future__ import annotations

from dataclasses import dataclass

from hvdq.graders.base import Grader
from hvdq.metrics import Scores, precision_recall, wilson
from hvdq.schema import Episode, Truth, corpus_fingerprint


@dataclass(frozen=True)
class GraderResult:
    """One grader against one defect type at one rate and one seed."""

    grader: str
    defect_type: str
    requested_rate: float
    seed: int
    scores: Scores
    clean_flagged: int
    clean_total: int
    clean_flagged_among_affected: int
    affected: int
    precision_ci: tuple[float, float]
    recall_ci: tuple[float, float]
    clean_rate_ci: tuple[float, float]
    baseline_recall_ci: tuple[float, float]

    @property
    def clean_rate(self) -> float:
        """Share of pristine episodes this grader wrongly flags."""
        if self.clean_total == 0:
            return 0.0
        return self.clean_flagged / self.clean_total

    @property
    def baseline_recall(self) -> float:
        """How often the grader fired on the affected episodes before corruption.

        This is the control for recall, and it has to share recall's
        denominator. The corpus-wide clean rate does not: recall is
        conditioned on the affected episodes, so comparing it against a rate
        computed over every episode compares two different questions and can
        credit a grader that flags a fixed subset regardless of the data.
        """
        if self.affected == 0:
            return 0.0
        return self.clean_flagged_among_affected / self.affected

    @property
    def beats_its_own_baseline(self) -> bool:
        """Whether corrupting an episode made this grader more likely to flag it.

        A grader that flags the same recordings either way carries no
        information about the defect, however good its precision looks. Judged
        on the intervals rather than the point estimates, so a gap inside the
        noise does not count.
        """
        if self.scores.recall is None or self.affected == 0:
            return False
        return self.recall_ci[0] > self.baseline_recall_ci[1]

    def to_json(self) -> dict[str, object]:
        return {
            "grader": self.grader,
            "defect_type": self.defect_type,
            "requested_rate": self.requested_rate,
            "seed": self.seed,
            "affected": self.affected,
            "true_positives": self.scores.true_positives,
            "false_positives": self.scores.false_positives,
            "false_negatives": self.scores.false_negatives,
            "precision": self.scores.precision,
            "recall": self.scores.recall,
            "f1": self.scores.f1,
            "precision_ci": list(self.precision_ci),
            "recall_ci": list(self.recall_ci),
            "clean_flagged": self.clean_flagged,
            "clean_total": self.clean_total,
            "clean_rate": self.clean_rate,
            "clean_rate_ci": list(self.clean_rate_ci),
            "clean_flagged_among_affected": self.clean_flagged_among_affected,
            "baseline_recall": self.baseline_recall,
            "baseline_recall_ci": list(self.baseline_recall_ci),
            "beats_its_own_baseline": self.beats_its_own_baseline,
        }


def score_grader(
    grader: Grader,
    clean: tuple[Episode, ...],
    dirty: tuple[Episode, ...],
    truth: Truth,
) -> GraderResult:
    """Run a grader on both corpora and score it against the truth file."""
    if corpus_fingerprint(clean) != truth.corpus_fingerprint:
        raise ValueError(
            "clean corpus fingerprint does not match the truth file; the scores "
            "would look reasonable and mean nothing"
        )
    if {e.recording_id for e in clean} != {e.recording_id for e in dirty}:
        raise ValueError("clean and corrupted corpora hold different recordings")

    affected = {defect.recording_id for defect in truth.planted}
    flagged = grader.flag(dirty)
    unknown = flagged - {e.recording_id for e in dirty}
    if unknown:
        raise ValueError(f"{grader.name} flagged recordings not in the corpus: {unknown}")

    true_positives = len(flagged & affected)
    false_positives = len(flagged - affected)
    false_negatives = len(affected - flagged)
    scores = precision_recall(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )

    clean_flags = grader.flag(clean)
    clean_flagged = len(clean_flags)
    clean_among_affected = len(clean_flags & affected)

    return GraderResult(
        grader=grader.name,
        defect_type=truth.defect_type,
        requested_rate=truth.requested_rate,
        seed=truth.seed,
        scores=scores,
        clean_flagged=clean_flagged,
        clean_total=len(clean),
        clean_flagged_among_affected=clean_among_affected,
        affected=len(affected),
        precision_ci=wilson(true_positives, true_positives + false_positives),
        recall_ci=wilson(true_positives, len(affected)),
        clean_rate_ci=wilson(clean_flagged, len(clean)),
        baseline_recall_ci=wilson(clean_among_affected, len(affected)),
    )
