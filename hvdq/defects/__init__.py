"""The defect taxonomy.

Every defect type is registered here by its stable name. The Phase 1 gate
sweeps the registry, so a generator added without being registered is a
generator nobody verifies, and a generator that fails the contract fails the
build rather than quietly skewing a grader score.
"""

from __future__ import annotations

from hvdq.defects.annotator_drift import AnnotatorDrift
from hvdq.defects.base import Defect
from hvdq.defects.boundary_shift import StepBoundaryShift
from hvdq.defects.near_duplicate import NearDuplicate
from hvdq.defects.time_offset import GlobalTimeOffset

REGISTRY: dict[str, type[Defect]] = {
    StepBoundaryShift.name: StepBoundaryShift,
    GlobalTimeOffset.name: GlobalTimeOffset,
    NearDuplicate.name: NearDuplicate,
    AnnotatorDrift.name: AnnotatorDrift,
}


def get_defect(name: str) -> Defect:
    """Build the registered generator called ``name``."""
    try:
        factory = REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY)) or "(none registered)"
        raise KeyError(f"{name}: no such defect type. Registered: {known}") from None
    return factory()


__all__ = [
    "Defect",
    "AnnotatorDrift",
    "GlobalTimeOffset",
    "NearDuplicate",
    "REGISTRY",
    "StepBoundaryShift",
    "get_defect",
]
