"""The defect taxonomy.

Every defect type is registered here by its stable name. The Phase 1 gate
sweeps the registry, so a generator added without being registered is a
generator nobody verifies, and a generator that fails the contract fails the
build rather than quietly skewing a grader score.
"""

from __future__ import annotations

from hvdq.defects.base import Defect
from hvdq.defects.boundary_shift import StepBoundaryShift

REGISTRY: dict[str, type[Defect]] = {
    StepBoundaryShift.name: StepBoundaryShift,
}


def get_defect(name: str) -> Defect:
    """Build the registered generator called ``name``."""
    try:
        factory = REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY)) or "(none registered)"
        raise KeyError(f"{name}: no such defect type. Registered: {known}") from None
    return factory()


__all__ = ["Defect", "REGISTRY", "get_defect", "StepBoundaryShift"]
