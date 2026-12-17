"""Phase 1's gate, run over every registered defect type.

The gate is that the oracle recovers 100% of planted defects, finds no
unaccounted change, and that the injector honours the rate it was asked for.
This sweeps seeds and rates rather than checking one draw, because a generator
can be correct on the seed it was developed against and wrong elsewhere.
"""

import pytest

from hvdq.defects import REGISTRY, get_defect
from hvdq.oracle import verify
from hvdq.schema import Episode, Step, corpus_fingerprint

SEEDS = range(12)
RATES = (0.1, 0.25, 0.5, 0.75, 1.0)


def corpus(size: int = 24, steps: int = 7) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"{1 + i % 4}_{i}",
            activity_id=1 + i % 4,
            has_recorded_error=bool(i % 3),
            steps=tuple(
                Step(
                    step_id=s,
                    description=f"step {s}",
                    # Distinct timings per episode: a corpus of identical
                    # annotations cannot carry a duplication defect.
                    start=float(i * 2 + s * 12),
                    end=float(i * 2 + s * 12 + 7),
                )
                for s in range(steps)
            ),
            person_id=f"p{i % 5}",
            environment_id=f"e{i % 3}",
        )
        for i in range(size)
    )


def test_the_registry_is_not_empty():
    assert REGISTRY, "no defect types registered"


def test_every_registered_name_resolves_to_a_generator_of_that_name():
    for name in REGISTRY:
        assert get_defect(name).name == name


def test_an_unknown_defect_name_is_refused_by_name():
    with pytest.raises(KeyError, match="no_such_defect"):
        get_defect("no_such_defect")


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("rate", RATES)
def test_injection_is_clean_across_seeds(name: str, rate: float):
    clean = corpus()
    before = corpus_fingerprint(clean)
    defect = get_defect(name)

    if rate > defect.max_rate:
        pytest.skip(f"{name} caps its rate at {defect.max_rate}")

    for seed in SEEDS:
        dirty, truth = defect.plant(clean, rate=rate, seed=seed)
        report = verify(clean, dirty, truth)

        assert report.is_clean_injection, (
            f"{name} seed={seed} rate={rate}: "
            f"missing={report.missing} unexpected={report.unexpected}"
        )
        assert report.recovered == len(truth.planted)
        assert truth.rate_is_honoured(), (
            f"{name} seed={seed} rate={rate}: asked {rate}, "
            f"got {truth.observed_rate}"
        )
        assert truth.corpus_fingerprint == before

    assert corpus_fingerprint(clean) == before, f"{name} mutated the clean corpus"
