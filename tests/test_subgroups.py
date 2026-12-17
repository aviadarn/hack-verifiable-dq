"""Grouping episodes by operator and site, for clustering and subgroup work.

Both open pillars of the project run through this module: the clustering that
widens an audit bound, and the aggregate-passes-subgroup-fails check. Both read
the same grouped indicators, so they share one tested path.
"""

import os
from pathlib import Path

import pytest

from hvdq.schema import Episode, Step
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus
from hvdq.subgroups import group_outcomes, recorded_error, tagged_with

ROOT = Path(os.environ.get("HVDQ_CC4D_ROOT", DEFAULT_ROOT))
needs_release = pytest.mark.skipif(
    not (ROOT / "annotations/annotation_json/error_annotations.json").exists(),
    reason=f"CaptainCook4D release not found under {ROOT}",
)


def episode(recording_id: str, person: str, tags: tuple[str, ...] = ()) -> Episode:
    return Episode(
        recording_id=recording_id,
        activity_id=1,
        has_recorded_error=bool(tags),
        steps=(Step(0, "step", 0.0, 10.0, error_tags=tags),),
        person_id=person,
        environment_id="e1",
    )


def test_outcomes_group_under_the_named_key():
    episodes = (
        episode("1_1", "p1", ("Order Error",)),
        episode("1_2", "p1"),
        episode("1_3", "p2", ("Timing Error",)),
    )
    grouped = group_outcomes(episodes, key="person_id", outcome=recorded_error)
    assert grouped == {"p1": [1.0, 0.0], "p2": [1.0]}


def test_a_tag_indicator_fires_only_for_that_tag():
    episodes = (
        episode("1_1", "p1", ("Order Error",)),
        episode("1_2", "p1", ("Timing Error",)),
    )
    grouped = group_outcomes(
        episodes, key="person_id", outcome=tagged_with("Order Error")
    )
    assert grouped == {"p1": [1.0, 0.0]}


def test_an_episode_missing_the_grouping_label_is_refused():
    episodes = (
        Episode("1_1", 1, False, (Step(0, "s", 0.0, 1.0),), person_id=None),
    )
    with pytest.raises(ValueError, match="person_id"):
        group_outcomes(episodes, key="person_id", outcome=recorded_error)


def test_an_unknown_grouping_key_is_refused_by_name():
    with pytest.raises(ValueError, match="operator_id"):
        group_outcomes((episode("1_1", "p1"),), key="operator_id", outcome=recorded_error)


@needs_release
def test_the_release_groups_into_eight_operators_and_ten_sites():
    corpus = load_corpus(ROOT)
    by_person = group_outcomes(corpus, key="person_id", outcome=recorded_error)
    by_site = group_outcomes(corpus, key="environment_id", outcome=recorded_error)

    assert len(by_person) == 8
    assert len(by_site) == 10
    assert sum(len(v) for v in by_person.values()) == 384
    assert sum(len(v) for v in by_site.values()) == 384
    assert sum(sum(v) for v in by_person.values()) == 220
