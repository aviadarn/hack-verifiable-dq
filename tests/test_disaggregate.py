"""Grader behaviour broken out by operator, site and task.

A quality bar that passes on average can still reject one operator's work
almost entirely. Pooled precision cannot show that, because the group that
suffers is a minority of the corpus and its failures average away.

Comparing the worst group against the rest across eight groups is a multiple
comparison, so the module reports every group and marks which survive a
Bonferroni correction rather than quoting the worst p as if one test had been
run.
"""

import pytest

from hvdq.disaggregate import by_subgroup, worst_group
from hvdq.graders.base import Grader
from hvdq.schema import Episode, Step


class FlagsBySite(Grader):
    """Fires on every episode from the named sites and no others."""

    name = "flags_by_site"

    def __init__(self, sites: set[str]) -> None:
        self.sites = sites

    def flag(self, episodes):
        return {e.recording_id for e in episodes if e.environment_id in self.sites}


class FlagsEveryOther(Grader):
    name = "flags_every_other"

    def flag(self, episodes):
        return {e.recording_id for i, e in enumerate(episodes) if i % 2 == 0}


def corpus(sites: int = 4, per_site: int = 20) -> tuple[Episode, ...]:
    return tuple(
        Episode(
            recording_id=f"{site}_{i}",
            activity_id=1,
            has_recorded_error=False,
            steps=(Step(0, "a", 0.0, 10.0),),
            person_id=f"p{site}",
            environment_id=f"e{site}",
        )
        for site in range(sites)
        for i in range(per_site)
    )


def test_rates_are_reported_for_every_group():
    rates = by_subgroup(FlagsBySite({"e1"}), corpus(), key="environment_id")
    assert set(rates) == {"e0", "e1", "e2", "e3"}
    assert rates["e1"].rate == pytest.approx(1.0)
    assert rates["e0"].rate == pytest.approx(0.0)
    assert all(r.total == 20 for r in rates.values())


def test_each_group_rate_carries_an_interval():
    rates = by_subgroup(FlagsBySite({"e1"}), corpus(), key="environment_id")
    for rate in rates.values():
        low, high = rate.ci
        assert 0.0 <= low <= high <= 1.0


def test_a_uniform_grader_shows_no_group_apart_from_the_rest():
    result = worst_group(by_subgroup(FlagsEveryOther(), corpus(), key="environment_id"))
    assert result.spread == pytest.approx(0.0)
    assert not result.survives_correction


def test_a_grader_that_targets_one_site_is_caught():
    rates = by_subgroup(FlagsBySite({"e1"}), corpus(), key="environment_id")
    result = worst_group(rates)
    assert result.label == "e1"
    assert result.rate == pytest.approx(1.0)
    assert result.rest_rate == pytest.approx(0.0)
    assert result.spread == pytest.approx(1.0)
    assert result.fisher_p < 1e-6
    assert result.survives_correction


def test_the_correction_divides_by_the_number_of_groups_tested():
    # Eight groups means each group's p is judged against 0.05 / 8.
    rates = by_subgroup(FlagsBySite({"e1"}), corpus(sites=8, per_site=10), key="environment_id")
    result = worst_group(rates)
    assert result.groups == 8
    assert result.alpha == pytest.approx(0.05 / 8)


def test_a_borderline_gap_does_not_survive_correction():
    # One site of four flagged at 0.6 against 0.4 elsewhere, n=20 per site.
    # Significant on its own, not after correcting for four tests.
    episodes = corpus(sites=4, per_site=20)
    targeted = {e.recording_id for e in episodes if e.environment_id == "e1"}

    class Borderline(Grader):
        name = "borderline"

        def flag(self, inner):
            out = set()
            for index, episode in enumerate(inner):
                threshold = 12 if episode.recording_id in targeted else 8
                if index % 20 < threshold:
                    out.add(episode.recording_id)
            return out

    result = worst_group(by_subgroup(Borderline(), episodes, key="environment_id"))
    assert result.spread > 0.0
    assert not result.survives_correction


def test_worst_group_refuses_fewer_than_two_groups():
    with pytest.raises(ValueError, match="at least two groups"):
        worst_group(by_subgroup(FlagsEveryOther(), corpus(sites=1), key="environment_id"))


def test_an_episode_without_the_grouping_label_is_refused():
    episodes = (
        Episode("1_1", 1, False, (Step(0, "a", 0.0, 1.0),), person_id=None),
    )
    with pytest.raises(ValueError, match="person_id"):
        by_subgroup(FlagsEveryOther(), episodes, key="person_id")
