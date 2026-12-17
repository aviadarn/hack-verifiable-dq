"""Audit sampling when defects cluster within an operator or a session.

The published acceptance-sampling work for annotation audits assumes
independent draws. Capture defects are not independent: a miscalibrated rig or
a confused annotator spoils a whole session. Treating a clustered sample as
independent reports a bound far tighter than the data supports, which is the
failure mode this module exists to prevent.
"""

import pytest

from hvdq.metrics import wilson
from hvdq.sampling import (
    audit_plan,
    bootstrap_icc,
    design_effect,
    effective_sample_size,
    intraclass_correlation,
    wilson_clustered,
)


def test_perfectly_clustered_defects_give_an_icc_near_one():
    # Every session is either wholly clean or wholly spoiled: knowing one clip
    # tells you the rest of its session exactly.
    clusters = [[1.0] * 8, [0.0] * 8, [1.0] * 8, [0.0] * 8, [1.0] * 8, [0.0] * 8]
    assert intraclass_correlation(clusters).value == pytest.approx(1.0, abs=1e-6)


def test_evenly_spread_defects_give_an_icc_near_zero():
    # The same overall defect rate, but spread identically across sessions, so
    # a session label carries no information.
    clusters = [[1.0, 0.0, 1.0, 0.0] for _ in range(6)]
    assert intraclass_correlation(clusters).value == pytest.approx(0.0, abs=1e-6)


def test_a_negative_raw_estimate_is_clamped_but_still_reported():
    # Less variance between clusters than within one. Meaningful, but it cannot
    # shrink a sample-size requirement below the independent case.
    clusters = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    estimate = intraclass_correlation(clusters)
    assert estimate.value == 0.0
    assert estimate.raw <= 0.0


def test_one_cluster_cannot_support_an_estimate():
    with pytest.raises(ValueError, match="at least two clusters"):
        intraclass_correlation([[1.0, 0.0, 1.0]])


def test_an_empty_cluster_is_refused():
    with pytest.raises(ValueError, match="empty cluster"):
        intraclass_correlation([[1.0, 0.0], []])


def test_the_estimate_reports_what_it_was_computed_from():
    clusters = [[1.0] * 5, [0.0] * 5, [1.0] * 10]
    estimate = intraclass_correlation(clusters)
    assert estimate.clusters == 3
    assert estimate.units == 20
    assert estimate.mean_cluster_size == pytest.approx(20 / 3)


def test_the_design_effect_is_one_when_nothing_clusters():
    assert design_effect(mean_cluster_size=10.0, icc=0.0) == pytest.approx(1.0)


def test_the_design_effect_is_one_for_singleton_clusters():
    # One unit per cluster is an independent sample however high the ICC.
    assert design_effect(mean_cluster_size=1.0, icc=0.9) == pytest.approx(1.0)


def test_the_design_effect_follows_one_plus_m_minus_one_rho():
    assert design_effect(mean_cluster_size=10.0, icc=0.1) == pytest.approx(1.9)
    assert design_effect(mean_cluster_size=4.0, icc=0.25) == pytest.approx(1.75)


def test_effective_sample_size_divides_by_the_design_effect():
    assert effective_sample_size(trials=200, deff=4.0) == pytest.approx(50.0)
    assert effective_sample_size(trials=200, deff=1.0) == pytest.approx(200.0)


def test_a_clustered_interval_with_no_clustering_equals_the_plain_one():
    assert wilson_clustered(20, 100, deff=1.0) == pytest.approx(wilson(20, 100))


def test_clustering_widens_the_interval():
    plain = wilson_clustered(20, 100, deff=1.0)
    clustered = wilson_clustered(20, 100, deff=4.0)
    assert (clustered[1] - clustered[0]) > (plain[1] - plain[0])
    assert clustered[0] < plain[0]
    assert clustered[1] > plain[1]


def test_a_design_effect_below_one_is_refused():
    with pytest.raises(ValueError, match="design effect"):
        wilson_clustered(20, 100, deff=0.5)


def test_the_independent_audit_size_matches_the_textbook_formula():
    # p = 0.10, half width 0.05, 95%: z^2 p (1-p) / h^2 = 138.3 -> 139.
    plan = audit_plan(prevalence=0.10, half_width=0.05, icc=0.0, cluster_size=1.0)
    assert plan.independent_units == 139
    assert plan.units == 139
    assert plan.design_effect == pytest.approx(1.0)


def test_clustering_multiplies_the_audit_size_by_the_design_effect():
    plan = audit_plan(prevalence=0.10, half_width=0.05, icc=0.1, cluster_size=11.0)
    assert plan.design_effect == pytest.approx(2.0)
    assert plan.independent_units == 139
    assert plan.units == 278
    assert plan.clusters == 26  # ceil(278 / 11)


def test_the_plan_reports_how_much_clustering_costs():
    plan = audit_plan(prevalence=0.10, half_width=0.05, icc=0.1, cluster_size=11.0)
    assert plan.extra_units == 139


def test_an_audit_plan_rejects_an_impossible_half_width():
    with pytest.raises(ValueError, match="half width"):
        audit_plan(prevalence=0.1, half_width=0.0, icc=0.0, cluster_size=1.0)


def test_the_bootstrap_is_reproducible_from_a_seed():
    clusters = [[1.0] * 6, [0.0] * 6, [1.0, 0.0] * 3, [0.0] * 6, [1.0] * 6]
    first = bootstrap_icc(clusters, seed=1, draws=200)
    second = bootstrap_icc(clusters, seed=1, draws=200)
    assert first == second


def test_a_different_seed_moves_the_bootstrap_interval():
    clusters = [[1.0] * 6, [0.0] * 6, [1.0, 0.0] * 3, [0.0] * 6, [1.0] * 6]
    first = bootstrap_icc(clusters, seed=1, draws=200)
    second = bootstrap_icc(clusters, seed=2, draws=200)
    assert (first.low, first.high) != (second.low, second.high)


def test_the_bootstrap_brackets_the_point_estimate():
    clusters = [[1.0] * 8, [0.0] * 8, [1.0] * 8, [0.0] * 8, [1.0] * 8, [0.0] * 8]
    interval = bootstrap_icc(clusters, seed=3, draws=300)
    assert interval.low <= interval.value <= interval.high


def test_evenly_spread_defects_give_an_interval_that_includes_zero():
    clusters = [[1.0, 0.0, 1.0, 0.0] for _ in range(8)]
    interval = bootstrap_icc(clusters, seed=4, draws=300)
    assert interval.low == pytest.approx(0.0, abs=1e-9)


def test_eight_clusters_give_a_wider_interval_than_eighty():
    # The honest reason this exists: an ICC from 8 operators is not a number
    # you can act on without seeing how wide it is.
    # Clusters with distinct but overlapping rates, so the ICC sits strictly
    # between 0 and 1 and the interval has room to narrow. Perfectly separated
    # clusters would pin it at exactly 1.0 at every cluster count.
    pattern = [
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 0.0],
    ]
    few = bootstrap_icc(pattern * 2, seed=5, draws=400)
    many = bootstrap_icc(pattern * 20, seed=5, draws=400)
    assert 0.0 < few.value < 1.0
    assert (few.high - few.low) > (many.high - many.low)


def test_the_bootstrap_needs_at_least_two_clusters():
    with pytest.raises(ValueError, match="at least two clusters"):
        bootstrap_icc([[1.0, 0.0]], seed=1, draws=10)


def test_the_bootstrap_refuses_a_nonpositive_draw_count():
    with pytest.raises(ValueError, match="draws"):
        bootstrap_icc([[1.0], [0.0]], seed=1, draws=0)
