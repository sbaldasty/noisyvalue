"""Framework tests: the lattice, the catalog, the evidence vocabulary, the solver.

Nothing here touches a dataset.  The Census products built on this are
exercised in test_nmf.py.
"""

import itertools
import math

import numpy as np
import pytest

from noisyvalue.dataset import (
    Axis,
    Binning,
    BlockStrategy,
    BoundedHistogram,
    BoundOnly,
    DiscreteGaussianFamily,
    DiscreteLaplaceFamily,
    ExactHistogram,
    ExactTotal,
    GeoLevel,
    GeographyUnavailable,
    Measurement,
    NoiseFamily,
    Partition,
    Product,
    Reconcile,
    Region,
    Source,
    Universe,
    ZeroRegion,
    marginal_coarsening,
    solve,
)
from noisyvalue.sample import sample_noisy_values
from noisyvalue.dataset.solve import build_values
from conftest import random_nodes
from noisyvalue.factors import Likelihood
from noisyvalue.laws import DiscreteGaussian


# ── partitions ───────────────────────────────────────────────────────────────

def test_partition_rejects_overlapping_groups():
    with pytest.raises(ValueError, match="appears in groups"):
        Partition(((0, 1), (1, 2)), 3)


def test_partition_rejects_atoms_outside_the_base_set():
    with pytest.raises(ValueError, match="outside range"):
        Partition(((0, 5),), 3)


def test_partition_distinguishes_a_cover_from_a_sub_selection():
    assert Partition(((0, 1), (2,)), 3).is_cover
    # "nursing homes only" names three of eight categories and pins nothing
    # about the rest; the distinction decides whether a total is known
    assert not Partition(((1,),), 3).is_cover


def test_partition_group_order_is_preserved_but_atom_order_is_not():
    p = Partition(((2, 1), (0,)), 3)
    assert p.groups == ((1, 2), (0,))


def test_refines_follows_the_coarsening_chain():
    fine = Partition.discrete(4)
    mid = Partition(((0, 1), (2, 3)), 4)
    coarse = Partition.trivial(4)
    assert fine.refines(mid) and mid.refines(coarse) and fine.refines(coarse)
    assert not mid.refines(fine)


def test_join_merges_positions_until_both_sides_agree():
    # query bins {0,1},{2},{3}; evidence bins {0},{1,2},{3}
    query = Partition(((0, 1), (2,), (3,)), 4)
    evidence = Partition(((0,), (1, 2), (3,)), 4)
    blocks = query.join(evidence)
    assert len(blocks) == 2
    first, second = blocks
    assert first.a_positions == (0, 1) and first.b_positions == (0, 1)
    assert first.exact
    assert second.a_positions == (2,) and second.b_positions == (2,)
    assert second.exact


def test_join_marks_a_partial_cover_as_inexact_but_contained():
    query = Partition(((0,),), 4)             # asks about one atom
    evidence = Partition(((0, 1), (2, 3)), 4)  # knows totals of pairs
    blocks = query.join(evidence)
    block = next(b for b in blocks if b.a_positions)
    assert not block.exact          # the pair total is not this cell's total
    assert block.contained          # but it does bound it


def test_join_against_a_marginalized_partition_collapses_to_one_block():
    query = Partition.discrete(5)
    blocks = query.join(Partition.trivial(5))
    assert len(blocks) == 1
    assert blocks[0].a_positions == (0, 1, 2, 3, 4)
    assert blocks[0].exact


def test_meet_is_the_coarsest_common_refinement():
    a = Partition(((0, 1, 2), (3, 4, 5)), 6)
    b = Partition(((0, 1), (2, 3), (4, 5)), 6)
    assert a.meet(b).groups == ((0, 1), (2,), (3,), (4, 5))


# ── catalog ──────────────────────────────────────────────────────────────────

def _axis():
    axis = Axis("size", ("s", "m", "l", "xl"))
    axis.declare("pairs", ((0, 1), (2, 3)), ("small", "large"))
    return axis


def test_axis_supplies_marginal_and_detailed_binnings_for_free():
    axis = _axis()
    assert set(axis.binnings) >= {"*", "detailed", "pairs"}
    assert axis.binning("*").labels == ("total",)
    assert axis.binning("detailed").labels == ("s", "m", "l", "xl")


def test_binning_rejects_labels_that_do_not_match_its_groups():
    with pytest.raises(ValueError, match="labels for"):
        Binning("bad", Partition(((0,), (1,)), 2), ("only one",))


def test_axis_rejects_a_binning_over_the_wrong_atom_set():
    with pytest.raises(ValueError, match="over 2 atoms"):
        _axis().add(Binning("x", Partition(((0,), (1,)), 2), ("a", "b")))


def test_axis_refines_reports_the_lattice_relation():
    axis = _axis()
    assert axis.refines("detailed", "pairs")
    assert not axis.refines("pairs", "detailed")


def test_measurement_parse_marginalizes_the_axes_a_name_omits():
    universe = Universe("u", (_axis(), Axis("colour", ("red", "blue"))))
    m = Measurement.parse("pairs", universe)
    assert m.specs == ("pairs", "*")
    assert m.shape == (2, 1)
    assert m.labels == (("small", "large"), ("total",))


def test_measurement_parse_rejects_a_binning_no_axis_declares():
    universe = Universe("u", (_axis(),))
    with pytest.raises(ValueError, match="no axis has binning"):
        Measurement.parse("weight", universe)


def test_detailed_resolves_every_axis():
    universe = Universe("u", (_axis(), Axis("colour", ("red", "blue"))))
    assert Measurement.parse("detailed", universe).cells == 8


# ── geography ────────────────────────────────────────────────────────────────

class _StubSource(Source):
    def __init__(self, levels):
        self._levels = tuple(levels)

    def levels(self):
        return self._levels


def _product(source, geographies):
    universe = Universe("u", (_axis(),))
    return Product("p", universe, [Measurement.parse("pairs", universe)],
                   geographies, source)


def test_a_level_the_source_carries_is_read_directly():
    p = _product(_StubSource(("County", "Block")),
                 (GeoLevel("county", native="County"),
                  GeoLevel("block", native="Block")))
    plan = p.plan("county")
    assert plan.read_level == "County" and not plan.aggregate


def test_an_incomparable_level_descends_to_the_atoms():
    p = _product(_StubSource(("Block",)),
                 (GeoLevel("block", native="Block"),
                  GeoLevel("group", derive_from="block", key=lambda g: g[:2])))
    plan = p.plan("group")
    assert plan.aggregate and plan.read_level == "Block"


def test_computable_in_principle_but_unavailable_here_is_reported():
    # the meet always exists mathematically; it is usable only when the
    # atoms are measured, and DHC-style releases stop partway down
    p = _product(_StubSource(("County",)),
                 (GeoLevel("county", native="County"),
                  GeoLevel("group", derive_from="block", key=lambda g: g[:2]),
                  GeoLevel("block", native="Block")))
    with pytest.raises(GeographyUnavailable, match="re-aggregated"):
        p.plan("group")
    with pytest.raises(GeographyUnavailable, match="not in this release"):
        p.plan("block")


# ── evidence ─────────────────────────────────────────────────────────────────

def _universe():
    hhgq = Axis("hhgq", ("house", "prison", "dorm", "ship"))
    hhgq.declare("pairs", ((0, 1), (2, 3)), ("a", "b"))
    age = Axis("age", ("young", "old"))
    return Universe("u", (hhgq, age))


def test_zero_region_pins_only_cells_wholly_inside_it():
    universe = _universe()
    zero = ZeroRegion(Region(({1}, {0})))          # prison, young
    detailed = Measurement.parse("detailed", universe)
    mask = zero.pinned(detailed.binnings)
    assert mask[1, 0] and mask.sum() == 1

    # a cell that merges prison with houses is not wholly inside the region
    merged = Measurement("m", universe, ("pairs", "detailed"))
    assert not zero.pinned(merged.binnings).any()


def test_upper_bounds_transfer_to_sub_slices_but_lower_bounds_do_not():
    universe = _universe()
    coarsening = marginal_coarsening(universe, {"hhgq": (0, 1, 2, 3)})
    bounds = BoundedHistogram(coarsening,
                              lo=np.array([[5], [7], [0], [0]]),
                              hi=np.array([[50], [70], [0], [0]]))

    whole = Measurement.parse("detailed", _universe())
    whole = Measurement("whole", universe, ("detailed", "*"))
    lo, hi = bounds.bounds(whole.binnings)
    assert list(hi[:, 0]) == [50, 70, 0, 0]
    assert list(lo[:, 0]) == [5, 7, 0, 0]      # the cell *is* the category

    sliced = Measurement("sliced", universe, ("detailed", "detailed"))
    lo, hi = bounds.bounds(sliced.binnings)
    assert list(hi[:, 0]) == [50, 70, 0, 0]    # a slice is still at most this
    assert np.isnan(lo).all()                  # but is not at least it


def test_a_bound_on_a_partial_cover_says_nothing_about_what_it_omits():
    universe = _universe()
    # a rule stated over prisons only, leaving the other three unaccounted
    coarsening = (Partition(((1,),), 4), Partition.trivial(2))
    bounds = BoundedHistogram(coarsening, hi=np.array([[9]]))
    marginal = Measurement("m", universe, ("*", "*"))
    lo, hi = bounds.bounds(marginal.binnings)
    assert np.isnan(hi).all()


def test_exact_histogram_splits_a_measurement_into_pinned_blocks():
    universe = _universe()
    coarsening = marginal_coarsening(universe, {"hhgq": (0, 0, 1, 1)})
    known = ExactHistogram(coarsening, np.array([[100], [20]]))
    detailed = Measurement.parse("detailed", universe)
    blocks = list(known.blocks(detailed.binnings, detailed.shape))
    assert len(blocks) == 2
    assert all(b.exact for b in blocks)
    assert sorted(b.total for b in blocks) == [20, 100]
    assert sorted(len(b.cells) for b in blocks) == [4, 4]


# ── the solver ───────────────────────────────────────────────────────────────

def _cells(universe, specs, values, evidence, **kwargs):
    m = Measurement("m", universe, specs)
    resolution = solve(m, values, 16.0, evidence, **kwargs)
    obs, roots = build_values(resolution, values, 16.0)
    from noisyvalue.core import NoisyInt
    return resolution, [NoisyInt(o, r) for o, r in zip(obs, roots)]


def _noise(value):
    nodes = random_nodes(value)
    return nodes[0] if nodes else None


def test_a_block_totalling_zero_empties_every_cell_in_it():
    universe = _universe()
    known = ExactHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 0, 1, 1)}),
        np.array([[0], [20]]))
    _, values = _cells(universe, ("detailed", "*"), [3, -1, 8, 9], [known])
    assert [int(v) for v in values[:2]] == [0, 0]
    assert all(_noise(v) is None for v in values[:2])


def test_one_free_cell_becomes_a_point_mass_at_the_block_total():
    universe = _universe()
    known = ExactHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 1, 2, 3)}),
        np.array([[40], [0], [0], [0]]))
    _, values = _cells(universe, ("detailed", "*"), [37, 1, 0, 2], [known])
    assert int(values[0]) == 40 and _noise(values[0]) is None


def test_two_free_cells_stay_anti_correlated_around_the_exact_total():
    from noisyvalue.sample import sample_noisy_values
    universe = _universe()
    known = ExactHistogram(
        marginal_coarsening(universe, {}), np.array([[100]]))
    _, values = _cells(universe, ("*", "detailed"), [30, 80], [known])
    a, b = sample_noisy_values(*values, n=300, rng=7)
    assert np.all(a.draws + b.draws == 100)
    assert len(np.unique(a.draws)) > 1
    # posterior centre is (obs_a - obs_b + total) / 2
    assert abs(a.mean() - 25) < 1.0


def _enumerated_means(obs, log_pmf, total, lo=0, hi=None):
    """Posterior means of integers in `[lo, hi]` with a known total."""
    hi = total if hi is None else hi
    points = np.array([p for p in itertools.product(range(lo, hi + 1), repeat=len(obs))
                       if sum(p) == total])
    weights = np.exp(log_pmf(points - np.array(obs)).sum(axis=1))
    return weights @ points / weights.sum()


@pytest.mark.parametrize("family, log_pmf", [
    (DiscreteGaussianFamily(), lambda k: -k ** 2 / 32),
    (DiscreteLaplaceFamily(),
     lambda k: -np.abs(k) / DiscreteLaplaceFamily().scale_from_variance(16.0)),
])
@pytest.mark.parametrize("obs, total", [([4, 5, 6], 12), ([9, -3, 1], 4), ([4, 9], 10)])
def test_free_cells_have_the_exact_posterior_given_their_total(family, log_pmf, obs, total):
    universe = _universe()
    covered = len(obs)
    known = ExactHistogram(
        marginal_coarsening(
            universe, {"hhgq": tuple(0 if i < covered else 1 for i in range(4))}),
        np.array([[total], [0]]))
    values = [*obs, *[0] * (4 - covered)]
    m = Measurement("m", universe, ("detailed", "*"))
    resolution = solve(m, values, 16.0, [known], family=family)
    assert not resolution.notes
    draws = np.array([s.draws for s in sample_noisy_values(
        *(resolution.prebuilt[i] for i in range(covered)), n=40_000, rng=2)])
    assert np.all(draws.sum(axis=0) == total)
    assert draws.mean(axis=1) == pytest.approx(
        _enumerated_means(obs, log_pmf, total), abs=0.06)


@pytest.mark.parametrize("specs", [((0, 0, 1, 1)), ((0, 0, 0, 1))])
def test_bounds_on_single_cells_still_hold_under_an_exact_total(specs):
    universe = _universe()
    size = specs.count(0)
    known = ExactHistogram(
        marginal_coarsening(universe, {"hhgq": specs}), np.array([[12], [0]]))
    bounds = BoundedHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 1, 2, 3)}),
        hi=np.array([[5], [99], [99], [99]]))
    _, values = _cells(universe, ("detailed", "*"), [9, 5, 4, 0], [known, bounds])
    draws = np.array([s.draws for s in sample_noisy_values(*values[:size], n=2000, rng=2)])
    assert np.all(draws.sum(axis=0) == 12)
    assert draws[0].max() == 5 and draws.min() >= 0


def test_a_cell_whose_bounds_meet_is_taken_off_the_block_total():
    universe = _universe()
    known = ExactHistogram(marginal_coarsening(universe, {}), np.array([[12]]))
    bounds = BoundedHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 1, 2, 3)}),
        lo=np.array([[0], [2], [0], [0]]), hi=np.array([[99], [2], [0], [0]]))
    resolution, values = _cells(
        universe, ("detailed", "*"), [9, 5, 4, 7], [known, bounds])
    assert [int(v) for v in values] == [10, 2, 0, 0]
    assert all(_noise(v) is None for v in values) and not resolution.notes


def test_an_impossible_total_is_reported_not_imposed():
    universe = _universe()
    known = ExactHistogram(marginal_coarsening(universe, {}), np.array([[12]]))
    bounds = BoundedHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 1, 2, 3)}), hi=np.full((4, 1), 2))
    resolution, values = _cells(
        universe, ("detailed", "*"), [1, 1, 1, 1], [known, bounds])
    (note,) = resolution.notes
    assert note["kind"].startswith("exact total") and note["cells"] == 4
    assert not resolution.prebuilt


def test_exact_total_declines_to_overrule_clear_measurements():
    # One cell of 40 people among 60 cells, every one measured to within 4
    obs = np.zeros(60, dtype=int)
    obs[0] = 40
    args = DiscreteGaussianFamily(), obs, 16.0, 40, np.zeros(60), np.full(60, np.inf), True
    assert ExactTotal().build(*args) is None

    # Imposing the total anyway drags the one large cell far below 40
    cells = ExactTotal(max_pull=math.inf).build(*args)
    draws = np.array([s.draws for s in sample_noisy_values(*cells.values(), n=500, rng=1)])
    assert np.all(draws.sum(axis=0) == 40)
    assert draws[0].mean() < 40 - 2 * 4

    # With as many cells but room for them all, the total is imposed
    args = DiscreteGaussianFamily(), obs + 40, 16.0, 60 * 41, *args[4:]
    assert len(ExactTotal().build(*args)) == 60


def test_the_total_can_be_kept_only_as_a_bound_and_says_so():
    universe = _universe()
    known = ExactHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 0, 0, 1)}),
        np.array([[12], [5]]))
    resolution, values = _cells(
        universe, ("detailed", "*"), [4, 5, 6, 5], [known], strategy=BoundOnly())
    (weakened,) = [n for n in resolution.notes if n["kind"].startswith("exact total")]
    assert weakened["cells"] == 3 and "bound only" in weakened["detail"]
    draws = sample_noisy_values(values[0], n=500, rng=2)[0].draws
    assert draws.max() <= 12 and draws.min() >= 0


class _EqualSplit(BlockStrategy):
    """A construction from outside the framework."""

    name = "equal split"

    def build(self, family, obs, variance, total, lo, hi, nonnegative):
        from noisyvalue.dataset.solve import exact_count
        share = total // len(obs)
        return {i: exact_count(share) for i in range(len(obs))}


def test_the_large_block_construction_is_pluggable():
    universe = _universe()
    known = ExactHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 0, 0, 1)}),
        np.array([[12], [5]]))
    resolution, values = _cells(universe, ("detailed", "*"), [4, 5, 6, 5],
                                [known], strategy=_EqualSplit())
    assert [int(v) for v in values[:3]] == [4, 4, 4]
    assert not [n for n in resolution.notes if n["kind"].startswith("exact total")]


def test_structural_zeros_are_taken_off_a_block_total_before_the_ladder():
    universe = _universe()
    zero = ZeroRegion(Region(({1}, None)), source="rule")   # no prisons here
    known = ExactHistogram(
        marginal_coarsening(universe, {"hhgq": (0, 0, 0, 1)}),
        np.array([[70], [0]]), source="known")
    # the block spans house, prison and dorm, but the rule empties prison, so
    # what is left is a two-cell block and gets the closed form, not a bound
    from noisyvalue.sample import sample_noisy_values
    _, values = _cells(universe, ("detailed", "*"), [30, 2, 45, 1],
                       [zero, known])
    assert int(values[1]) == 0
    a, b = sample_noisy_values(values[0], values[2], n=200, rng=3)
    assert np.all(a.draws + b.draws == 70)
    assert len(np.unique(a.draws)) > 1
    assert abs(a.mean() - 27.5) < 1.0


def test_nonnegativity_is_the_default_and_can_be_declined():
    universe = _universe()
    _, values = _cells(universe, ("*", "*"), [-40], [])
    assert sample_noisy_values(values[0], n=200, rng=1)[0].draws.min() >= 0
    _, values = _cells(universe, ("*", "*"), [-40], [], nonnegative=False)
    assert sample_noisy_values(values[0], n=200, rng=1)[0].draws.min() < 0


def test_a_bound_outside_the_sampled_support_is_dropped_as_inert():
    universe = _universe()
    huge = BoundedHistogram(marginal_coarsening(universe, {}),
                            hi=np.array([[10 ** 9]]))
    _, values = _cells(universe, ("*", "*"), [500], [huge])
    # 0 and 10**9 are both hundreds of sd away, so neither can bind
    (factor,) = _noise(values[0]).group.factors
    assert type(factor) is Likelihood and factor.law is DiscreteGaussian

    tight = BoundedHistogram(marginal_coarsening(universe, {}),
                             hi=np.array([[505]]))
    _, values = _cells(universe, ("*", "*"), [500], [tight])
    node = _noise(values[0])
    assert node.group.range(node.name) == (-np.inf, 505)
    assert sample_noisy_values(values[0], n=400, rng=1)[0].draws.max() <= 505


def test_dropping_an_inert_bound_leaves_the_posterior_unchanged():
    universe = _universe()
    family = DiscreteGaussianFamily()
    plain = family.cell(500, 16.0)
    bounded = family.cell(500, 16.0, lo=0, hi=10 ** 9)
    assert np.array_equal(sample_noisy_values(plain, n=500, rng=4)[0].draws,
                          sample_noisy_values(bounded, n=500, rng=4)[0].draws)


# ── the discrete Laplace family ──────────────────────────────────────────────

def test_laplace_scale_and_variance_conversions_are_inverse():
    family = DiscreteLaplaceFamily()
    for scale in (1.0, 30.0, 300.0):
        variance = family.variance_from_scale(scale)
        assert family.scale_from_variance(variance) == pytest.approx(scale)


def test_laplace_cell_posterior_is_centred_at_the_observation():
    family = DiscreteLaplaceFamily()
    variance = family.variance_from_scale(30.0)   # Wikimedia's historical scale
    draws = sample_noisy_values(family.cell(1000, variance), n=8000, rng=1)[0].draws

    assert draws.dtype == int
    assert draws.mean() == pytest.approx(1000.0, abs=2.0)
    assert draws.var() == pytest.approx(variance, rel=0.1)


def test_laplace_cell_respects_a_nonnegativity_bound():
    family = DiscreteLaplaceFamily()
    variance = family.variance_from_scale(30.0)
    draws = sample_noisy_values(family.cell(40, variance, lo=0), n=4000, rng=3)[0].draws

    assert draws.min() >= 0


def test_laplace_cell_pinned_by_equal_bounds_is_exact():
    family = DiscreteLaplaceFamily()
    cell = family.cell(40, 1800.0, lo=7, hi=7)

    assert cell._obs == 7
    assert np.all(sample_noisy_values(cell, n=50, rng=4)[0].draws == 7)


def test_laplace_dropping_an_inert_bound_leaves_the_posterior_unchanged():
    family = DiscreteLaplaceFamily()
    # scale 5: the inert slack is max(60, 32 * 5) = 160, so both bounds are
    # provably outside the sampled support and must be dropped
    variance = family.variance_from_scale(5.0)
    plain = family.cell(500, variance)
    bounded = family.cell(500, variance, lo=0, hi=10 ** 9)

    assert np.array_equal(sample_noisy_values(plain, n=500, rng=4)[0].draws,
                          sample_noisy_values(bounded, n=500, rng=4)[0].draws)


def test_a_pair_with_a_known_sum_is_one_unknown_measured_twice():
    variance, total = 9.0, 25
    a, b = DiscreteGaussianFamily().pair(10, 20, variance, total, (0, 0), (np.inf, np.inf))
    x, y = (s.draws for s in sample_noisy_values(a, b, n=50_000, rng=0))
    assert np.all(x + y == total) and len(random_nodes(a)) == 1
    k = np.arange(0, total + 1)
    w = np.exp(-((k - 10) ** 2 + (total - k - 20) ** 2) / (2 * variance))
    np.testing.assert_allclose(
        np.bincount(x, minlength=len(k)) / len(x), w / w.sum(), atol=0.01)


@pytest.mark.parametrize("family, scale", [
    (DiscreteGaussianFamily(), 8.0), (DiscreteLaplaceFamily(), 5.0)])
def test_a_suppressed_cell_matches_a_direct_computation(family, scale):
    variance = scale ** 2 if family.name == "discrete gaussian" else (
        family.variance_from_scale(scale))
    cell = family.suppressed(30, variance)
    truth, noise = np.arange(0, 150), np.arange(-400, 401)
    pmf = np.exp(family.law_cls.log_density(noise, 0, scale))
    pmf /= pmf.sum()
    w = np.array([pmf[noise + t < 30].sum() for t in truth])
    w /= w.sum()
    draws = sample_noisy_values(cell, n=100_000, rng=0)[0].draws
    np.testing.assert_allclose(
        np.bincount(draws, minlength=150)[:150] / len(draws), w, atol=0.004)
    assert int(cell) == np.searchsorted(np.cumsum(w), 0.5)


def test_laplace_family_has_no_pair_closed_form():
    family = DiscreteLaplaceFamily()
    assert family.pair(10, 20, 1800.0, 25, (0, 0), (25, 25)) is None


# ── suppressed cells ─────────────────────────────────────────────────────────

def test_suppressed_cell_is_roughly_uniform_below_the_threshold():
    family = DiscreteLaplaceFamily()
    cell = family.suppressed(450, family.variance_from_scale(30.0))
    draws = sample_noisy_values(cell, n=8000, rng=1)[0].draws

    assert draws.min() >= 0
    assert draws.mean() == pytest.approx(450 / 2, abs=20)
    assert draws.std() == pytest.approx(450 / np.sqrt(12), rel=0.15)
    assert (draws >= 450).mean() < 0.12          # the shoulder is a fringe


def test_suppressed_cell_obs_is_the_posterior_median():
    family = DiscreteGaussianFamily()
    cell = family.suppressed(90, 332.2)

    assert 35 <= cell._obs <= 55                 # ~ threshold / 2
    draws = sample_noisy_values(cell, n=4000, rng=2)[0].draws
    assert np.median(draws) == pytest.approx(cell._obs, abs=6)


def test_suppressed_cell_respects_an_upper_bound():
    family = DiscreteGaussianFamily()
    draws = sample_noisy_values(family.suppressed(550, 8109.0, hi=500), n=2000, rng=3)[0].draws
    assert draws.max() <= 500


def test_suppressed_cells_share_names_when_asked():
    family = DiscreteLaplaceFamily()
    a = family.suppressed(450, 1800.0, name="s_cell")
    b = family.suppressed(450, 1800.0, name="s_cell")
    batch_a, batch_b = sample_noisy_values(a, b, n=100, rng=4)
    assert np.array_equal(batch_a.draws, batch_b.draws)


def test_a_measurement_with_no_released_query_must_be_fully_pinned():
    universe = _universe()
    m = Measurement("m", universe, ("*", "*"))
    resolution = solve(m, None, 0.0, ())
    with pytest.raises(ValueError, match="every cell must be pinned"):
        build_values(resolution, None, 0.0)


def test_a_total_alone_does_not_pin_several_unmeasured_cells():
    universe = _universe()
    m = Measurement("m", universe, ("pairs", "*"))
    total = ExactHistogram(marginal_coarsening(universe, {}), [[5]], source="total")
    resolution = solve(m, None, 0.0, (total,))
    assert [note["source"] for note in resolution.notes] == ["total"]
    with pytest.raises(ValueError, match="every cell must be pinned"):
        build_values(resolution, None, 0.0)

    # but evidence that comes after it may
    each = ExactHistogram(marginal_coarsening(universe, {"hhgq": (0, 0, 1, 1)}), [[2], [3]])
    resolution = solve(m, None, 0.0, (total, each))
    assert list(build_values(resolution, None, 0.0)[0]) == [2, 3]


def test_solve_rejects_a_value_array_that_does_not_match_the_shape():
    universe = _universe()
    m = Measurement("m", universe, ("detailed", "*"))
    with pytest.raises(ValueError, match="do not match its shape"):
        solve(m, [1, 2, 3], 1.0, ())


# ── the view ─────────────────────────────────────────────────────────────────

class _ListSource(Source):
    """A source whose measurements are handed to it, for testing `View` alone."""

    def __init__(self, values, evidence=()):
        self.values = values          # {measurement name: [cell values]}
        self.evidence = tuple(evidence)
        self.reads = 0

    def levels(self):
        return ("here",)

    def read_measurements(self, level, selection, measurements):
        from noisyvalue.dataset import MeasurementRow
        self.reads += 1
        for m in measurements:
            if m.name in self.values:
                yield MeasurementRow("area", m.name, self.values[m.name], 4.0)

    def read_evidence(self, level, selection):
        return {"area": self.evidence}

    def geo_columns(self, level, selection, geo_keys):
        return {"area": list(geo_keys)}


def _view_product(source, measurements):
    universe = _universe()
    return Product("p", universe, measurements,
                   (GeoLevel("here", native="here"),), source)


def test_a_view_returns_the_same_nodes_for_a_repeated_measurement():
    universe = _universe()
    m = Measurement("m", universe, ("detailed", "*"), native="m_dpq")
    source = _ListSource({"m": [1, 2, 3, 4]})
    view = _view_product(source, [m]).view("here")
    first, second = view.query("m"), view.query("m")
    assert all(a._root is b._root
               for a, b in zip(first["value"], second["value"]))
    assert source.reads == 1          # and the source is not walked twice


def test_two_measurements_naming_the_same_cells_share_them():
    universe = _universe()
    a = Measurement("a", universe, ("pairs", "*"), native="a_dpq")
    b = Measurement("b", universe, ("pairs", "*"), native="b_dpq")  # same cells
    source = _ListSource({"a": [10, 20], "b": [11, 19]})
    view = _view_product(source, [a, b]).view("here")
    first, second = view.query("a"), view.query("b")
    assert all(x._root is y._root
               for x, y in zip(first["value"], second["value"]))
    # b's own measurement was therefore not used, and the view says so
    report = view.unused_evidence()
    assert report.empty


def test_differently_binned_measurements_share_nothing_and_report_nothing():
    universe = _universe()
    fine = Measurement("fine", universe, ("detailed", "*"), native="f")
    coarse = Measurement("coarse", universe, ("pairs", "*"), native="c")
    source = _ListSource({"fine": [1, 2, 3, 4], "coarse": [3, 7]})
    view = _view_product(source, [fine, coarse]).view("here")
    view.queries(["fine", "coarse"])
    assert view.cells == 6                     # no cell key is named twice
    assert view.unused_evidence().empty


def test_partially_overlapping_measurements_are_reported_not_reconciled():
    universe = _universe()
    universe.axis("hhgq").declare("split", ((0, 1), (2,), (3,)),
                                  ("a", "dorm", "ship"))
    pairs = Measurement("pairs", universe, ("pairs", "*"), native="p")
    split = Measurement("split", universe, ("split", "*"), native="s")
    # both name the house+prison cell; only `split` breaks dorm from ship, so
    # one of the three cells collides and two are new
    source = _ListSource({"pairs": [30, 12], "split": [31, 5, 8]})
    view = _view_product(source, [pairs, split]).view("here")
    first = view.query("pairs")
    second = view.query("split")

    report = view.unused_evidence()
    assert list(report["kind"]) == ["overlapping measurements not reconciled"]
    assert int(report["cells"].iloc[0]) == 1
    # each measurement keeps its own posterior for the cell they both name
    assert first["value"].array[0]._root is not second["value"].array[0]._root
    assert int(first["value"].array[0]) == 30
    assert int(second["value"].array[0]) == 31


def test_a_view_holds_only_the_cells_it_has_been_asked_for():
    universe = _universe()
    small = Measurement("small", universe, ("*", "*"), native="s")
    big = Measurement("big", universe, ("detailed", "detailed"), native="b")
    source = _ListSource({"small": [100], "big": list(range(8))})
    view = _view_product(source, [small, big]).view("here")
    assert view.cells == 0
    view.query("small")
    assert view.cells == 1
    view.query("big")
    assert view.cells == 9


def test_reconciling_needs_a_lattice_family():
    universe = _universe()
    m = Measurement("m", universe, ("detailed", "*"), native="m_dpq")
    product = _view_product(_ListSource({"m": [1, 2, 3, 4]}), [m])
    with pytest.raises(TypeError, match="needs a `LatticeFamily`"):
        product.view("here", evidence=[Reconcile()], family=NoiseFamily())
