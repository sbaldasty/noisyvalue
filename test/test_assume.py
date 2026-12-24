import itertools

import numpy as np
import pandas as pd
import pytest

import noisyvalue as nv
from noisyvalue import (
    DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace, NoisyFloat, NoisyInt,
    assume_between, assume_equal, assume_flat, assume_sum, assume_sums, sample_noisy_values)
from noisyvalue.dataset import DiscreteGaussianFamily, DiscreteLaplaceFamily
from conftest import random_nodes
from noisyvalue.pandas import NoisyIntArray
from noisyvalue.release import SharedLatentRegistry, observe_release
from noisyvalue.solvers import solve


def _draws(*values, n=20_000, rng=0):
    out = [s.draws for s in sample_noisy_values(*values, n=n, rng=rng)]
    return out[0] if len(out) == 1 else out


def _source(value):
    (node,) = random_nodes(value)
    return node


# ── assume_between ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cls, law", [
    (NoisyFloat, Gaussian), (NoisyFloat, Laplace),
    (NoisyInt, DiscreteGaussian), (NoisyInt, DiscreteLaplace),
])
def test_range_conditions_the_posterior(cls, law):
    x = cls.observe(3, law, scale=3)
    unrestricted = _draws(x, n=200_000)
    assert assume_between(x, 0, 5) is None

    draws = _draws(x, n=100_000)
    expected = unrestricted[(unrestricted >= 0) & (unrestricted <= 5)]
    assert draws.min() >= 0 and draws.max() <= 5
    assert draws.mean() == pytest.approx(expected.mean(), abs=0.03)
    assert draws.std() == pytest.approx(expected.std(), abs=0.03)
    assert float(x) == 3


def test_values_built_earlier_and_later_both_reflect_the_assumption():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    earlier = 2 * x + 1
    assume_between(x, 0, 10)
    later = 2 * x + 1
    a, b, x_draws = _draws(earlier, later, x)
    np.testing.assert_array_equal(a, 2 * x_draws + 1)
    np.testing.assert_array_equal(b, a)
    assert a.min() == 1


def test_ranges_accumulate_in_any_order():
    ranges = [(0, np.inf), (-5, 8), (2, 20)]
    ends = set()
    for order in (ranges, ranges[::-1]):
        x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
        for low, high in order:
            assume_between(x, low, high)
        node = _source(x)
        ends.add(node.group.range(node.name))
        assert node.group.range(node.name) == (2, 8)
        draws = _draws(x)
        assert (draws.min(), draws.max()) == (2, 8)
    assert len(ends) == 1


def test_one_sided_ranges_accept_infinity():
    x, y = (NoisyFloat.observe(0.0, Gaussian, scale=1) for _ in range(2))
    assume_between(x, low=0)
    assume_between(y, -np.inf, 0)
    assert _draws(x).min() >= 0 and _draws(y).max() <= 0


def test_assuming_about_a_linear_function_narrows_its_source():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    assume_between(1 - 2 * x, -8, 4)        # -1.5 <= x <= 4.5
    draws = _draws(x)
    assert (draws.min(), draws.max()) == (-1, 4)


def test_assuming_about_a_float_function_of_a_lattice_source():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    assume_between(x / 2, 0.6, 2.4)
    assert set(np.unique(_draws(x))) == {2, 3, 4}


def test_integer_range_can_pin_a_value():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    assume_between(x, 5, 5)
    assert np.all(_draws(x) == 5)
    assert int(x) == 3


def test_assuming_about_one_of_a_tied_pair_moves_the_other():
    a, b = DiscreteGaussianFamily().pair(5, 6, 9.0, 12, (0, 0), (np.inf, np.inf))
    assume_between(a, 7)
    a_draws, b_draws = _draws(a, b)
    assert a_draws.min() == 7 and b_draws.max() == 5
    assert np.all(a_draws + b_draws == 12)


def test_values_drawn_around_the_source_respect_it():
    count = NoisyInt.observe(5, DiscreteGaussian, scale=3)
    successes = NoisyInt.binomial(count, 1.0, obs=5)
    assume_between(count, 2, 6)
    count_draws, success_draws = _draws(count, successes)
    np.testing.assert_array_equal(count_draws, success_draws)
    assert (count_draws.min(), count_draws.max()) == (2, 6)


def test_release_and_registry_values_accept_assumptions():
    released = observe_release(3, mechanism="gaussian", scale=3.0)
    assume_between(released, 0)
    assert _draws(released).min() == 0

    registry = SharedLatentRegistry()
    first = registry.observe("n", 3, mechanism="gaussian", scale=3.0)
    assume_between(first, 0)
    second = registry.observe("n", -4, mechanism="gaussian", scale=3.0)
    assert _draws(second).min() == 0


def test_pandas_elements_share_the_assumption():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    column = pd.Series(NoisyIntArray._from_sequence([x]))
    assume_between(column.iloc[0], 0)
    assert _draws(column.sum()).min() == 0


@pytest.mark.parametrize("family, law, variance", [
    (DiscreteGaussianFamily(), DiscreteGaussian, 9.0),
    (DiscreteLaplaceFamily(), DiscreteLaplace, DiscreteLaplaceFamily.variance_from_scale(3)),
])
def test_observe_then_assume_matches_the_dataset_cells(family, law, variance):
    x = NoisyInt.observe(4, law, scale=3)
    assume_between(x, 0, 9)
    cell = family.cell(4, variance, lo=0, hi=9)
    np.testing.assert_array_equal(_draws(x), _draws(cell))


def test_a_constant_is_only_checked():
    assume_between(NoisyInt.lift(5), 0, 10)
    with pytest.raises(ValueError, match="known to be 5"):
        assume_between(NoisyInt.lift(5), 6, 10)


# ── refusals leave everything as it was ───────────────────────────────────────

def test_contradictions_are_refused_and_change_nothing():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    assume_between(x, 0, 5)
    before = _source(x).group
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(x, 6, 10)
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(x, 2.2, 2.8)
    with pytest.raises(ValueError, match="empty"):
        assume_between(x, 4, 3)
    assert _source(x).group is before


def test_a_range_too_deep_in_a_tail_is_refused():
    x = NoisyFloat.observe(0.0, Laplace, scale=1)
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(x, -1000, -900)


def test_a_range_deep_in_a_tail_of_integer_noise_is_exact_not_refused():
    # Lattice laws are tabulated in log space, so no range of integers is too
    # far out; only an empty one is impossible.
    x = NoisyInt.observe(0, DiscreteGaussian, scale=1)
    assume_between(x, 10_000, 10_002)
    assert set(_draws(x, n=2000).tolist()) == {10_000}
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(NoisyInt.observe(0, DiscreteGaussian, scale=1), 0.2, 0.8)


def _noisy_scale():
    return NoisyFloat.observe(
        1.0, Gaussian, scale=NoisyFloat.gaussian(3, 1, low=1, high=5, obs=3.0))


@pytest.mark.parametrize("make, match", [
    (lambda x: x + NoisyFloat.observe(1.0, Gaussian, scale=1), "integer-valued"),
    (lambda x: x * NoisyFloat.observe(1.0, Gaussian, scale=1), "nonlinear"),
    (lambda x: x * x.exp(), "nonlinear"),
    (lambda x: x.exp(), "nonlinear"),
    (lambda x: x * x, "nonlinear"),
    (lambda x: x.round_nearest(), "nonlinear"),
    (lambda x: nv.noisy_max(x, 0), "nonlinear"),
    (lambda x: _noisy_scale(), "other noisy values"),
])
def test_unsupported_values_are_refused(make, match):
    x = NoisyFloat.observe(1.0, Gaussian, scale=1)
    before = _source(x).group
    with pytest.raises(NotImplementedError, match=match):
        assume_between(make(x), 0, 5)
    assert _source(x).group is before


@pytest.mark.parametrize("args, error", [
    ((NoisyFloat.lift(1.0) > 0, 0, 1), TypeError),
    ((3.0, 0, 1), TypeError),
    ((NoisyFloat.lift(1.0), NoisyFloat.lift(0.0), 1), TypeError),
    ((NoisyFloat.lift(1.0), float("nan"), 1), ValueError),
])
def test_bad_arguments_are_refused(args, error):
    with pytest.raises(error):
        assume_between(*args)


# ── assume_sum and assume_equal ───────────────────────────────────────────────

def _observe(obs, scale=3, law=DiscreteGaussian):
    return NoisyInt.observe(obs, law, scale=scale)


_TREE = {"state": (24, 2), "c1": (12, 2), "c2": (9, 2),
         "t11": (3, 3), "t12": (6, 3), "t21": (2, 3), "t22": (10, 3)}

_TREE_FACTS = [
    lambda v: assume_sum(v["c1"], [v["t11"], v["t12"]]),
    lambda v: assume_sum(v["c2"], [v["t21"], v["t22"]]),
    lambda v: assume_sum(v["state"], [v["c1"], v["c2"]]),
    lambda v: assume_between(v["t21"], 0, 4),
    lambda v: assume_between(v["c1"], 10),
]


def _enumerated_moments(law):
    """Posterior mean and covariance of `_TREE` by summing over every case."""
    def weight(name, x):
        obs, scale = _TREE[name]
        z = (x - obs) / scale
        return np.exp(-0.5 * z ** 2 if law is DiscreteGaussian else -np.abs(z))

    grid = np.arange(-18, 32)
    a, b, c, d = np.meshgrid(grid, grid, grid, grid, indexing="ij", sparse=True)
    x = {"state": a + b + c + d, "c1": a + b, "c2": c + d,
         "t11": a, "t12": b, "t21": c, "t22": d}
    w = 1.0
    for name in _TREE:
        w = w * weight(name, x[name])
    w = w * ((c >= 0) & (c <= 4)) * (a + b >= 10)
    w /= w.sum()
    mean = np.array([(w * x[k]).sum() for k in _TREE])
    cov = np.array([[(w * (x[p] - mean[i]) * (x[q] - mean[j])).sum()
                     for j, q in enumerate(_TREE)] for i, p in enumerate(_TREE)])
    return mean, cov


@pytest.mark.parametrize("law", [DiscreteGaussian, DiscreteLaplace])
def test_nested_sums_and_ranges_match_enumeration(law):
    v = {k: _observe(obs, scale, law) for k, (obs, scale) in _TREE.items()}
    earlier = 2 * v["t11"]
    for fact in _TREE_FACTS:
        fact(v)
    assume_flat(*v.values())
    draws = np.array(_draws(*v.values(), earlier, n=200_000))
    state, c1, c2, t11, t12, t21, t22, twice = draws
    np.testing.assert_array_equal(state, c1 + c2)
    np.testing.assert_array_equal(c1, t11 + t12)
    np.testing.assert_array_equal(c2, t21 + t22)
    np.testing.assert_array_equal(twice, 2 * t11)
    assert t21.min() == 0 and t21.max() == 4 and c1.min() == 10

    mean, cov = _enumerated_moments(law)
    np.testing.assert_allclose(draws[:7].mean(axis=1), mean, atol=0.03)
    np.testing.assert_allclose(np.cov(draws[:7]), cov, atol=0.1)


def test_order_of_assumptions_does_not_change_the_posterior():
    def moments(order):
        v = {k: _observe(*_TREE[k]) for k in _TREE}
        for i in order:
            _TREE_FACTS[i](v)
        group = _source(v["state"]).group
        # exact marginal of each member, from its solved table
        return [belief.weights @ (belief.start + np.arange(len(belief.weights)))
                for belief in (solve(group, [_source(x).name]).belief for x in v.values())]

    expected = [(_enumerated_moments(DiscreteGaussian)[0])]
    for order in itertools.permutations(range(5)):
        np.testing.assert_allclose(moments(order), expected[0], atol=1e-6)


def test_sampling_some_members_gives_the_same_posterior_as_sampling_all():
    v = {k: _observe(*_TREE[k]) for k in _TREE}
    for fact in _TREE_FACTS:
        fact(v)
    assume_flat(*v.values())
    mean, cov = _enumerated_moments(DiscreteGaussian)
    names = list(_TREE)
    for pair in itertools.combinations(range(len(names)), 2):
        draws = np.array(_draws(*(v[names[i]] for i in pair), n=50_000))
        np.testing.assert_allclose(draws.mean(axis=1), mean[list(pair)], atol=0.06)
        np.testing.assert_allclose(np.cov(draws)[0, 1], cov[pair], atol=0.15)


def test_exact_total_over_nonnegative_parts():
    parts = [_observe(n) for n in (1, -2, 4, 0, 3)]
    for part in parts:
        assume_between(part, 0)
    assume_sum(4, parts)
    assume_flat(*parts)
    draws = np.array(_draws(*parts))
    assert np.all(draws.sum(axis=0) == 4) and draws.min() == 0


def test_equality_combines_two_measurements():
    a, b = _observe(70), _observe(76)
    assume_equal(a, b)
    a_draws, b_draws = _draws(a, b, n=100_000)
    np.testing.assert_array_equal(a_draws, b_draws)
    assert a_draws.mean() == pytest.approx(73, abs=0.05)
    assert a_draws.std() == pytest.approx(3 / np.sqrt(2), abs=0.02)
    assert (int(a), int(b)) == (70, 76)


def test_equality_combines_different_laws():
    a, b = _observe(5), _observe(9, scale=2, law=DiscreteLaplace)
    assume_equal(a, b)
    x = np.arange(-40, 60)
    w = np.exp(-0.5 * ((x - 5) / 3) ** 2 - np.abs(x - 9) / 2)
    assert _draws(a, n=100_000).mean() == pytest.approx(w @ x / w.sum(), abs=0.05)


def test_equality_with_a_number_pins_the_value():
    a = _observe(5)
    assume_equal(a, 7)
    assert np.all(_draws(a) == 7)
    b = _observe(5)
    assume_sum(12, [a, b])
    assert np.all(_draws(b) == 5)


def test_binomial_values_take_part_in_sums():
    hits, misses = NoisyInt.binomial(6, 0.5, obs=3), NoisyInt.binomial(4, 0.5, obs=2)
    assume_sum(5, [hits, misses])
    # hypergeometric: 5 successes over 10 trials, 6 of them in the first group
    draws = _draws(hits, n=100_000)
    assert draws.mean() == pytest.approx(3.0, abs=0.02)
    assert draws.var() == pytest.approx(5 * 0.6 * 0.4 * 5 / 9, abs=0.02)


def test_range_over_a_difference_orders_two_values():
    a, b = _observe(7), _observe(4)
    unrestricted = np.array(_draws(a, b, n=400_000))
    kept = unrestricted[:, unrestricted[0] <= unrestricted[1]]
    assume_between(b - a, 0)
    draws = np.array(_draws(a, b, n=100_000))
    assert np.all(draws[0] <= draws[1])
    np.testing.assert_allclose(draws.mean(axis=1), kept.mean(axis=1), atol=0.05)


def test_ranges_over_one_sum_accumulate():
    a, b = _observe(7), _observe(4)
    assume_between(a + b, 5, 20)
    assume_between(0 - a - b, -12, 0)
    assert (_draws(a + b).min(), _draws(a + b).max()) == (5, 12)


def test_a_value_drawn_around_a_tied_source_follows_it():
    a, b = _observe(5), _observe(6)
    for x in (a, b):
        assume_between(x, 0)
    successes = NoisyInt.binomial(a, 1.0, obs=5)
    assume_sum(9, [a, b])
    s, b_draws = _draws(successes, b)
    assert np.all(s + b_draws == 9)


def test_a_sum_with_a_vanishing_tail_is_still_exact():
    # the two sides disagree by 25 standard errors
    a, b = _observe(0, scale=2), _observe(70, scale=2)
    assume_equal(a, b)
    draws = _draws(a, n=50_000)
    assert draws.mean() == pytest.approx(35, abs=0.05)
    assert draws.std() == pytest.approx(np.sqrt(2), abs=0.03)


def test_a_long_chain_of_equalities():
    values = [_observe(5) for _ in range(1500)]
    for x in values:
        assert _source(x).group.lone
    from noisyvalue.factors import Linear
    from noisyvalue.groups import Group
    facts = [Linear({_source(x).name: 1, _source(y).name: -1}, 0.0, 0.0)
             for x, y in zip(values, values[1:])]
    measured = [f for x in values for f in _source(x).group.factors]
    solved = solve(Group([_source(x) for x in values], [*measured, *facts]))
    draws = solved.draw(np.random.default_rng(0), 2_000)
    assert len(draws) == 1500 and len({d.tobytes() for d in draws.values()}) == 1


def test_repeating_an_assumption_changes_nothing():
    a, b, total = _observe(5), _observe(6), _observe(14)
    assume_sum(total, [a, b])
    before = _draws(a)
    assume_sum(total, [b, a])
    assume_equal(a + b, total)
    np.testing.assert_array_equal(_draws(a), before)


def test_sums_already_true_by_construction_are_accepted():
    a, b = _observe(5), _observe(6)
    before = _source(a).group
    assume_sum(a + b, [a, b])
    assert _source(a).group is before
    assume_sum(5, [2, 3])
    with pytest.raises(ValueError, match="differ by 1"):
        assume_sum(6, [2, 3])
    with pytest.raises(ValueError, match="differ by 1"):
        assume_equal(a, a + 1)


def test_linked_values_refuse_facts_that_close_a_loop():
    table = [[_observe(5) for _ in range(2)] for _ in range(2)]
    assume_between(table[1][1], 0)      # else it could be solved approximately
    for row in table:
        assume_sum(10, row)
    assume_sum(10, [table[0][0], table[1][0]])
    group = _source(table[0][0]).group
    with pytest.raises(NotImplementedError, match="already linked"):
        assume_sum(10, [table[0][1], table[1][1]])
    assert _source(table[1][1]).group is group


@pytest.mark.parametrize("assume, error, match", [
    (lambda a, b, t: assume_equal(a, b + 5000), ValueError, "contradicts"),
    (lambda a, b, t: assume_sum(a + 0.5, [b]), ValueError, "contradicts"),
    (lambda a, b, t: assume_between(t, 100), ValueError, "contradicts"),
    (lambda a, b, t: assume_sum(a, [b, b]), NotImplementedError, "more than others"),
    (lambda a, b, t: assume_sum(a, [b * b]), NotImplementedError, "nonlinear"),
    (lambda a, b, t: assume_sum(a, [NoisyFloat.observe(1.0, Laplace, scale=1)]),
     NotImplementedError, "integer-valued"),
    (lambda a, b, t: assume_sum(a, [_noisy_scale()]), NotImplementedError, "other noisy values"),
    (lambda a, b, t: assume_sum(a, []), ValueError, "at least one"),
    (lambda a, b, t: assume_equal(a, b > 0), TypeError, "Expected a number"),
])
def test_refused_sums_change_nothing(assume, error, match):
    a, b, t, u = _observe(5), _observe(6), _observe(7), _observe(8)
    assume_equal(t, u)
    before = [_source(x).group for x in (a, b, t, u)]
    with pytest.raises(error, match=match):
        assume(a, b, t)
    assert before == [_source(x).group for x in (a, b, t, u)]


def test_a_range_on_one_member_reaches_the_others():
    a, b = _observe(5), _observe(6)
    assume_sum(11, [a, b])
    assume_between(a, 8)
    assert _draws(b).max() == 3


# ── groups elsewhere in the library ───────────────────────────────────────────

def _tied_pair():
    a, b = _observe(5), _observe(6)
    assume_between(a, 0)
    assume_sum(12, [a, b])
    return a, b


def test_copy_of_tied_values_is_tied_and_independent():
    a, b = _tied_pair()
    a2, b2 = nv.copy(a, b)
    draws = _draws(a, b, a2, b2)
    assert np.all(draws[2] + draws[3] == 12)
    assert abs(np.corrcoef(draws[0], draws[2])[0, 1]) < 0.03
    assume_between(a2, 9)
    assert _draws(a).min() < 9


def test_copy_of_one_tied_value_keeps_its_posterior():
    a, b = _tied_pair()
    alone = nv.copy(a)
    assert _draws(alone, n=50_000).mean() == pytest.approx(_draws(a, n=50_000).mean(), abs=0.05)


def test_tied_values_survive_saving_even_when_saved_alone(tmp_path):
    a, b = _tied_pair()
    nv.save(tmp_path / "both.json", (a, b))
    a2, b2 = nv.load(tmp_path / "both.json")
    x, y = _draws(a2, b2)
    assert np.all(x + y == 12) and x.min() == 0

    nv.save(tmp_path / "one.json", a)
    alone = _draws(nv.load(tmp_path / "one.json"), n=50_000)
    assert alone.mean() == pytest.approx(_draws(a, n=50_000).mean(), abs=0.05)


def test_one_sided_facts_survive_saving(tmp_path):
    a, b = _observe(7), _observe(4)
    assume_between(b - a, 0)
    nv.save(tmp_path / "x.json", (a, b))
    x, y = _draws(*nv.load(tmp_path / "x.json"))
    assert np.all(x <= y)


def test_plotting_uses_the_joint_posterior_of_tied_values():
    from noisyvalue.visual import _compute_posterior_quadrature_points
    a, b = _tied_pair()
    independent = _observe(0)
    for value in (a, a - b, a + b, a - b + independent):
        points, weights = _compute_posterior_quadrature_points(value)
        draws = _draws(value, n=100_000)
        mean = weights @ points
        assert mean == pytest.approx(draws.mean(), abs=0.15)
        assert np.sqrt(weights @ (points - mean) ** 2) == pytest.approx(draws.std(), abs=0.2)


def test_rereading_a_member_of_a_group_is_refused():
    read = lambda: DiscreteGaussianFamily().cell(3, 9.0, name="row")
    other = _observe(5)
    first, again = read(), read()
    assume_sum(8, [first, other])
    for pair in ((first, again), (other, again)):
        with pytest.raises(ValueError, match="Two versions"):
            sample_noisy_values(*pair)


# ── copy ──────────────────────────────────────────────────────────────────────

def test_copy_is_untouched_by_later_assumptions_and_vice_versa():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    before = nv.copy(x)
    assert type(before) is NoisyInt and int(before) == 3
    assume_between(x, 0)
    assert _draws(before).min() < 0
    assume_between(before, -2, 2)
    assert _draws(x).max() > 2


def test_copies_made_together_stay_correlated_but_independent_of_the_originals():
    x = NoisyFloat.observe(3.0, Gaussian, scale=3)
    y = x + NoisyFloat.observe(1.0, Gaussian, scale=1)
    x2, y2 = nv.copy(x, y)
    corr = np.corrcoef(_draws(x, y, x2, y2))
    assert corr[2, 3] == pytest.approx(corr[0, 1], abs=0.02)
    assert abs(corr[0, 2]) < 0.03


def test_copy_preserves_hierarchical_noise():
    n = NoisyInt.observe(50, DiscreteGaussian, scale=4)
    k = NoisyInt.binomial(n, 1.0, obs=50)
    n2, k2 = nv.copy(n, k)
    a, b = _draws(n2, k2)
    np.testing.assert_array_equal(a, b)


# ── one name, two versions ────────────────────────────────────────────────────

def test_rereading_a_value_after_an_assumption_is_refused():
    read = lambda: DiscreteGaussianFamily().cell(3, 9.0, name="row")
    first, again = read(), read()
    a, b = _draws(first, again)             # same source, same distribution: fine
    np.testing.assert_array_equal(a, b)

    assume_between(first, 0)
    for pair in ((first, again), (again, first)):
        with pytest.raises(ValueError, match="Two versions"):
            sample_noisy_values(*pair)
    with pytest.raises(ValueError, match="Two versions"):
        assume_between(first - again, 0)
    sample_noisy_values(nv.copy(first), again)


def test_a_prepared_sampler_is_a_snapshot():
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    sampler = nv.noisy_value_sampler(x)
    assume_between(x, 0)
    assert sampler.sample(5_000, rng=0)[0].draws.min() < 0
    assert _draws(x).min() == 0


def test_assumptions_survive_saving_and_loading(tmp_path):
    x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
    assume_between(x, 0, 6)
    nv.save(tmp_path / "x.json", x)
    loaded = nv.load(tmp_path / "x.json")
    assert (_draws(loaded).min(), _draws(loaded).max()) == (0, 6)
    assume_between(loaded, 2)
    assert _draws(loaded).min() == 2


# ── sums of many parts ───────────────────────────────────────────────────────

def test_a_sum_of_many_parts_is_exact_far_from_what_was_observed():
    # 400 parts must each drop by one sd: 20 sds of their sum, where its
    # probability without reweighting is about 1e-87
    parts = [NoisyInt.observe(60, DiscreteGaussian, scale=5) for _ in range(400)]
    assume_sum(400 * 55, parts)
    draws = np.array(_draws(*parts[:3], sum(parts[1:], parts[0]), n=4000))
    assert np.all(draws[3] == 400 * 55)
    assert draws[:3].mean(axis=1) == pytest.approx([55] * 3, abs=0.4)
    assert draws[:3].std(axis=1) == pytest.approx([5 * np.sqrt(1 - 1 / 400)] * 3, abs=0.3)


@pytest.mark.parametrize("total", [0, 1, 12, 23, 24])
def test_a_total_at_the_very_end_of_what_is_possible(total):
    parts = [NoisyInt.observe(o, DiscreteGaussian, scale=1) for o in (3, -4, 9)]
    for part in parts:
        assume_between(part, 0, 8)
    assume_sum(total, parts)
    assume_flat(*parts)

    points = np.array([p for p in itertools.product(range(9), repeat=3) if sum(p) == total])
    weights = np.exp(-0.5 * ((points - (3, -4, 9)) ** 2).sum(axis=1))
    expected = weights @ points / weights.sum()
    draws = np.array(_draws(*parts))
    assert np.all(draws.sum(axis=0) == total)
    assert draws.mean(axis=1) == pytest.approx(expected, abs=0.03)


def test_drawing_from_wide_tables_in_pieces_changes_nothing(monkeypatch):
    from noisyvalue.messages import Table
    parts = [NoisyInt.observe(o, DiscreteGaussian, scale=4) for o in (10, 20, 30, 40)]
    assume_sum(105, parts)
    whole = np.array(_draws(*parts, n=500))
    monkeypatch.setattr(Table, "CHUNK", 1000)
    np.testing.assert_array_equal(whole, _draws(*parts, n=500))


# ── assume_sums ──────────────────────────────────────────────────────────────

def _hierarchy(seed=0, fans=(3, 4, 3)):
    """Noisy counts of nested areas, as one dict per level, top first.  An
    area's key is the path of positions that leads to it."""
    rng = np.random.default_rng(seed)
    truths = [{p: int(rng.integers(0, 30))
               for p in itertools.product(*(range(f) for f in fans))}]
    for _ in fans:
        above = {}
        for path, count in truths[0].items():
            above[path[:-1]] = above.get(path[:-1], 0) + count
        truths.insert(0, above)
    return [{path: NoisyInt.observe(count + int(rng.normal(0, 4)), DiscreteGaussian, scale=4)
             for path, count in level.items()} for level in truths]


def _children(level):
    parts = {}
    for path, value in level.items():
        parts.setdefault(path[:-1], []).append(value)
    return parts


def _state(values):
    return [_source(v).group for v in values]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2)])
def test_assume_sums_equals_one_assume_sum_per_key(order):
    levels = _hierarchy()
    values = [v for level in levels for v in level.values()]
    for level in levels[1:]:
        for value in level.values():
            assume_between(value, 0)
    one_by_one = nv.copy(*values)
    renamed = dict(zip(map(id, values), one_by_one))
    for i in (0, 1, 2):
        for path, parts in _children(levels[i + 1]).items():
            assume_sum(renamed[id(levels[i][path])], [renamed[id(p)] for p in parts])

    for i in order:
        assert assume_sums(levels[i], _children(levels[i + 1])) is None
    (group,) = {_source(v).group for v in values}
    assert len(group.linears) == 1 + 3 + 12

    for value, other in zip(values, one_by_one):
        beliefs = [
            solve(_source(v).group, [_source(v).name]).belief for v in (value, other)]
        assert beliefs[0].start == beliefs[1].start
        np.testing.assert_allclose(beliefs[0].weights, beliefs[1].weights, atol=1e-12)


def test_assume_sums_takes_pandas_groups():
    levels = _hierarchy()
    counties = pd.DataFrame({
        "geoid": [p[0] for p in levels[1]],
        "value": NoisyIntArray._from_sequence(list(levels[1].values()))})
    tracts = pd.DataFrame({
        "county": [p[0] for p in levels[2]],
        "value": NoisyIntArray._from_sequence(list(levels[2].values()))})
    tracts = tracts.sample(frac=1, random_state=0)
    assume_sums(counties.set_index("geoid")["value"], tracts.groupby("county")["value"])
    for (path, total), parts in zip(levels[1].items(), _children(levels[2]).values()):
        draws = _draws(total, *parts, n=200)
        assert np.all(draws[0] == sum(draws[1:]))


def test_assume_sums_accepts_plain_totals_and_single_parts():
    a, b, c = (NoisyInt.observe(o, DiscreteGaussian, scale=3) for o in (10, 20, 30))
    assume_sums({"pair": 33, "single": 28, "known": 5}, {
        "pair": [a, b], "single": [c], "known": [2, 3]})
    a_draws, b_draws, c_draws = _draws(a, b, c)
    assert np.all(a_draws + b_draws == 33) and np.all(c_draws == 28)
    assume_sums({}, {})


def _observed(*obs):
    return [NoisyInt.observe(o, DiscreteGaussian, scale=3) for o in obs]


@pytest.mark.parametrize("totals, parts, error, match", [
    # Each is wrong about "bad" only, after something valid about "good"
    (lambda v: 900, lambda v: [v[2], v[3]], ValueError, "'bad'.*contradicts"),
    (lambda v: 900, lambda v: [v[2]], ValueError, "'bad'.*contradicts"),
    (lambda v: 6, lambda v: [2, 3], ValueError, "'bad'.*differ by 1"),
    (lambda v: v[0], lambda v: [v[1], v[2]], NotImplementedError, "(?s)'bad'.*already linked"),
    (lambda v: v[0], lambda v: [v[2] * v[3]], NotImplementedError, "'bad'.*nonlinear"),
    (lambda v: v[0], lambda v: [], ValueError, "'bad'.*at least one part"),
    (lambda v: v[0], lambda v: v[2], TypeError, "'bad'.*collection"),
    (lambda v: v[0], lambda v: "v2", TypeError, "'bad'.*collection"),
    (lambda v: v[0], lambda v: ["v2"], TypeError, "'bad'.*number, got 'v2'"),
    (lambda v: v[0], lambda v: [pd.NA], TypeError, "'bad'.*number, got <NA>"),
    (lambda v: np.nan, lambda v: [v[2]], TypeError, "'bad'.*number, got nan"),
    (lambda v: None, lambda v: [v[2]], TypeError, "'bad'.*number, got None"),
])
def test_assume_sums_does_everything_or_nothing(totals, parts, error, match):
    v = _observed(10, 20, 30, 40)
    assume_between(v[3], 35)
    before = _state(v)
    with pytest.raises(error, match=match):
        assume_sums({"good": v[0], "single": 31, "bad": totals(v)},
                    {"good": [v[1]], "single": [v[2]], "bad": parts(v)})
    assert _state(v) == before


def test_assume_sums_wants_the_same_keys_once_each():
    a, b, c, d = _observed(10, 20, 30, 40)
    with pytest.raises(ValueError, match="No parts given for 1 of the keys: 'y'"):
        assume_sums({"x": a, "y": b}, {"x": [c]})
    with pytest.raises(ValueError, match="No total given for 1 of the keys: 'y'"):
        assume_sums({"x": a}, {"x": [c], "y": [d]})
    with pytest.raises(ValueError, match="more than one entry for 'x'"):
        assume_sums(pd.Series([1, 2], index=["x", "x"]), {"x": [c]})
    with pytest.raises(TypeError, match="by key"):
        assume_sums([a, b], [[c], [d]])
    assert all(_source(v).group.lone for v in (a, b, c, d))


def test_a_loop_within_one_call_is_refused():
    # Row and column totals of one table
    a, b, c, d, r1, r2, c1, c2 = _observed(1, 2, 3, 4, 3, 7, 4, 6)
    assume_between(a, 0)
    with pytest.raises(NotImplementedError, match="already linked"):
        assume_sums({"r1": r1, "r2": r2, "c1": c1, "c2": c2},
                    {"r1": [a, b], "r2": [c, d], "c1": [a, c], "c2": [b, d]})
    assert _source(a).group.lone


def test_repeating_sums_changes_nothing():
    levels = _hierarchy(fans=(2, 2))
    values = [v for level in levels for v in level.values()]
    for _ in range(2):
        for i in (0, 1):
            assume_sums(levels[i], _children(levels[i + 1]))
    (group,) = {_source(v).group for v in values}
    assert len(group.linears) == 3


# ── factors: ranges and priors ────────────────────────────────────────────────

_DIE = (np.arange(1, 7), np.full(6, 1 / 6))


def test_a_range_is_a_factor_and_leaves_the_law_alone():
    x = NoisyFloat.observe(1.0, Gaussian, scale=1)
    before = _source(x).group
    assume_between(x, 0)
    (measurement,) = before.factors
    after = _source(x).group
    assert after.lone and [type(f).__name__ for f in after.factors] == ["Range", "Likelihood"]
    assert after.factors[1] is measurement
    assert _draws(x).min() >= 0


def test_a_binomial_can_be_given_a_range():
    k = NoisyInt.binomial(10, 0.5, obs=4)
    assume_between(k, 7)
    draws = _draws(k)
    assert set(draws.tolist()) == {7, 8, 9, 10}
    # Probabilities 120, 45, 10 and 1 out of 1024, renormalized
    assert np.mean(draws == 7) == pytest.approx(120 / 176, abs=0.01)


def test_assume_prior_multiplies_the_measurement():
    x = _observe(9, scale=100)
    nv.assume_prior(x, _DIE)
    assert set(_draws(x).tolist()) == set(range(1, 7))
    # Through a difference, the prior still applies to the true value
    y = _observe(2, scale=2)
    nv.assume_prior(10 - y, _DIE)
    assert set((10 - _draws(y)).tolist()) <= set(range(1, 7))


@pytest.mark.parametrize("make", [
    lambda: NoisyInt.binomial(10, 0.5, obs=3), lambda: NoisyInt.discrete_gaussian(3, obs=1)])
def test_a_value_drawn_from_a_law_has_its_prior_already(make):
    x = make()
    assert [type(f).__name__ for f in _source(x).group.factors] == ["Prior"]
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_prior(x, _DIE)
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_alike([x])


def test_a_second_prior_is_refused():
    x = _observe(3)
    nv.assume_prior(x, _DIE)
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_prior(x, _DIE)


@pytest.mark.parametrize("prior, error", [
    (([1, 3], [0.5, 0.5]), ValueError),
    (([1, 2], [0.5, -0.5]), ValueError),
    (([1, 2], [0.0, 0.0]), ValueError),
    ((np.arange(3), np.ones(2)), ValueError),
    ("die", TypeError),
])
def test_bad_priors_are_refused(prior, error):
    x = _observe(3)
    with pytest.raises(error):
        nv.assume_prior(x, prior)
    assert not _source(x).group.priors


@pytest.mark.parametrize("make", [
    lambda: NoisyFloat.observe(3.0, Gaussian, scale=1),
    lambda: 2 * _observe(3),
    lambda: _observe(3) + _observe(4),
])
def test_priors_need_one_integer_source(make):
    with pytest.raises(NotImplementedError):
        nv.assume_prior(make(), _DIE)


def test_a_prior_that_contradicts_a_range_changes_nothing():
    x = _observe(50, scale=1)
    assume_between(x, 40, 60)
    group = _source(x).group
    with pytest.raises(ValueError, match="contradicts"):
        nv.assume_prior(x, _DIE)
    assert _source(x).group is group


def test_priors_and_sums_combine_exactly():
    # Two dice that are only measured badly, but whose sum is known to be 7
    a, b = _observe(3, scale=50), _observe(3, scale=50)
    nv.assume_prior(a, _DIE)
    nv.assume_prior(b, _DIE)
    assume_sum(7, [a, b])
    group = _source(a).group
    belief = solve(group, [_source(a).name]).belief
    np.testing.assert_allclose(belief.weights, np.full(6, 1 / 6), atol=0.02)


def test_assume_alike_learns_a_shared_prior():
    rng = np.random.default_rng(0)
    truth = rng.choice([0, 200], size=800)
    values = [NoisyInt.observe(int(t + round(rng.normal(0, 30))), DiscreteGaussian, scale=30)
              for t in truth]
    flat = np.array([v._obs for v in values])
    nv.assume_alike(values)
    means = np.array([_draws(v, n=500).mean() for v in values[:100]])
    assert np.abs(means - truth[:100]).mean() < 0.5 * np.abs(flat[:100] - truth[:100]).mean()
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_alike(values[:2])


def test_assume_alike_is_all_or_nothing():
    values = [_observe(5), _observe(6), NoisyFloat.observe(1.0, Gaussian, scale=1)]
    with pytest.raises(NotImplementedError):
        nv.assume_alike(values)
    assert not any(_source(v).group.priors for v in values)


def test_copy_and_save_keep_every_factor(tmp_path):
    a, b, total = _observe(3, scale=50), _observe(4, scale=50), _observe(7, scale=1)
    nv.assume_prior(a, _DIE)
    assume_between(b, 2, 5)
    assume_sum(total, [a, b])
    copied = nv.copy(a, b, total)
    path = tmp_path / "values.json"
    nv.save(path, (a, b, total))
    loaded = nv.load(path)
    for values in (copied, loaded):
        group = _source(values[0]).group
        assert sorted(type(f).__name__ for f in group.factors) == [
            "Likelihood", "Likelihood", "Likelihood", "Linear", "Prior", "Range"]
        expected = _draws(a, b, total, n=4000)
        for got, want in zip(_draws(*values, n=4000), expected):
            assert got.mean() == pytest.approx(want.mean(), abs=0.15)


def test_measuring_a_tied_statistic_again_reaches_the_others():
    registry = SharedLatentRegistry()
    a = registry.observe("a", 10, mechanism="gaussian", scale=3.0)
    b = registry.observe("b", 14, mechanism="gaussian", scale=2.0)
    assume_sum(30, [a, b])
    registry.observe("a", 20, mechanism="gaussian", scale=2.0)
    a_draws, b_draws = _draws(a, b, n=100_000)
    assert np.all(a_draws + b_draws == 30)
    k = np.arange(-20, 60)
    w = np.exp(-((k - 10) / 3) ** 2 / 2 - ((k - 20) / 2) ** 2 / 2 - ((30 - k - 14) / 2) ** 2 / 2)
    assert a_draws.mean() == pytest.approx(w @ k / w.sum(), abs=0.02)
