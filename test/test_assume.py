import numpy as np
import pandas as pd
import pytest
import sympy as sp

import noisyvalue as nv
from noisyvalue import (
    DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace, NoisyFloat, NoisyInt,
    assume_between, sample_noisy_values)
from noisyvalue.dataset import DiscreteGaussianFamily, DiscreteLaplaceFamily
from noisyvalue.graph import NoiseNode
from noisyvalue.pandas import NoisyIntArray
from noisyvalue.release import SharedLatentRegistry, observe_release


def _draws(*values, n=20_000, rng=0):
    out = [s.draws for s in sample_noisy_values(*values, n=n, rng=rng)]
    return out[0] if len(out) == 1 else out


def _source(value):
    (node,) = [n for n in value._root.closure() if isinstance(n, NoiseNode)]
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
    ranges = [(0, sp.oo), (-5, 8), (2, 20)]
    ends = set()
    for order in (ranges, ranges[::-1]):
        x = NoisyInt.observe(3, DiscreteGaussian, scale=3)
        for low, high in order:
            assume_between(x, low, high)
        ends.add((_source(x).params.low, _source(x).params.high))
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
    a, b = DiscreteGaussianFamily().pair(5, 6, 9.0, 12, True)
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
    before = _source(x).params
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(x, 6, 10)
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(x, 2.2, 2.8)
    with pytest.raises(ValueError, match="empty"):
        assume_between(x, 4, 3)
    assert _source(x).params is before


def test_a_range_too_deep_in_a_tail_is_refused():
    x = NoisyFloat.observe(0.0, Laplace, scale=1)
    with pytest.raises(ValueError, match="contradicts"):
        assume_between(x, -1000, -900)


def _noisy_scale():
    return NoisyFloat.observe(
        1.0, Gaussian, scale=NoisyFloat.gaussian(3, 1, low=1, high=5, obs=3.0))


@pytest.mark.parametrize("make, match", [
    (lambda x: x + NoisyFloat.observe(1.0, Gaussian, scale=1), "several"),
    (lambda x: x.exp(), "nonlinear"),
    (lambda x: x * x, "nonlinear"),
    (lambda x: x.round_nearest(), "nonlinear"),
    (lambda x: nv.noisy_max(x, 0), "nonlinear"),
    (lambda x: NoisyInt.binomial(10, 0.5, obs=4), "no bounds"),
    (lambda x: _noisy_scale(), "other noisy values|several"),
])
def test_unsupported_values_are_refused(make, match):
    x = NoisyFloat.observe(1.0, Gaussian, scale=1)
    before = _source(x).params
    with pytest.raises(NotImplementedError, match=match):
        assume_between(make(x), 0, 5)
    assert _source(x).params is before


@pytest.mark.parametrize("args, error", [
    ((NoisyFloat.lift(1.0) > 0, 0, 1), TypeError),
    ((3.0, 0, 1), TypeError),
    ((NoisyFloat.lift(1.0), NoisyFloat.lift(0.0), 1), TypeError),
    ((NoisyFloat.lift(1.0), float("nan"), 1), ValueError),
])
def test_bad_arguments_are_refused(args, error):
    with pytest.raises(error):
        assume_between(*args)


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


def test_copy_preserves_latents_solved_from_constraints():
    from noisyvalue.graph import DerivedNode, LatentNode
    theta, eps = LatentNode(), NoiseNode(Gaussian, loc=0, scale=1, low=-sp.oo, high=sp.oo)
    x = NoisyFloat(5.0, DerivedNode(
        theta.expr, constraints=(theta.expr + eps.expr - 5,), deps=(theta, eps)))
    before = nv.copy(x)
    assume_between(x, 5)
    assert _draws(x).min() >= 5
    assert _draws(before).min() < 5


# ── one symbol, two versions ──────────────────────────────────────────────────

def test_rereading_a_value_after_an_assumption_is_refused():
    read = lambda: DiscreteGaussianFamily().cell(3, 9.0, symbol="row")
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
