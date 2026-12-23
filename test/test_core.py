import noisyvalue as nv
import numpy as np
import pytest
import scipy.stats

import conftest as noise

from numpy.random import default_rng
from conftest import random_nodes, value_of
from noisyvalue.core import NoisyBool
from noisyvalue.core import NoisyFloat
from noisyvalue.core import NoisyInt
from noisyvalue.sample import sample_noisy_values
from noisyvalue.sources import sources_of
from noisyvalue.graph import Constant, Operation
from noisyvalue.graph import Draw, Unknown
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.laws import DiscreteLaplace
from noisyvalue.laws import Gaussian
from noisyvalue.laws import Laplace


_rng_factory = lambda: default_rng(42)


def test_literal_conversions_use_native_root_model():
    converted = NoisyFloat.lift(7.0)

    assert isinstance(converted._root, Constant)
    assert converted._root.deps == ()
    assert float(converted) == 7.0


def test_noisyfloat_round_nearest_for_deterministic_value():
    value = NoisyFloat.lift(2.6)
    rounded = value.round_nearest()

    assert isinstance(rounded, NoisyInt)
    assert int(rounded) == 3
    draws = sample_noisy_values(rounded, n=5, rng=123)[0].draws
    assert np.all(draws == 3)


def test_noisyfloat_round_nearest_tie_uses_floor_plus_half_rule():
    value = NoisyFloat.lift(2.5)
    rounded = value.round_nearest()

    assert int(rounded) == 3
    draws = sample_noisy_values(rounded, n=4, rng=123)[0].draws
    assert np.all(draws == 3)


def test_noisyfloat_divide_by_zero_returns_inf_observation():
    node = noise.gaussian(0, 1)
    x = NoisyFloat(1.0, node)
    y = NoisyFloat(0.0, node)

    z = x / y

    assert isinstance(z, NoisyFloat)
    assert np.isinf(float(z))


def test_noisyfloat_zero_divide_zero_returns_nan_observation():
    node = noise.gaussian(0, 1)
    x = NoisyFloat(0.0, node)
    y = NoisyFloat(0.0, node)

    z = x / y

    assert isinstance(z, NoisyFloat)
    assert np.isnan(float(z))


def test_noisyfloat_guarded_returns_value_when_guard_true():
    x = NoisyFloat.lift(3.5)

    guarded = x.guarded(True)

    assert isinstance(guarded, NoisyFloat)
    assert float(guarded) == pytest.approx(3.5)
    draws = sample_noisy_values(guarded, n=5, rng=123)[0].draws
    assert np.all(draws == 3.5)


def test_noisyfloat_guarded_returns_nan_when_guard_false():
    x = NoisyFloat.lift(3.5)

    guarded = x.guarded(False)

    assert isinstance(guarded, NoisyFloat)
    assert np.isnan(float(guarded))
    draws = sample_noisy_values(guarded, n=5, rng=123)[0].draws
    assert np.all(np.isnan(draws))


def test_noisyfloat_guarded_preserves_uncertainty_when_guard_is_noisy_bool():
    eps_node = noise.gaussian(0, 1)
    value = 4.0 - value_of(eps_node)
    guarded = value.guarded(value > 0)

    assert isinstance(guarded, NoisyFloat)
    draws = sample_noisy_values(guarded, n=128, rng=123)[0].draws
    finite = draws[np.isfinite(draws)]
    assert draws.shape == (128,)
    assert finite.size > 0


def test_noisyfloat_power_supports_plain_exponent():
    x = NoisyFloat.lift(3.0)

    z = x ** 2

    assert isinstance(z, NoisyFloat)
    assert float(z) == pytest.approx(9.0)


def test_noisyfloat_reverse_power_supports_plain_base():
    x = NoisyFloat.lift(3.0)

    z = 2.0 ** x

    assert isinstance(z, NoisyFloat)
    assert float(z) == pytest.approx(8.0)


def test_noisyfloat_invalid_real_power_returns_nan_observation():
    x = NoisyFloat.lift(-1.0)
    y = NoisyFloat.lift(0.5)

    z = x ** y

    assert isinstance(z, NoisyFloat)
    assert np.isnan(float(z))


def test_noisyint_binomial_explicit_obs_replaces_resample_pattern():
    resampled = NoisyInt.binomial(2, 0.5, obs=5)

    assert isinstance(resampled, NoisyInt)
    assert int(resampled) == 5
    assert random_nodes(resampled)

    draws = sample_noisy_values(resampled, n=128, rng=123)[0].draws
    assert draws.dtype == int
    assert np.all(draws >= 0)
    assert np.all(draws <= 2)


def test_noisyint_binomial_preserves_upstream_dependency_from_n():
    count = NoisyInt.observe(3, DiscreteGaussian, scale=1)
    resampled = NoisyInt.binomial(count, 0.5, obs=3)

    assert set(count._root.closure()) <= set(resampled._root.closure())


def test_noisyint_binomial_invalid_binomial_parameter_yields_nan_draws():
    prob = NoisyFloat.lift(1.5)
    resampled = NoisyInt.binomial(10, prob, obs=3)

    noisy_float = value_of(resampled._root)
    draws = sample_noisy_values(noisy_float, n=16, rng=123)[0].draws

    assert draws.shape == (16,)
    assert np.all(np.isnan(draws))


def test_noisyint_binomial_invalid_parameter_raises_instead_of_corrupting_draws():
    prob = NoisyFloat.lift(1.5)
    resampled = NoisyInt.binomial(10, prob, obs=3)

    with pytest.raises(ValueError, match="NaN"):
        sample_noisy_values(resampled, n=16, rng=123)[0]


def test_draw_obs():
    '''
    The observed value of a NoisyFloat is its true value plus noise.
    '''
    noisy_float = NoisyFloat.draw(5.0, Gaussian, scale=1, rng=_rng_factory())
    expected_noise = _rng_factory().normal(loc=0, scale=1)
    assert float(noisy_float) == expected_noise + 5.0


# ── NoisyFloat.gaussian ────────────────────────────────────────────────────────

def test_noisyfloat_gaussian_returns_noisyfloat_with_float_obs():
    x = NoisyFloat.gaussian(0, 1, rng=42)

    assert isinstance(x, NoisyFloat)
    assert isinstance(x._obs, float)


def test_noisyfloat_gaussian_root_is_unknown():
    x = NoisyFloat.gaussian(0, 1, rng=42)

    assert isinstance(x._root, Unknown)


def test_noisyfloat_gaussian_explicit_obs_is_used():
    x = NoisyFloat.gaussian(0, 1, obs=7.5)

    assert x._obs == 7.5


def test_noisyfloat_gaussian_same_rng_gives_same_obs():
    assert NoisyFloat.gaussian(0, 1, rng=42)._obs == NoisyFloat.gaussian(0, 1, rng=42)._obs


def test_noisyfloat_gaussian_plain_params_yield_an_unknown():
    x = NoisyFloat.gaussian(3, 2, rng=42)

    assert [type(n) for n in random_nodes(x)] == [Unknown]


def test_noisyfloat_gaussian_samples_from_correct_distribution():
    x = NoisyFloat.gaussian(3.0, 2.0, rng=42)
    draws = sample_noisy_values(x, n=4000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(3.0, abs=0.15)
    assert draws.std() == pytest.approx(2.0, abs=0.15)


def test_noisyfloat_gaussian_unbounded_by_default():
    x = NoisyFloat.gaussian(3.0, 2.0, rng=42)

    assert x._root.group.range(x._root.name) == (-np.inf, np.inf)
    assert not x._root.group.ranges


def test_noisyfloat_gaussian_truncated_samples_stay_within_bounds():
    x = NoisyFloat.gaussian(3.0, 2.0, low=2.0, high=4.0, rng=42)
    draws = sample_noisy_values(x, n=2000, rng=99)[0].draws

    assert draws.min() >= 2.0
    assert draws.max() <= 4.0


def test_noisyfloat_gaussian_truncated_matches_scipy_truncnorm():
    loc, scale, low, high = 3.0, 2.0, 1.0, 5.0
    x = NoisyFloat.gaussian(loc, scale, low=low, high=high, obs=loc)
    draws = sample_noisy_values(x, n=20000, rng=99)[0].draws

    a, b = (low - loc) / scale, (high - loc) / scale
    assert draws.mean() == pytest.approx(
        scipy.stats.truncnorm.mean(a, b, loc=loc, scale=scale), abs=0.05)
    assert draws.std() == pytest.approx(
        scipy.stats.truncnorm.std(a, b, loc=loc, scale=scale), abs=0.05)


# ── NoisyFloat.laplace ─────────────────────────────────────────────────────────

def test_noisyfloat_laplace_returns_noisyfloat_with_float_obs():
    x = NoisyFloat.laplace(0, 1, rng=42)

    assert isinstance(x, NoisyFloat)
    assert isinstance(x._obs, float)


def test_noisyfloat_laplace_explicit_obs_is_used():
    x = NoisyFloat.laplace(0, 1, obs=7.5)

    assert x._obs == 7.5


def test_noisyfloat_laplace_samples_from_correct_distribution():
    x = NoisyFloat.laplace(3.0, 2.0, rng=42)
    draws = sample_noisy_values(x, n=4000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(3.0, abs=0.2)
    assert draws.std() == pytest.approx(2.0 * np.sqrt(2.0), abs=0.25)


def test_noisyfloat_laplace_unbounded_by_default():
    x = NoisyFloat.laplace(3.0, 2.0, rng=42)

    assert x._root.group.range(x._root.name) == (-np.inf, np.inf)
    assert not x._root.group.ranges


def test_noisyfloat_laplace_truncated_samples_stay_within_bounds():
    x = NoisyFloat.laplace(3.0, 2.0, low=1.0, high=5.0, rng=42)
    draws = sample_noisy_values(x, n=2000, rng=99)[0].draws

    assert draws.min() >= 1.0
    assert draws.max() <= 5.0


def test_noisyfloat_laplace_truncated_quantile_stays_within_bounds():
    x = NoisyFloat.laplace(3.0, 2.0, low=1.0, high=5.0, obs=3.0)
    q = x._root.group.only_law.quantile(np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 1.0, 5.0)

    assert np.all(q >= 1.0) and np.all(q <= 5.0)
    assert q[0] == pytest.approx(1.0)
    assert q[-1] == pytest.approx(5.0)


def test_noisyfloat_gaussian_noisy_loc_obs_uses_observed_value_of_loc():
    mu = NoisyFloat.gaussian(5.0, 0.0001, rng=1)
    x = NoisyFloat.gaussian(mu, 0.0001, rng=2)

    assert x._obs == pytest.approx(5.0, abs=0.05)


def test_noisyfloat_gaussian_noisy_loc_propagates_uncertainty_in_sampling():
    mu = NoisyFloat.gaussian(5.0, 1.0, rng=1)
    x = NoisyFloat.gaussian(mu, 0.1, rng=2)
    draws = sample_noisy_values(x, n=4000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(5.0, abs=0.2)
    assert draws.std() == pytest.approx(1.0, abs=0.15)


def test_noisyfloat_gaussian_shared_noisy_loc_induces_correlation():
    mu = NoisyFloat.gaussian(0, 1, rng=1)
    x = NoisyFloat.gaussian(mu, 0.01, rng=2)
    y = NoisyFloat.gaussian(mu, 0.01, rng=3)

    batch_x, batch_y = sample_noisy_values(x, y, n=2000, rng=42)
    corr = np.corrcoef(batch_x.draws, batch_y.draws)[0, 1]
    assert corr > 0.99


# ── NoisyInt.binomial ──────────────────────────────────────────────────────────

def test_noisyint_binomial_returns_noisyint_with_int_obs():
    k = NoisyInt.binomial(10, 0.3, rng=42)

    assert isinstance(k, NoisyInt)
    assert isinstance(k._obs, int)


def test_noisyint_binomial_root_is_unknown():
    k = NoisyInt.binomial(10, 0.3, rng=42)

    assert isinstance(k._root, Unknown)


def test_noisyint_binomial_explicit_obs_is_used():
    k = NoisyInt.binomial(10, 0.3, obs=4)

    assert k._obs == 4


def test_noisyint_binomial_same_rng_gives_same_obs():
    assert NoisyInt.binomial(10, 0.3, rng=42)._obs == NoisyInt.binomial(10, 0.3, rng=42)._obs


def test_noisyint_binomial_plain_params_yield_an_unknown():
    k = NoisyInt.binomial(10, 0.3, rng=42)

    assert [type(n) for n in random_nodes(k)] == [Unknown]


def test_noisyint_binomial_samples_from_correct_distribution():
    k = NoisyInt.binomial(20, 0.4, rng=42)
    draws = sample_noisy_values(k, n=4000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(8.0, abs=0.3)


def test_noisyint_binomial_noisy_p_obs_uses_observed_value_of_p():
    p = NoisyFloat.gaussian(0.5, 0.0001, rng=1)
    k = NoisyInt.binomial(10, p, rng=2)

    assert k._obs == pytest.approx(5.0, abs=1.0)


def test_noisyint_binomial_noisy_p_propagates_uncertainty_in_sampling():
    p = NoisyFloat.gaussian(0.5, 0.05, rng=1)
    k = NoisyInt.binomial(10, p, rng=2)
    draws = sample_noisy_values(k, n=4000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(5.0, abs=0.3)
    assert draws.std() > np.sqrt(10 * 0.5 * 0.5)  # wider than pure binomial variance


# ── NoisyInt.discrete_gaussian ────────────────────────────────────────────────

def test_noisyint_discrete_gaussian_returns_noisyint_with_int_obs():
    k = NoisyInt.discrete_gaussian(10, rng=42)

    assert isinstance(k, NoisyInt)
    assert isinstance(k._obs, int)


def test_noisyint_discrete_gaussian_prior_is_its_law():
    k = NoisyInt.discrete_gaussian(10, rng=42)

    assert k._root.group.only_law.law is DiscreteGaussian


def test_noisyint_discrete_gaussian_explicit_obs_is_used():
    k = NoisyInt.discrete_gaussian(10, obs=-3)

    assert k._obs == -3


def test_noisyint_discrete_gaussian_same_rng_gives_same_obs():
    assert NoisyInt.discrete_gaussian(10, rng=42)._obs == NoisyInt.discrete_gaussian(10, rng=42)._obs


def test_noisyint_discrete_gaussian_plain_scale_yields_an_unknown():
    k = NoisyInt.discrete_gaussian(10, rng=42)

    assert [type(n) for n in random_nodes(k)] == [Unknown]


def test_noisyint_discrete_gaussian_samples_are_integers():
    k = NoisyInt.discrete_gaussian(10, rng=42)
    draws = sample_noisy_values(k, n=200, rng=99)[0].draws

    assert draws.dtype == int


def test_noisyint_discrete_gaussian_samples_have_correct_mean_and_variance():
    k = NoisyInt.discrete_gaussian(20, rng=42)
    draws = sample_noisy_values(k, n=8000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(0.0, abs=1.0)
    assert draws.var() == pytest.approx(400.0, rel=0.1)


def test_noisyint_discrete_gaussian_noisy_scale_propagates_uncertainty():
    sigma = NoisyFloat.gaussian(10.0, 1.0, rng=1)
    k = NoisyInt.discrete_gaussian(sigma, rng=2)
    draws = sample_noisy_values(k, n=4000, rng=99)[0].draws

    assert draws.mean() == pytest.approx(0.0, abs=0.5)
    assert draws.std() == pytest.approx(10.0, abs=1.5)


# ── NoisyInt.discrete_laplace ─────────────────────────────────────────────────

def test_noisyint_discrete_laplace_returns_noisyint_with_int_obs():
    k = NoisyInt.discrete_laplace(10, rng=42)

    assert isinstance(k, NoisyInt)
    assert isinstance(k._obs, int)


def test_noisyint_discrete_laplace_prior_is_its_law():
    k = NoisyInt.discrete_laplace(10, rng=42)

    assert k._root.group.only_law.law is DiscreteLaplace


def test_noisyint_discrete_laplace_same_rng_gives_same_obs():
    assert NoisyInt.discrete_laplace(10, rng=42)._obs == NoisyInt.discrete_laplace(10, rng=42)._obs


def test_noisyint_discrete_laplace_samples_have_correct_mean_and_variance():
    k = NoisyInt.discrete_laplace(20, rng=42)
    draws = sample_noisy_values(k, n=8000, rng=99)[0].draws

    # two-sided geometric with scale 20: variance = 2p/(1-p)^2, p = e^(-1/20)
    p = np.exp(-1 / 20)
    assert draws.mean() == pytest.approx(0.0, abs=1.5)
    assert draws.var() == pytest.approx(2 * p / (1 - p) ** 2, rel=0.1)


def test_noisyint_discrete_laplace_tails_are_heavier_than_gaussian():
    # P(|X| > 4 sd) is ~3.5e-3 for Laplace noise but ~6e-5 for Gaussian;
    # this is what distinguishes the log-density from the Gaussian node's
    k = NoisyInt.discrete_laplace(30, rng=42)
    draws = sample_noisy_values(k, n=20000, rng=99)[0].draws

    assert (np.abs(draws) > 4 * draws.std()).mean() > 1e-3


def test_noisyint_discrete_laplace_respects_truncation_bounds():
    k = NoisyInt.discrete_laplace(10, low=0, high=5, rng=1)
    draws = sample_noisy_values(k, n=500, rng=99)[0].draws

    assert draws.min() >= 0
    assert draws.max() <= 5


def test_mixing_noisy_types_in_one_expression_keeps_every_operand_noisy():
    """A chain of three or more additions used to silently drop operands.

    `bin_op` lifted the right operand with the left's own class, so once the
    running total had promoted to NoisyFloat, each further NoisyInt was
    treated as a plain scalar and sympified down to its observation. The sum
    still looked right; it just had no uncertainty from anything past the
    second term.
    """
    parts = [NoisyInt.discrete_gaussian(5, obs=obs) for obs in (10, 20, 30, 40)]
    total = parts[0]
    for part in parts[1:]:
        total = total + part

    assert len(sources_of([total._root]).unknowns) == len(parts)

    batches = sample_noisy_values(total, *parts, n=300, rng=4)
    assert np.array_equal(batches[0].draws, sum(b.draws for b in batches[1:]))
    assert batches[0].draws.std() > 5


def test_a_noisy_float_times_a_noisy_int_keeps_both_posteriors():
    scale = NoisyFloat.gaussian(2.0, 0.5, rng=1)
    count = NoisyInt.discrete_gaussian(5, obs=100)
    product = scale * count

    assert len(sources_of([product._root]).unknowns) == 2
    a, b, c = sample_noisy_values(product, scale, count, n=300, rng=6)
    assert np.allclose(a.draws, b.draws * c.draws)


def test_noisy_min_and_noisy_max_for_plain_floats_match_python_min_max():
    lo = nv.noisy_min(3.0, -1.5, 8.0)
    hi = nv.noisy_max(3.0, -1.5, 8.0)

    assert isinstance(lo, NoisyFloat)
    assert isinstance(hi, NoisyFloat)
    assert float(lo) == -1.5
    assert float(hi) == 8.0


def test_noisy_min_raises_for_empty_input():
    with pytest.raises(ValueError, match="Requires at least one value"):
        nv.noisy_min()


def test_noisy_max_combines_noisy_value_metadata():
    eps_node = noise.gaussian(0, 1)
    a = 1.0 - value_of(eps_node)
    b = 2.0 * a

    out = nv.noisy_max(a, b)

    assert isinstance(out, NoisyFloat)
    assert float(out) == 2.0
    assert list(sources_of([out._root]).unknowns.values()) == [eps_node]
    draws = sample_noisy_values(a, b, out, n=200, rng=0)
    assert np.allclose(draws[2].draws, np.maximum(draws[0].draws, draws[1].draws))


def test_noisy_min_and_noisy_max_accept_a_single_iterable():
    assert float(nv.noisy_min([3.0, -1.5, 8.0])) == -1.5
    assert float(nv.noisy_max(x for x in (3.0, -1.5, 8.0))) == 8.0
    assert float(nv.noisy_max(np.array([3.0, 8.0]))) == 8.0
    assert float(nv.noisy_min(NoisyFloat.lift(4.0))) == 4.0
    with pytest.raises(ValueError, match="Requires at least one value"):
        nv.noisy_max([])


def test_noisy_min_and_noisy_max_preserve_integer_type():
    a = nv.NoisyInt.lift(4)
    lo, hi = nv.noisy_min(a, 7, 5), nv.noisy_max([a, 7, 5])
    assert isinstance(lo, nv.NoisyInt) and int(lo) == 4
    assert isinstance(hi, nv.NoisyInt) and int(hi) == 7
    assert isinstance(nv.noisy_max(3), nv.NoisyInt)


def test_noisy_min_and_noisy_max_mixing_ints_and_floats_gives_float():
    out = nv.noisy_min(nv.NoisyInt.lift(4), 3.5)
    assert isinstance(out, NoisyFloat) and float(out) == 3.5
    assert float(nv.noisy_max(3.5, nv.NoisyInt.lift(4))) == 4.0


@pytest.mark.parametrize("make", [
    lambda: NoisyFloat.gaussian(0, -1, rng=0),
    lambda: NoisyFloat.laplace(0, 0, rng=0),
    lambda: NoisyInt.discrete_gaussian(-2, rng=0),
    lambda: NoisyInt.discrete_laplace(1, low=5, high=4, rng=0),
])
def test_constructor_draw_refuses_invalid_parameters(make):
    with pytest.raises(ValueError, match="cannot draw"):
        make()


# ── equality ──────────────────────────────────────────────────────────────────

def _probability(event):
    return sample_noisy_values(event, n=100_000, rng=0)[0].draws.mean()


def test_integer_equality_has_the_probability_of_coinciding():
    count = NoisyInt.binomial(4, 0.5, obs=2)
    other = NoisyInt.binomial(4, 0.5, obs=3)
    pmf = scipy.stats.binom.pmf(np.arange(5), 4, 0.5)

    assert bool(count == 2) and not bool(count != 2)
    assert not bool(count == other) and bool(count != other)
    assert _probability(count == 2) == pytest.approx(pmf[2], abs=0.01)
    assert _probability(count != 2) == pytest.approx(1 - pmf[2], abs=0.01)
    assert _probability(2 == count) == pytest.approx(pmf[2], abs=0.01)
    assert _probability(count == other) == pytest.approx((pmf ** 2).sum(), abs=0.01)


def test_equality_and_inequality_are_complementary_in_every_draw():
    a = NoisyInt.discrete_gaussian(2, obs=0)
    b = NoisyInt.discrete_gaussian(2, obs=1)
    eq, ne, a_draws, b_draws = (
        s.draws for s in sample_noisy_values(a == b, a != b, a, b, n=2_000, rng=0))
    np.testing.assert_array_equal(eq, a_draws == b_draws)
    np.testing.assert_array_equal(ne, ~eq)


def test_equality_combines_with_boolean_connectives():
    count = NoisyInt.binomial(2, 0.5, obs=1)
    assert _probability((count == 0) | (count == 2)) == pytest.approx(0.5, abs=0.01)
    assert _probability(~(count == 1)) == pytest.approx(0.5, abs=0.01)


def test_float_equality_of_continuous_values_is_identity():
    x = NoisyFloat.gaussian(0, 1, obs=1.0)
    y = NoisyFloat.gaussian(0, 1, obs=1.0)
    assert bool(x == y)                      # the observations agree ...
    assert _probability(x == y) == 0.0       # ... but the true values do not
    assert _probability(x != y) == 1.0
    assert _probability(x == x) == 1.0
    assert _probability(x != x) == 0.0


def test_float_equality_sees_point_masses():
    x = NoisyFloat.gaussian(0, 1, obs=1.0)
    assert _probability(nv.noisy_max(x, 0.0) == 0) == pytest.approx(0.5, abs=0.01)


def test_tolerance_absorbs_rounding_error_that_equality_does_not():
    x = NoisyFloat.gaussian(0, 1, obs=1.0)
    roundtrip = x.exp().log()
    assert _probability(roundtrip == x) < 1.0
    assert _probability(abs(roundtrip - x) < 1e-9) == 1.0


def _correlated_events():
    x = NoisyFloat.gaussian(0, 1, obs=1.0)
    y = NoisyFloat.gaussian(0, 1, obs=-2.0)
    return x > 0, (x + y) > 0


def test_bool_equality_is_agreement_in_every_draw():
    p, q = _correlated_events()
    assert isinstance(p == q, NoisyBool) and isinstance(p != q, NoisyBool)
    assert not bool(p == q) and bool(p != q)
    eq, ne, p_draws, q_draws = (
        s.draws for s in sample_noisy_values(p == q, p != q, p, q, n=20_000, rng=0))
    np.testing.assert_array_equal(eq, p_draws == q_draws)
    np.testing.assert_array_equal(ne, p_draws != q_draws)
    assert eq.mean() == pytest.approx(0.75, abs=0.02)


def test_bool_equality_with_itself_and_its_negation():
    p, _ = _correlated_events()
    assert _probability(p == p) == 1.0
    assert _probability(p == ~p) == 0.0
    assert _probability(p != ~p) == 1.0


@pytest.mark.parametrize("true, false", [(True, False), (1, 0), (np.True_, np.False_)])
def test_bool_equality_with_a_constant(true, false):
    p, _ = _correlated_events()
    same, negated, p_draws = (
        s.draws for s in sample_noisy_values(p == true, p == false, p, n=2_000, rng=0))
    np.testing.assert_array_equal(same, p_draws)
    np.testing.assert_array_equal(negated, ~p_draws)


def test_comparing_numbers_with_booleans_is_refused():
    p, _ = _correlated_events()
    for number in (NoisyFloat.lift(1.0), NoisyInt.lift(1)):
        for compare in (lambda: number == p, lambda: p == number,
                        lambda: number != p, lambda: p != number,
                        lambda: number == True, lambda: number != np.False_):
            with pytest.raises(TypeError, match="Cannot compare"):
                compare()


@pytest.mark.parametrize("value", [5, 0.5, None, "yes"])
def test_bool_lift_refuses_non_booleans(value):
    with pytest.raises(TypeError, match="Expected a boolean"):
        NoisyBool.lift(value)
    with pytest.raises(TypeError, match="Expected a boolean"):
        NoisyBool.lift(True) == value


def test_bool_has_no_ordering_or_hash():
    p, q = _correlated_events()
    with pytest.raises(TypeError):
        p < q
    with pytest.raises(TypeError, match="unhashable"):
        hash(p)


# ── observe and draw ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("cls, law", [
    (NoisyFloat, Gaussian), (NoisyFloat, Laplace), (NoisyFloat, DiscreteGaussian),
    (NoisyInt, DiscreteGaussian), (NoisyInt, DiscreteLaplace),
])
def test_observe_centres_the_posterior_on_the_observation(cls, law):
    x = cls.observe(72, law, scale=3)
    draws = sample_noisy_values(x, n=50_000, rng=0)[0].draws
    expected = law.sample(law.Params(loc=0, scale=3),
                          default_rng(1), size=(50_000,))
    assert type(x) is cls and float(x) == 72
    assert draws.mean() == pytest.approx(72, abs=0.1)
    assert draws.std() == pytest.approx(expected.std(), rel=0.03)


def test_observe_subtracts_the_noise():
    # noise that is always positive means the true value is below the observation
    x = NoisyFloat.observe(10.0, Gaussian, scale=1, loc=5, low=2)
    draws = sample_noisy_values(x, n=20_000, rng=0)[0].draws
    assert draws.max() <= 8
    assert draws.mean() == pytest.approx(5, abs=0.05)


def test_observe_accepts_a_noisy_scale():
    scale = NoisyFloat.gaussian(3, 1, low=1, high=5, obs=3.0)
    x = NoisyFloat.observe(10.0, Gaussian, scale=scale)
    draws, scales = (s.draws for s in sample_noisy_values(x, scale, n=50_000, rng=0))
    assert ((draws - 10) / scales).std() == pytest.approx(1, abs=0.02)
    assert float(NoisyFloat.draw(10.0, Gaussian, scale=scale, rng=0)) != 10.0


def test_an_observed_value_is_an_unknown_with_one_measurement():
    x = NoisyFloat.observe(10.0, Gaussian, scale=2)
    assert isinstance(x._root, Unknown)
    (factor,) = x._root.group.factors
    assert (factor.obs, factor.law, factor.params.scale) == (10.0, Gaussian, 2)


def test_only_a_noisy_parameter_makes_a_draw():
    scale = NoisyFloat.gaussian(3, 1, low=1, obs=3.0)
    x = NoisyFloat.observe(10.0, Gaussian, scale=scale)
    assert [type(n) for n in random_nodes(x)] == [Unknown, Draw]
    fixed = NoisyFloat.observe(10.0, Gaussian, scale=NoisyFloat.lift(3))
    assert [type(n) for n in random_nodes(fixed)] == [Unknown]
    with pytest.raises(NotImplementedError, match="other noisy values"):
        nv.assume_between(x, 0)


def test_whole_number_noise_around_a_fraction():
    x = NoisyFloat.observe(10.25, DiscreteGaussian, scale=2)
    nv.assume_between(x, 8, 12)
    draws = sample_noisy_values(x, n=2000, rng=0)[0].draws
    assert set(draws.tolist()) == {8.25, 9.25, 10.25, 11.25}


def test_truncated_noise_with_a_noisy_parent_is_truncated_given_it():
    # the range restricts the child draw by draw; it says nothing about the parent
    parent = NoisyFloat.gaussian(0, 1, obs=0.0)
    child = NoisyFloat.gaussian(parent, 1, low=0, obs=1.0)
    p, c = (s.draws for s in sample_noisy_values(parent, child, n=20_000, rng=0))
    assert c.min() >= 0
    assert p.mean() == pytest.approx(0, abs=0.03)
    assert np.corrcoef(p, c)[0, 1] > 0.3


def test_noise_bounds_must_be_plain_numbers():
    with pytest.raises(TypeError, match="plain numbers"):
        NoisyFloat.gaussian(0, 1, low=NoisyFloat.gaussian(0, 1, obs=0.0), obs=1.0)


def test_draw_forwards_noise_parameters_and_seed():
    a = NoisyInt.draw(50, DiscreteGaussian, scale=4, rng=3)
    b = NoisyInt.draw(50, DiscreteGaussian, scale=4, rng=3)
    assert type(a) is NoisyInt and int(a) == int(b)
    draws = sample_noisy_values(a, n=20_000, rng=0)[0].draws
    assert draws.mean() == pytest.approx(int(a), abs=0.2)


@pytest.mark.parametrize("call, error", [
    (lambda: NoisyInt.observe(72, Gaussian, scale=3), ValueError),
    (lambda: NoisyInt.draw(72, Laplace, scale=3), ValueError),
    (lambda: NoisyInt.observe(72.5, DiscreteGaussian, scale=3), ValueError),
    (lambda: NoisyFloat.observe(72, "gaussian", scale=3), TypeError),
    (lambda: NoisyFloat.observe(72, Gaussian), TypeError),
    (lambda: NoisyFloat.observe(72, Gaussian, sigma=3), TypeError),
    (lambda: NoisyFloat.observe(72, noise.gaussian(0, 1)), TypeError),
])
def test_observe_and_draw_refuse_bad_noise(call, error):
    with pytest.raises(error):
        call()


@pytest.mark.parametrize("combine, expected", [
    (lambda x: x + 1.5, 5.5), (lambda x: 1.5 + x, 5.5), (lambda x: x - 0.5, 3.5),
    (lambda x: x * 0.5, 2.0), (lambda x: x / 2.5, 1.6), (lambda x: x ** 0.5, 2.0),
    (lambda x: x ** -1, 0.25), (lambda x: 2.5 ** x, 39.0625), (lambda x: x < 4.5, True),
    (lambda x: x == 4.5, False), (lambda x: nv.noisy_max(x, 4.5), 4.5),
])
def test_an_integer_and_a_plain_float_combine_without_rounding(combine, expected):
    # The float used to be cut to an integer in the observation, not in draws
    result = combine(NoisyInt.lift(4))
    assert result._obs == expected
    assert np.all(sample_noisy_values(result, n=3, rng=0)[0].draws == expected)


def test_large_integers_stay_exact():
    x = NoisyInt.lift(10 ** 12)
    assert int(x * x + 1) == 10 ** 24 + 1
