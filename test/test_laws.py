import dataclasses

import numpy as np
import pytest
import sympy as sp

from noisyvalue.laws import Binomial
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.laws import DiscreteLaplace
from noisyvalue.laws import Gaussian
from noisyvalue.laws import GaussianCensored
from noisyvalue.laws import Laplace
from noisyvalue.laws import LocationScale


def test_params_are_the_dataclass_fields_in_order():
    params = LocationScale(loc=1, scale=2, low=-sp.oo, high=sp.oo)
    assert params.as_dict() == {"loc": 1, "scale": 2, "low": -sp.oo, "high": sp.oo}
    censored = GaussianCensored.Params(cutoff=5, scale=2, low=0, high=sp.oo)
    assert list(censored.as_dict()) == ["cutoff", "scale", "low", "high"]


def test_params_are_frozen_and_replace_returns_a_copy():
    params = LocationScale(loc=1, scale=2, low=-sp.oo, high=sp.oo)
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.loc = 3
    moved = params.replace(loc=3)
    assert (params.loc, moved.loc, moved.scale) == (1, 3, 2)
    assert type(moved) is LocationScale


def test_params_map_applies_to_every_parameter():
    params = LocationScale(loc=1, scale=2, low=-sp.oo, high=sp.oo).map(float)
    assert type(params) is LocationScale
    assert params.as_dict() == {"loc": 1.0, "scale": 2.0, "low": -np.inf, "high": np.inf}


def test_bounds_are_required():
    with pytest.raises(TypeError):
        LocationScale(loc=0, scale=1)


def test_describe_names_the_law_and_its_parameters():
    params = Binomial.Params(trials=10, prob=0.5)
    assert Binomial.describe(params) == "Binomial(trials=10, prob=0.5)"


def test_scalar_params_give_a_0d_draw():
    rng = np.random.default_rng(0)
    for law, params in (
            (Gaussian, dict(loc=0, scale=1, low=-sp.oo, high=sp.oo)),
            (Laplace, dict(loc=0, scale=1, low=0, high=sp.oo)),
            (Binomial, dict(trials=10, prob=0.5)),
            (DiscreteGaussian, dict(loc=0, scale=3, low=-sp.oo, high=sp.oo)),
            (GaussianCensored, dict(cutoff=5, scale=2, low=0, high=sp.oo))):
        draw = law.sample(law.Params(**params), rng)
        assert draw.shape == ()
        assert np.isfinite(draw)


def test_size_broadcasts_constant_params_to_independent_draws():
    rng = np.random.default_rng(0)
    params = LocationScale(loc=0, scale=3, low=-sp.oo, high=sp.oo)
    for law in (Gaussian, DiscreteGaussian):
        draws = law.sample(params, rng, size=500)
        assert draws.shape == (500,)
        assert len(np.unique(draws)) > 1


def test_sample_broadcasts_scalar_against_array_params():
    rng = np.random.default_rng(0)
    loc = np.array([0.0, 100.0, 200.0])
    params = LocationScale(loc=loc, scale=1.0, low=-np.inf, high=np.inf)
    for law in (Gaussian, Laplace):
        draws = law.sample(params, rng)
        assert draws.shape == (3,)
        assert np.all(np.abs(draws - loc) < 30)


def test_grouped_lattice_sampling_draws_each_row_from_its_own_params():
    rng = np.random.default_rng(0)
    loc = np.repeat([0.0, 1000.0, 5000.0], 2000)
    scale = np.where(loc == 5000.0, -1.0, 2.0)   # last group is invalid
    params = LocationScale(loc=loc, scale=scale, low=-np.inf, high=np.inf)
    draws = DiscreteGaussian.sample(params, rng)
    assert draws.shape == loc.shape
    assert np.all(np.abs(draws[:2000]) < 20)
    assert np.all(np.abs(draws[2000:4000] - 1000) < 20)
    assert np.all(np.isnan(draws[4000:]))
    assert np.all(draws[:4000] == np.round(draws[:4000]))


def test_grouped_lattice_sampling_preserves_row_order_when_groups_interleave():
    rng = np.random.default_rng(0)
    loc = np.tile([0.0, 1000.0], 500)
    params = LocationScale(loc=loc, scale=1.0, low=-np.inf, high=np.inf)
    draws = DiscreteGaussian.sample(params, rng)
    assert np.all(np.abs(draws - loc) < 10)


def test_censored_sampling_respects_support_per_row():
    rng = np.random.default_rng(0)
    low = np.repeat([0.0, 50.0], 1000)
    params = GaussianCensored.Params(cutoff=10.0, scale=2.0, low=low, high=np.inf)
    draws = GaussianCensored.sample(params, rng)
    assert np.all(draws >= low)
    assert np.all(draws[:1000] <= 10 + 30)
    # an unbounded-below censored posterior is improper, so it yields NaN
    improper = params.replace(low=-np.inf)
    assert np.isnan(GaussianCensored.sample(improper, rng))


@pytest.mark.parametrize("law", [DiscreteGaussian, DiscreteLaplace])
def test_lattice_quantiles_are_integers_within_the_truncation(law):
    params = LocationScale(loc=2, scale=10, low=0, high=sp.oo)
    q = law.quantile(params, np.array([0.0, 0.01, 0.5, 0.99, 1.0]))
    assert np.all(q == np.round(q))
    assert np.all(q >= 0)
    assert np.all(np.diff(q) >= 0)
    # truncating at 0 pushes mass right of loc
    assert law.quantile(params, 0.5) > 2


def test_lattice_quantiles_match_the_sampled_law():
    rng = np.random.default_rng(0)
    params = LocationScale(loc=5, scale=3, low=0, high=20)
    draws = DiscreteLaplace.sample(params, rng, size=20000)
    for u in [0.1, 0.5, 0.9]:
        assert abs(DiscreteLaplace.quantile(params, u) - np.quantile(draws, u)) <= 1


def test_lattice_quantiles_refuse_invalid_params():
    params = LocationScale(loc=0, scale=1, low=5, high=1)
    with pytest.raises(ValueError, match="DiscreteGaussian"):
        DiscreteGaussian.quantile(params, 0.5)
