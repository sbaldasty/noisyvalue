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


def test_params_are_the_dataclass_fields_in_order():
    law = Gaussian(loc=1, scale=2, low=-sp.oo, high=sp.oo)
    assert law.params == {"loc": 1, "scale": 2, "low": -sp.oo, "high": sp.oo}
    assert list(GaussianCensored(cutoff=5, scale=2, low=0, high=sp.oo).params) == [
        "cutoff", "scale", "low", "high"]


def test_laws_are_frozen_and_replace_returns_a_copy():
    law = Gaussian(loc=1, scale=2, low=-sp.oo, high=sp.oo)
    with pytest.raises(dataclasses.FrozenInstanceError):
        law.loc = 3
    moved = law.replace(loc=3)
    assert (law.loc, moved.loc, moved.scale) == (1, 3, 2)
    assert type(moved) is Gaussian


def test_bounds_are_required():
    with pytest.raises(TypeError):
        Gaussian(loc=0, scale=1)


def test_scalar_params_give_a_0d_draw():
    rng = np.random.default_rng(0)
    for law in (Gaussian(loc=0, scale=1, low=-sp.oo, high=sp.oo),
                Laplace(loc=0, scale=1, low=0, high=sp.oo),
                Binomial(trials=10, prob=0.5),
                DiscreteGaussian(loc=0, scale=3, low=-sp.oo, high=sp.oo),
                GaussianCensored(cutoff=5, scale=2, low=0, high=sp.oo)):
        draw = law.sample(rng)
        assert draw.shape == ()
        assert np.isfinite(draw)


def test_size_broadcasts_constant_params_to_independent_draws():
    rng = np.random.default_rng(0)
    for law in (Gaussian(loc=0, scale=1, low=-sp.oo, high=sp.oo),
                DiscreteGaussian(loc=0, scale=3, low=-sp.oo, high=sp.oo)):
        draws = law.sample(rng, size=500)
        assert draws.shape == (500,)
        assert len(np.unique(draws)) > 1


def test_sample_broadcasts_scalar_against_array_params():
    rng = np.random.default_rng(0)
    loc = np.array([0.0, 100.0, 200.0])
    for cls in (Gaussian, Laplace):
        draws = cls(loc=loc, scale=1.0, low=-np.inf, high=np.inf).sample(rng)
        assert draws.shape == (3,)
        assert np.all(np.abs(draws - loc) < 30)


def test_grouped_lattice_sampling_draws_each_row_from_its_own_params():
    rng = np.random.default_rng(0)
    loc = np.repeat([0.0, 1000.0, 5000.0], 2000)
    scale = np.where(loc == 5000.0, -1.0, 2.0)   # last group is invalid
    draws = DiscreteGaussian(loc=loc, scale=scale, low=-np.inf, high=np.inf).sample(rng)
    assert draws.shape == loc.shape
    assert np.all(np.abs(draws[:2000]) < 20)
    assert np.all(np.abs(draws[2000:4000] - 1000) < 20)
    assert np.all(np.isnan(draws[4000:]))
    assert np.all(draws[:4000] == np.round(draws[:4000]))


def test_grouped_lattice_sampling_preserves_row_order_when_groups_interleave():
    rng = np.random.default_rng(0)
    loc = np.tile([0.0, 1000.0], 500)
    draws = DiscreteGaussian(loc=loc, scale=1.0, low=-np.inf, high=np.inf).sample(rng)
    assert np.all(np.abs(draws - loc) < 10)


def test_censored_sampling_respects_support_per_row():
    rng = np.random.default_rng(0)
    low = np.repeat([0.0, 50.0], 1000)
    draws = GaussianCensored(cutoff=10.0, scale=2.0, low=low, high=np.inf).sample(rng)
    assert np.all(draws >= low)
    assert np.all(draws[:1000] <= 10 + 30)
    # an unbounded-below censored posterior is improper, so it yields NaN
    improper = GaussianCensored(cutoff=10.0, scale=2.0, low=-np.inf, high=np.inf)
    assert np.isnan(improper.sample(rng))


@pytest.mark.parametrize("law_cls", [DiscreteGaussian, DiscreteLaplace])
def test_lattice_quantiles_are_integers_within_the_truncation(law_cls):
    law = law_cls(loc=2, scale=10, low=0, high=sp.oo)
    q = law.quantile(np.array([0.0, 0.01, 0.5, 0.99, 1.0]))
    assert np.all(q == np.round(q))
    assert np.all(q >= 0)
    assert np.all(np.diff(q) >= 0)
    # truncating at 0 pushes mass right of loc
    assert law.quantile(0.5) > 2


def test_lattice_quantiles_match_the_sampled_law():
    rng = np.random.default_rng(0)
    law = DiscreteLaplace(loc=5, scale=3, low=0, high=20)
    draws = law.sample(rng, size=20000)
    for u in [0.1, 0.5, 0.9]:
        assert abs(law.quantile(u) - np.quantile(draws, u)) <= 1


def test_lattice_quantiles_refuse_invalid_params():
    law = DiscreteGaussian(loc=0, scale=1, low=5, high=1)
    with pytest.raises(ValueError, match="DiscreteGaussian"):
        law.quantile(0.5)
