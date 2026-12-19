import math

import numpy as np
import pytest

import noisyvalue as nv
from noisyvalue import DiscreteGaussian
from noisyvalue.factored import (
    Quantity, assume_alike, assume_between, assume_equal, assume_prior,
    assume_sum, assume_sums, observe, sample)
from noisyvalue.factors import Contradiction, Pmf


def test_observe_is_a_variable_with_one_factor():
    x = observe(72, DiscreteGaussian, scale=3)
    assert repr(x) == "~72"
    (v,) = x.terms
    assert "Measured" in v.model.describe(v)
    assert x.marginal().mean == pytest.approx(72)


def test_assume_between_truncates_in_place():
    x = observe(1, DiscreteGaussian, scale=3)
    y = x + 10
    assume_between(x, 0, math.inf)
    assert sample(y, n=2000, rng=0).min() >= 10


def test_computed_values_can_be_negative():
    a = observe(3, DiscreteGaussian, scale=1)
    b = observe(10, DiscreteGaussian, scale=1)
    difference = a - b
    assert difference.obs == -7
    assert sample(difference, n=2000, rng=0).mean() == pytest.approx(-7, abs=0.2)


def test_assume_sum_agrees_with_today():
    obs = (4, 12, 9)
    total = observe(30, DiscreteGaussian, scale=1)
    parts = [observe(o, DiscreteGaussian, scale=5) for o in obs]
    for part in parts:
        assume_between(part, 0, math.inf)
    assume_sum(total, parts)

    old_total = nv.NoisyInt.observe(30, DiscreteGaussian, scale=1)
    old_parts = [nv.NoisyInt.observe(o, DiscreteGaussian, scale=5) for o in obs]
    for part in old_parts:
        nv.assume_between(part, 0, math.inf)
    nv.assume_sum(old_total, old_parts)

    old = nv.sample_float_array(old_parts, n=40000, rng=0).mean(axis=1)
    new = [p.marginal().mean for p in parts]
    np.testing.assert_allclose(new, old, atol=0.1)
    draws = sample(total, *parts, n=1000, rng=0)
    np.testing.assert_array_equal(draws[0], draws[1:].sum(axis=0))


def test_assume_equal_on_computed_values():
    a, b, c, d = (observe(o, DiscreteGaussian, scale=2) for o in (10, 5, 9, 4))
    assume_equal(a - b, c - d)
    draws = sample(a, b, c, d, n=2000, rng=0)
    np.testing.assert_array_equal(draws[0] - draws[1], draws[2] - draws[3])


def test_assume_sums_by_key_is_all_or_none():
    totals = {k: observe(20, DiscreteGaussian, scale=1) for k in "ab"}
    parts = {k: [observe(10, DiscreteGaussian, scale=3) for _ in range(2)] for k in "ab"}
    assume_sums(totals, parts)
    draws = sample(totals["a"], *parts["a"], n=500, rng=0)
    np.testing.assert_array_equal(draws[0], draws[1] + draws[2])

    # Tying a part of one sum to a part of the same sum closes a loop
    with pytest.raises(ValueError, match="loop"):
        assume_sums({"c": parts["b"][0], "d": parts["a"][0]},
                    {"c": [observe(1, DiscreteGaussian, scale=1)], "d": [parts["a"][1]]})
    (v,) = parts["b"][0].terms
    assert len(v.model.factors_of(v)) == 2


def test_contradiction_changes_nothing():
    a = observe(5, DiscreteGaussian, scale=1)
    assume_between(a, 0, 10)
    with pytest.raises(Contradiction):
        assume_between(a, 20, 30)
    assert a.marginal().mean == pytest.approx(5, abs=0.01)


def test_assume_prior_and_alike():
    die = Pmf(np.arange(1, 7), np.full(6, 1 / 6))
    x = observe(9, DiscreteGaussian, scale=100)
    assume_prior(x, die)
    assert x.marginal().values.max() == 6

    rng = np.random.default_rng(0)
    truth = rng.choice([0, 200], size=1000)
    values = [observe(int(t + round(rng.normal(0, 30))), DiscreteGaussian, scale=30)
              for t in truth]
    assume_alike(values)
    means = np.array([v.marginal().mean for v in values[:200]])
    flat = np.array([v.obs for v in values[:200]])
    assert np.abs(means - truth[:200]).mean() < np.abs(flat - truth[:200]).mean()


def test_only_coefficients_of_one():
    a = observe(5, DiscreteGaussian, scale=1)
    with pytest.raises(NotImplementedError):
        assume_between(a + a, 0, 10)
    assert isinstance(a + 1, Quantity)
