import itertools
import math

import numpy as np
import pytest

import noisyvalue as nv
from noisyvalue import DiscreteGaussian, DiscreteLaplace
from noisyvalue.factors import (
    Between, Contradiction, Equal, Linear, Measured, Model, Pmf, Prior, Sum,
    Unbounded, learn_prior)

DIE = Pmf(np.arange(1, 7), np.full(6, 1 / 6))


def brute_force(factors_by_variable, linear, variables, ranges):
    """Marginals by enumerating every combination of values."""
    joint = {}
    for combo in itertools.product(*(range(lo, hi + 1) for lo, hi in ranges)):
        value = dict(zip(variables, combo))
        weight = 1.0
        for v in variables:
            for f in factors_by_variable[v]:
                weight *= float(f.weights(np.array(value[v])))
        for f in linear:
            total = sum(s * value[v] for v, s in f.terms.items())
            weight *= f.low <= total <= f.high
        joint[combo] = weight
    total = sum(joint.values())
    marginals = []
    for i, (lo, hi) in enumerate(ranges):
        p = np.zeros(hi - lo + 1)
        for combo, w in joint.items():
            p[combo[i] - lo] += w / total
        marginals.append(p)
    return marginals


def test_two_dice_sum_to_a_triangle():
    m = Model()
    a, b, total = m.variable("a"), m.variable("b"), m.variable("total")
    m.add(Prior(a, DIE), Prior(b, DIE), Sum(total, [a, b]))
    marginal = m.marginal(total)
    assert list(marginal.values) == list(range(2, 13))
    np.testing.assert_allclose(marginal.probabilities * 36, [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1])


def test_measured_alone_is_the_flat_posterior_of_observe():
    m = Model()
    x = m.variable("x")
    m.add(Measured(x, 72, DiscreteGaussian, scale=3))
    marginal = m.marginal(x)
    assert marginal.mean == pytest.approx(72)
    assert marginal.sd == pytest.approx(3, rel=1e-3)
    draws = nv.sample_noisy_values(
        nv.NoisyInt.observe(72, DiscreteGaussian, scale=3), n=40000, rng=0)[0]
    assert marginal.mean == pytest.approx(float(np.mean(draws.draws)), abs=0.1)


def test_between_truncates():
    m = Model()
    x = m.variable("x")
    m.add(Measured(x, 1, DiscreteGaussian, scale=3), Between(x, 0, math.inf))
    marginal = m.marginal(x)
    assert marginal.values.min() == 0
    assert marginal.probability(-math.inf, -1) == 0


def test_measured_sum_matches_enumeration():
    m = Model()
    total, a, b = m.variable("total"), m.variable("a"), m.variable("b")
    m.add(Measured(total, 10, DiscreteLaplace, scale=1),
          Measured(a, 2, DiscreteGaussian, scale=2), Between(a, 0, 20),
          Measured(b, 5, DiscreteGaussian, scale=2), Between(b, 0, 20),
          Sum(total, [a, b]))
    variables = [total, a, b]
    unary = {v: m.factors_of(v)[:-1] for v in variables}
    expected = brute_force(unary, [m.factors_of(a)[-1]], variables, [(0, 40), (0, 20), (0, 20)])
    for v, (lo, p) in zip(variables, [(0, expected[0]), (0, expected[1]), (0, expected[2])]):
        marginal = m.marginal(v)
        full = np.zeros(len(p))
        full[marginal.values - lo] = marginal.probabilities
        np.testing.assert_allclose(full, p, atol=1e-10)


def test_range_factor_matches_enumeration():
    m = Model()
    a, b = m.variable("a"), m.variable("b")
    m.add(Prior(a, DIE), Prior(b, DIE), Linear({a: 1, b: -1}, 1, math.inf))
    expected = brute_force({a: m.factors_of(a)[:1], b: m.factors_of(b)[:1]},
                           [m.factors_of(a)[1]], [a, b], [(1, 6), (1, 6)])
    np.testing.assert_allclose(m.marginal(a).probabilities, expected[0][1:])
    np.testing.assert_allclose(m.marginal(b).probabilities, expected[1][:-1])


def test_unmeasured_total_gets_the_prior_its_parts_imply():
    # Flat blocks known to be at least 0 imply a total far from their measurements
    m = Model()
    blocks = m.variables("block", 18)
    total = m.variable("total")
    for block in blocks:
        m.add(Measured(block, 35, DiscreteGaussian, scale=89), Between(block, 0, math.inf))
    m.add(Sum(total, blocks))
    assert m.marginal(total).mean > 1400
    m.add(Measured(total, 630, DiscreteGaussian, scale=1.75))
    assert m.marginal(total).mean == pytest.approx(630, abs=0.5)
    assert sum(m.marginal(b).mean for b in blocks) == pytest.approx(630, abs=0.5)


def test_agrees_with_assume_sum():
    m = Model()
    total, parts = m.variable("total"), m.variables("part", 3)
    m.add(Measured(total, 30, DiscreteGaussian, scale=1))
    old_total = nv.NoisyInt.observe(30, DiscreteGaussian, scale=1)
    old_parts = []
    for part, obs in zip(parts, (4, 12, 9)):
        m.add(Measured(part, obs, DiscreteGaussian, scale=5), Between(part, 0, math.inf))
        old = nv.NoisyInt.observe(obs, DiscreteGaussian, scale=5)
        nv.assume_between(old, 0, math.inf)
        old_parts.append(old)
    m.add(Sum(total, parts))
    nv.assume_sum(old_total, old_parts)
    draws = nv.sample_float_array(old_parts, n=40000, rng=0)
    for part, row in zip(parts, draws):
        assert m.marginal(part).mean == pytest.approx(row.mean(), abs=0.1)


def test_samples_are_joint_and_follow_the_marginals():
    m = Model()
    total, parts = m.variable("total"), m.variables("part", 4)
    m.add(Measured(total, 40, DiscreteGaussian, scale=2))
    for part in parts:
        m.add(Measured(part, 10, DiscreteGaussian, scale=6), Between(part, 0, math.inf))
    m.add(Sum(total, parts))
    alone = m.variable("alone")
    m.add(Prior(alone, DIE))
    draws = m.sample(50000, rng=1)
    np.testing.assert_array_equal(draws[total], sum(draws[p] for p in parts))
    assert draws[parts[0]].dtype == np.int64
    for v in (parts[0], alone):
        marginal = m.marginal(v)
        assert draws[v].mean() == pytest.approx(marginal.mean, abs=0.05 * marginal.sd)
    only = m.sample(10, rng=1, variables=[alone])
    assert list(only) == [alone]


def test_equal_ties_two_measurements():
    m = Model()
    a, b = m.variable("a"), m.variable("b")
    m.add(Measured(a, 10, DiscreteGaussian, scale=4),
          Measured(b, 20, DiscreteGaussian, scale=4), Equal(a, b))
    marginal = m.marginal(a)
    assert marginal.mean == pytest.approx(15, abs=0.01)
    assert marginal.sd == pytest.approx(4 / math.sqrt(2), rel=0.01)


def test_a_loop_is_refused_and_nothing_is_added():
    m = Model()
    a, b, c = m.variables("v", 3)
    m.add(Sum(a, [b, c]))
    with pytest.raises(ValueError, match="loop"):
        m.add(Prior(a, DIE), Equal(b, c))
    assert m.factors_of(a) == m.factors_of(b)[:1]


def test_unbounded_variable_is_reported():
    m = Model()
    a, b, total = m.variables("v", 3)
    m.add(Measured(a, 5, DiscreteGaussian, scale=1), Sum(total, [a, b]))
    with pytest.raises(Unbounded, match="could be any size"):
        m.marginal(total)


def test_contradiction_names_the_factor():
    m = Model()
    a, b, total = m.variables("v", 3)
    m.add(Prior(a, DIE), Prior(b, DIE), Between(total, 20, 30))
    with pytest.raises(Contradiction, match="v_1|v_2|v_3"):
        m.add(Sum(total, [a, b]))
    assert len(m.factors_of(total)) == 1
    assert m.marginal(a).mean == pytest.approx(3.5)
    # Unchecked, the contradiction shows when solving
    m.add(Sum(total, [a, b]), check=False)
    with pytest.raises(Contradiction):
        m.marginal(a)


def test_variables_belong_to_their_model():
    m, other = Model(), Model()
    with pytest.raises(ValueError, match="not a variable"):
        m.add(Prior(other.variable("x"), DIE))
    m.variable("x")
    with pytest.raises(ValueError, match="already"):
        m.variable("x")


def test_learn_prior_recovers_a_two_point_population():
    rng = np.random.default_rng(0)
    truth = rng.choice([0, 200], size=2000)
    m = Model()
    xs = m.variables("x", len(truth))
    for x, t in zip(xs, truth):
        m.add(Measured(x, int(t + round(rng.normal(0, 30))), DiscreteGaussian, scale=30))
    pmf = learn_prior(m, xs)
    prior = Prior(xs[0], pmf)
    assert float(prior.weights(np.arange(0, 30)).sum()) == pytest.approx(0.5, abs=0.08)
    assert float(prior.weights(np.arange(150, 260)).sum()) == pytest.approx(0.5, abs=0.08)
    np.testing.assert_allclose(pmf.weights.sum(), 1)
