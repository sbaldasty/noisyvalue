"""Priors that depend on another unknown, compared with trying all possible values."""
import numpy as np
import pytest
from scipy.stats import nbinom, poisson

import noisyvalue as nv
from noisyvalue import DiscreteGaussian, NoisyInt, explain, sample_noisy_values
from noisyvalue.factors import Conditional
from noisyvalue.groups import suppressed
from noisyvalue.solvers import MixtureSolver, PropagationSolver, solve

K = np.arange(12)
SIZES = [0.25, 1, 4], [0.3, 0.4, 0.3]


def _counts(mean):
    return K, nbinom.pmf(K, 1.5, 1.5 / (1.5 + mean))


def _observe(obs, scale):
    return NoisyInt.observe(obs, DiscreteGaussian, scale=scale)


def _enumerate(obs, scale, expected, exact=(), noisy=()):
    """The mean and covariance of counts that share a size, from every combination of values.
    `exact` has pairs of coefficients and a total, `noisy` also the scale of its noise."""
    x = np.stack(np.meshgrid(*[K] * len(obs), indexing="ij")).reshape(len(obs), -1)
    p = 0
    for size, weight in zip(*SIZES):
        q = weight
        for value, e in zip(x, expected):
            row = _counts(e * size)[1]
            q = q * (row / row.sum())[value]
        p = p + q
    for value, o in zip(x, obs):
        p = p * np.exp(-0.5 * ((value - o) / scale) ** 2)
    for coefficients, total in exact:
        p = p * (np.array(coefficients) @ x == total)
    for coefficients, total, sd in noisy:
        p = p * np.exp(-0.5 * ((np.array(coefficients) @ x - total) / sd) ** 2)
    p = p / p.sum()
    mean = x @ p
    return mean, (x * p) @ x.T - np.outer(mean, mean)


def _model(obs, scale, expected, exact=(), noisy=()):
    values = [_observe(o, scale) for o in obs]
    nv.assume_shared_size(values, expected, SIZES, _counts)
    for coefficients, total in exact:
        nv.assume_sum(total, [v for v, c in zip(values, coefficients) if c])
    for coefficients, total, sd in noisy:
        nv.assume_sum(_observe(total, sd), [v for v, c in zip(values, coefficients) if c])
    return values


def _moments(solver, values):
    group = values[0]._root.group
    names = [v._root.name for v in values]
    draws = solver.solve(group, names).draw(np.random.default_rng(0), 200_000)
    x = np.array([draws[name] for name in names])
    return x.mean(1), np.cov(x)


CASES = {
    "alone": dict(obs=[5, 2, 1, -1], scale=3, expected=[2, 2, 0.5, 0.1]),
    "noisy total": dict(obs=[5, 2, 1, -1], scale=3, expected=[2, 2, 0.5, 0.1],
                        noisy=[([1, 1, 1, 1], 12, 1.0)]),
    "sharp total of vague counts": dict(obs=[1, 3, -4], scale=6, expected=[1, 1, 1],
                                        noisy=[([1, 1, 1], 14, 1.0)]),
    "exact total": dict(obs=[5, 2, 1, -1, 1], scale=3, expected=[2, 2, 0.5, 0.1, 1],
                        exact=[([1, 1, 1, 1, 1], 10)]),
}
ROWS_AND_COLUMNS = dict(obs=[5, 2, 1, -1], scale=3, expected=[2, 2, 0.5, 0.1], noisy=[
    ([1, 1, 0, 0], 9, 2.0), ([0, 0, 1, 1], 0, 2.0), ([1, 0, 1, 0], 4, 2.0), ([0, 1, 0, 1], 5, 2.0)])


@pytest.mark.parametrize("case", CASES)
def test_trying_each_size_is_exact(case):
    mean, covariance = _enumerate(**CASES[case])
    found = _moments(MixtureSolver, _model(**CASES[case]))
    np.testing.assert_allclose(found[0], mean, atol=0.03)
    np.testing.assert_allclose(found[1], covariance, atol=0.08)


def test_moments_without_draws_are_exact():
    case = CASES["exact total"]
    mean, covariance = _enumerate(**case)
    for i, value in enumerate(_model(**case)):
        found = solve(value._root.group, [value._root.name]).moments
        assert found == pytest.approx((mean[i], covariance[i, i]), rel=1e-6)


@pytest.mark.parametrize("case", [*CASES, "rows and columns"])
def test_gaussians_in_place_of_priors_come_close(case):
    case = CASES.get(case, ROWS_AND_COLUMNS)
    mean, covariance = _enumerate(**case)
    found = _moments(PropagationSolver, _model(**case))
    sd = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose((found[0] - mean) / sd, 0, atol=0.04)
    np.testing.assert_allclose(np.sqrt(np.diag(found[1])) / sd, 1, atol=0.04)
    np.testing.assert_allclose(np.sqrt(abs(found[1].sum())), np.sqrt(abs(covariance.sum())), atol=0.03)


def test_several_sets_tied_by_a_sum():
    # Exact against approximate, as there are too many combinations to enumerate
    sets = [_model([5, 2, 1], 3, [2, 2, 0.5]), _model([9, 11, 4], 4, [2, 3, 1]),
            _model([0, 1, -2], 3, [1, 0.5, 0.5])]
    values = [v for some in sets for v in some]
    nv.assume_sum(_observe(28, 1.5), values)
    exact, close = (_moments(s, values) for s in (MixtureSolver, PropagationSolver))
    sd = np.sqrt(np.diag(exact[1]))
    np.testing.assert_allclose((close[0] - exact[0]) / sd, 0, atol=0.05)
    np.testing.assert_allclose(np.sqrt(np.diag(close[1])) / sd, 1, atol=0.05)


def test_one_count_tells_about_another():
    def children(adults):
        many, few = _observe(adults, 3), _observe(9, 20)
        k = np.arange(200)
        nv.assume_shared_size([many, few], [10, 10], ([1, 2, 4], [1, 1, 1]),
                              lambda mean: (k, poisson.pmf(k, mean)))
        return sample_noisy_values(few, n=5000, rng=0)[0].draws.mean()
    assert children(10) < 15 and children(40) > 35


def test_which_solver_is_used():
    values = _model(**CASES["alone"])
    assert "mixture solver, exact" in repr(explain(*values))
    table = _model(**ROWS_AND_COLUMNS)
    with pytest.raises(NotImplementedError, match="propagation solver could, approximately"):
        sample_noisy_values(*table, n=10)
    assert "propagation solver, approximate" in repr(explain(*table, approximate=True))
    x = np.array([b.draws for b in sample_noisy_values(*table, n=10, rng=0, approximate=True)])
    assert x.shape == (4, 10)


def test_values_may_be_shifted_negated_and_limited():
    a, b = _observe(5, 3), _observe(2, 3)
    nv.assume_shared_size([a + 1, 4 - b], [2, 2], SIZES, _counts)
    nv.assume_between(a, 0)
    x, y = (batch.draws for batch in sample_noisy_values(a + 1, 4 - b, n=5000, rng=0))
    assert x.min() == 1 and x.max() <= 11 and y.min() == 0 and y.max() <= 11


def test_limits_after_the_prior_agree_with_enumeration():
    values = _model([5, 2], 3, [2, 2])
    nv.assume_between(values[0], 0, 3)
    x = np.stack(np.meshgrid(K, K, indexing="ij")).reshape(2, -1)
    p = sum(w * np.prod([(lambda t: t / t.sum())(_counts(2 * s)[1])[v] for v in x], axis=0)
            for s, w in zip(*SIZES))
    p = p * np.exp(-0.5 * (((x[0] - 5) / 3) ** 2 + ((x[1] - 2) / 3) ** 2)) * (x[0] <= 3)
    mean = x @ p / p.sum()
    for solver in (MixtureSolver, PropagationSolver):
        np.testing.assert_allclose(_moments(solver, values)[0], mean, atol=0.05)


def test_the_prior_counts_as_a_choice():
    values = [_observe(1, 3) for _ in range(3)]
    for v in values:
        nv.assume_between(v, 0)
    with pytest.raises(ValueError, match="assume_shared_size"):
        sample_noisy_values(sum(values), n=10)
    nv.assume_shared_size(values, [1, 1, 1], SIZES, _counts)
    assert sample_noisy_values(sum(values), n=10, rng=0)[0].draws.min() >= 0


def test_a_value_takes_one_prior():
    values = _model(**CASES["alone"])
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_prior(values[0], (K, np.ones(12)))
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_shared_size([values[0], _observe(1, 3)], [1, 1], SIZES, _counts)
    twice = _observe(1, 3)
    with pytest.raises(ValueError, match="already has a prior"):
        nv.assume_shared_size([twice, twice + 1], [1, 1], SIZES, _counts)
    assert not twice._root.group.conditionals


def test_few_counts_with_an_exact_total_need_the_exact_solver():
    # Whole numbers this tied make the Gaussians far too certain
    values = _model([5, 2, 1], 3, [2, 2, 1], exact=[([1, 1, 1], 8)])
    group = values[0]._root.group
    assert MixtureSolver.refusal(group) is None
    assert "exact sum" in PropagationSolver.refusal(group)


def test_saved_and_copied_values_keep_their_shared_size(tmp_path):
    values = _model(**CASES["noisy total"])
    expected = [b.draws for b in sample_noisy_values(*values, n=50, rng=0)]
    nv.save(tmp_path / "size.json", tuple(values))
    for same in (nv.load(tmp_path / "size.json"), nv.copy(*values)):
        group = same[0]._root.group
        assert sum(isinstance(f, Conditional) for f in group.factors) == 4
        assert group is same[3]._root.group and group is not values[0]._root.group
        found = _moments(MixtureSolver, same)
        np.testing.assert_allclose(found[0], _moments(MixtureSolver, values)[0], atol=0.02)
    assert len(expected) == 4


@pytest.mark.parametrize("change, error", [
    (dict(expected=[1]), "2 values but 1"), (dict(expected=[1, 0]), "positive"),
    (dict(sizes=([1, -1], [1, 1])), "positive"), (dict(sizes=([1, 2], [1])), "one weight"),
    (dict(values=[]), "at least one")])
def test_arguments_are_checked(change, error):
    arguments = dict(values=[_observe(1, 3), _observe(2, 3)], expected=[1, 1], sizes=SIZES,
                     counts=_counts) | change
    with pytest.raises(ValueError, match=error):
        nv.assume_shared_size(**arguments)


def test_a_contradiction_is_refused_and_changes_nothing():
    values = [_observe(3, 3), _observe(4, 3)]
    nv.assume_between(values[0], 50, 60)
    with pytest.raises(ValueError):
        nv.assume_shared_size(values, [1, 1], SIZES, _counts)
    assert not values[1]._root.group.conditionals


def test_withheld_values_are_solved_exactly_or_refused():
    def values():
        withheld = suppressed(2, DiscreteGaussian, dict(loc=0, scale=3), low=0)
        return [_observe(3, 3), NoisyInt(1, withheld)]

    few = values()
    nv.assume_shared_size(few, [1, 1], SIZES, _counts)
    assert "mixture solver, exact" in repr(explain(*few))

    # Too many sizes to try each, and the approximate solver needs measurements
    many = np.linspace(0.5, 2, MixtureSolver.MOST + 1), np.ones(MixtureSolver.MOST + 1)
    with pytest.raises(NotImplementedError, match="withheld"):
        nv.assume_shared_size(values(), [1, 1], many, _counts)
