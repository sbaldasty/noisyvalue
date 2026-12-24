import numpy as np
import pytest

import noisyvalue as nv
from conftest import random_nodes
from noisyvalue import (
    DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace, NoisyFloat, NoisyInt,
    assume_between, assume_equal, assume_sum, assume_sums, sample_noisy_values)
from noisyvalue.groups import Group
from noisyvalue.plan import Plan
from noisyvalue.solvers import DirectSolver, GaussianSolver, TreeSolver, solve


def _floats(*obs, scale=1.0):
    return [NoisyFloat.observe(float(o), Gaussian, scale=scale) for o in obs]


def _ints(*obs, scale=2):
    return [NoisyInt.observe(o, DiscreteGaussian, scale=scale) for o in obs]


def _group(value):
    (node,) = random_nodes(value)
    return node.group


def _draws(*values, n=100_000, rng=0, **options):
    return np.array([s.draws for s in sample_noisy_values(*values, n=n, rng=rng, **options)])


def _solvers(*values, **options):
    return [solution.solver for solution in Plan(values, **options).solutions]


# ── choosing ──────────────────────────────────────────────────────────────────

def test_each_group_gets_its_own_solver():
    x, y, z = _floats(1, 2, 3.5)
    a, b, total = _ints(3, 4, 9)
    alone = NoisyFloat.observe(3.0, Laplace, scale=1)
    assume_sum(z, [x, y])
    assume_sum(total, [a, b])
    values = (alone, x, a, total, y)
    assert _solvers(*values) == ["direct", "gaussian", "tree"]
    text = repr(nv.explain(*values))
    assert "gaussian solver, exact: 3 unknowns in 1 independent group" in text
    assert nv.noisy_value_sampler(*values).plan.solutions[2].solver == "tree"


def test_explain_counts_draws_and_merged_unknowns():
    x, y = _floats(1, 2)
    child = NoisyFloat.gaussian(NoisyFloat.gaussian(0, 1, obs=0.0), 1, obs=0.0)
    text = repr(nv.explain(x + y, child))
    assert "merging Gaussians: 1 unknown fewer" in text
    assert "then, given the unknowns: 1 draw" in text
    assert repr(nv.explain(NoisyInt.lift(3))) == "nothing is uncertain"


@pytest.mark.parametrize("make", [
    lambda: (_ints(3)[0], NoisyFloat.observe(3.0, Laplace, scale=1)),
    lambda: [NoisyFloat.observe(3.0, Laplace, scale=1) for _ in range(2)],
])
def test_without_a_solver_all_reasons_are_given_and_nothing_changes(make):
    a, b = make()
    before = _group(a), _group(b)
    with pytest.raises(NotImplementedError) as error:
        assume_equal(a, b)
    for solver in ("direct", "gaussian", "tree"):
        assert f"- {solver}: it takes" in str(error.value)
    assert (_group(a), _group(b)) == before


def test_all_solutions_share_one_interface():
    x, y, z = _floats(1, 2, 3.5)
    assume_sum(z, [x, y])
    a, b, total = _ints(3, 4, 9)
    assume_sum(total, [a, b])
    ranged = _ints(5)[0]
    assume_between(ranged, 4, 6)
    for value in (x, a, ranged):
        solution = solve(_group(value))
        rng = np.random.default_rng(0)
        drawn = solution.draw(rng, 100_000)
        made = solution.transform(rng.random((solution.dims, 100_000)))
        assert drawn.keys() == made.keys() == _group(value).nodes.keys()
        for name in drawn:
            mean, variance = solve(_group(value), [name]).moments
            for draws in (drawn[name], made[name]):
                assert draws.mean() == pytest.approx(mean, abs=0.02)
                assert draws.var() == pytest.approx(variance, rel=0.02)


# ── the Gaussian solver ───────────────────────────────────────────────────────

def test_gaussian_sums_match_the_textbook_formula():
    # x + y = z measured as 10 + 10 = 26 with equal noise: each moves by 2
    x, y, z = _floats(10, 10, 26)
    assume_sum(z, [x, y])
    draws = _draws(x, y, z)
    np.testing.assert_allclose(draws.mean(axis=1), [12, 12, 24], atol=0.02)
    np.testing.assert_allclose(
        np.cov(draws), np.array([[2, -1, 1], [-1, 2, 1], [1, 1, 2]]) / 3, atol=0.02)
    np.testing.assert_allclose(draws[0] + draws[1], draws[2])


def test_gaussian_sums_may_overlap():
    # A 2 x 2 table with noisy row and column totals, against least squares
    observed = np.array([5.0, 6.0, 7.0, 9.0, 13.0, 15.0, 10.0, 18.0])
    scales = np.array([1.0, 2.0, 1.5, 1.0, 0.5, 1.0, 2.0, 1.0])
    values = [NoisyFloat.observe(o, Gaussian, scale=s) for o, s in zip(observed, scales)]
    a, b, c, d, *totals = values
    assume_sums(dict(zip("rsuv", totals)),
                {"r": [a, b], "s": [c, d], "u": [a, c], "v": [b, d]})
    design = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                       [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
    cells = np.linalg.inv(design.T / scales ** 2 @ design)
    mean = design @ cells @ (design.T / scales ** 2 @ observed)
    draws = _draws(*values)
    assert _solvers(*values) == ["gaussian"]
    np.testing.assert_allclose(draws.mean(axis=1), mean, atol=0.02)
    np.testing.assert_allclose(np.cov(draws), design @ cells @ design.T, atol=0.03)
    (group,) = {_group(v) for v in values}
    # Eight unknowns with only four ways to vary
    assert solve(group).dims == 4


def test_a_repeated_sum_and_a_contradictory_one():
    a, b, c = _floats(1, 2, 3)
    assume_equal(a, b)
    assume_equal(b, c)
    assume_equal(a, c)       # follows from the others
    before = _group(a)
    assert solve(before).dims == 1
    with pytest.raises(ValueError, match="contradicts"):
        assume_equal(a, c + 1)
    assert _group(a) is before
    np.testing.assert_allclose(_draws(a).mean(), 2, atol=0.01)


def test_gaussian_totals_need_not_be_whole_numbers():
    a, b = _floats(1, 2)
    assume_sum(4.5, [a, b])
    np.testing.assert_allclose(_draws(a + b), 4.5)
    # Many standard deviations away is no problem
    c, d = _floats(0, 1e6)
    assume_equal(c, d)
    assert _draws(c).mean() == pytest.approx(5e5)


@pytest.mark.parametrize("then", [
    lambda a, b: assume_between(a, 0), lambda a, b: assume_between(a - b, 0)])
def test_ranges_on_tied_gaussians_are_refused(then):
    a, b, c = _floats(1, 2, 3)
    assume_sum(c, [a, b])
    before = _group(a)
    with pytest.raises(NotImplementedError, match="gaussian: it"):
        then(a, b)
    assert _group(a) is before


def test_tied_gaussians_can_be_copied_saved_and_plotted(tmp_path):
    a, b, c = _floats(1, 2, 6)
    assume_sum(c, [a, b])
    nv.save(tmp_path / "x.json", (a, b, c))
    for values in (nv.copy(a, b, c), nv.load(tmp_path / "x.json")):
        draws = _draws(*values)
        np.testing.assert_allclose(draws[0] + draws[1], draws[2])
        np.testing.assert_allclose(draws.mean(axis=1), [2, 3, 5], atol=0.02)
    from noisyvalue.visual import _compute_posterior_quadrature_points
    points, weights = _compute_posterior_quadrature_points(a * b)
    assert weights @ points == pytest.approx(_draws(a * b).mean(), abs=0.05)
    points, weights = _compute_posterior_quadrature_points(c - a - b)
    np.testing.assert_allclose(points, 0, atol=1e-9)


def test_the_gaussian_and_tree_solvers_agree_where_both_apply():
    obs, scales = (30, 41, 80, 77), (6, 8, 7, 9)
    results = []
    for cls, law in ((NoisyInt, DiscreteGaussian), (NoisyFloat, Gaussian)):
        a, b, total, again = (cls.observe(o, law, scale=s) for o, s in zip(obs, scales))
        assume_sum(total, [a, b])
        assume_equal(total, again)
        (group,) = {_group(v) for v in (a, b, total, again)}
        results.append([solve(group, [name]).moments for name in group.nodes])
    np.testing.assert_allclose(*results, rtol=1e-6)


# ── moments of single laws ────────────────────────────────────────────────────

@pytest.mark.parametrize("law", [Gaussian, Laplace, DiscreteGaussian, DiscreteLaplace])
@pytest.mark.parametrize("low, high", [
    (-np.inf, np.inf), (4, np.inf), (-3, 5), (9, 14), (-np.inf, 0)])
def test_moments_of_a_restricted_law(law, low, high):
    params = law.Params(loc=3, scale=2)
    mean, variance = law.moments(params, low, high)
    # Midpoints are accurate where the quantile function is not too steep
    u = (np.arange(2_000_000) + 0.5) / 2_000_000
    x = law.quantile(params, u, low, high)
    assert mean == pytest.approx(x.mean(), abs=1e-3)
    assert variance == pytest.approx(x.var(), rel=1e-3)


# ── the approximate solver ────────────────────────────────────────────────────

_TABLE = (5, 6, 7, 9, 13, 15, 10, 18)      # four cells, two row and two column totals


def _table(scale=2):
    a, b, c, d, *totals = values = _ints(*_TABLE, scale=scale)
    assume_sums(dict(zip("rsuv", totals)),
                {"r": [a, b], "s": [c, d], "u": [a, c], "v": [b, d]})
    return values


@pytest.mark.parametrize("scale", [0.8, 1, 2])
def test_overlapping_sums_of_whole_numbers_are_close_to_enumeration(scale):
    k = np.arange(-6, 24)
    a, b, c, d = np.meshgrid(k, k, k, k, indexing="ij", sparse=True)
    true = [a, b, c, d, a + b, c + d, a + c, b + d]
    w = np.exp(-sum((x - o) ** 2 for x, o in zip(true, _TABLE)) / (2 * scale ** 2))
    w /= w.sum()
    mean = [(w * x).sum() for x in true]
    sd = [np.sqrt((w * (x - m) ** 2).sum()) for x, m in zip(true, mean)]
    values = _table(scale)
    draws = _draws(*values, approximate=True)
    np.testing.assert_allclose(draws.mean(axis=1), mean, atol=0.02)
    np.testing.assert_allclose(draws.std(axis=1), sd, rtol=0.05 if scale < 1 else 0.02)
    np.testing.assert_allclose(draws[0] + draws[1], draws[4])
    np.testing.assert_allclose(draws[1] + draws[3], draws[7])


def test_approximating_takes_permission_and_is_reported():
    with pytest.raises(NotImplementedError, match="Pass approximate=True"):
        _draws(*_table())
    text = repr(nv.explain(*_table(), approximate=True))
    assert "continuous solver, approximate, as it treats whole numbers as continuous: 8" in text
    # Exact solvers still come first
    a, b, total = _ints(3, 4, 9)
    assume_sum(total, [a, b])
    assert _solvers(a, approximate=True) == ["tree"]
    assert _draws(a, approximate=True).dtype.kind == "i"


def test_overlapping_sums_are_kept_by_copies_and_files(tmp_path):
    values = _table()
    nv.save(tmp_path / "x.json", tuple(values))
    for again in (nv.copy(*values), nv.load(tmp_path / "x.json")):
        assert _solvers(*again, approximate=True) == ["continuous"]
        np.testing.assert_allclose(_draws(*again, approximate=True).mean(axis=1),
                                   _draws(*values, approximate=True).mean(axis=1),
                                   atol=0.03)
    assume_equal(values[0], _ints(6)[0])
    assert _solvers(values[0], approximate=True) == ["continuous"]


@pytest.mark.parametrize("then", [
    lambda x: assume_between(x, 0),
    lambda x: nv.assume_prior(x, (np.arange(20), np.ones(20))),
    lambda x: assume_equal(x, NoisyInt.observe(5, DiscreteLaplace, scale=2)),
    lambda x: assume_equal(x, _ints(5, scale=0.5)[0])])
def test_what_the_approximation_cannot_represent_is_refused(then):
    x = _table()[0]
    before = _group(x)
    with pytest.raises(NotImplementedError, match="continuous: it"):
        then(x)
    assert _group(x) is before


def test_continuous_draws_of_counts_are_not_cut_off():
    a = _table()[0]
    mean = solve(_group(a), [a._root.name], approximate=True).moments[0]
    draws, successes = _draws(a, NoisyInt.binomial(abs(a), 1.0, obs=5), approximate=True)
    assert draws.mean() == pytest.approx(mean, abs=0.02)
    # A number of trials is rounded to the nearest whole one
    assert np.abs(successes - np.abs(draws)).max() <= 0.5
    assert (successes - np.abs(draws)).mean() == pytest.approx(0, abs=0.02)
