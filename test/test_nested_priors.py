"""Areas within areas whose cells have priors that depend on the size of the area."""
import numpy as np
import pytest
from scipy.stats import nbinom

from noisyvalue import copy, load, save
from noisyvalue.blocks import Block, Layout, SharedSize
from noisyvalue.core import NoisyInt
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.nested import KNOWN, Nested, Unit
from noisyvalue.solvers import (
    MixtureSolver, NestedPropagationSolver, NestedSolver, PropagationSolver, solve)

SIZES = np.array([0.25, 1, 4])
KINDS = np.array([4, 1.5, 0.3])     # expected counts at size 1
X = np.arange(120)
PRIOR = SharedSize([0.3, 0.4, 0.3], 0, np.array(
    [[nbinom.pmf(X, 1.5, 1.5 / (1.5 + mean * size)) for size in SIZES] for mean in KINDS]
).transpose(0, 2, 1))

# Three cells, alone or with their total, which is measured too
CELLS = Layout(3, DiscreteGaussian, [0, 1, 2], [3, 3, 3], np.zeros((0, 3)))
TABLE = Layout(4, DiscreteGaussian, [0, 1, 2, 3], [4, 4, 4, 2], [[1, 1, 1, -1]])
#   0 ── 1 ── 3, 4, 5
#   └─── 2 ── 6, 7
PARENTS = [-1, 0, 0, 1, 1, 1, 2, 2]


def _nested(layout, positions, seed=0, root=None):
    rng = np.random.default_rng(seed)
    truth = np.zeros((8, 3))
    truth[3:] = rng.negative_binomial(1.5, 1.5 / (1.5 + KINDS * rng.choice(SIZES, (5, 1))))
    for child in range(7, 0, -1):
        truth[PARENTS[child]] += truth[child]
    units = []
    for number, cells in enumerate(truth):
        x = np.array([*cells, cells.sum()])[:layout.size]
        obs = np.rint(x + layout.scales * rng.standard_normal(len(x))).astype(int)
        prior = dict(prior=PRIOR, kinds=[0, 1, 2, -1][:layout.size]) if number >= 3 else {}
        links = positions, (0,) * len(positions)
        if number == 0 and root is not None:
            links = (KNOWN,) * len(positions), tuple(x[list(positions)])
        units.append(Unit(Block(layout, obs, np.zeros(len(layout.sums.indptr) - 1), **prior),
                          *links))
    return Nested(units, PARENTS)


def _cells(group):
    return [unit.group.node(i).name for unit in group.units for i in range(3)]


def _compare(group, reference, names, mean_off, sd_off):
    found = NestedPropagationSolver.solve(group, names)._joint()
    draws = reference.solve(group.expanded(), names).draw(np.random.default_rng(0), 100_000)
    x = np.array([draws[name] for name in names])
    sd = x.std(axis=1)
    np.testing.assert_allclose((found[0] - x.mean(axis=1)) / sd, 0, atol=mean_off)
    np.testing.assert_allclose(np.sqrt(np.diag(found[1])) / sd, 1, atol=sd_off)


@pytest.mark.parametrize("seed", range(3))
def test_close_to_exact_answers(seed):
    # Cells tied across levels one by one, and through the sizes
    group = _nested(CELLS, (0, 1, 2), seed)
    assert MixtureSolver.refusal(group.expanded()) is None
    _compare(group, MixtureSolver, _cells(group), 0.05, 0.05)


@pytest.mark.parametrize("positions", [(0, 1, 2), (3,), (2, 0, 1), (0, 3)])
def test_close_to_the_careful_solver(positions):
    group = _nested(TABLE, positions)
    names = _cells(group) + [unit.group.node(3).name for unit in group.units]
    _compare(group, PropagationSolver, names, 0.05, 0.05)


@pytest.mark.parametrize("positions", [(0, 1, 2), (2, 0, 1), (3,), (0, 3)])
def test_draws_agree_with_the_moments_and_add_up(positions):
    group = _nested(TABLE, positions)
    names = _cells(group) + [unit.group.node(3).name for unit in group.units]
    solution = solve(group, names, approximate=True)
    assert solution.solver == "nested propagation"
    mean, covariance = solution._joint()
    x = solution.draw(np.random.default_rng(0), 50_000)
    x = np.array([x[name] for name in names])
    sd = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose((x.mean(axis=1) - mean) / sd, 0, atol=0.03)
    np.testing.assert_allclose((np.cov(x) - covariance) / np.outer(sd, sd), 0, atol=0.04)
    cells, totals = x[:24].reshape(8, 3, -1), x[24:]
    np.testing.assert_allclose(cells.sum(axis=1), totals, atol=1e-6)
    every = np.concatenate([cells, totals[:, None]], axis=1)[:, list(positions)]
    np.testing.assert_allclose(every[1] + every[2], every[0], atol=1e-6)
    np.testing.assert_allclose(every[3:6].sum(axis=0), every[1], atol=1e-6)


def test_priors_narrow_small_areas_and_everything_around_them():
    group = _nested(TABLE, (0, 1, 2))
    plain = Nested([unit._replace(group=unit.group.without_prior()) for unit in group.units],
                   PARENTS)
    for solver, some in (NestedPropagationSolver, group), (NestedSolver, plain):
        names = [unit.group.node(3).name for unit in some.units]
        variances = np.diag(solver.solve(some, names)._joint()[1])
        if some is group:
            narrow = variances
    assert np.all(narrow < variances)


def test_exactly_known_total():
    group = _nested(TABLE, (3,), root="known")
    names = [unit.group.node(3).name for unit in group.units[3:]]
    x = solve(group, names, approximate=True).draw(np.random.default_rng(0), 100)
    np.testing.assert_allclose(sum(x.values()), group.units[0].offsets[0], atol=0.01)


def test_saved_and_copied(tmp_path):
    group = _nested(TABLE, (0, 1, 2))
    values = [NoisyInt(0, unit.group.node(3)) for unit in group.units]
    save(tmp_path / "areas.json", tuple(values))
    mean, covariance = solve(group, [v._root.name for v in values], approximate=True)._joint()
    for same in load(tmp_path / "areas.json"), copy(*values):
        other = same[0]._root.group
        assert isinstance(other, Nested) and other is not group and other.dependent
        found = solve(other, [v._root.name for v in same], approximate=True)._joint()
        np.testing.assert_allclose(found[0], mean, atol=1e-6)
        np.testing.assert_allclose(found[1], covariance, atol=1e-6)


def test_a_block_alone_has_ordinary_factors():
    block = _nested(TABLE, (3,)).units[4].group.copied({})
    names = [block.node(i).name for i in range(4)]
    assert len(block.expanded().conditionals) == 3
    assert solve(block, names).solver == "mixture"


def test_refusals():
    group = _nested(TABLE, (3,))
    with pytest.raises(NotImplementedError, match="nested propagation solver could"):
        solve(group, [])
    units = list(group.units)
    units[1] = units[3]._replace(group=units[3].group.copied({}))
    assert "contain no others" in NestedPropagationSolver.refusal(Nested(units, PARENTS))
    units = [*_nested(TABLE, (3,), root="known").units[:1], *group.units[3:5]]
    assert "far too certain" in NestedPropagationSolver.refusal(Nested(units, [-1, 0, 0]))
    fixed = Layout(3, DiscreteGaussian, [0, 1, 2], [3, 3, 3], [[1, 1, 1]])
    units = [Unit(Block(fixed, np.array([1, 1, 1]), np.array([3.0]), prior=PRIOR, kinds=[0, 1, 2]),
                  (0,), (0,)) for _ in range(2)]
    units.insert(0, _nested(TABLE, (3,)).units[0])
    assert "must not tie the values" in NestedPropagationSolver.refusal(Nested(units, [-1, 0, 0]))
