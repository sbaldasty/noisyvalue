import numpy as np
import pytest

from noisyvalue import copy, load, sample_noisy_values, save
from noisyvalue.blocks import Block, Layout
from noisyvalue.core import NoisyInt
from noisyvalue.groups import observed
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.nested import KNOWN, Nested, Tree, Unit, as_nested
from noisyvalue.solvers import ContinuousSolver, solve

# Two parts and their sum, the last measured twice
LAYOUT = Layout(3, DiscreteGaussian, [0, 1, 2, 2], [4, 4, 2, 3], [[1, 1, -1]])
#   0 ── 1 ── 3, 4
#   └─── 2 ── 5, 6, 7
PARENTS = [-1, 0, 0, 1, 1, 2, 2, 2]


def _block(total, offset=0):
    obs = np.array([total // 2, total - total // 2 + 2, total, total + 1])
    return Unit(Block(LAYOUT, obs, np.zeros(1)), (2,), (offset,))


def _single(total, offset=0):
    node = observed((total, DiscreteGaussian, dict(loc=0, scale=3)))
    return Unit(node.group, (0,), (offset,))


def _nested():
    units = [_block(100), _block(60, 1), _single(45), _block(20), _single(30, 2),
             _block(9), _block(17), _single(21)]
    return Nested(units, PARENTS, [0, 3, 0, 0, 0, 0, 0, 0])


def _nodes(group):
    """Every unknown, unit by unit."""
    return [node for unit in group.units for node in (
        [unit.group.node(i) for i in range(3)] if isinstance(unit.group, Block)
        else list(unit.group.nodes.values()))]


def _expected(group, names):
    """The mean and covariance with all factors taken at once."""
    solution = ContinuousSolver.solve(group.expanded(), names)
    return solution._mean, solution._system.covariance(solution._positions)


def test_level_by_level_is_the_same_as_all_at_once():
    group = _nested()
    names = [node.name for node in _nodes(group)]
    mean, covariance = _expected(group, names)
    solution = solve(group, names, approximate=True)
    assert solution.solver == "nested"
    found = solution._joint()
    np.testing.assert_allclose(found[0], mean, atol=1e-9)
    np.testing.assert_allclose(found[1], covariance, atol=1e-9)


@pytest.mark.parametrize("dense", [True, False])
def test_draws_have_the_right_moments_and_add_up(dense, monkeypatch):
    group = _nested()
    nodes = _nodes(group)
    names = [node.name for node in nodes]
    mean, covariance = _expected(group, names)
    solution = solve(group, names, approximate=True)
    if not dense:
        monkeypatch.setattr(type(solution._links), "_DENSE", 10_000)
    draws = solution.draw(np.random.default_rng(0), 50_000)
    x = np.array([draws[name] for name in names])
    np.testing.assert_allclose(x.mean(1), mean, atol=0.08)
    np.testing.assert_allclose(np.cov(x), covariance, atol=0.25)
    # Totals are at 2, 5, 6, 9, 10, 13, 16 and 17
    np.testing.assert_allclose(x[0] + x[1], x[2], atol=1e-6)
    np.testing.assert_allclose(x[2], x[5] + 1 + x[6], atol=1e-6)
    np.testing.assert_allclose(x[5] + 1, x[9] + x[10] + 2 + 3, atol=1e-6)
    np.testing.assert_allclose(x[6], x[13] + x[16] + x[17], atol=1e-6)


def test_a_wanted_total_is_the_one_that_links():
    # Alone, or with others of its unit
    group = _nested()
    nodes = _nodes(group)
    mean, covariance = _expected(group, [node.name for node in nodes])
    for i in (2, 5, 9, 10):
        found = solve(group, [nodes[i].name], approximate=True).moments
        assert found == pytest.approx((mean[i], covariance[i, i]))


def test_saved_and_copied_values_stay_tied(tmp_path):
    nodes = _nodes(_nested())
    values = [NoisyInt(0, nodes[i]) for i in (6, 13, 16, 17)]
    path = tmp_path / "nested.json"
    save(path, tuple(values))
    for same in (load(path), copy(*values)):
        whole, *parts = [b.draws for b in sample_noisy_values(
            *same, n=2000, rng=0, approximate=True)]
        np.testing.assert_allclose(whole, sum(parts), atol=1e-6)
        assert whole.std() > 1


def test_they_are_refused_without_permission():
    value = NoisyInt(0, _nodes(_nested())[0])
    with pytest.raises(NotImplementedError, match="approximate"):
        sample_noisy_values(value, n=10)


def test_separate_trees_are_separate_groups():
    units = [_single(10), _single(4), _single(6), _single(7), _single(8), _single(8)]
    result = as_nested(units, [-1, 0, 0, -1, -1, 4], np.zeros(6))
    assert [len(group.units) for group in result] == [3, 2]
    assert units[3].group.nodes and not isinstance(
        next(iter(units[3].group.nodes.values())).group, Nested)


@pytest.mark.parametrize("parents", [[1, 0], [-1, -1], [-1, 5], [-1, 2, 1]])
def test_units_must_form_a_tree(parents):
    with pytest.raises(ValueError):
        Tree(np.array(parents))


# ── several links ────────────────────────────────────────────────────────────

# Cells 0, 1 and 2, the sum of the first two, and that of all, measured unevenly
CELLS = Layout(5, DiscreteGaussian, [0, 1, 2, 3, 4, 4], [3, 4, 5, 2, 2, 3],
               [[1, 1, 0, -1, 0], [1, 1, 1, 0, -1]])


def _cells(a, b, c, offsets=(0, 0, 0)):
    obs = np.array([a, b + 1, c - 2, a + b, a + b + c, a + b + c + 1])
    return Unit(Block(CELLS, obs, np.zeros(2)), (0, 1, 2), offsets)


def _nested_cells():
    one = observed((12, DiscreteGaussian, dict(loc=0, scale=2))).group
    known = observed((9, DiscreteGaussian, dict(loc=0, scale=3))).group
    units = [
        _cells(60, 40, 22), _cells(35, 21, 13, (1, 0, 0)),
        Unit(known, (KNOWN, KNOWN, 0), (27, 17, 0)),        # two cells known, with units inside
        _cells(10, 5, 5), Unit(one, (0, KNOWN, KNOWN), (0, 7, 4)),
        _cells(9, 6, 3), _cells(8, 4, 4), _cells(9, 6, 3)]
    extra = np.zeros((8, 3))
    extra[1] = 9, 8, 3
    return Nested(units, PARENTS, extra)


def _every_node(group):
    return [node for unit in group.units for node in (
        [unit.group.node(i) for i in range(5)] if isinstance(unit.group, Block)
        else unit.group.nodes.values())]


def test_cell_by_cell_is_the_same_as_all_at_once():
    group = _nested_cells()
    names = [node.name for node in _every_node(group)]
    mean, covariance = _expected(group, names)
    found = solve(group, names, approximate=True)._joint()
    np.testing.assert_allclose(found[0], mean, atol=1e-8)
    np.testing.assert_allclose(found[1], covariance, atol=1e-8)
    # And for some of them, in any order
    some = [27, 3, 11, 14, 0]
    found = solve(group, [names[i] for i in some], approximate=True)._joint()
    np.testing.assert_allclose(found[0], mean[some], atol=1e-8)
    np.testing.assert_allclose(found[1], covariance[np.ix_(some, some)], atol=1e-8)


@pytest.mark.parametrize("some", [range(32), [2, 12, 13, 18, 19, 30]])
def test_draws_cell_by_cell(some):
    group = _nested_cells()
    nodes = _every_node(group)
    names = [nodes[i].name for i in some]
    mean, covariance = _expected(group, names)
    draws = solve(group, names, approximate=True).draw(np.random.default_rng(0), 50_000)
    x = np.array([draws[name] for name in names])
    np.testing.assert_allclose(x.mean(1), mean, atol=0.08)
    np.testing.assert_allclose(np.cov(x), covariance, atol=0.25)


@pytest.mark.parametrize("wanted", [
    [(3, 0), (5, 1)], [(3, 0), (4, 4), (6, 2)], [(1, 0), (6, 3), (3, 1)], [(2, 0), (4, 1)],
    [(u, p) for u in (3, 4, 5, 6) for p in range(5)]])
def test_draws_where_blocks_and_larger_areas_lie_side_by_side(wanted):
    #   0 ── 1 ── 5, 6
    #   ├─── 2 ── 7
    #   └─── 3, 4
    units = [_cells(80, 50, 30), _cells(20, 12, 8), _cells(25, 14, 7), _cells(16, 9, 5),
             _cells(18, 11, 9), _cells(9, 6, 3), _cells(11, 7, 4), _cells(24, 15, 6)]
    group = Nested(units, [-1, 0, 0, 0, 0, 1, 1, 2], np.full((8, 3), 1.0))
    names = [units[u].group.node(p).name for u, p in wanted]
    mean, covariance = _expected(group, names)
    draws = solve(group, names, approximate=True).draw(np.random.default_rng(0), 50_000)
    x = np.array([draws[name] for name in names])
    np.testing.assert_allclose(x.mean(1), mean, atol=0.08)
    np.testing.assert_allclose(np.cov(x), covariance, atol=0.25)


def test_every_cell_adds_up_in_draws():
    group = _nested_cells()
    names = [node.name for node in _every_node(group)]
    draws = solve(group, names, approximate=True).draw(np.random.default_rng(0), 100)
    links = []
    for unit in group.units:
        inside = list(unit.group.nodes)
        links.append([o + (0 if p == KNOWN else draws[inside[p]])
                      for p, o in zip(unit.positions, unit.offsets)])
    for parent in (0, 1, 2):
        for k in range(3):
            parts = sum(links[c][k] for c in np.flatnonzero(np.array(PARENTS) == parent))
            np.testing.assert_allclose(
                np.broadcast_to(links[parent][k], 100), parts + group.extra[parent, k], atol=1e-6)


def test_linking_cells_tells_more_than_linking_totals():
    def sd(links):
        units = [Unit(_cells(*c).group, links, (0,) * len(links))
                 for c in ((20, 12, 6), (10, 6, 3), (10, 6, 3))]
        name = units[1].group.node(0).name
        return solve(Nested(units, [-1, 0, 0]), [name], approximate=True).moments[1] ** 0.5
    assert sd((0, 1, 2)) < 0.97 * sd((4,))


def test_cells_that_cannot_add_up_are_refused():
    units = [_cells(20, 12, 6), _single(3)]
    with pytest.raises(ValueError, match="same links"):
        Nested(units, [-1, 0])


def test_units_linked_by_cells_are_saved_and_copied(tmp_path):
    nodes = _every_node(_nested_cells())
    values = [NoisyInt(0, node) for node in nodes]
    expected = [b.draws for b in sample_noisy_values(*values, n=20, rng=0, approximate=True)]
    save(tmp_path / "cells.json", tuple(values))
    for same in (load(tmp_path / "cells.json"), copy(*values)):
        found = [b.draws for b in sample_noisy_values(*same, n=20, rng=0, approximate=True)]
        np.testing.assert_allclose(found, expected, atol=1e-6)
