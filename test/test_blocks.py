import numpy as np
import pytest

import noisyvalue as nv
from noisyvalue import (
    DiscreteGaussian, Gaussian, NoisyFloat, NoisyInt, assume_between, assume_equal, assume_flat,
    sample_noisy_values)
from noisyvalue.blocks import Block, Layout
from noisyvalue.plan import Plan
from noisyvalue.solvers import solve

# Cells 0 to 3 of a 2 by 2 table, then its row and column totals
SUMS = np.array([[1, 1, 0, 0, -1, 0, 0, 0], [0, 0, 1, 1, 0, -1, 0, 0],
                 [1, 0, 1, 0, 0, 0, -1, 0], [0, 1, 0, 1, 0, 0, 0, -1]])
TABLE = Layout(8, DiscreteGaussian, [0, 1, 2, 3, 4, 5, 6, 7, 4], [2, 2, 2, 2, 3, 3, 3, 3, 4], SUMS)
OBS = np.array([5, 6, 7, 9, 13, 15, 10, 18, 12])


def _block(shift=0, layout=TABLE):
    return Block(layout, OBS + shift, np.zeros(4))


def _values(block, positions=range(8)):
    return [NoisyInt(0, block.node(i)) for i in positions]


def _moments(group, node):
    return solve(group, [node.name], approximate=True).moments


def _draws(*values, n=40_000, rng=0):
    return np.array([b.draws for b in sample_noisy_values(*values, n=n, rng=rng, approximate=True)])


def test_a_block_says_the_same_as_its_expanded_group():
    block = _block()
    for i in range(8):
        node = block.node(i)
        assert _moments(block, node) == pytest.approx(_moments(block.expanded(), node))
    group = block.expanded()
    assert not isinstance(group, Block) and group.members == block.members == 8
    assert len(group.linears) == 4 and len(block.factors) == len(group.factors) == 12


def test_unknowns_are_created_when_asked_for():
    block = _block()
    assert not block.nodes
    a = block.node(4)
    assert block.node(4) is a and list(block.nodes) == [a.name]
    assert "8 unknowns" in repr(nv.explain(NoisyInt(0, a), approximate=True))
    assert len(block.nodes) == 8 or list(block.nodes) == [a.name]
    # A second block of the layout needs nothing expanded
    other = _block(3)
    _draws(NoisyInt(0, other.node(4)), n=5)
    assert len(other.nodes) == 1


def test_alike_blocks_are_drawn_together_but_independently():
    blocks = [_block(shift) for shift in (0, 10, 50)]
    values = [v for block in blocks for v in _values(block, (0, 4))]
    assert len({s.pattern for s in Plan(values, approximate=True).solutions}) == 1
    draws = _draws(*values)
    expected = [_moments(b, b.node(i)) for b in blocks for i in (0, 4)]
    np.testing.assert_allclose(draws.mean(axis=1), [m for m, _ in expected], atol=0.05)
    np.testing.assert_allclose(draws.var(axis=1), [v for _, v in expected], rtol=0.05)
    correlation = np.corrcoef(draws)
    assert correlation[0, 1] > 0.1
    np.testing.assert_allclose(correlation[0:2, 2:], 0, atol=0.03)


def test_drawing_few_members_agrees_with_drawing_all():
    block = _block()
    everything, some = _draws(*_values(block)), _draws(*_values(block, (1, 4, 6)))
    np.testing.assert_allclose(np.cov(everything[[1, 4, 6]]), np.cov(some), atol=0.08)
    np.testing.assert_allclose(everything[0] + everything[1], everything[4], atol=1e-6)


def test_assumptions_replace_the_block():
    block = _block()
    earlier, = _values(block, [4])
    assume_equal(earlier, NoisyInt.observe(20, DiscreteGaussian, scale=1))
    assert not isinstance(earlier._root.group, Block)
    # An unknown asked for afterwards is in the new group too
    later, = _values(block, [0])
    assert later._root.group is earlier._root.group
    draws = _draws(*_values(block))
    np.testing.assert_allclose(draws[0] + draws[1], draws[4], atol=1e-6)
    assert draws[4].mean() > 15
    with pytest.raises(NotImplementedError):
        assume_between(later, 0)


def test_copies_and_files_keep_blocks(tmp_path):
    blocks = [_block(), _block(10)]
    values = tuple(v for block in blocks for v in _values(block, (4, 0)))
    nv.save(tmp_path / "x.json", values)
    loaded = nv.load(tmp_path / "x.json")
    for again in (nv.copy(*values), loaded):
        groups = {id(v._root.group): v._root.group for v in again}
        (one, other) = groups.values()
        assert isinstance(one, Block) and one.layout is other.layout and len(one.nodes) == 2
        for old, new in zip(values, again):
            assert _moments(new._root.group, new._root) == pytest.approx(
                _moments(old._root.group, old._root))
    # Different members of one block, from two loads of it, are not independent
    twice = nv.load(tmp_path / "x.json")
    with pytest.raises(ValueError, match="Two versions"):
        _draws(loaded[0], twice[1])


def test_blocks_whose_sums_nest_are_solved_exactly():
    layout = Layout(3, DiscreteGaussian, [0, 1, 2], [2, 2, 1], [[1, 1, -1]])
    values = _values(Block(layout, np.array([3, 4, 9]), np.zeros(1)), range(3))
    a, b, total = (s.draws for s in sample_noisy_values(*values, n=100, rng=0))
    assert a.dtype.kind == "i" and np.array_equal(a + b, total)


def test_alike_cells_are_drawn_together_but_independently():
    cells = [NoisyInt.observe(o, DiscreteGaussian, scale=3) for o in (0, 5, 5, 90)]
    for cell in cells[:3]:
        assume_between(cell, 0)
    assume_flat(*cells)
    floats = [NoisyFloat.observe(float(o), Gaussian, scale=1) for o in (3, 8)]
    patterns = [s.pattern for s in Plan(cells + floats).solutions]
    assert patterns[1] == patterns[2] and patterns[4] == patterns[5] and len(set(patterns)) == 4
    draws = np.array([b.draws for b in sample_noisy_values(*cells, *floats, n=40_000, rng=0)])
    alone = [sample_noisy_values(v, n=40_000, rng=1)[0].draws for v in (*cells, *floats)]
    np.testing.assert_allclose(draws.mean(axis=1), np.mean(alone, axis=1), atol=0.06)
    np.testing.assert_allclose(draws.std(axis=1), np.std(alone, axis=1), rtol=0.03)
    np.testing.assert_allclose(np.corrcoef(draws) - np.eye(6), 0, atol=0.03)
    assert draws[:3].min() == 0
