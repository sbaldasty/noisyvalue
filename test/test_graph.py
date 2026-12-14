import numpy as np
import pytest
import conftest as noise
import sympy as sp

from conftest import from_node
from noisyvalue.graph import BinomialNode
from noisyvalue.graph import DerivedNode
from noisyvalue.graph import DiscreteGaussianNode
from noisyvalue.graph import DiscreteLaplaceNode
from noisyvalue.graph import LatentNode
from noisyvalue.graph import GaussianCensoredNode
from noisyvalue.graph import GaussianNode
from noisyvalue.graph import LaplaceNode


def test_node_constructors_reject_unknown_kwargs():
    with pytest.raises(TypeError):
        LatentNode(symbol=sp.Symbol("theta_node"))


def test_node_derived_uses_explicit_dependencies():
    theta = LatentNode()
    eps = noise.gaussian(0, 1)

    value = DerivedNode(expr=theta.expr + eps.expr, deps=(theta, eps))

    assert {dep.expr for dep in value.deps} == {theta.expr, eps.expr}


def test_node_noise_uses_explicit_dependencies():
    theta = LatentNode()

    z = GaussianNode.create(deps=(theta,), loc=theta.expr, scale=1, low=-sp.oo, high=sp.oo)

    assert {dep.expr for dep in z.deps} == {theta.expr}


def test_node_uses_fresh_symbols_for_each_node():
    first = LatentNode()
    second = LatentNode()

    assert first.expr != second.expr


def test_node_derived_wires_wrapper_and_symbol_nodes_explicitly():
    theta_node = LatentNode()
    theta = theta_node.expr
    base_root = DerivedNode(expr=theta, constraints=(theta - 2.0,), deps=(theta_node,))
    wrapped = from_node(obs=3.0, root=base_root, expr=theta + 1.0)

    out = DerivedNode(expr=theta + 2.0, deps=(wrapped._root, theta_node))

    dep_symbols = {dep.expr for dep in out.deps}
    assert wrapped._root.expr in dep_symbols
    assert theta in dep_symbols



# ── sample_arrays ────────────────────────────────────────────────────────────


def test_sample_arrays_scalar_params_give_a_0d_draw():
    rng = np.random.default_rng(0)
    for node in (GaussianNode.create(loc=0, scale=1, low=-sp.oo, high=sp.oo),
                 LaplaceNode.create(loc=0, scale=1, low=0, high=sp.oo),
                 BinomialNode.create(trials=10, prob=0.5),
                 DiscreteGaussianNode.create(loc=0, scale=3, low=-sp.oo, high=sp.oo),
                 GaussianCensoredNode.create(cutoff=5, scale=2, low=0, high=sp.oo)):
        draw = type(node).sample_arrays(rng, *node.float_params())
        assert draw.shape == ()
        assert np.isfinite(draw)


def test_sample_arrays_broadcasts_scalar_against_array_params():
    rng = np.random.default_rng(0)
    loc = np.array([0.0, 100.0, 200.0])
    for cls in (GaussianNode, LaplaceNode):
        draws = cls.sample_arrays(rng, loc, 1.0, -np.inf, np.inf)
        assert draws.shape == (3,)
        assert np.all(np.abs(draws - loc) < 30)


def test_grouped_lattice_sampling_draws_each_row_from_its_own_params():
    rng = np.random.default_rng(0)
    loc = np.repeat([0.0, 1000.0, 5000.0], 2000)
    scale = np.where(loc == 5000.0, -1.0, 2.0)   # last group is invalid
    draws = DiscreteGaussianNode.sample_arrays(rng, loc, scale, -np.inf, np.inf)
    assert draws.shape == loc.shape
    assert np.all(np.abs(draws[:2000]) < 20)
    assert np.all(np.abs(draws[2000:4000] - 1000) < 20)
    assert np.all(np.isnan(draws[4000:]))
    assert np.all(draws[:4000] == np.round(draws[:4000]))


def test_grouped_lattice_sampling_preserves_row_order_when_groups_interleave():
    rng = np.random.default_rng(0)
    loc = np.tile([0.0, 1000.0], 500)
    draws = DiscreteGaussianNode.sample_arrays(rng, loc, 1.0, -np.inf, np.inf)
    assert np.all(np.abs(draws - loc) < 10)


def test_censored_sampling_respects_support_per_row():
    rng = np.random.default_rng(0)
    low = np.repeat([0.0, 50.0], 1000)
    draws = GaussianCensoredNode.sample_arrays(rng, 10.0, 2.0, low, np.inf)
    assert np.all(draws >= low)
    assert np.all(draws[:1000] <= 10 + 30)
    # an unbounded-below censored posterior is improper, so it yields NaN
    assert np.isnan(GaussianCensoredNode.sample_arrays(rng, 10.0, 2.0, -np.inf, np.inf))


@pytest.mark.parametrize("node_cls", [DiscreteGaussianNode, DiscreteLaplaceNode])
def test_lattice_quantiles_are_integers_within_the_truncation(node_cls):
    node = node_cls.create(loc=2, scale=10, low=0, high=sp.oo)
    q = node.quantile(np.array([0.0, 0.01, 0.5, 0.99, 1.0]))
    assert np.all(q == np.round(q))
    assert np.all(q >= 0)
    assert np.all(np.diff(q) >= 0)
    # truncating at 0 pushes mass right of loc
    assert node.quantile(0.5) > 2


def test_lattice_quantiles_match_the_sampled_law():
    rng = np.random.default_rng(0)
    node = DiscreteLaplaceNode.create(loc=5, scale=3, low=0, high=20)
    draws = node.sample_arrays(
        rng, *(np.full(20000, p) for p in node.float_params()))
    for u in [0.1, 0.5, 0.9]:
        assert abs(node.quantile(u) - np.quantile(draws, u)) <= 1


def test_lattice_quantiles_refuse_invalid_params():
    node = DiscreteGaussianNode.create(loc=0, scale=1, low=5, high=1)
    with pytest.raises(ValueError, match="DiscreteGaussianNode"):
        node.quantile(0.5)
