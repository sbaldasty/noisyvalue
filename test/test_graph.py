import numpy as np
import pytest
import conftest as noise
import sympy as sp

from conftest import from_node
from noisyvalue.graph import DerivedNode
from noisyvalue.graph import Node
from noisyvalue.graph import NoiseNode
from noisyvalue.laws import Gaussian


def test_node_constructors_reject_unknown_kwargs():
    with pytest.raises(TypeError):
        Node(symbol=sp.Symbol("z"))


def test_node_derived_uses_explicit_dependencies():
    theta = noise.gaussian(0, 1)
    eps = noise.gaussian(0, 1)

    value = DerivedNode(expr=theta.expr + eps.expr, deps=(theta, eps))

    assert {dep.expr for dep in value.deps} == {theta.expr, eps.expr}


def test_node_noise_uses_explicit_dependencies():
    theta = noise.gaussian(0, 1)

    z = NoiseNode(Gaussian, loc=theta.expr, scale=1, deps=(theta,))

    assert {dep.expr for dep in z.deps} == {theta.expr}


def test_node_noise_derives_dependencies_from_node_parameters():
    theta = noise.gaussian(0, 1)

    z = NoiseNode(Gaussian, loc=theta, scale=1)

    assert z.deps == (theta,)
    assert z.params.loc == theta.expr


def test_node_noise_constant_node_parameter_adds_no_dependency():
    z = NoiseNode(Gaussian, loc=DerivedNode(3), scale=1)

    assert z.deps == ()
    assert z.params.loc == 3


def test_node_noise_refuses_parameter_symbols_outside_its_dependencies():
    theta = noise.gaussian(0, 1)

    with pytest.raises(ValueError, match="outside its dependencies"):
        NoiseNode(Gaussian, loc=theta.expr, scale=1)


def test_node_noise_accepts_symbols_reachable_through_a_derived_dependency():
    theta = noise.gaussian(0, 1)
    eps = noise.gaussian(0, 1)
    total = DerivedNode(theta.expr + eps.expr, deps=(theta, eps))

    z = NoiseNode(Gaussian, loc=total, scale=1)

    assert z.deps == (total,)


def test_node_noise_sympifies_its_parameters():
    z = NoiseNode(Gaussian, loc=0, scale=2.5)

    assert isinstance(z.params.loc, sp.Basic)
    assert isinstance(z.params.scale, sp.Basic)


def test_node_noise_refuses_parameters_of_another_law():
    with pytest.raises(TypeError, match="trials"):
        NoiseNode(Gaussian, trials=10, prob=0.5)


def test_node_uses_fresh_symbols_for_each_node():
    first = noise.gaussian(0, 1)
    second = noise.gaussian(0, 1)

    assert first.expr != second.expr


def test_node_derived_wires_wrapper_and_symbol_nodes_explicitly():
    z_node = noise.gaussian(0, 1)
    theta = z_node.expr
    base_root = DerivedNode(expr=theta, deps=(z_node,))
    wrapped = from_node(obs=3.0, root=base_root, expr=theta + 1.0)

    out = DerivedNode(expr=theta + 2.0, deps=(wrapped._root, z_node))

    dep_symbols = {dep.expr for dep in out.deps}
    assert wrapped._root.expr in dep_symbols
    assert theta in dep_symbols
