import numpy as np
import pytest
import conftest as noise
import sympy as sp

from conftest import from_node
from noisyvalue.graph import DerivedNode
from noisyvalue.graph import LatentNode
from noisyvalue.graph import NoiseNode
from noisyvalue.laws import Gaussian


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

    z = NoiseNode(Gaussian, loc=theta.expr, scale=1, low=-sp.oo, high=sp.oo, deps=(theta,))

    assert {dep.expr for dep in z.deps} == {theta.expr}


def test_node_noise_derives_dependencies_from_node_parameters():
    theta = LatentNode()

    z = NoiseNode(Gaussian, loc=theta, scale=1, low=-sp.oo, high=sp.oo)

    assert z.deps == (theta,)
    assert z.params.loc == theta.expr


def test_node_noise_constant_node_parameter_adds_no_dependency():
    z = NoiseNode(Gaussian, loc=DerivedNode(3), scale=1, low=-sp.oo, high=sp.oo)

    assert z.deps == ()
    assert z.params.loc == 3


def test_node_noise_refuses_parameter_symbols_outside_its_dependencies():
    theta = LatentNode()

    with pytest.raises(ValueError, match="outside its dependencies"):
        NoiseNode(Gaussian, loc=theta.expr, scale=1, low=-sp.oo, high=sp.oo)


def test_node_noise_accepts_symbols_reachable_through_a_derived_dependency():
    theta = LatentNode()
    eps = noise.gaussian(0, 1)
    total = DerivedNode(theta.expr + eps.expr, deps=(theta, eps))

    z = NoiseNode(Gaussian, loc=total, scale=1, low=-sp.oo, high=sp.oo)

    assert z.deps == (total,)


def test_node_noise_sympifies_its_parameters():
    z = NoiseNode(Gaussian, loc=0, scale=2.5, low=-sp.oo, high=sp.oo)

    assert isinstance(z.params.loc, sp.Basic)
    assert isinstance(z.params.scale, sp.Basic)


def test_node_noise_refuses_parameters_of_another_law():
    with pytest.raises(TypeError, match="trials"):
        NoiseNode(Gaussian, trials=10, prob=0.5)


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
