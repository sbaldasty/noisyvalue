import sympy as sp

from noisyvalue.core import NoisyFloat
from noisyvalue.graph import DerivedNode, NoiseNode
from noisyvalue.laws import Binomial, DiscreteGaussian, Gaussian
from sympy import Basic, sympify


def from_node(obs, root, expr=None):
    expr = root.expr if expr is None else sp.sympify(expr)
    if expr != root.expr:
        root = DerivedNode.operational(expr, deps=[root])
    return NoisyFloat(obs, root)


def rooted_float(obs, expr, eqns=(), deps=()):
    expr = sp.sympify(expr)
    eqns = tuple(sp.sympify(eqn) for eqn in eqns)
    root = DerivedNode(expr, constraints=eqns, deps=deps)
    return from_node(obs=obs, root=root, expr=expr)


def _to_expr(value):
    if isinstance(value, Basic):
        return value
    if isinstance(value, (int, float)):
        return value

    from noisyvalue.core import NoisyFloat, NoisyInt

    if isinstance(value, (NoisyFloat, NoisyInt)):
        return value._root

    expr = sympify(value)
    if isinstance(expr, Basic):
        return expr
    raise TypeError(f"Unsupported value type: {type(value)}")


def gaussian(loc, scale):
    return NoiseNode(Gaussian(
        loc=_to_expr(loc), scale=_to_expr(scale), low=-sp.oo, high=sp.oo))


def binomial(n, p):
    return NoiseNode(Binomial(trials=_to_expr(n), prob=_to_expr(p)))


def discrete_gaussian(scale):
    return NoiseNode(DiscreteGaussian(loc=_to_expr(0), scale=_to_expr(scale), low=-sp.oo, high=sp.oo))
