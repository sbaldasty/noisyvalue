"""Evaluating and analyzing the graph of nodes under noisy values.

- `Evaluation`: the values of nodes, given draws of their random sources
- `linear_form`: a node as a linear function of random sources, if it is one
- `describe`: a node as text
"""

import math
from collections import Counter
from fractions import Fraction
from typing import NamedTuple

from .graph import Constant, NoiseNode, Node, Operation, walk
from .groups import range_of
from .operations import compute


# ── evaluation ───────────────────────────────────────────────────────────────

class Evaluation:
    """The values of the nodes `roots` as a function of random draws.

    Every node is computed once, with one NumPy call for all the draws,
    however many of the roots use it.  Prepared once and reusable, it is a
    snapshot: later assumptions about its sources do not reach it.
    """

    def __init__(self, roots):
        self._roots = tuple(roots)
        # A node's parameters and range may change later, so they are kept
        self._steps = tuple(
            (node, node.deps, node.params, *map(float, range_of(node)))
            if isinstance(node, NoiseNode) else (node, node.deps, None, None, None)
            for node in walk(*self._roots))
        # How often each result is needed, so that it can be dropped after
        self._uses = Counter(id(dep) for _, deps, *_ in self._steps for dep in deps)
        self._uses.update(map(id, self._roots))

    def run(self, draws, rng=None, n=None):
        """The value of each root, an array or, if constant, a number.

        `draws` maps the names of random sources to arrays.  Noise with
        parents may be left out if `rng` is given: it is then drawn `n` times
        from its law, given its parents, within its range.
        """
        draws = dict(draws)
        uses = dict(self._uses)
        values = {}
        for node, deps, params, low, high in self._steps:
            if isinstance(node, Constant):
                value = node.value
            elif isinstance(node, Operation):
                value = compute(node.name, *(values[id(arg)] for arg in deps))
            else:
                if node.name not in draws:
                    given = params.map(
                        lambda p: values[id(p)] if isinstance(p, Node) else p)
                    draws[node.name] = node.law.sample(
                        given, rng, size=(n,), low=low, high=high)
                value = draws[node.name]
            values[id(node)] = value
            for dep in deps:
                uses[id(dep)] -= 1
                if not uses[id(dep)]:
                    del values[id(dep)]
        return tuple(values[id(root)] for root in self._roots)


# ── linear functions ─────────────────────────────────────────────────────────

class LinearForm(NamedTuple):
    """`offset + sum(slope * source)`, over random sources by name.

    The numbers are `Fraction`s, which are exact, unless floats went into
    them.  A slope may be 0, if a source cancels out.
    """
    offset: object
    slopes: dict


def exact(x):
    """A plain number, with an `int` as a `Fraction` so that dividing by it
    is exact.  A float stays one: 0.1 is meant, not the nearest binary
    fraction."""
    return Fraction(x) if isinstance(x, int) else x


def linear_args(node):
    """The arguments that an operation is a linear function of, as pairs of
    an argument and its coefficient, or None if it is not linear."""
    if not isinstance(node, Operation):
        return None
    if node.name == "add":
        return [(arg, Fraction(1)) for arg in node.args]
    if node.name == "subtract":
        return [(node.args[0], Fraction(1)), (node.args[1], Fraction(-1))]
    if node.name in ("multiply", "divide"):
        a, b = node.args
        if node.name == "multiply" and isinstance(a, Constant):
            a, b = b, a
        if isinstance(b, Constant) and math.isfinite(b.value):
            factor = exact(b.value)
            if node.name == "multiply":
                return [(a, factor)]
            if factor != 0:
                return [(a, 1 / factor)]
    return None


def linear_form(root):
    """`root` as a `LinearForm`, or None if it is not written as one: products
    are not expanded, nor is a nonlinear part that cancels noticed."""
    weights = {id(root): Fraction(1)}
    offset, slopes = Fraction(0), {}
    # Each node is reached after everything that uses it
    for node in reversed(walk(root)):
        weight = weights.pop(id(node), None)
        if weight is None:
            continue  # only a parameter of some noise
        if isinstance(node, Constant):
            if not math.isfinite(node.value):
                return None
            offset += weight * exact(node.value)
        elif isinstance(node, NoiseNode):
            slopes[node.name] = slopes.get(node.name, 0) + weight
        else:
            args = linear_args(node)
            if args is None:
                return None
            for arg, factor in args:
                weights[id(arg)] = weights.get(id(arg), 0) + weight * factor
    return LinearForm(offset, slopes)


# ── text ─────────────────────────────────────────────────────────────────────

_INFIX = {
    "add": "+", "subtract": "-", "multiply": "*", "divide": "/",
    "floor_divide": "//", "remainder": "%", "power": "**",
    "less": "<", "less_equal": "<=", "greater": ">", "greater_equal": ">=",
    "equal": "==", "not_equal": "!=", "and": "&", "or": "|",
}


def describe(node, depth=4, most=6):
    """`node` as text, such as `(72 - id_0) * 2`.  Parts more than `depth`
    operations down, or beyond the first `most` arguments, become `...`."""
    def text(node, depth, outermost=False):
        if isinstance(node, Constant):
            return str(node.value)
        if isinstance(node, NoiseNode):
            return node.name
        if depth == 0:
            return "..."
        args = [text(arg, depth - 1) for arg in node.args[:most]]
        if len(node.args) > most:
            args.append("...")
        if node.name not in _INFIX:
            return f"{node.name}({', '.join(args)})"
        joined = f" {_INFIX[node.name]} ".join(args)
        return joined if outermost else f"({joined})"

    return text(node, depth, outermost=True)
