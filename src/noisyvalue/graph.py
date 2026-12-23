"""The graph that every noisy value carries.

A noisy value is a function of random quantities, and its graph says which
one.  There are four kinds of node:

- `Constant`: a plain number
- `Unknown`: a true value, known only through factors (`factors.py`)
- `Draw`: a random number drawn from a law (`laws.py`) whose parameters depend
  on other nodes
- `Operation`: a named function (`operations.py`) of other nodes

The difference between the two random ones is that evidence is only ever about
unknowns.  What is believed about them is the product of their factors; the
draws are then made given the unknowns, one after another, and can teach
nothing about them.  So the unknowns are solved for on their own first.

Nodes may be shared, within one value and between several, which is what
keeps values correlated.  This module only represents: `expressions.py`
evaluates and analyzes graphs, and `groups.py` solves for the unknowns.

Graphs may be very deep, as adding up thousands of values one at a time makes
a chain of thousands of operations, so nothing here or there recurses.
"""

import math
from itertools import count

from .operations import OPERATIONS, compute_number, number


class Name:
    counter = count()

    @classmethod
    def fresh(cls):
        return f"id_{next(cls.counter)}"


class Node:
    @property
    def deps(self):
        """The nodes this one is defined in terms of."""
        return ()

    def closure(self):
        """This node and all below it, each after those it depends on."""
        return walk(self)


class Constant(Node):
    """A plain number: a `bool`, `int` or `float`."""

    def __init__(self, value):
        self.value = number(value)


class Unknown(Node):
    """A true value that is not known exactly.

    `name` identifies it: factors refer to it by name, and two nodes with one
    name are the same quantity.  It is unique unless given.

    `group` is the `groups.Group` holding all that is known about it, and about
    the unknowns it is tied to.  Create an unknown with one of the functions in
    `groups.py`, which attach the factor it starts from: with no factor at all
    it would have no distribution.
    """

    def __init__(self, name=None):
        self.name = Name.fresh() if name is None else name
        self.group = None


class Draw(Node):
    """A random number distributed as `law`, restricted to `[low, high]`, at
    parameters of which at least one varies.

    The parameters are given by name and collected into the law's own `Params`
    record, so they cannot disagree with the law.  Each is a plain number or a
    `Node`, e.g. `Draw(Gaussian, loc=mean, scale=1)`.

    The restriction is part of how the number is drawn, for any values of the
    parameters, and so no evidence about them.  Without a varying parameter
    this would be an `Unknown` with a `Prior`, which is refused here so that
    there is one way to say it (`groups.random_source` picks the right one).
    """

    def __init__(self, law, /, *, low=-math.inf, high=math.inf, name=None, **params):
        self.law = law
        self.params = plain_params(law, params)
        self.low, self.high = number(low), number(high)
        self.name = Name.fresh() if name is None else name
        if not self.deps:
            raise ValueError("A Draw needs a parameter that is a node and not constant")

    @property
    def deps(self):
        return nodes_among(self.params)


def plain_params(law, params):
    """The `Params` record of `law` for the parameters given by name, each a
    plain number or a node that varies."""
    def plain(value):
        if isinstance(value, Constant):
            return value.value
        return value if isinstance(value, Node) else number(value)

    return law.Params(**params).map(plain)


def nodes_among(params):
    return tuple(p for p in params.as_dict().values() if isinstance(p, Node))


class Operation(Node):
    """The operation named `name` on the nodes `args`."""

    def __init__(self, name, args):
        if name not in OPERATIONS:
            raise ValueError(f"Unknown operation: {name!r}")
        self.name = name
        self.args = tuple(args)

    @property
    def deps(self):
        return self.args


def operate(name, *args):
    """The node for an operation on nodes or plain numbers, computed right
    away if all of them are constant."""
    args = [arg if isinstance(arg, Node) else Constant(arg) for arg in args]
    if all(isinstance(arg, Constant) for arg in args):
        return Constant(compute_number(name, *(arg.value for arg in args)))
    return Operation(name, args)


def walk(*roots):
    """The `roots` and every node below them, once each, in an order that
    puts each node after those it depends on."""
    seen = set()
    ordered = []
    stack = [(root, False) for root in reversed(roots)]
    while stack:
        node, finished = stack.pop()
        if finished:
            ordered.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((dep, False) for dep in reversed(node.deps) if id(dep) not in seen)
    return tuple(ordered)


def same_function(a, b):
    """Whether two nodes or plain numbers are written the same way in terms
    of the same unknowns and draws."""
    compared = set()
    stack = [(a, b)]
    while stack:
        a, b = stack.pop()
        if a is b or (id(a), id(b)) in compared:
            continue
        compared.add((id(a), id(b)))
        if isinstance(a, Operation) and isinstance(b, Operation):
            if a.name != b.name or len(a.args) != len(b.args):
                return False
            stack.extend(zip(a.args, b.args))
        elif isinstance(a, (Unknown, Draw)) and type(a) is type(b):
            if a.name != b.name:
                return False
        elif isinstance(a, Constant) and isinstance(b, Constant):
            stack.append((a.value, b.value))
        elif isinstance(a, Node) or isinstance(b, Node) or a != b:
            return False
    return True
