"""The graph that every noisy value carries.

A noisy value is a function of random sources, and its graph says which one.
There are three kinds of node:

- `Constant`: a plain number
- `NoiseNode`: a random source, with a law (`laws.py`) and its parameters
- `Operation`: a named function (`operations.py`) of other nodes

Nodes may be shared, within one value and between several, which is what
keeps values correlated.  This module only represents: `expressions.py`
evaluates and analyzes graphs, and `groups.py` solves for the sources.

Graphs may be very deep, as adding up thousands of values one at a time makes
a chain of thousands of operations, so nothing here or there recurses.
"""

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


class NoiseNode(Node):
    """A random variable distributed as `law` at `params` (see `laws.py`).

    The parameters are given by name and collected into the law's own
    `Params` record, so they cannot disagree with the law.  Each is a plain
    number or a `Node`, whose value then varies from draw to draw.  So
    hierarchical noise is built by passing nodes as parameters, e.g.
    `NoiseNode(Gaussian, loc=mean, scale=1)`.

    `name` identifies the random variable: factors refer to it by name, and
    two nodes with one name are the same variable, drawn once.  It is unique
    unless given.

    `group` is the `groups.Group` holding the factors assumed about this node
    (and the other nodes they tie it to), or None.  Its ranges restrict
    `law` (`groups.range_of`), which has no bounds of its own; unless they
    are its only factors, a node in a group is not distributed as `law`
    alone.  Either way it is drawn through `groups.solve_sources`.  The other
    members are not dependencies, so `closure` leaves them out.
    """

    def __init__(self, law, /, *, name=None, **params):
        def plain(value):
            if isinstance(value, Constant):
                return value.value
            return value if isinstance(value, Node) else number(value)

        self.law = law
        self.params = law.Params(**params).map(plain)
        self.name = Name.fresh() if name is None else name
        self.group = None

    @property
    def deps(self):
        return tuple(p for p in self.params.as_dict().values() if isinstance(p, Node))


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
    of the same random sources."""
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
        elif isinstance(a, NoiseNode) and isinstance(b, NoiseNode):
            if a.name != b.name:
                return False
        elif isinstance(a, Constant) and isinstance(b, Constant):
            stack.append((a.value, b.value))
        elif isinstance(a, Node) or isinstance(b, Node) or a != b:
            return False
    return True
