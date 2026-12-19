from . import util
from itertools import count
from sympy import Symbol
from sympy import sympify


class Name:
    counter = count()

    @classmethod
    def fresh(cls):
        return f"id_{next(cls.counter)}"


class Node:
    def __init__(self, deps=()):
        self.expr = Symbol(Name.fresh())
        self.deps = util.as_tuple(deps, Node)

    def closure(self):
        seen = set()
        ordered = []

        def walk(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            ordered.append(node)
            for dep in node.deps:
                walk(dep)

        walk(self)
        return tuple(ordered)

    def latent_symbols(self):
        return {x.expr for x in self.closure() if isinstance(x, LatentNode)}

    def all_constraints(self):
        return frozenset(
            c
            for node in self.closure()
            if isinstance(node, DerivedNode)
            for c in node.constraints
        )


class LatentNode(Node):
    pass


class DerivedNode(Node):
    def __init__(self, expr, constraints=(), deps=()):
        super().__init__(deps)
        self.expr = sympify(expr)
        self.constraints = frozenset(sympify(x) for x in constraints)

    @classmethod
    def operational(cls, expr, deps=()):
        flat_deps = []
        flat_eqns = []
        for node in deps:
            if isinstance(node, DerivedNode):
                flat_eqns.extend(node.constraints)
                flat_deps.extend(node.deps)
            else:
                flat_deps.append(node)
        return cls(expr, frozenset(flat_eqns), frozenset(flat_deps))


class NoiseNode(Node):
    """A random variable distributed as `law` at `params` (see `laws.py`).

    The parameters are given by name and collected into the law's own
    `Params` record, so they cannot disagree with the law.  Each may be a
    plain value, a SymPy expression, or a `Node`; a node stands for its own
    expression and, when that expression has free symbols, becomes a
    dependency.  So hierarchical noise is built by passing parent nodes as
    parameters, e.g. `NoiseNode(Gaussian, loc=theta, scale=1)`, and the
    dependencies cannot disagree with the parameters.
    `deps` is for callers that already hold parameters as expressions over
    known nodes (e.g. deserialization); either way, every free symbol of the
    parameters must belong to a node reachable through the dependencies.

    `group` is the `groups.Group` holding the factors assumed about this node
    (and the other nodes they tie it to), or None.  Its ranges restrict
    `law` (`groups.range_of`), which has no bounds of its own; unless they
    are its only factors (`groups.drawn_alone`), a node in a group is not
    distributed as `law` alone and must be drawn through its group.  The other members are
    not dependencies, so `closure` leaves them out.
    """

    def __init__(self, law, /, *, deps=(), **params):
        deps = list(util.as_tuple(deps, Node))

        def to_expr(value):
            if isinstance(value, Node):
                if value.expr.free_symbols:
                    deps.append(value)
                value = value.expr
            return sympify(value)

        params = law.Params(**params).map(to_expr)
        super().__init__(deps)
        self.law = law
        self.params = params
        self.group = None
        self._check_deps()

    def _check_deps(self):
        missing = self.param_symbols()
        if not missing:
            return
        for dep in self.deps:
            missing -= {node.expr for node in dep.closure()}
        if missing:
            names = ", ".join(sorted(str(s) for s in missing))
            raise ValueError(
                f"{self.law.describe(self.params)} refers to symbols of nodes "
                f"outside its dependencies: {names}")

    def param_symbols(self):
        return {s for p in self.params.as_dict().values() for s in p.free_symbols}


def topological_sort_law_nodes(law_nodes):
    law_symbols = {node.expr for node in law_nodes}
    by_symbol = {node.expr: node for node in law_nodes}
    predecessors = {
        node.expr: {
            dep.expr
            for dep in node.deps
            if not isinstance(dep, DerivedNode) and dep.expr in law_symbols
        }
        for node in law_nodes
    }
    ordered = []
    resolved = set()
    remaining = set(law_symbols)
    while remaining:
        ready = {sym for sym in remaining if predecessors[sym] <= resolved}
        for sym in sorted(ready, key=str):
            ordered.append(by_symbol[sym])
            resolved.add(sym)
            remaining.discard(sym)
    return tuple(ordered)
