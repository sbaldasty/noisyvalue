"""Factor graphs: a prototype of beliefs built from factors.

A *variable* is an unknown integer.  A *factor* is a nonnegative function of
one or more variables, and what is believed about all of them together is the
product of every factor, rescaled to total 1.  Each thing that noisyvalue can
say is one kind of factor:

- `Measured`: a released number and the noise added to it (the likelihood)
- `Between`: a range that the true value lies in
- `Prior`: how common each value is, for example as learned by `learn_prior`
- `Linear`, `Sum` and `Equal`: a signed sum of variables lies in a range

A flat prior is no factor at all.  A variable has no distribution of its own,
only factors: its `Model.marginal` follows from every factor connected to it,
which is why a variable with no factor of its own can still have a sharp
marginal, and why giving each of several variables a flat prior is an opinion
about their sum.

This is a prototype.  It sits beside `observe` and the `assume_*` functions and
does not interact with noisy values.  Variables are integers, coefficients are
1 or -1, and the solution is exact as long as the factors form a tree: it uses
the same message passing as `groups.py`, so a factor that would close a loop is
refused when it is added.  `factored.py` builds `observe` and the `assume_*`
functions on top of it.
"""

import itertools
import math
from typing import NamedTuple

import numpy as np

from . import util
from .core import _noise_node
from .groups import Contradiction, Fact, Group, Table


class Variable:
    """An unknown integer of a `Model`.  Made by `Model.variable`."""

    __slots__ = ("name", "model")

    def __init__(self, name, model):
        self.name = name
        self.model = model

    def __repr__(self):
        return self.name

    # `Group.solve` chooses its root by name
    __str__ = __repr__


class Pmf(NamedTuple):
    """Probabilities of the consecutive integers in `values`."""
    values: np.ndarray
    weights: np.ndarray


class _Lookup:
    """A function given by a table on consecutive integers, zero elsewhere."""

    def __init__(self, values, weights):
        values = np.asarray(values, dtype=np.int64)
        if len(values) == 0 or np.any(np.diff(values) != 1):
            raise ValueError("A table needs consecutive integers")
        self.start = int(values[0])
        self.weights = np.asarray(weights, dtype=float)

    @property
    def support(self):
        return self.start, self.start + len(self.weights) - 1

    def __call__(self, k):
        index = np.asarray(k) - self.start
        inside = (index >= 0) & (index < len(self.weights))
        return np.where(inside, self.weights[np.clip(index, 0, len(self.weights) - 1)], 0.0)


# ── factors ──────────────────────────────────────────────────────────────────

class Factor:
    """A nonnegative function of some variables.  `variables` lists them."""

    variables = ()


class Unary(Factor):
    """A factor of one variable.  `support` bounds where it is nonzero (either
    end may be infinite) and `weights(k)` evaluates it at the integers `k`."""

    @property
    def variable(self):
        return self.variables[0]

    @property
    def support(self):
        raise NotImplementedError

    def weights(self, k):
        raise NotImplementedError


class Measured(Unary):
    """`obs` was released for `variable` after adding noise from a law.

    The arguments after the variable are those of `NoisyInt.observe`: the
    factor is the probability of `obs` given each true value `k`, that is,
    the noise's probability of `obs - k`.  The law must be integer-valued
    and its parameters plain numbers.
    """

    def __init__(self, variable, obs, noise, /, **params):
        node = _noise_node(noise, params)
        if not (node.law.integer_valued and hasattr(node.law, "tabulate")):
            raise ValueError(f"{node.law.__name__} noise is not a tabulated integer law")
        if node.deps:
            raise TypeError("The noise parameters must be plain numbers")
        if int(obs) != float(obs):
            raise ValueError(f"Expected a whole number, got {obs}")
        self.variables = (variable,)
        self.obs = int(obs)
        self.law = node.law
        self.params = node.params.map(float)
        noise_values, probabilities = self.law.tabulate(self.params)
        # The true value k gives obs when the noise is obs - k
        self._table = _Lookup(self.obs - noise_values[::-1], probabilities[::-1])

    @property
    def support(self):
        return self._table.support

    def weights(self, k):
        return self._table(k)

    def __repr__(self):
        params = ", ".join(
            f"{name}={value:g}" for name, value in self.params.as_dict().items()
            if not (name == "loc" and value == 0) and np.isfinite(value))
        return f"Measured({self.variable}, {self.obs}, {self.law.__name__}, {params})"


class Between(Unary):
    """`low <= variable <= high`; either end may be infinite."""

    def __init__(self, variable, low, high):
        if low > high:
            raise ValueError(f"Empty range [{low}, {high}]")
        self.variables = (variable,)
        self.low = low
        self.high = high

    @property
    def support(self):
        return self.low, self.high

    def weights(self, k):
        return ((k >= self.low) & (k <= self.high)).astype(float)

    def __repr__(self):
        return f"Between({self.variable}, {self.low}, {self.high})"


class Prior(Unary):
    """How common each value of `variable` is, before any measurement.

    `pmf` is a `Pmf`, or a pair of consecutive integers and their weights,
    such as a law's `tabulate` gives; values outside it are impossible.  One
    `Pmf` may serve many variables, as `learn_prior` intends.
    """

    def __init__(self, variable, pmf):
        values, weights = pmf
        self.variables = (variable,)
        self._table = _Lookup(values, weights)

    @property
    def support(self):
        return self._table.support

    def weights(self, k):
        return self._table(k)

    def __repr__(self):
        low, high = self.support
        return f"Prior({self.variable}, {low}..{high})"


class Linear(Factor):
    """`low <= sum(sign * variable) <= high`, with `terms` mapping each
    variable to a sign of 1 or -1.  `low == high` for an exact sum."""

    def __init__(self, terms, low, high):
        terms = dict(terms)
        if len(terms) < 2:
            raise ValueError("A linear factor needs two or more variables; use Between for one")
        if any(sign not in (1, -1) for sign in terms.values()):
            raise ValueError("Signs must be 1 or -1")
        if low > high:
            raise ValueError(f"Empty range [{low}, {high}]")
        self.terms = terms
        self.variables = tuple(terms)
        self.low = low
        self.high = high

    def __repr__(self):
        shown = list(self.terms.items())
        if len(shown) > 6:
            shown = [*shown[:3], ("…", 1), shown[-1]]
        text = " ".join(f"{'+' if s > 0 else '-'} {v}" for v, s in shown).lstrip("+ ")
        if self.low == self.high:
            return f"Linear({text} = {self.low})"
        return f"Linear({self.low} <= {text} <= {self.high})"


class Sum(Linear):
    """`total` is the sum of `parts`."""

    def __init__(self, total, parts):
        parts = list(parts)
        if total in parts or len(set(parts)) != len(parts):
            raise ValueError("A variable may appear only once in a sum")
        super().__init__({total: 1, **{part: -1 for part in parts}}, 0, 0)
        self.total = total
        self.parts = tuple(parts)

    def __repr__(self):
        parts = list(map(str, self.parts))
        if len(parts) > 4:
            parts = [*parts[:2], f"… ({len(parts)} parts)", parts[-1]]
        return f"Sum({self.total} = {' + '.join(parts)})"


class Equal(Linear):
    """`a` and `b` are equal."""

    def __init__(self, a, b):
        super().__init__({a: 1, b: -1}, 0, 0)

    def __repr__(self):
        a, b = self.variables
        return f"Equal({a}, {b})"


# ── models ───────────────────────────────────────────────────────────────────

class Marginal:
    """The probabilities of the values of one variable."""

    def __init__(self, values, probabilities):
        self.values = values
        self.probabilities = probabilities

    @property
    def mean(self):
        return float(self.probabilities @ self.values)

    @property
    def sd(self):
        return float(np.sqrt(self.probabilities @ (self.values - self.mean) ** 2))

    def probability(self, low=-math.inf, high=math.inf):
        """The probability that the value lies in `[low, high]`."""
        inside = (self.values >= low) & (self.values <= high)
        return float(self.probabilities[inside].sum())

    def interval(self, p=0.95):
        """The central interval holding probability `p`."""
        cdf = np.cumsum(self.probabilities)
        tail = (1 - p) / 2
        low = np.searchsorted(cdf, tail, side="right")
        high = np.searchsorted(cdf, 1 - tail, side="left")
        last = len(self.values) - 1
        return int(self.values[min(low, last)]), int(self.values[min(high, last)])

    def __repr__(self):
        low, high = self.interval()
        return f"Marginal(mean={self.mean:.6g}, sd={self.sd:.4g}, 95% in [{low}, {high}])"


class Unbounded(ValueError):
    """A variable has no measurement or prior, and the factors around it do
    not bound it either.  Not a contradiction: a later factor may bound it."""


class Model:
    """Variables and the factors over them.

    Factors are only ever added, all or none per call to `add`: one that would
    close a loop (connect two variables a second way) is refused, and so is
    one that contradicts the others, so marginals and draws stay exact.
    """

    def __init__(self):
        self._variables = {}
        self._factors = []
        self._factors_of = {}
        # Connected groups: each variable's representative, and their members
        self._root_of = {}
        self._members = {}

    def variable(self, name=None):
        """A new variable.  Names must be unique; the default is `x0`, `x1`...,
        counted across all models, so that models can be merged."""
        if name is None:
            name = f"x{next(_unnamed)}"
        if name in self._variables:
            raise ValueError(f"There is already a variable named {name!r}")
        variable = Variable(name, self)
        self._variables[name] = variable
        self._factors_of[variable] = []
        self._root_of[variable] = variable
        self._members[variable] = [variable]
        return variable

    def variables(self, prefix, n):
        """`n` new variables named `prefix_1`..`prefix_n`."""
        return [self.variable(f"{prefix}_{i}") for i in range(1, n + 1)]

    def add(self, *factors, check=True):
        """Add factors, all or none.

        Refuses a factor that would close a loop.  With `check`, also solves
        each connected group the factors touch and, if they leave some
        variable no possible value, raises `Contradiction` and adds nothing.
        """
        for factor in factors:
            for v in factor.variables:
                if self._factors_of.get(v) is None:
                    raise ValueError(f"{v!r} is not a variable of this model")
        # Loops, found among the connected groups before anything changes
        joined = {}

        def find(root):
            while root in joined:
                root = joined[root]
            return root

        for factor in factors:
            roots = [find(self._root_of[v]) for v in factor.variables]
            if len(set(roots)) != len(roots):
                raise ValueError(
                    f"{factor!r} would close a loop: some of its variables are "
                    "already connected by other factors")
            for root in roots[1:]:
                joined[root] = roots[0]

        lengths = {v: len(self._factors_of[v]) for f in factors for v in f.variables}
        count = len(self._factors)
        unions = []
        for factor in factors:
            self._factors.append(factor)
            for v in factor.variables:
                self._factors_of[v].append(factor)
            first = factor.variables[0]
            for v in factor.variables[1:]:
                if self._root_of[v] is not self._root_of[first]:
                    unions.append(self._union(self._root_of[first], self._root_of[v]))
        if not check:
            return
        try:
            for root in {self._root_of[v] for f in factors for v in f.variables}:
                try:
                    self._solve(root, {root})
                except Unbounded:
                    pass
        except Contradiction:
            for union in reversed(unions):
                self._undo(*union)
            del self._factors[count:]
            for v, length in lengths.items():
                del self._factors_of[v][length:]
            raise

    def absorb(self, other):
        """Move every variable and factor of `other` into this model."""
        if other is self:
            return
        clash = self._variables.keys() & other._variables.keys()
        if clash:
            raise ValueError(f"Both models have variables named {sorted(clash)[:3]}")
        self._variables.update(other._variables)
        self._factors.extend(other._factors)
        self._factors_of.update(other._factors_of)
        self._root_of.update(other._root_of)
        self._members.update(other._members)
        for v in other._variables.values():
            v.model = self
        other.__init__()

    def factors_of(self, variable):
        """The factors that involve `variable`, in the order they were added."""
        return list(self._factors_of[variable])

    def marginal(self, variable):
        """The exact `Marginal` of `variable`, given every factor."""
        solved = self._solve(variable, {variable})
        belief = solved.belief
        values = belief.start + np.arange(len(belief.weights))
        return Marginal(values, belief.weights)

    def sample(self, n, rng=None, variables=None):
        """`n` joint draws of `variables` (default all), as integer arrays by
        variable."""
        rng = util.generator(rng)
        wanted = list(self._variables.values()) if variables is None else list(variables)
        by_group = {}
        for v in wanted:
            by_group.setdefault(self._root_of[v], set()).add(v)
        draws = {}
        for root, some in by_group.items():
            values = self._solve(root, some).draw(rng, n)
            draws.update({v: values[v].astype(np.int64) for v in some})
        return {v: draws[v] for v in wanted}

    def __repr__(self):
        return (f"Model({len(self._variables)} variables, {len(self._factors)} "
                f"factors, {len(self._members)} connected groups)")

    def describe(self, variable):
        """One line per factor that involves `variable`."""
        return "\n".join(repr(f) for f in self._factors_of[variable]) or "(no factors: flat)"

    # ── solving ──────────────────────────────────────────────────────────────

    def _union(self, a, b):
        """Join the groups represented by `a` and `b`; returns how to undo it."""
        if len(self._members[a]) < len(self._members[b]):
            a, b = b, a
        moved = self._members.pop(b)
        for v in moved:
            self._root_of[v] = a
        self._members[a].extend(moved)
        return a, b, len(moved)

    def _undo(self, a, b, n):
        moved = self._members[a][-n:]
        del self._members[a][-n:]
        self._members[b] = moved
        for v in moved:
            self._root_of[v] = b

    def _solve(self, variable, wanted):
        members = self._members[self._root_of[variable]]
        linear = list({id(f): f for v in members for f in self._factors_of[v]
                       if isinstance(f, Linear)}.values())
        low, high = self._domains(members, linear)
        beliefs = []
        for v in members:
            k = np.arange(low[v], high[v] + 1)
            weights = np.ones(len(k))
            for factor in self._factors_of[v]:
                if isinstance(factor, Unary):
                    weights *= factor.weights(k)
            try:
                beliefs.append(_Member(v, Table(low[v], weights)))
            except Contradiction:
                raise Contradiction(f"The factors on {v} leave it no possible value") from None
        facts = {}
        for factor in linear:
            facts[Fact(factor.terms, factor.low, factor.high)] = factor
        try:
            return _Component(beliefs, facts).solve(wanted)
        except Contradiction as error:
            raise Contradiction(f"{facts.get(error.fact)!r} cannot hold") from None

    def _domains(self, members, linear):
        """The values each variable can take: its unary factors' supports,
        narrowed by what the linear factors and the other variables allow.
        A variable with no measurement or prior gets its range this way, and
        a flat prior over that range is the same as no prior at all."""
        low = {v: -math.inf for v in members}
        high = {v: math.inf for v in members}
        for v in members:
            for factor in self._factors_of[v]:
                if isinstance(factor, Unary):
                    a, b = factor.support
                    if a > -math.inf:
                        low[v] = max(low[v], math.ceil(a))
                    if b < math.inf:
                        high[v] = min(high[v], math.floor(b))
        for _ in range(10 * len(members) + 10):
            changed = False
            for factor in linear:
                changed |= _narrow(factor, low, high)
            if not changed:
                break
        for v in members:
            if low[v] > high[v]:
                raise Contradiction(f"The factors around {v} leave it no possible value")
        for v in members:
            if not (np.isfinite(low[v]) and np.isfinite(high[v])):
                raise Unbounded(
                    f"{v} could be any size: it has no measurement or prior, and "
                    "the factors around it do not bound it")
        return {v: int(x) for v, x in low.items()}, {v: int(x) for v, x in high.items()}


_unnamed = itertools.count()


def _narrow(factor, low, high):
    """Narrow each variable of a linear factor to what the others allow.
    Returns whether anything changed."""
    # The range of sign * v for each term
    spans = {v: (s * low[v], s * high[v]) if s > 0 else (s * high[v], s * low[v])
             for v, s in factor.terms.items()}
    finite_low = sum(a for a, _ in spans.values() if a > -math.inf)
    finite_high = sum(b for _, b in spans.values() if b < math.inf)
    infinite_low = sum(a == -math.inf for a, _ in spans.values())
    infinite_high = sum(b == math.inf for _, b in spans.values())
    changed = False
    for v, s in factor.terms.items():
        a, b = spans[v]
        others_low = (-math.inf if infinite_low - (a == -math.inf)
                      else finite_low - (a if a > -math.inf else 0))
        others_high = (math.inf if infinite_high - (b == math.inf)
                       else finite_high - (b if b < math.inf else 0))
        # low <= s * v + others <= high
        lo, hi = factor.low - others_high, factor.high - others_low
        if s < 0:
            lo, hi = -hi, -lo
        lo = math.ceil(lo) if lo > -math.inf else lo
        hi = math.floor(hi) if hi < math.inf else hi
        if lo > low[v]:
            low[v], changed = lo, True
        if hi < high[v]:
            high[v], changed = hi, True
    return changed


class _Member(NamedTuple):
    """A variable in the place of a group's noise node, with its belief: the
    product of its one-variable factors."""
    expr: Variable
    belief: Table


class _Prebuilt:
    """A message kind whose messages are already built."""

    @staticmethod
    def of(member):
        return member.belief


class _Component(Group):
    """One connected part of a model, solved by `Group`'s message passing."""

    def _message_kind(self):
        return _Prebuilt


# ── learning a prior ─────────────────────────────────────────────────────────

def learn_prior(model, variables, *, low=0, high=None, bins=25, iterations=2000):
    """A prior shared by `variables`, learned from their measurements.

    Treats the true values as drawn from one unknown distribution and finds
    the one that makes the `Measured` factors most probable (empirical Bayes,
    by EM).  The distribution is piecewise uniform: about `bins` pieces,
    narrow near `low` and wider further out, up to `high` (default: as high as
    any measurement reaches).  Add it back with `Prior(v, pmf)` for each
    variable.  Other factors are ignored while learning, and the result is a
    point estimate: its own uncertainty is not carried forward.
    """
    tables = []
    for v in variables:
        measured = [f for f in model.factors_of(v) if isinstance(f, Measured)]
        if measured:
            a = max(f.support[0] for f in measured)
            b = min(f.support[1] for f in measured)
            k = np.arange(a, b + 1)
            weights = np.prod([f.weights(k) for f in measured], axis=0)
            tables.append((a, weights))
    if not tables:
        raise ValueError("None of the variables is measured")
    if high is None:
        high = max(a + len(w) - 1 for a, w in tables)
    edges = low + np.unique(np.round(np.r_[0, 1, np.geomspace(2, high - low + 1, bins)]))
    edges = edges.astype(np.int64)
    sizes = np.diff(edges)

    # Each variable's average likelihood within each piece
    likelihood = np.empty((len(tables), len(sizes)))
    for row, (a, weights) in zip(likelihood, tables):
        cumulative = np.r_[0.0, np.cumsum(weights)]
        position = np.clip(edges - a, 0, len(weights))
        row[:] = (cumulative[position[1:]] - cumulative[position[:-1]]) / sizes
    likelihood = likelihood[likelihood.sum(axis=1) > 0]
    likelihood /= likelihood.max(axis=1, keepdims=True)

    mass = np.full(len(sizes), 1 / len(sizes))
    for _ in range(iterations):
        responsibility = likelihood * mass
        responsibility /= responsibility.sum(axis=1, keepdims=True)
        updated = responsibility.mean(axis=0)
        if np.abs(updated - mass).max() < 1e-10:
            mass = updated
            break
        mass = updated
    values = np.arange(edges[0], edges[-1])
    piece = np.searchsorted(edges, values, side="right") - 1
    return Pmf(values, mass[piece] / sizes[piece])
