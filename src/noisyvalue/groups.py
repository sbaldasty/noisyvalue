"""Random sources and the factors that are known about them.

A `Group` holds noise nodes and factors over them (see `factors.py`).  Each
member keeps its own law, and the joint posterior is the product of the laws
and every factor: `Range`s and `Prior`s of one member, and `Linear`s that
bound a signed sum of members and so make them dependent.  Nothing derived is
stored, so the order in which factors became known cannot matter.

Every source without parents is drawn through a solved form
(`solve_sources`): a `SolvedGroup` for a group, and a `SolvedAlone` for a
source with no factor but ranges (or none), drawn from its own law restricted
to them (`range_of`), which works for every law, continuous ones included.
Both are a deterministic function of uniforms, for sampling and quadrature
alike.  Groups are solved as described below.

For a source with parents (`deps`) a range is not evidence about the parents:
it restricts the source's law given them, draw by draw, as the truncated noise
of `NoisyFloat.gaussian(..., low=0)` is.  Such a source only ever has ranges,
since assumptions refuse it.

The posterior is solved exactly by message passing, which needs the group to be
a tree: following `Linear`s from source to source never leads back to the start.
`assume.py` refuses sums that would close a loop, such as the row *and* column
totals of one table.

One pass over the tree turns each subtree into a `Message`, a distribution over
one source; a second pass draws from them.  The parts of a sum are added in a
balanced binary tree, which is what keeps sums of thousands of parts cheap.
What a message holds is the only thing that depends on the laws, so supporting
another family of laws exactly means adding a `Message` class to
`MESSAGE_KINDS`.
"""

import math
from typing import NamedTuple

import numpy as np

from .factors import Linear, Prior, Range
from .graph import NoiseNode, same_function
from .operations import number


class Contradiction(ValueError):
    """The factors of a group leave no possible value, or none whose
    probability is large enough to compute.  `factor` is the `Linear` at
    which that showed, if any."""

    factor = None


# ── messages ─────────────────────────────────────────────────────────────────

class Message:
    """A distribution over one source, or over a partial sum of sources."""

    @classmethod
    def accepts(cls, node):
        """Whether the law of `node` can be represented exactly."""
        raise NotImplementedError

    @classmethod
    def of(cls, law, params, low=-np.inf, high=np.inf):
        """The law at these parameters, which are floats, restricted to
        `[low, high]`."""
        raise NotImplementedError

    def weighted(self, factor):
        """This distribution times a one-source factor with `weights(k)`."""
        raise NotImplementedError

    def negated(self):
        raise NotImplementedError

    def plus(self, other):
        """The sum of two independent quantities."""
        raise NotImplementedError

    def given_sum(self, sign, other, low, high):
        """This quantity `x`, given `low <= sign * x + other <= high`."""
        raise NotImplementedError

    def tilted(self, slope):
        """This distribution reweighted by `exp(slope * value)`."""
        raise NotImplementedError

    @property
    def moments(self):
        """The mean and variance."""
        raise NotImplementedError

    def draw(self, u):
        """Values at the quantiles `u`; uniform `u` gives random draws."""
        raise NotImplementedError

    def draw_between(self, low, high, u):
        """As `draw`, restricted to `[low, high]`, which may vary per draw."""
        raise NotImplementedError

    def draw_part(self, rest, total, u):
        """As `draw`, given that this plus the independent `rest` is `total`."""
        raise NotImplementedError


class Table(Message):
    """Probabilities of the consecutive integers from `start`.

    Serves any law with a `tabulate(params)` method returning its support and
    probabilities, and is as exact as that table.
    """

    # Smaller probabilities are dropped.  The product of two kept ones is still
    # an ordinary number; below about 1e-308 arithmetic is many times slower.
    TINY = 1e-150

    # Most table entries `draw_part` works on at once
    CHUNK = 4_000_000

    def __init__(self, start, weights):
        total = weights.sum()
        nonzero = np.flatnonzero(weights > self.TINY * total)
        if nonzero.size == 0 or not np.isfinite(total):
            raise Contradiction
        first, last = nonzero[0], nonzero[-1]
        self.start = int(start) + int(first)
        self.weights = weights[first:last + 1] / total
        # Accumulated from both ends, so neither tail is lost to rounding.
        self._below = np.concatenate([[0.0], np.cumsum(self.weights)])
        self._above = np.concatenate([np.cumsum(self.weights[::-1])[::-1], [0.0]])

    @classmethod
    def accepts(cls, node):
        return hasattr(node.law, "tabulate")

    @classmethod
    def of(cls, law, params, low=-np.inf, high=np.inf):
        try:
            support, weights = law.tabulate(params, low, high)
        except ValueError:
            raise Contradiction from None
        return cls(support[0], weights)

    def weighted(self, factor):
        k = self.start + np.arange(len(self.weights))
        return Table(self.start, self.weights * factor.weights(k))

    def negated(self):
        return Table(-(self.start + len(self.weights) - 1), self.weights[::-1])

    def plus(self, other):
        return Table(self.start + other.start, np.convolve(self.weights, other.weights))

    def given_sum(self, sign, other, low, high):
        x = self.start + np.arange(len(self.weights))
        first, end = other._range(low - sign * x, high - sign * x)
        if low == high:
            padded = np.append(other.weights, 0.0)
            mass = np.where(end > first, padded[first], 0.0)
        else:
            mass = np.where(
                other._below[first] > 0.5,
                other._above[first] - other._above[end],
                other._below[end] - other._below[first])
        return Table(self.start, self.weights * np.maximum(mass, 0.0))

    def tilted(self, slope):
        exponents = slope * np.arange(len(self.weights))
        # Zero weights stay zero whatever their exponent
        exponents -= exponents[self.weights > 0].max()
        with np.errstate(over="ignore", invalid="ignore"):
            weights = np.where(self.weights > 0, self.weights * np.exp(exponents), 0.0)
        return Table(self.start, weights)

    @property
    def moments(self):
        offset = np.arange(len(self.weights))
        mean = self.weights @ offset
        return self.start + mean, self.weights @ (offset - mean) ** 2

    def draw(self, u):
        return self.draw_between(-np.inf, np.inf, u)

    def draw_between(self, low, high, u):
        first, end = self._range(low, high)
        from_below = self._below[first] + u * (self._below[end] - self._below[first])
        from_above = self._above[first] - u * (self._above[first] - self._above[end])
        index = np.where(
            self._below[first] > 0.5,
            np.searchsorted(-self._above, -from_above, side="right") - 1,
            np.searchsorted(self._below, from_below, side="right") - 1)
        return self.start + np.clip(index, first, end - 1)

    def draw_part(self, rest, total, u):
        # One row of conditional probabilities per distinct total
        totals, row = np.unique(np.asarray(total).astype(int), return_inverse=True)
        order = np.argsort(row, kind="stable")
        chunk = max(1, self.CHUNK // len(self.weights))
        ends = np.searchsorted(row[order], np.arange(0, len(totals) + chunk, chunk))
        result = np.empty(len(row), dtype=int)
        for i, (first, end) in enumerate(zip(ends[:-1], ends[1:])):
            draws = order[first:end]
            result[draws] = self._draw_rows(
                rest, totals[i * chunk:(i + 1) * chunk], row[draws] - i * chunk, u[draws])
        return result

    def _draw_rows(self, rest, totals, row, u):
        other = totals[:, None] - self.start - np.arange(len(self.weights)) - rest.start
        inside = (other >= 0) & (other < len(rest.weights))
        joint = self.weights * np.where(
            inside, rest.weights[np.clip(other, 0, len(rest.weights) - 1)], 0.0)
        # Scaled first, as products of two small weights may be tiny
        joint /= joint.max(axis=1, keepdims=True)
        cdf = np.cumsum(joint, axis=1)
        cdf /= cdf[:, -1:]
        last = len(self.weights) - 1 - np.argmax(joint[:, ::-1] > 0, axis=1)
        # Offsetting each row by its number makes one sorted array of them all
        flat = (cdf + np.arange(len(totals))[:, None]).ravel()
        index = np.searchsorted(flat, row + u, side="right") - row * len(self.weights)
        return self.start + np.clip(index, 0, last[row])

    def _range(self, low, high):
        """Positions `[first, end)` of the integers in `[low, high]`."""
        size = len(self.weights)
        first = np.clip(np.ceil(np.asarray(low, dtype=float)) - self.start, 0, size)
        end = np.clip(np.floor(np.asarray(high, dtype=float)) - self.start + 1, 0, size)
        return first.astype(int), np.maximum(first, end).astype(int)


# Tried in order; the first that accepts every member of a group is used.
MESSAGE_KINDS = (Table,)


# ── groups ───────────────────────────────────────────────────────────────────

class Group:
    """Noise nodes and the factors over them; the `Linear` ones form a tree.

    Factors are kept combined: one `Range` and at most one `Prior` per member,
    and one `Linear` per set of signed terms, so `linears` maps those terms to
    it.  A group is built up with `add` and `absorb`, and never modified once
    attached: a new factor makes a new group and points the members' `group`
    at it.  The members' own parameters may change at any time, so a group is
    solved afresh whenever its posterior is needed.  A member's range is
    passed to its law, which restricts itself to it more exactly than
    weighting its table would (a table spans only so far from the law's
    centre).
    """

    def __init__(self, nodes, factors=()):
        self.nodes = {node.name: node for node in nodes}
        self.linears = {}  # frozenset of the terms of a Linear -> the Linear
        self.ranges = {}   # name -> Range
        self.priors = {}   # name -> Prior
        for factor in factors:
            self.add(factor)

    @property
    def factors(self):
        return (*self.linears.values(), *self.ranges.values(), *self.priors.values())

    @property
    def size(self):
        return len(self.nodes) + len(self.linears)

    def add(self, factor):
        """Add a factor about members, combined with what is known: ranges
        of one member, and sums over the same terms, narrow each other.
        Raises `ValueError` for a second prior on a member."""
        if isinstance(factor, Linear):
            terms = frozenset(factor.terms.items())
            known = self.linears.get(terms)
            if known is not None:
                factor = Linear(
                    factor.terms, max(known.low, factor.low), min(known.high, factor.high))
            self.linears[terms] = factor
        elif isinstance(factor, Range):
            known = self.ranges.get(factor.name)
            if known is not None:
                factor = Range(factor.name, max(known.low, factor.low),
                               min(known.high, factor.high))
            self.ranges[factor.name] = factor
        elif isinstance(factor, Prior):
            if factor.name in self.priors:
                raise ValueError(f"{factor.name} already has a prior")
            self.priors[factor.name] = factor
        else:
            raise TypeError(f"Not a factor: {factor!r}")

    def absorb(self, other):
        """Add the members and factors of `other`, which shares none."""
        self.nodes.update(other.nodes)
        self.linears.update(other.linears)
        self.ranges.update(other.ranges)
        self.priors.update(other.priors)

    def range(self, name):
        """The ends of a member's range, as plain numbers."""
        r = self.ranges.get(name)
        return (-math.inf, math.inf) if r is None else (r.low, r.high)

    @property
    def lone(self):
        """Whether this is one member drawn from its own law: no factor but
        a range, which its law is restricted to."""
        return len(self.nodes) == 1 and not self.linears and not self.priors

    def _belief(self, kind, name):
        node = self.nodes[name]
        low, high = self.range(name)
        belief = kind.of(node.law, node.params.map(float), float(low), float(high))
        prior = self.priors.get(name)
        return belief if prior is None else belief.weighted(prior)

    def attach(self):
        for node in self.nodes.values():
            node.group = self

    def solve(self, wanted=None):
        """The joint posterior of the members `wanted`, by name (default all).

        Raises `Contradiction` if the factors cannot all hold, and
        `NotImplementedError` if no kind of message suits every member.  A
        `lone` group is drawn from its member's law: a `SolvedAlone`.
        """
        if self.lone:
            (node,) = self.nodes.values()
            return SolvedAlone(node)
        kind = self._message_kind()
        wanted = set(self.nodes if wanted is None else wanted)
        root = min(wanted, key=str)

        # Top-down: each sum with the member it was reached from
        linears_at = {name: [] for name in self.nodes}
        for linear in self.linears.values():
            for name in linear.terms:
                linears_at[name].append(linear)
        reached = []
        frontier = [(root, None)]
        while frontier:
            parent, via = frontier.pop()
            for linear in linears_at[parent]:
                if linear is via:
                    continue
                children = [name for name in linear.terms if name != parent]
                reached.append((linear, parent, children))
                frontier.extend((child, linear) for child in children)

        # Bottom-up: fold each sum into the member it was reached from
        beliefs = {name: self._belief(kind, name) for name in self.nodes}
        steps = []
        for linear, parent, children in reversed(reached):
            parts = [_signed(beliefs[c], linear.terms[c]) for c in children]
            sign = linear.terms[parent]
            slope = 0.0
            if linear.low == linear.high:
                slope = _centring_tilt([*parts, _signed(beliefs[parent], sign)], linear.low)
                if slope:
                    parts = [part.tilted(slope) for part in parts]
            # Parts nobody wants are summed on their own and never drawn
            unwanted = [_Sum(m) for c, m in zip(children, parts) if c not in wanted]
            drawn = [_Sum(m, c) for c, m in zip(children, parts) if c in wanted]
            halves = [_add_up(side) for side in (unwanted, drawn) if side]
            if unwanted:
                halves[0] = _Sum(halves[0].message)
            total = _add_up(halves)
            # The tilt has to reach every term of the sum, the parent included
            try:
                beliefs[parent] = _tilted(beliefs[parent], slope * sign).given_sum(
                    sign, total.message, linear.low, linear.high)
            except Contradiction as error:
                error.factor = linear
                raise
            if drawn:
                steps.append(_Step(linear, parent, total))
                wanted.add(parent)
        return SolvedGroup(root, beliefs[root], steps[::-1])

    def _message_kind(self):
        for kind in MESSAGE_KINDS:
            if all(kind.accepts(node) for node in self.nodes.values()):
                return kind
        laws = sorted({node.law.__name__ for node in self.nodes.values()})
        raise NotImplementedError(
            "Sums, equalities and priors are only supported for values with "
            f"integer-valued noise, not {', '.join(laws)}")


class _Sum(NamedTuple):
    """A node of the binary tree that adds up the parts of a `Linear`."""
    message: Message
    name: object = None  # at a leaf, the member to draw, if it is wanted
    halves: tuple = ()     # the two nodes this one is the sum of

    @property
    def splits(self):
        return 1 + sum(half.splits for half in self.halves) if self.halves else 0


def _add_up(sums):
    if len(sums) == 1:
        return sums[0]
    middle = len(sums) // 2
    left, right = _add_up(sums[:middle]), _add_up(sums[middle:])
    return _Sum(left.message.plus(right.message), halves=(left, right))


def _signed(message, sign):
    return message if sign > 0 else message.negated()


def _tilted(message, slope):
    return message.tilted(slope) if slope else message


def _centring_tilt(messages, total):
    """A `slope` that makes `total` a typical sum once all are tilted by it.

    Reweighting every term of a sum by `exp(slope * value)` multiplies the
    joint probability by `exp(slope * total)`, a constant once the total is
    known, so it changes nothing.  But it avoids computing with the far tail of
    the sum, where the probabilities may be too small to represent.  Returns 0
    when the total is typical already.
    """
    slope, limits = 0.0, [-np.inf, np.inf]
    for _ in range(100):
        moments = [_tilted(m, slope).moments for m in messages]
        mean, variance = np.sum(moments, axis=0)
        # Being within a few standard deviations is enough
        if abs(total - mean) <= 4 * np.sqrt(variance):
            break
        # The mean grows with the slope: Newton's method, kept in bounds
        limits[0 if mean < total else 1] = slope
        step = (total - mean) / variance if variance > 0 else np.inf
        if limits[0] < slope + step < limits[1]:
            slope += step
        elif np.isfinite(limits).all():
            slope = np.mean(limits)
        else:
            break  # no slope can reach this total
    return slope


class _Step(NamedTuple):
    """Drawing the wanted members of `linear` other than `parent`, given it."""
    linear: Linear
    parent: object
    total: _Sum


class SolvedGroup:
    """The joint posterior of some members of a group, ready to draw from.

    Draws are a deterministic function of `dims` independent uniforms, so a
    quadrature grid over the unit cube serves as well as random numbers.
    """

    def __init__(self, root, belief, steps):
        self._root = root
        self._belief = belief
        self._steps = steps
        self.dims = 1 + sum(
            (step.linear.low != step.linear.high) + step.total.splits for step in steps)

    @property
    def belief(self):
        """The marginal posterior of the root, the first wanted member by
        name, as a `Message`."""
        return self._belief

    def draw(self, rng, n):
        """`n` joint draws, as a dict of float arrays by name."""
        return self.transform(rng.random((self.dims, n)))

    def transform(self, u):
        """Values by name, for uniforms `u` of shape `(dims, n)`."""
        u = iter(u)
        values = {self._root: self._belief.draw(next(u))}
        for step in self._steps:
            linear = step.linear
            offset = linear.terms[step.parent] * values[step.parent]
            total = linear.low - offset
            if linear.low != linear.high:
                total = step.total.message.draw_between(total, linear.high - offset, next(u))
            pending = [(step.total, total)]
            while pending:
                node, total = pending.pop()
                if node.halves:
                    left, right = node.halves
                    part = right.message.draw_part(left.message, total, next(u))
                    pending += (left, total - part), (right, part)
                elif node.name is not None:
                    values[node.name] = linear.terms[node.name] * total
        # Adding 0.0 turns a negated zero back into plain zero
        return {name: np.asarray(v, dtype=float) + 0.0 for name, v in values.items()}


class SolvedAlone:
    """One source drawn from its own law, restricted to its range: a source
    in no group, or alone in one with only ranges.  The same interface as
    `SolvedGroup`, with one uniform per draw."""

    dims = 1

    def __init__(self, node):
        self._name = node.name
        self._law = node.law
        self._params = node.params.map(float)
        self._low, self._high = map(float, range_of(node))

    def draw(self, rng, n):
        """`n` draws, as a dict of one float array by name."""
        return {self._name: self._law.sample(
            self._params, rng, size=(n,), low=self._low, high=self._high)}

    def transform(self, u):
        """Values by name, for uniforms `u` of shape `(1, n)`."""
        # A quadrature grid repeats each uniform many times
        unique, position = np.unique(u[0], return_inverse=True)
        values = np.asarray(
            self._law.quantile(self._params, unique, self._low, self._high), dtype=float)
        return {self._name: values.reshape(-1)[position]}


def solve_sources(nodes):
    """Solved forms that draw the noise `nodes`, which have no parents,
    jointly: `SolvedGroup`s first, then a `SolvedAlone` per other node, so
    that random draws come in the same order as ever."""
    nodes = list({node.name: node for node in nodes}.values())
    wanted = {node.name for node in nodes}
    solved = [group.solve([s for s in group.nodes if s in wanted])
              for group in groups_of(nodes) if not group.lone]
    return tuple(solved) + tuple(SolvedAlone(node) for node in nodes if _drawn_alone(node))


def same_source(a, b):
    """Whether two noise nodes with one name are one distribution: the same
    law and parameters, and either one group or, both drawn alone, one
    range.  Two reads of one Wikimedia cell are the latter."""
    if a.law is not b.law or not all(
            map(same_function, a.params.as_dict().values(), b.params.as_dict().values())):
        return False
    if a.group is b.group:
        return True
    return _drawn_alone(a) and _drawn_alone(b) and range_of(a) == range_of(b)


def bounded(node, low=-math.inf, high=math.inf):
    """`node`, new and in no group, with the factor `low <= node <= high`
    attached; infinite ends add nothing.

    The range becomes a factor, as `assume_between` would make it, but
    without its checks: for code that builds many values at once and knows
    the range is possible.  It is also how a law is truncated, as in
    `NoisyFloat.gaussian(..., low=0)`.
    """
    low, high = number(low), number(high)
    if low != -math.inf or high != math.inf:
        Group([node], [Range(node.name, low, high)]).attach()
    return node


def _drawn_alone(node):
    """Whether `node` is drawn from its own law, not through a group."""
    return node.group is None or node.group.lone


def range_of(node):
    """The ends of the range `node` is known to lie in, as plain numbers;
    infinite if none is.  A node with no other factor is drawn from its law
    restricted to them (`SolvedAlone`), as is noise with parents."""
    return (-math.inf, math.inf) if node.group is None else node.group.range(node.name)


def groups_of(nodes):
    """The distinct groups that any of `nodes` belong to."""
    found = {}
    for node in nodes:
        if isinstance(node, NoiseNode) and node.group is not None:
            found[id(node.group)] = node.group
    return tuple(found.values())
