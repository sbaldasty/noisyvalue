"""Random sources tied together by facts about their sums.

Saying that a total equals the sum of its parts makes the sources beneath them
dependent.  A `Group` records that: its members are noise nodes, each of which
keeps its own law (what is known about that source alone), and its `Fact`s each
bound a signed sum of members.  The joint posterior is the product of the laws,
restricted to where every fact holds.  Nothing derived is stored, so the order
in which facts and laws became known cannot matter.

The posterior is solved exactly by message passing, which needs the group to be
a tree: following facts from source to source never leads back to the start.
`assume.py` refuses facts that would close a loop, such as the row *and* column
totals of one table.

One pass over the tree turns each subtree into a `Message`, a distribution over
one source; a second pass draws from them.  The parts of a sum are added in a
balanced binary tree, which is what keeps sums of thousands of parts cheap.
What a message holds is the only thing that depends on the laws, so supporting
another family of laws exactly means adding a `Message` class to
`MESSAGE_KINDS`.
"""

from typing import NamedTuple

import numpy as np

from .graph import NoiseNode


class Contradiction(ValueError):
    """The facts of a group leave no possible value, or none whose probability
    is large enough to compute.  `fact` is the one at which that showed."""

    fact = None


class Fact:
    """`low <= sum(sign * symbol) <= high`, over the symbols of noise nodes.

    `terms` maps each symbol to a sign of 1 or -1.  `low` and `high` are plain
    numbers, possibly infinite, and equal for an exact sum.
    """

    def __init__(self, terms, low, high):
        self.terms = dict(terms)
        self.low = low
        self.high = high

    def renamed(self, symbols):
        return Fact({symbols[s]: sign for s, sign in self.terms.items()}, self.low, self.high)


# ── messages ─────────────────────────────────────────────────────────────────

class Message:
    """A distribution over one source, or over a partial sum of sources."""

    @classmethod
    def accepts(cls, node):
        """Whether the law of `node` can be represented exactly."""
        raise NotImplementedError

    @classmethod
    def of(cls, node):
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
    def of(cls, node):
        support, weights = node.law.tabulate(node.params.map(float))
        return cls(support[0], weights)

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
    """Noise nodes and the facts that tie them, forming a tree.

    Never modified: a new fact makes a new group and points the members' `group`
    at it.  The members' own parameters may change at any time, so a group is
    solved afresh whenever its posterior is needed.
    """

    def __init__(self, nodes, facts):
        self.nodes = {node.expr: node for node in nodes}
        self.facts = tuple(facts)

    def attach(self):
        for node in self.nodes.values():
            node.group = self

    def solve(self, wanted=None):
        """The joint posterior of the symbols `wanted` (default all).

        Raises `Contradiction` if the facts cannot all hold, and
        `NotImplementedError` if no kind of message suits every member.
        """
        kind = self._message_kind()
        wanted = set(self.nodes if wanted is None else wanted)
        root = min(wanted, key=str)

        # Top-down: each fact with the member it was reached from
        facts_at = {symbol: [] for symbol in self.nodes}
        for fact in self.facts:
            for symbol in fact.terms:
                facts_at[symbol].append(fact)
        reached = []
        frontier = [(root, None)]
        while frontier:
            parent, via = frontier.pop()
            for fact in facts_at[parent]:
                if fact is via:
                    continue
                children = [symbol for symbol in fact.terms if symbol != parent]
                reached.append((fact, parent, children))
                frontier.extend((child, fact) for child in children)

        # Bottom-up: fold each fact into the member it was reached from
        beliefs = {symbol: kind.of(node) for symbol, node in self.nodes.items()}
        steps = []
        for fact, parent, children in reversed(reached):
            parts = [_signed(beliefs[c], fact.terms[c]) for c in children]
            sign = fact.terms[parent]
            slope = 0.0
            if fact.low == fact.high:
                slope = _centring_tilt([*parts, _signed(beliefs[parent], sign)], fact.low)
                if slope:
                    parts = [part.tilted(slope) for part in parts]
            # Parts nobody wants are summed on their own and never drawn
            unwanted = [_Sum(m) for c, m in zip(children, parts) if c not in wanted]
            drawn = [_Sum(m, c) for c, m in zip(children, parts) if c in wanted]
            halves = [_add_up(side) for side in (unwanted, drawn) if side]
            if unwanted:
                halves[0] = _Sum(halves[0].message)
            total = _add_up(halves)
            # The tilt has to reach every term of the fact, the parent included
            try:
                beliefs[parent] = _tilted(beliefs[parent], slope * sign).given_sum(
                    sign, total.message, fact.low, fact.high)
            except Contradiction as error:
                error.fact = fact
                raise
            if drawn:
                steps.append(_Step(fact, parent, total))
                wanted.add(parent)
        return SolvedGroup(root, beliefs[root], steps[::-1])

    def _message_kind(self):
        for kind in MESSAGE_KINDS:
            if all(kind.accepts(node) for node in self.nodes.values()):
                return kind
        laws = sorted({node.law.__name__ for node in self.nodes.values()})
        raise NotImplementedError(
            "Sums and equalities are only supported between values with "
            f"integer-valued noise, not {', '.join(laws)}")


class _Sum(NamedTuple):
    """A node of the binary tree that adds up the parts of a fact."""
    message: Message
    symbol: object = None  # at a leaf, the member to draw, if it is wanted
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
    """Drawing the wanted members of `fact` other than `parent`, given it."""
    fact: Fact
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
            (step.fact.low != step.fact.high) + step.total.splits for step in steps)

    @property
    def belief(self):
        """The marginal posterior of the root, the first wanted symbol by
        name, as a `Message`."""
        return self._belief

    def draw(self, rng, n):
        """`n` joint draws, as a dict of float arrays by symbol."""
        return self.transform(rng.random((self.dims, n)))

    def transform(self, u):
        """Values by symbol, for uniforms `u` of shape `(dims, n)`."""
        u = iter(u)
        values = {self._root: self._belief.draw(next(u))}
        for step in self._steps:
            fact = step.fact
            offset = fact.terms[step.parent] * values[step.parent]
            total = fact.low - offset
            if fact.low != fact.high:
                total = step.total.message.draw_between(total, fact.high - offset, next(u))
            pending = [(step.total, total)]
            while pending:
                node, total = pending.pop()
                if node.halves:
                    left, right = node.halves
                    part = right.message.draw_part(left.message, total, next(u))
                    pending += (left, total - part), (right, part)
                elif node.symbol is not None:
                    values[node.symbol] = fact.terms[node.symbol] * total
        # Adding 0.0 turns a negated zero back into plain zero
        return {symbol: np.asarray(v, dtype=float) + 0.0 for symbol, v in values.items()}


def groups_of(nodes):
    """The distinct groups that any of `nodes` belong to."""
    found = {}
    for node in nodes:
        if isinstance(node, NoiseNode) and node.group is not None:
            found[id(node.group)] = node.group
    return tuple(found.values())
