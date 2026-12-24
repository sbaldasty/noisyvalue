"""Solving for unknowns: from factors to a distribution to draw from.

`solve` picks a solver for one group of unknowns.  Every `Solver` first says
whether it can handle a group (`refusal`), and turns one into a `Solution`:

- `DirectSolver`: one unknown with a single law, drawn from it
- `GaussianSolver`: Gaussian unknowns tied by exact sums, by linear algebra
- `TreeSolver`: whole numbers tied by sums that nest like a tree, by adding up
  tables of probabilities

They are tried in that order, and the first that accepts is used.  All of them
are exact, up to rounding and to the far tails that tables of probabilities
leave out (6 standard deviations for discrete Gaussian noise, and 30 scales for
discrete Laplace noise).  If none accepts, that is an error which gives their
reasons: nothing falls back on an approximation by itself.

If the user permits it (`approximate=True`, wherever something is computed)
there is one more to try:

- `ContinuousSolver`: treats whole numbers with discrete Gaussian noise as
  continuous, so that `GaussianSolver` can solve for them

To support more cases, add a solver to `SOLVERS` or `APPROXIMATE_SOLVERS`.
"""

import functools
import math
from typing import NamedTuple

import numpy as np
import scipy.sparse
import scipy.special

from .factors import Linear
from .laws import DiscreteGaussian, Gaussian
from .messages import Contradiction, Table, belief, has_table


class Solver:
    """A way to solve for some groups.  Never instantiated."""

    name = None

    @classmethod
    def refusal(cls, group):
        """Why this solver cannot handle `group`, or None if it can."""
        raise NotImplementedError

    @classmethod
    def solve(cls, group, wanted):
        """The `Solution` for the members `wanted`, a nonempty list of names.
        Raises `Contradiction` if the factors cannot all hold."""
        raise NotImplementedError


class Solution:
    """The joint posterior of the wanted members of a group.

    `solver` names what found it, and `approximation` says in what way it is
    not exact, or is None.  `dims` is how many independent uniforms it
    takes to give every wanted member a value (`transform`).  `moments` are the
    mean and variance of a member if it was the only one wanted.

    Solutions of one class with the same `pattern` have the same distribution
    but for a shift, so `draw_alike` can draw them all at once.  It is hashable,
    or None if that is not supported.
    """

    solver = None
    approximation = None
    pattern = None

    def draw(self, rng, n):
        """`n` joint draws, as a dict of float arrays by name."""
        return self.draw_alike([self], rng, n)

    @classmethod
    def draw_alike(cls, solutions, rng, n):
        """The draws of independent solutions with one `pattern`, together."""
        raise NotImplementedError

    def transform(self, u):
        """Values by name, for uniforms `u` of shape `(dims, n)`.  A quadrature
        grid over the unit cube serves as well as random numbers."""
        raise NotImplementedError


def solve(group, wanted=None, approximate=False):
    """The posterior of the members `wanted`, by name (default all), from the
    first solver that accepts the group; approximate ones only with `approximate`.

    Raises `NotImplementedError` if none does, and `Contradiction` if the
    factors cannot all hold.
    """
    wanted = list(group.nodes if wanted is None else wanted)
    reasons = []
    for solver in SOLVERS + (APPROXIMATE_SOLVERS if approximate else ()):
        reason = _refusal(solver, group)
        if reason is None:
            return solver.solve(group, wanted)
        reasons.append(f"\n- {solver.name}: {reason}")
    if not approximate:
        reasons += [
            f"\nThe {solver.name} solver could, approximately: it {solver.approximation}. "
            "Pass approximate=True where you sample or plot to allow that."
            for solver in APPROXIMATE_SOLVERS if _refusal(solver, group) is None]
    raise NotImplementedError(
        "No solver can combine what is known about these values." + "".join(reasons))


def _refusal(solver, group):
    """`solver.refusal(group)`, found once for all blocks of one layout."""
    if group.layout is None:
        return solver.refusal(group)
    known = group.layout.refusals
    if solver not in known:
        known[solver] = solver.refusal(group.expanded())
    return known[solver]


# How many numbers to draw in one call, at most
_AT_ONCE = 5_000_000


def draw(solutions, rng, n):
    """`n` joint draws of independent solutions, as a dict of arrays by name.
    Those that are alike are drawn in one NumPy call."""
    alike = {}
    for i, solution in enumerate(solutions):
        pattern = solution.pattern
        alike.setdefault((type(solution), i if pattern is None else (pattern,)), []).append(solution)
    draws = {}
    for (kind, _), batch in alike.items():
        if len(batch) == 1:
            draws.update(batch[0].draw(rng, n))
            continue
        step = max(1, _AT_ONCE // (n * max(1, batch[0].dims)))
        for start in range(0, len(batch), step):
            draws.update(kind.draw_alike(batch[start:start + step], rng, n))
    return draws


# ── one law ──────────────────────────────────────────────────────────────────

class DirectSolver(Solver):
    """Draws a single unknown from its only `Prior` or `Likelihood`, restricted
    to its range.  That works for every law."""

    name = "direct"

    @classmethod
    def refusal(cls, group):
        if group.only_law is None:
            return "it takes a single value about which one thing is known, besides a range"
        return None

    @classmethod
    def solve(cls, group, wanted):
        return DirectSolution(group.only_law, *group.range(group.only_law.name))


class DirectSolution(Solution):
    solver = "direct"
    dims = 1

    def __init__(self, factor, low, high):
        self._factor = factor
        self._low, self._high = float(low), float(high)

    @property
    def moments(self):
        return self._factor.moments(self._low, self._high)

    @property
    def pattern(self):
        params = tuple(vars(self._factor.params).values())
        if any(isinstance(p, np.ndarray) for p in params):
            return None
        _, sign, low, high = self._factor.in_law(self._low, self._high)
        return self._factor.law, params, sign, low, high

    @classmethod
    def draw_alike(cls, solutions, rng, n):
        first = solutions[0]._factor
        _, sign, low, high = first.in_law(solutions[0]._low, solutions[0]._high)
        draws = sign * first.law.sample(
            first.params, rng, size=(len(solutions), n), low=low, high=high)
        return {s._factor.name: s._factor.in_law(s._low, s._high)[0] + row
                for s, row in zip(solutions, draws)}

    def transform(self, u):
        # A quadrature grid repeats each uniform many times
        unique, position = np.unique(u[0], return_inverse=True)
        values = np.asarray(
            self._factor.quantile(unique, self._low, self._high), dtype=float)
        return {self._factor.name: values.reshape(-1)[position]}


# ── linear algebra ───────────────────────────────────────────────────────────

class GaussianSolver(Solver):
    """Gaussian unknowns of which some signed sums are known exactly.

    Before the sums the unknowns are independent and Gaussian, and knowing the
    sums keeps them jointly Gaussian.  The sums may overlap in any way.
    """

    name = "gaussian"
    laws = (Gaussian,)

    @classmethod
    def refusal(cls, group):
        others = sorted({factor.law.__name__ for name in group.nodes
                         for factor in group.laws(name) if factor.law not in cls.laws})
        if others:
            return f"it takes Gaussian noise only, not {', '.join(others)}"
        if any(group.range(name) != (-math.inf, math.inf) for name in group.nodes):
            return "it cannot restrict tied values to a range"
        if any(linear.low != linear.high for linear in group.linears.values()):
            return "it takes sums that are known exactly, not within a range"
        return None

    @classmethod
    def solve(cls, group, wanted):
        if group.layout is not None:
            return GaussianSolution(
                wanted, [group.position(name) for name in wanted], _layout_system(group.layout),
                group.layout.centers(group.obs), group.totals)
        names = list(group.nodes)
        row_of = {name: i for i, name in enumerate(names)}
        # Several laws of one member are a precision-weighted mean
        precision, weighted = np.zeros(len(names)), np.zeros(len(names))
        for i, name in enumerate(names):
            for factor in group.laws(name):
                weight = 1 / factor.params.scale ** 2
                precision[i] += weight
                weighted[i] += weight * factor.center

        linears = list(group.linears.values())
        rows, columns, signs = [], [], []
        for i, linear in enumerate(linears):
            for name, sign in linear.terms.items():
                rows.append(i)
                columns.append(row_of[name])
                signs.append(float(sign))
        sums = scipy.sparse.csr_array(
            (signs, (rows, columns)), shape=(len(linears), len(names)))
        return GaussianSolution(
            wanted, [row_of[name] for name in wanted], _System(1 / precision, sums),
            weighted / precision, np.array([linear.low for linear in linears], dtype=float))


class _System:
    """Independent Gaussians with the variances `variance`, given the value of
    `sums @ x`: all that does not depend on what was observed.  So it is worked
    out once for all blocks with one `Layout`."""

    def __init__(self, variance, sums):
        self.variance, self.sums = variance, sums
        # The covariance of the sums, in units of their standard deviations.
        # Sums that follow from others give it eigenvalues of 0
        covariance = (sums * variance @ sums.T).toarray()
        self.spread = np.sqrt(np.diag(covariance))
        values, vectors = np.linalg.eigh(covariance / self.spread / self.spread[:, None])
        free = values > 1e-10 * max(1, len(values))
        self.dependent = vectors[:, ~free]
        scaled = vectors[:, free] / self.spread[:, None]
        self.inverse = scaled / values[free] @ scaled.T
        self._directions = {}

    def covariance(self, positions):
        """That of some of the unknowns, given the sums."""
        positions = list(positions)
        reach = self.sums[:, positions].toarray() * self.variance[positions]
        return np.diag(self.variance[positions]) - reach.T @ self.inverse @ reach

    def directions(self, positions):
        """The independent directions in which some of the unknowns vary, as a
        matrix that turns standard Gaussians into their deviations."""
        if positions not in self._directions:
            values, vectors = np.linalg.eigh(self.covariance(positions))
            free = values > 1e-12 * self.variance.max()
            if len(self._directions) >= 8:
                self._directions.clear()
            self._directions[positions] = vectors[:, free] * np.sqrt(values[free])
        return self._directions[positions]


@functools.lru_cache(maxsize=64)
def _layout_system(layout):
    return _System(layout.variance, layout.sums)


class GaussianSolution(Solution):
    """Independent Gaussians `x`, given that `sums @ x == totals`."""

    solver = "gaussian"

    def __init__(self, wanted, positions, system, mean, totals):
        self._wanted, self._positions = wanted, tuple(positions)
        self._system = system
        self._totals = totals
        excess = (totals - system.sums @ mean) / system.spread
        if system.dependent.shape[1]:
            size = (abs(totals) + abs(system.sums) @ abs(mean)) / system.spread
            if np.any(abs(system.dependent.T @ excess) > 1e-9 * (1 + size.max(initial=0))):
                raise Contradiction
        self._prior_mean = mean
        self._mean = self._corrected(mean)[list(self._positions)]

    def _corrected(self, x):
        """`x` moved to where the sums hold.  This makes independent draws into
        draws given the sums, and the independent mean into theirs."""
        system = self._system
        excess = (self._totals - (system.sums @ x).T).T
        return x + (system.variance * (system.sums.T @ (system.inverse @ excess)).T).T

    @property
    def moments(self):
        return float(self._mean[0]), float(self._system.covariance(self._positions)[0, 0])

    @property
    def pattern(self):
        # With more members than sums it is less work to draw all of them
        if len(self._positions) > len(self._totals):
            return None
        return id(self._system), self._positions

    def draw(self, rng, n):
        if self.pattern is not None:
            return self.draw_alike([self], rng, n)
        variance = self._system.variance
        noise = np.sqrt(variance)[:, None] * rng.standard_normal((len(variance), n))
        x = self._corrected(self._prior_mean[:, None] + noise)
        return {name: x[i] for name, i in zip(self._wanted, self._positions)}

    @classmethod
    def draw_alike(cls, solutions, rng, n):
        directions = solutions[0]._directions
        draws = directions @ rng.standard_normal((len(solutions), directions.shape[1], n))
        draws += np.stack([s._mean for s in solutions])[:, :, None]
        return {name: row for s, x in zip(solutions, draws) for name, row in zip(s._wanted, x)}

    @property
    def _directions(self):
        return self._system.directions(self._positions)

    @property
    def dims(self):
        return self._directions.shape[1]

    def transform(self, u):
        x = self._mean[:, None] + self._directions @ scipy.special.ndtri(u)
        return dict(zip(self._wanted, x))


class ContinuousSolver(GaussianSolver):
    """As `GaussianSolver`, with discrete Gaussian noise taken to be continuous.

    Means, variances and intervals come out nearly right, as the two kinds of
    noise hardly differ at a scale of `SMALLEST_SCALE` or more.  But draws are not whole
    numbers, so nothing that depends on that is right: two values are never
    equal by chance, and `x > 5` differs from `x >= 6`.  Sums still hold in
    every draw.
    """

    name = "continuous"
    laws = (Gaussian, DiscreteGaussian)
    approximation = "treats whole numbers as continuous"

    # Compared to enumerating small tables with all their margins measured at one
    # scale, the worst errors of a mean and a standard deviation were 0.001 and
    # 0.3% at scale 1, 0.02 and 4% at 0.8, and 0.06 and 13% at 0.7
    SMALLEST_SCALE = 0.8

    @classmethod
    def refusal(cls, group):
        if any(factor.law is DiscreteGaussian and factor.params.scale < cls.SMALLEST_SCALE
               for name in group.nodes for factor in group.laws(name)):
            return ("it takes whole numbers only if everything measured about each has a "
                    f"combined noise scale of at least {cls.SMALLEST_SCALE}")
        return super().refusal(group)

    @classmethod
    def solve(cls, group, wanted):
        solution = super().solve(group, wanted)
        solution.solver, solution.approximation = cls.name, cls.approximation
        return solution


# ── tables along a tree ──────────────────────────────────────────────────────

class TreeSolver(Solver):
    """Whole numbers tied by sums, as long as following the sums from unknown
    to unknown never leads back to the start.  The row *and* column totals of
    one table do.

    One pass over the tree turns each subtree into a `Table` about one unknown;
    a second pass draws from them.  The parts of a sum are added in a balanced
    binary tree, which is what keeps sums of thousands of parts cheap.
    """

    name = "tree"

    @classmethod
    def refusal(cls, group):
        laws = sorted({factor.law.__name__ for name in group.nodes
                       for factor in group.laws(name) if not has_table(factor)})
        if laws:
            return f"it takes integer-valued noise only, not {', '.join(laws)}"
        # A connected graph is a tree if it has the fewest possible links
        if sum(len(terms) - 1 for terms in group.linears) != len(group.nodes) - 1:
            return ("some of the values are already linked to each other by other sums, "
                    "and it takes only sums that nest like a tree")
        return None

    @classmethod
    def solve(cls, group, wanted):
        group = group.expanded()
        root = min(wanted, key=str)
        wanted = set(wanted)

        # Top-down: each sum with the member it was reached from
        linears_at = {name: [] for name in group.nodes}
        for linear in group.linears.values():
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
        beliefs = {name: belief(group, name) for name in group.nodes}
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
        return TreeSolution(root, beliefs[root], steps[::-1])


class _Sum(NamedTuple):
    """A node of the binary tree that adds up the parts of a `Linear`."""
    message: Table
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


class TreeSolution(Solution):
    """The joint posterior of some members of a group, ready to draw from.

    The root is the first wanted member by name, and `belief` its marginal
    posterior, as a `Table`.
    """

    solver = "tree"

    def __init__(self, root, belief, steps):
        self._root = root
        self.belief = belief
        self._steps = steps
        self.dims = 1 + sum(
            (step.linear.low != step.linear.high) + step.total.splits for step in steps)

    @property
    def moments(self):
        return self.belief.moments

    def draw(self, rng, n):
        return self.transform(rng.random((self.dims, n)))

    def transform(self, u):
        u = iter(u)
        values = {self._root: self.belief.draw(next(u))}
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


# Tried in order; the first that accepts a group is used.
SOLVERS = (DirectSolver, GaussianSolver, TreeSolver)

# Tried after those, for groups that permit it.
APPROXIMATE_SOLVERS = (ContinuousSolver,)
