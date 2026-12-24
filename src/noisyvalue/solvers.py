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
- `NestedSolver`: the same for areas within areas (`nested.py`), one at a time and
  then all of them through their totals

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
from .nested import Nested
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
    if (solver is NestedSolver) != isinstance(group, Nested):
        return "it does not take " + (
            "areas tied together level by level" if solver is not NestedSolver else
            "values other than areas tied together level by level")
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

    def check(self, mean, totals):
        """Raise `Contradiction` if the sums cannot have these `totals`."""
        if self.dependent.shape[1]:
            excess = (totals - self.sums @ mean) / self.spread
            size = (abs(totals) + abs(self.sums) @ abs(mean)) / self.spread
            if np.any(abs(self.dependent.T @ excess) > 1e-9 * (1 + size.max(initial=0))):
                raise Contradiction

    def gain(self, positions):
        """By how much each sum being too low raises some of the unknowns."""
        positions = list(positions)
        return self.inverse @ (self.sums[:, positions].toarray() * self.variance[positions])

    def covariance(self, positions):
        """That of some of the unknowns, given the sums.  A position may repeat."""
        positions = np.asarray(positions, dtype=np.int64)
        reach = self.sums[:, positions].toarray() * self.variance[positions]
        alone = np.where(positions[:, None] == positions, self.variance[positions], 0)
        return alone - reach.T @ self.inverse @ reach

    def directions(self, positions):
        """The independent directions in which some of the unknowns vary, as a
        matrix that turns standard Gaussians into their deviations."""
        if positions not in self._directions:
            if len(self._directions) >= 8:
                self._directions.clear()
            self._directions[positions] = _directions(
                self.covariance(positions), self.variance.max())
        return self._directions[positions]


@functools.lru_cache(maxsize=256)
def _layout_system(layout):
    return _System(layout.variance, layout.sums)


class GaussianSolution(Solution):
    """Independent Gaussians `x`, given that `sums @ x == totals`."""

    solver = "gaussian"

    def __init__(self, wanted, positions, system, mean, totals):
        self._wanted, self._positions = wanted, tuple(positions)
        self._system = system
        self._totals = totals
        system.check(mean, totals)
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


# ── areas within areas ───────────────────────────────────────────────────────

class NestedSolver(Solver):
    """For `Nested` groups.  Each unit is solved by itself as `ContinuousSolver`
    does, which gives an estimate of its total.  One pass up the tree combines that
    with what the units inside say, and one pass down conditions each on the unit
    around it.  The rest of a unit then follows its total.
    """

    name = "nested"
    approximation = ContinuousSolver.approximation

    @classmethod
    def refusal(cls, group):
        kinds = {id(unit.group.layout): unit.group for unit in group.units
                 if unit.group.layout is not None}
        singles = (unit.group for unit in group.units if unit.group.layout is None)
        for part in (*kinds.values(), *singles):
            reason = _refusal(ContinuousSolver, part)
            if reason is not None:
                return reason
        return None

    @classmethod
    def solve(cls, group, wanted):
        return NestedSolution(group, wanted)


class NestedSolution(Solution):
    """`_shift + _load * total + residual` for each wanted member, where `total` is
    that of its unit, and the residuals of each unit are independent of it."""

    solver = "nested"
    approximation = ContinuousSolver.approximation

    # Up to this many numbers, work out the covariance of the units' totals
    # rather than draw all of them
    _DENSE = 20_000_000

    def __init__(self, group, wanted):
        self._wanted = list(wanted)
        n = len(group.units)
        mean, variance = np.empty(n), np.empty(n)
        located = {}        # unit -> (indices into wanted, positions)
        for i, name in enumerate(self._wanted):
            number, position = group.locate(name)
            rows, positions = located.setdefault(number, ([], []))
            rows.append(i)
            positions.append(position)

        k = len(self._wanted)
        self._unit = np.empty(k, dtype=np.int64)
        self._shift, self._load = np.empty(k), np.empty(k)
        self._residuals = []    # (directions, rows of `wanted`, by unit) for alike units
        alike = {}
        for number, unit in enumerate(group.units):
            rows, positions = located.get(number, ((), ()))
            self._unit[list(rows)] = number
            alike.setdefault((unit.group.layout, unit.position, tuple(positions)), []).append(
                (number, rows))
        for (layout, link, positions), found in alike.items():
            for start in range(0, len(found), 5000):
                numbers, rows = zip(*found[start:start + 5000])
                units = [group.units[i] for i in numbers]
                self._add_alike(layout, link, positions, units, np.array(numbers),
                                np.array(rows, dtype=np.int64), mean, variance)
        self._totals = _TreeTotals(group.tree, mean, variance, group.extra)

    def _add_alike(self, layout, link, positions, units, numbers, rows, mean, variance):
        """Solve units that are measured alike and wanted alike, each by itself."""
        offset = np.array([unit.offset for unit in units], dtype=float)
        if layout is None:
            alone = [_single(unit.group) for unit in units]
            mean[numbers] = [m for m, _ in alone] + offset
            variance[numbers] = [v for _, v in alone]
            for column in rows.T:
                self._shift[column], self._load[column] = -offset, 1
            return
        system = _layout_system(layout)
        obs = np.stack([unit.group.obs for unit in units])
        centers = layout.centers_of(obs)
        totals = np.stack([unit.group.totals for unit in units])
        if system.dependent.shape[1]:
            for center, total in zip(centers, totals):
                system.check(center, total)
        members = [link, *positions]
        # Of each of `members`, given the sums
        excess = totals - (system.sums @ centers.T).T
        means = centers[:, members] + excess @ system.gain(tuple(members))
        covariance = system.covariance(members)
        mean[numbers], variance[numbers] = means[:, 0] + offset, covariance[0, 0]
        if not positions:
            return
        load = covariance[0, 1:] / covariance[0, 0]
        for column, m, l in zip(rows.T, means.T[1:], load):
            self._load[column] = l
            self._shift[column] = m - l * mean[numbers]
        left = covariance[1:, 1:] - np.outer(load, load) * covariance[0, 0]
        directions = _directions(left, system.variance.max())
        if directions.shape[1]:
            self._residuals.append((directions, rows))

    def draw(self, rng, n):
        units, at = np.unique(self._unit, return_inverse=True)
        if len(units) * self._totals.size <= self._DENSE and len(units) <= 1000:
            mean, covariance = self._totals.moments(units)
            directions = _directions(covariance, np.diag(covariance).max())
            totals = mean[:, None] + directions @ rng.standard_normal((directions.shape[1], n))
        else:
            totals = np.empty((len(units), n))
            step = max(1, self._DENSE // self._totals.size)
            for start in range(0, n, step):
                some = min(step, n - start)
                totals[:, start:start + some] = self._totals.draw(rng, some)[units]
        x = totals[at]
        x *= self._load[:, None]
        x += self._shift[:, None]
        for directions, rows in self._residuals:
            for some in np.array_split(rows, max(1, rows.size * n // _AT_ONCE)):
                x[some] += directions @ rng.standard_normal((len(some), directions.shape[1], n))
        return dict(zip(self._wanted, x))

    def _joint(self):
        """The mean and covariance of the wanted members."""
        units, at = np.unique(self._unit, return_inverse=True)
        mean, covariance = self._totals.moments(units)
        joint = covariance[np.ix_(at, at)] * np.outer(self._load, self._load)
        for directions, rows in self._residuals:
            for row in rows:
                joint[np.ix_(row, row)] += directions @ directions.T
        return self._shift + self._load * mean[at], joint

    @property
    def moments(self):
        mean, covariance = self._joint()
        return float(mean[0]), float(covariance[0, 0])

    @functools.cached_property
    def _spread(self):
        mean, covariance = self._joint()
        return mean, _directions(covariance, np.diag(covariance).max())

    @property
    def dims(self):
        return self._spread[1].shape[1]

    def transform(self, u):
        mean, directions = self._spread
        return dict(zip(self._wanted, mean[:, None] + directions @ scipy.special.ndtri(u)))


def _single(group):
    """The mean and variance of a lone unknown with Gaussian measurements."""
    (name,) = group.nodes
    laws = group.laws(name)
    weights = [1 / factor.params.scale ** 2 for factor in laws]
    variance = 1 / sum(weights)
    return variance * sum(w * f.center for w, f in zip(weights, laws)), variance


def _directions(covariance, scale):
    """A matrix that turns standard Gaussians into ones with this covariance,
    without the directions that hardly vary compared to the variance `scale`."""
    values, vectors = np.linalg.eigh(covariance)
    free = values > 1e-12 * scale
    return vectors[:, free] * np.sqrt(values[free])


class _TreeTotals:
    """The totals of the units of a `nested.Tree`: given an independent estimate of
    each with its variance, that each is the sum of those inside it and `extra`.

    For a unit, `s` and `mu` are the variance and mean of its total as far as it and
    the units inside tell.  `inside_s` and `inside_mu` are those of the sum of the
    units directly inside it, without its own estimate.
    """

    def __init__(self, tree, mean, variance, extra):
        self.tree, self.size = tree, tree.size
        self.s, self.mu = variance.copy(), mean.copy()
        self.inside_s, self.inside_mu = np.zeros(tree.size), extra.copy()
        self._extra = extra
        for units in (*reversed(tree.levels), np.array([tree.root])):
            inner = units[self.inside_s[units] > 0]
            own, other = 1 / self.s[inner], 1 / self.inside_s[inner]
            self.mu[inner] = (own * self.mu[inner] + other * self.inside_mu[inner]) / (own + other)
            self.s[inner] = 1 / (own + other)
            above = tree.parents[units]
            if above[0] >= 0:
                np.add.at(self.inside_s, above, self.s[units])
                np.add.at(self.inside_mu, above, self.mu[units])

    def draw(self, rng, n):
        """`n` joint draws of every total, one row for each."""
        tree = self.tree
        x = self.mu[:, None] + np.sqrt(self.s)[:, None] * rng.standard_normal((self.size, n))
        # Independent so far, given the units inside.  From the top down, spread
        # what a unit's total differs from the sum inside it
        for units in tree.levels:
            above, position = np.unique(tree.parents[units], return_inverse=True)
            sums = scipy.sparse.csr_array(
                (np.ones(len(units)), (position, np.arange(len(units)))),
                shape=(len(above), len(units))) @ x[units]
            excess = x[above] - self._extra[above, None] - sums
            x[units] += (self.s[units] / self.inside_s[tree.parents[units]])[:, None] * (
                excess[position])
        return x

    def means(self):
        x = self.mu.copy()
        for units in self.tree.levels:
            above = self.tree.parents[units]
            x[units] += self.s[units] / self.inside_s[above] * (x[above] - self.inside_mu[above])
        return x

    def moments(self, units):
        """The mean and covariance of the totals of some units.

        `g[u, j]` is how much total `j` goes up with that of `u`, as far as the units
        directly inside tell.  Given the unit around them, units `c` have covariance
        `diag(s) - s s' / sum(s)`, independently for each unit around.
        """
        tree, s = self.tree, self.s
        columns = np.arange(len(units))
        g = np.zeros((self.size, len(units)))
        covariance = np.zeros((len(units), len(units)))
        g[units, columns] = 1
        for level in reversed(tree.levels):
            some = level[np.any(g[level] != 0, axis=1)]
            above = tree.parents[some]
            covariance += (g[some] * s[some, None]).T @ g[some]
            parents, position = np.unique(above, return_inverse=True)
            up = np.zeros((len(parents), len(units)))
            np.add.at(up, position, g[some] * (s[some] / self.inside_s[above])[:, None])
            covariance -= (up * self.inside_s[parents, None]).T @ up
            g[parents] += up
        top = g[tree.root]
        covariance += s[tree.root] * np.outer(top, top)
        return self.means()[units], covariance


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
APPROXIMATE_SOLVERS = (ContinuousSolver, NestedSolver)
