"""Solving for unknowns: from factors to a distribution to draw from.

`solve` picks a solver for one group of unknowns.  Every `Solver` first says
whether it can handle a group (`refusal`), and turns one into a `Solution`:

- `DirectSolver`: one unknown with a single law, drawn from it
- `GaussianSolver`: Gaussian unknowns tied by exact sums, by linear algebra
- `TreeSolver`: whole numbers tied by sums that nest like a tree, by adding up
  tables of probabilities
- `MixtureSolver`: the same, where priors depend on a few other unknowns, by
  trying every value of those

They are tried in that order, and the first that accepts is used.  All of them
are exact, up to rounding and to the far tails that tables of probabilities
leave out (6 standard deviations for discrete Gaussian noise, and 30 scales for
discrete Laplace noise).  If none accepts, that is an error which gives their
reasons: nothing falls back on an approximation by itself.

If the user permits it (`approximate=True`, wherever something is computed)
there is one more to try:

- `ContinuousSolver`: treats whole numbers with discrete Gaussian noise as
  continuous, so that `GaussianSolver` can solve for them
- `PropagationSolver`: priors that depend on other unknowns, by finding Gaussians to put in
  their place
- `NestedPropagationSolver`: the same for areas within areas (`propagation.py`)
- `NestedSolver`: as `ContinuousSolver` for areas within areas (`nested.py`), one at a time and
  then all of them through their links

To support more cases, add a solver to `SOLVERS` or `APPROXIMATE_SOLVERS`.
"""

from __future__ import annotations

import functools
import itertools
import math
import warnings
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.csgraph
import scipy.special

from . import propagation
from .blocks import Block
from .factors import Likelihood, Linear, Prior, Suppressed
from .gaussian import directions as _directions, inverse as _inverse
from .laws import DiscreteGaussian, Gaussian
from .nested import KNOWN, Nested
from .messages import Contradiction, Table, belief, has_table

if TYPE_CHECKING:
    import numpy.typing as npt

    from .blocks import Layout
    from .groups import Group
    from .learning import Learner
    from .nested import Tree, Unit

    # How many units there are of some kinds, as pairs of a kind and a number
    type _Counts = tuple[tuple[int, int], ...]
    # A unit with priors that depend on its size: its number, the unit, and of its wanted
    # members the indices into `wanted` and the positions
    type _Dependent = tuple[int, Unit, Sequence[int], Sequence[int]]
    # Of the links of all units: the means, and positions in the list of covariances
    type _Links = tuple[np.ndarray, np.ndarray, list[Any]]


class Solver:
    """A way to solve for some groups.  Never instantiated.  Those with `nested` take a
    `Nested`, and others any other `Group`, which `_refusal` sees to."""

    name: ClassVar[str | None] = None
    approximation: ClassVar[str]    # of approximate ones, what they do
    # Whether it is for groups with `Conditional`s, or for others
    conditional: ClassVar[bool] = False
    # Whether it is for `Nested` groups, or for others
    nested: ClassVar[bool] = False

    @classmethod
    def refusal(cls, group: Any) -> str | None:
        """Why this solver cannot handle `group`, or None if it can."""
        raise NotImplementedError

    @classmethod
    def solve(cls, group: Any, wanted: list[str]) -> Solution:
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

    solver: str | None = None
    approximation: str | None = None

    @property
    def pattern(self) -> Hashable | None:
        return None

    @property
    def dims(self) -> int:
        raise NotImplementedError

    @property
    def moments(self) -> tuple[float, float]:
        raise NotImplementedError

    def draw(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        """`n` joint draws, as a dict of float arrays by name."""
        return self.draw_alike([self], rng, n)

    @classmethod
    def draw_alike(cls, solutions: Sequence[Any], rng: np.random.Generator,
                   n: int) -> dict[str, np.ndarray]:
        """The draws of independent solutions with one `pattern`, together."""
        raise NotImplementedError

    def transform(self, u: np.ndarray) -> dict[str, np.ndarray]:
        """Values by name, for uniforms `u` of shape `(dims, n)`.  A quadrature
        grid over the unit cube serves as well as random numbers."""
        raise NotImplementedError


def solve(group: Group, wanted: Iterable[str] | None = None, approximate: bool = False) -> Solution:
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


def _refusal(solver: type[Solver], group: Group) -> str | None:
    """`solver.refusal(group)`, found once for all blocks of one layout."""
    if solver.nested != isinstance(group, Nested):
        return "it does not take " + (
            "areas tied together level by level" if not solver.nested else
            "values other than areas tied together level by level")
    if group.dependent != solver.conditional:
        return "it " + (
            "takes only values whose priors depend on another value" if solver.conditional else
            "does not take priors that depend on another value")
    if not isinstance(group, Block) or group.dependent:
        return solver.refusal(group.expanded() if isinstance(group, Block) else group)
    known = group.layout.refusals
    if solver not in known:
        known[solver] = solver.refusal(group.expanded())
    return known[solver]


# How many numbers to draw in one call, at most
_AT_ONCE = 5_000_000


def draw(solutions: Iterable[Solution], rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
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
    def refusal(cls, group: Group) -> str | None:
        if group.only_law is None:
            return "it takes a single value about which one thing is known, besides a range"
        return None

    @classmethod
    def solve(cls, group: Group, wanted: list[str]) -> Solution:
        factor = group.only_law
        assert factor is not None       # or it is refused
        return DirectSolution(factor, *group.range(factor.name))


class DirectSolution(Solution):
    solver = "direct"

    def __init__(self, factor: Prior | Likelihood, low: float, high: float) -> None:
        self._factor = factor
        self._low, self._high = float(low), float(high)

    @property
    def dims(self) -> int:
        return 1

    @property
    def moments(self) -> tuple[float, float]:
        return self._factor.moments(self._low, self._high)

    @property
    def pattern(self) -> Hashable | None:
        params = tuple(vars(self._factor.params).values())
        if any(isinstance(p, np.ndarray) for p in params):
            return None
        _, sign, low, high = self._factor.in_law(self._low, self._high)
        return self._factor.law, params, sign, low, high

    @classmethod
    def draw_alike(cls, solutions: Sequence[Self], rng: np.random.Generator,
                   n: int) -> dict[str, np.ndarray]:
        first = solutions[0]._factor
        _, sign, low, high = first.in_law(solutions[0]._low, solutions[0]._high)
        draws = sign * first.law.sample(
            first.params, rng, size=(len(solutions), n), low=low, high=high)
        return {s._factor.name: s._factor.in_law(s._low, s._high)[0] + row
                for s, row in zip(solutions, draws)}

    def transform(self, u: np.ndarray) -> dict[str, np.ndarray]:
        # A quadrature grid repeats each uniform many times
        unique, position = np.unique(u[0], return_inverse=True)
        values = np.asarray(
            self._factor.quantile(unique, self._low, self._high), dtype=float)
        return {self._factor.name: values.reshape(-1)[position]}


_WITHHELD = "it takes measured values, not ones that were withheld for being small"


# ── linear algebra ───────────────────────────────────────────────────────────

class GaussianSolver(Solver):
    """Gaussian unknowns of which some signed sums are known exactly.

    Before the sums the unknowns are independent and Gaussian, and knowing the
    sums keeps them jointly Gaussian.  The sums may overlap in any way.
    """

    name = "gaussian"
    laws = (Gaussian,)

    @classmethod
    def refusal(cls, group: Group) -> str | None:
        others = sorted({factor.law.__name__ for name in group.nodes
                         for factor in group.laws(name) if factor.law not in cls.laws})
        if others:
            return f"it takes Gaussian noise only, not {', '.join(others)}"
        if any(isinstance(factor, Suppressed)
               for name in group.nodes for factor in group.laws(name)):
            return _WITHHELD
        if any(group.range(name) != (-math.inf, math.inf) for name in group.nodes):
            return "it cannot restrict tied values to a range"
        if any(linear.low != linear.high for linear in group.linears.values()):
            return "it takes sums that are known exactly, not within a range"
        return None

    @classmethod
    def solve(cls, group: Group, wanted: list[str]) -> Solution:
        if isinstance(group, Block):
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
                # Only a `Suppressed` has no center, and those are refused
                weighted[i] += weight * factor.center  # type: ignore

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

    def __init__(self, variance: np.ndarray, sums: Any) -> None:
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
        self._directions: dict[tuple[int, ...], np.ndarray] = {}

    def check(self, mean: np.ndarray, totals: np.ndarray) -> None:
        """Raise `Contradiction` if the sums cannot have these `totals`."""
        if self.dependent.shape[1]:
            excess = (totals - self.sums @ mean) / self.spread
            size = (abs(totals) + abs(self.sums) @ abs(mean)) / self.spread
            if np.any(abs(self.dependent.T @ excess) > 1e-9 * (1 + size.max(initial=0))):
                raise Contradiction

    def gain(self, positions: Iterable[int]) -> np.ndarray:
        """By how much each sum being too low raises some of the unknowns."""
        positions = list(positions)
        return self.inverse @ (self.sums[:, positions].toarray() * self.variance[positions])

    def covariance(self, positions: npt.ArrayLike | Sequence[Any]) -> np.ndarray:
        """That of some of the unknowns, given the sums.  A position may repeat."""
        positions = np.asarray(positions, dtype=np.int64)
        reach = self.sums[:, positions].toarray() * self.variance[positions]
        alone = np.where(positions[:, None] == positions, self.variance[positions], 0)
        return alone - reach.T @ self.inverse @ reach

    def directions(self, positions: tuple[int, ...]) -> np.ndarray:
        """The independent directions in which some of the unknowns vary, as a
        matrix that turns standard Gaussians into their deviations."""
        if positions not in self._directions:
            if len(self._directions) >= 8:
                self._directions.clear()
            self._directions[positions] = _directions(
                self.covariance(positions), self.variance.max())
        return self._directions[positions]


@functools.lru_cache(maxsize=256)
def _layout_system(layout: Layout) -> _System:
    return _System(layout.variance, layout.sums)


class GaussianSolution(Solution):
    """Independent Gaussians `x`, given that `sums @ x == totals`."""

    solver = "gaussian"

    def __init__(self, wanted: Sequence[str], positions: Iterable[int], system: _System,
                 mean: np.ndarray, totals: np.ndarray) -> None:
        self._wanted, self._positions = wanted, tuple(positions)
        self._system = system
        self._totals = totals
        system.check(mean, totals)
        self._prior_mean = mean
        self._mean = self._corrected(mean)[list(self._positions)]

    def _corrected(self, x: np.ndarray) -> np.ndarray:
        """`x` moved to where the sums hold.  This makes independent draws into
        draws given the sums, and the independent mean into theirs."""
        system = self._system
        excess = (self._totals - (system.sums @ x).T).T
        return x + (system.variance * (system.sums.T @ (system.inverse @ excess)).T).T

    @property
    def moments(self) -> tuple[float, float]:
        return float(self._mean[0]), float(self._system.covariance(self._positions)[0, 0])

    @property
    def pattern(self) -> Hashable | None:
        # With more members than sums it is less work to draw all of them
        if len(self._positions) > len(self._totals):
            return None
        return id(self._system), self._positions

    def draw(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        if self.pattern is not None:
            return self.draw_alike([self], rng, n)
        variance = self._system.variance
        noise = np.sqrt(variance)[:, None] * rng.standard_normal((len(variance), n))
        x = self._corrected(self._prior_mean[:, None] + noise)
        return {name: x[i] for name, i in zip(self._wanted, self._positions)}

    @classmethod
    def draw_alike(cls, solutions: Sequence[Self], rng: np.random.Generator,
                   n: int) -> dict[str, np.ndarray]:
        directions = solutions[0]._directions
        draws = directions @ rng.standard_normal((len(solutions), directions.shape[1], n))
        draws += np.stack([s._mean for s in solutions])[:, :, None]
        return {name: row for s, x in zip(solutions, draws) for name, row in zip(s._wanted, x)}

    @property
    def _directions(self) -> np.ndarray:
        return self._system.directions(self._positions)

    @property
    def dims(self) -> int:
        return self._directions.shape[1]

    def transform(self, u: np.ndarray) -> dict[str, np.ndarray]:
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
    def refusal(cls, group: Group) -> str | None:
        if any(factor.law is DiscreteGaussian and factor.params.scale < cls.SMALLEST_SCALE
               for name in group.nodes for factor in group.laws(name)):
            return ("it takes whole numbers only if everything measured about each has a "
                    f"combined noise scale of at least {cls.SMALLEST_SCALE}")
        return super().refusal(group)

    @classmethod
    def solve(cls, group: Group, wanted: list[str]) -> Solution:
        solution = super().solve(group, wanted)
        solution.solver, solution.approximation = cls.name, cls.approximation
        return solution


# ── areas within areas ───────────────────────────────────────────────────────

class NestedSolver(Solver):
    """For `Nested` groups.  Each unit is solved by itself as `ContinuousSolver`
    does, which gives an estimate of its links.  One pass up the tree combines that
    with what the units inside say, and one pass down conditions each on the unit
    around it.  The rest of a unit then follows its links.
    """

    name = "nested"
    nested = True
    approximation = ContinuousSolver.approximation

    @classmethod
    def refusal(cls, group: Nested) -> str | None:
        return cls._refusal_of([unit.group for unit in group.units])

    @staticmethod
    def _refusal_of(groups: Sequence[Group]) -> str | None:
        kinds = {id(group.layout): group for group in groups if isinstance(group, Block)}
        singles = (group for group in groups if not isinstance(group, Block))
        for part in (*kinds.values(), *singles):
            reason = _refusal(ContinuousSolver, part)
            if reason is not None:
                return reason
        return None

    @classmethod
    def solve(cls, group: Nested, wanted: list[str]) -> Solution:
        return NestedSolution(group, wanted)


class _Readers(NamedTuple):
    """How wanted members follow the links of the units they are in, for units
    that are alike.  Member `rows[i, j]` of `wanted` is `load[j] @ links` of unit
    `units[i]`, plus its shift and its residual."""
    units: np.ndarray
    rows: np.ndarray
    load: np.ndarray


class NestedSolution(Solution):
    """`shift + load @ links + residual` for each wanted member, where `links` are
    those of its unit, and the residuals of each unit are independent of them."""

    solver = "nested"
    approximation = ContinuousSolver.approximation

    def __init__(self, group: Nested, wanted: Iterable[str]) -> None:
        self._wanted = list(wanted)
        areas, own = self._prepare(group)
        if areas:
            if group.fit is None:
                group.fit = _propagation(group, areas, own)
                propagation.fit([group.fit])
            self._add_dependent(group.fit, areas, *own)
        mean, kind, covariances = own
        if group.links == 1:
            self._links = _TreeTotals(
                group.tree, mean[:, 0], np.array(covariances)[kind, 0, 0], group.extra[:, 0])
        else:
            self._links = _TreeCells(group.tree, mean, kind, covariances, group.extra)

    def _prepare(self, group: Nested) -> tuple[list[_Dependent], _Links]:
        """Everything about units without priors.  Returns the others, with the members
        wanted of each, and the mean, kind and covariances of the links."""
        # unit -> (indices into wanted, positions)
        located: dict[int, tuple[list[int], list[int]]] = {}
        for i, name in enumerate(self._wanted):
            number, position = group.locate(name)
            rows, positions = located.setdefault(number, ([], []))
            rows.append(i)
            positions.append(position)

        self._shift = np.empty(len(self._wanted))
        self._readers: list[_Readers] = []
        # (directions, rows of `wanted`, by unit) for alike units
        self._residuals: list[tuple[np.ndarray, np.ndarray]] = []
        mean = np.empty((len(group.units), group.links))
        kind = np.empty(len(group.units), dtype=np.int64)
        kinds: dict[Any, int] = {}      # units whose links are measured alike
        covariances: list[Any] = []
        alike: dict[Any, list[tuple[int, Sequence[int]]]] = {}
        areas: list[_Dependent] = []          # those with priors that depend on their size
        for number, unit in enumerate(group.units):
            rows, positions = located.get(number, ((), ()))
            if unit.group.dependent:
                areas.append((number, unit, rows, positions))
                continue
            layout = unit.group.layout if isinstance(unit.group, Block) else None
            alike.setdefault((layout, unit.positions, tuple(positions)), []).append(
                (number, rows))
        for (layout, links, positions), found in alike.items():
            for start in range(0, len(found), 5000):
                numbers, rows = zip(*found[start:start + 5000])
                units = [group.units[i] for i in numbers]
                numbers, rows = np.array(numbers), np.array(rows, dtype=np.int64)
                offsets = np.array([unit.offsets for unit in units], dtype=float)
                if layout is None:
                    self._add_single(links, units, offsets, numbers, rows,
                                     mean, kind, kinds, covariances)
                    continue
                key = layout, links
                if key not in kinds:
                    kinds[key] = len(covariances)
                    covariances.append(_link_covariance(layout, links))
                kind[numbers] = kinds[key]
                self._add_alike(layout, links, positions, units, offsets, numbers, rows,
                                mean, covariances[kinds[key]])
        return areas, (mean, kind, covariances)

    def _add_single(self, links: tuple[int, ...], units: Sequence[Unit], offsets: np.ndarray,
                    numbers: np.ndarray, rows: np.ndarray, mean: np.ndarray, kind: np.ndarray,
                    kinds: dict[Any, int], covariances: list[Any]) -> None:
        """Units of a single unknown."""
        free = np.array(links) != KNOWN
        mean[numbers] = offsets
        for number, unit in zip(numbers, units):
            center, variance = _single(unit.group)
            mean[number, free] += center
            if (links, variance) not in kinds:
                kinds[links, variance] = len(covariances)
                covariances.append(np.diag(np.where(free, variance, 0.0)))
            kind[number] = kinds[links, variance]
        if rows.size:
            self._shift[rows[:, 0]] = -offsets[:, free][:, 0]
            self._readers.append(_Readers(numbers, rows, free[None].astype(float)))

    def _add_alike(self, layout: Layout, links: tuple[int, ...] | np.ndarray,
                   positions: tuple[int, ...], units: Sequence[Unit], offsets: np.ndarray,
                   numbers: np.ndarray, rows: np.ndarray, mean: np.ndarray,
                   own: np.ndarray) -> None:
        """Solve units that are measured alike and wanted alike, each by itself."""
        system = _layout_system(layout)
        # Units with a layout are all `Block`s
        obs = np.stack([unit.group.obs for unit in units])  # type: ignore
        centers = layout.centers_of(obs)
        totals = np.stack([unit.group.totals for unit in units])  # type: ignore
        if system.dependent.shape[1]:
            for center, total in zip(centers, totals):
                system.check(center, total)
        links = np.array(links)
        free = np.flatnonzero(links != KNOWN)
        members = [*links[free].tolist(), *positions]
        # Of each of `members`, given the sums
        excess = totals - (system.sums @ centers.T).T
        means = centers[:, members] + excess @ system.gain(tuple(members))
        mean[numbers] = offsets
        mean[np.ix_(numbers, free)] += means[:, :len(free)]
        if not positions:
            return
        joint = system.covariance(members)
        across, left = joint[len(free):, :len(free)], joint[len(free):, len(free):]
        load = np.zeros((len(positions), len(links)))
        load[:, free] = across @ _inverse(own[np.ix_(free, free)])
        left = left - load[:, free] @ across.T
        for j, position in enumerate(positions):    # a link follows itself exactly
            if position in links:
                load[j] = links == position
                left[j] = left[:, j] = 0
        self._shift[rows] = means[:, len(free):] - mean[numbers] @ load.T
        self._readers.append(_Readers(numbers, rows, load))
        directions = _directions(left, system.variance.max())
        if directions.shape[1]:
            self._residuals.append((directions, rows))

    def _add_dependent(self, fit: propagation.Propagation, areas: list[_Dependent],
                       mean: np.ndarray, kind: np.ndarray, covariances: list[Any]) -> None:
        """Units with priors that depend on their size, as fitted."""
        units = np.array([area.unit for area in fit.areas])
        mean[units] = fit.link_means()
        for i, unit in enumerate(units):
            kind[unit] = len(covariances)
            covariances.append(_Fitted(fit, i) if mean.shape[1] > 1 else fit.link_covariance(i))

        # Shared loads, where the links say everything about the cells
        alike: dict[Any, tuple[np.ndarray, np.ndarray, list[int], list[np.ndarray]]] = {}
        for i, (number, unit, rows, positions) in enumerate(areas):
            if not len(rows):
                continue
            block, area, positions = unit.group, fit.areas[i], tuple(positions)
            assert isinstance(block, Block) and block.kinds is not None     # or it is refused
            cells = _in_cells(block.layout, (block.kinds >= 0).tobytes())
            reads, left = cells.members(positions)
            shift = cells.shift(block, positions)
            rows = np.array(rows)
            links = fit.measured[area.measured]
            if links.all_cells:
                load = reads[:, links.cells]
                alike.setdefault((area.measured, block.layout, positions), (load, left, [], []))
                _, _, those, their_rows = alike[area.measured, block.layout, positions]
                those.append(number)
                their_rows.append(rows)
                self._shift[rows] = shift - load @ area.offset
                continue
            center, covariance = fit.cells(i)
            across = reads @ covariance @ links.links.T
            load = across @ _inverse(links.link_covariance(covariance))
            left = left + reads @ covariance @ reads.T - load @ across.T
            self._shift[rows] = shift + reads @ center - load @ (area.offset + links.links @ center)
            self._add_reader(np.array([number]), rows[None], load, left, np.diag(covariance).max())
        for (_, layout, _), (load, left, those, rows) in alike.items():
            self._add_reader(np.array(those), np.array(rows), load, left, layout.variance.max())

    def _add_reader(self, units: np.ndarray, rows: np.ndarray, load: np.ndarray, left: np.ndarray,
                    scale: float) -> None:
        """`left` is the covariance of what the links do not tell."""
        self._readers.append(_Readers(units, rows, load))
        directions = _directions((left + left.T) / 2, scale)
        if directions.shape[1]:
            self._residuals.append((directions, rows))

    def draw(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        x = self._links.draw(rng, n, self._readers, len(self._wanted))
        x += self._shift[:, None]
        for directions, rows in self._residuals:
            for some in np.array_split(rows, max(1, rows.size * n // _AT_ONCE)):
                x[some] += directions @ rng.standard_normal((len(some), directions.shape[1], n))
        return dict(zip(self._wanted, x))

    def _joint(self) -> tuple[np.ndarray, np.ndarray]:
        """The mean and covariance of the wanted members."""
        mean, joint = self._links.moments(self._readers, len(self._wanted))
        for directions, rows in self._residuals:
            for row in rows:
                joint[np.ix_(row, row)] += directions @ directions.T
        return self._shift + mean, joint

    @property
    def moments(self) -> tuple[float, float]:
        mean, covariance = self._joint()
        return float(mean[0]), float(covariance[0, 0])

    @functools.cached_property
    def _spread(self) -> tuple[np.ndarray, np.ndarray]:
        mean, covariance = self._joint()
        return mean, _directions(covariance, np.diag(covariance).max())

    @property
    def dims(self) -> int:
        return self._spread[1].shape[1]

    def transform(self, u: np.ndarray) -> dict[str, np.ndarray]:
        mean, directions = self._spread
        return dict(zip(self._wanted, mean[:, None] + directions @ scipy.special.ndtri(u)))


@functools.lru_cache(maxsize=256)
def _link_covariance(layout: Layout, links: tuple[int, ...] | np.ndarray) -> np.ndarray:
    """The covariance of the links of a block, from its own measurements."""
    links = np.array(links)
    free = np.flatnonzero(links != KNOWN)
    covariance = np.zeros((len(links), len(links)))
    covariance[np.ix_(free, free)] = _layout_system(layout).covariance(links[free])
    return covariance


class _Fitted:
    """In place of a `_Kind`, for a unit fitted by a `Propagation`."""

    def __init__(self, fit: propagation.Propagation, number: int) -> None:
        self._fit, self._number = fit, number

    @property
    def covariance(self) -> np.ndarray:
        return self._fit.link_covariance(self._number)


def _propagation(group: Nested, areas: list[_Dependent], own: _Links) -> propagation.Propagation:
    """Prepare to fit the units with priors that depend on their size."""
    measured, numbers, prepared = [], {}, []
    for number, unit, _, _ in areas:
        block = unit.group
        assert isinstance(block, Block) and block.kinds is not None     # or it is refused
        cells = _in_cells(block.layout, (block.kinds >= 0).tobytes())
        free = [k for k, p in enumerate(unit.positions) if p != KNOWN]
        positions = tuple(unit.positions[k] for k in free)
        key = cells, unit.positions
        if key not in numbers:
            numbers[key] = len(measured)
            reads, left = cells.members(positions)
            if left.any():
                raise NotImplementedError(_LINKS_FROM_CELLS)
            links = np.zeros((group.links, reads.shape[1]))
            links[free] = reads
            measured.append(propagation.Measured.of(cells.precision, links))
        offset = np.array(unit.offsets, dtype=float)
        offset[free] += cells.shift(block, positions)
        prepared.append(propagation.Area(
            number, numbers[key], cells.precision @ cells.means(block), offset,
            block.prior_of_all, block.kinds[block.kinds >= 0]))
    mean, kind, covariances = own
    return propagation.Propagation(
        group.tree, mean, kind, covariances, group.extra, prepared, measured)


def fit_areas(groups: Sequence[Nested], learner: Learner | None) -> None:
    """Fit the areas of `Nested` groups together with their priors, and let their
    blocks and later solutions have the result (`learning.learn_area_prior`)."""
    fits, all_areas = [], []
    for group in groups:
        reason = NestedPropagationSolver.refusal(group)
        if reason is not None:
            raise NotImplementedError(f"A prior cannot be given to these areas: {reason}")
        solution = NestedSolution.__new__(NestedSolution)
        solution._wanted = []
        areas, own = solution._prepare(group)
        fits.append(_propagation(group, areas, own))
        all_areas.append(areas)
    propagation.fit(fits, learner)
    for group, fit, areas in zip(groups, fits, all_areas):
        group.fit = fit
        for area, (_, unit, _, _) in zip(fit.areas, areas):
            block = unit.group
            assert isinstance(block, Block) and block.kinds is not None     # or it is refused
            block.kinds[block.kinds >= 0] = area.kinds


_LINKS_FROM_CELLS = "the links of an area have to follow from its values with priors"


class _InCells:
    """The members of blocks of one layout, seen from some of them, the cells.  Each is a
    number plus `load @ cells`, plus a residual that is independent of those.
    `precision` is that of the cells from all measurements in the block."""

    def __init__(self, layout: Layout, cells: np.ndarray) -> None:
        self._system = _layout_system(layout)
        self.cells = np.flatnonzero(cells)
        self._covariance = self._system.covariance(self.cells)
        spread = np.sqrt(np.maximum(np.diag(self._covariance), 0))
        if spread.min() < 1e-6 or np.linalg.eigvalsh(
                self._covariance / spread / spread[:, None])[0] < 1e-9:
            raise NotImplementedError("exact sums must not tie the values with priors to each other")
        self.precision = np.linalg.inv(self._covariance)
        self.precision = (self.precision + self.precision.T) / 2
        self._members: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    def members(self, positions: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        """The loads of some members, and the covariance of their residuals."""
        if positions not in self._members:
            if len(self._members) >= 8:
                self._members.clear()
            count = len(positions)
            joint = self._system.covariance([*positions, *self.cells])
            across = joint[:count, count:]
            load = across @ self.precision
            left = joint[:count, :count] - load @ across.T
            # Those that follow from the cells, exactly
            follow = np.diag(left) < 1e-9 * np.diag(joint)[:count]
            left[follow] = left[:, follow] = 0
            for j, position in enumerate(positions):
                if position in self.cells:
                    load[j] = self.cells == position
            self._members[positions] = load, left
        return self._members[positions]

    def means(self, block: Block, positions: Iterable[int] | None = None) -> np.ndarray:
        """Of the cells or other members, from the measurements in a block."""
        positions = self.cells if positions is None else list(positions)
        centers = block.layout.centers(block.obs)
        self._system.check(centers, block.totals)
        excess = block.totals - self._system.sums @ centers
        return centers[positions] + excess @ self._system.gain(positions)

    def shift(self, block: Block, positions: tuple[int, ...]) -> np.ndarray:
        """The numbers to add to `load @ cells`."""
        return self.means(block, positions) - self.members(positions)[0] @ self.means(block)


@functools.lru_cache(maxsize=64)
def _in_cells(layout: Layout, cells: bytes) -> _InCells:
    return _InCells(layout, np.frombuffer(cells, dtype=bool))


def _single(group: Group) -> tuple[float, float]:
    """The mean and variance of a lone unknown with Gaussian measurements."""
    (name,) = group.nodes
    return _single_member(group, name)


class _TreeTotals:
    """The totals of the units of a `nested.Tree`, for units with a single link: given an independent estimate of
    each with its variance, that each is the sum of those inside it and `extra`.

    For a unit, `s` and `mu` are the variance and mean of its total as far as it and
    the units inside tell.  `inside_s` and `inside_mu` are those of the sum of the
    units directly inside it, without its own estimate.
    """

    def __init__(self, tree: Tree, mean: np.ndarray, variance: np.ndarray,
                 extra: np.ndarray) -> None:
        self.tree, self.size = tree, tree.size
        self.s, self.mu = variance.copy(), mean.copy()
        self.inside_s, self.inside_mu = np.zeros(tree.size), extra.copy()
        self._extra = extra
        for units in (*reversed(tree.levels), np.array([tree.root])):
            inner = units[self.inside_s[units] > 0]
            own, other = self.s[inner], self.inside_s[inner]    # `own` is 0 if it is known
            self.mu[inner] = (other * self.mu[inner] + own * self.inside_mu[inner]) / (own + other)
            self.s[inner] = own * other / (own + other)
            above = tree.parents[units]
            if above[0] >= 0:
                np.add.at(self.inside_s, above, self.s[units])
                np.add.at(self.inside_mu, above, self.mu[units])

    # Up to this many numbers, work out the covariance of the units' totals
    # rather than draw all of them
    _DENSE = 20_000_000

    def draw(self, rng: np.random.Generator, n: int, readers: list[_Readers],
             size: int) -> np.ndarray:
        """`n` joint draws of what `readers` make of the totals, `size` rows."""
        x = np.empty((size, n))
        if not readers:
            return x
        units = np.unique(np.concatenate([r.units for r in readers]))
        if len(units) * self.size <= self._DENSE and len(units) <= 1000:
            mean, covariance = self._moments(units)
            directions = _directions(covariance, np.diag(covariance).max())
            totals = mean[:, None] + directions @ rng.standard_normal((directions.shape[1], n))
        else:
            totals = np.empty((len(units), n))
            step = max(1, self._DENSE // self.size)
            for start in range(0, n, step):
                some = min(step, n - start)
                totals[:, start:start + some] = self._draw_all(rng, some)[units]
        for r in readers:
            at = np.searchsorted(units, r.units)
            for column, load in zip(r.rows.T, r.load[:, 0]):
                x[column] = load * totals[at]
        return x

    def moments(self, readers: list[_Readers], size: int) -> tuple[np.ndarray, np.ndarray]:
        """The mean and covariance of what `readers` make of the totals."""
        unit, load = np.empty(size, dtype=np.int64), np.empty(size)
        for r in readers:
            unit[r.rows], load[r.rows] = r.units[:, None], r.load[:, 0]
        units, at = np.unique(unit, return_inverse=True)
        mean, covariance = self._moments(units)
        return load * mean[at], covariance[np.ix_(at, at)] * np.outer(load, load)

    def _draw_all(self, rng: np.random.Generator, n: int) -> np.ndarray:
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

    def means(self) -> np.ndarray:
        x = self.mu.copy()
        for units in self.tree.levels:
            above = self.tree.parents[units]
            x[units] += self.s[units] / self.inside_s[above] * (x[above] - self.inside_mu[above])
        return x

    def _moments(self, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


class _Kind(NamedTuple):
    """What units have in common that are measured alike all the way down.
    `covariance` is that of their links as far as they and the units inside tell.
    For units that contain others, `gain` is by how much their own estimate
    being higher than the sum inside raises the links, and `inside` and `inverse` are
    the covariance of the sum of the links inside, and its inverse."""
    covariance: np.ndarray
    gain: np.ndarray = None  # type: ignore
    inside: np.ndarray = None  # type: ignore
    inverse: np.ndarray = None  # type: ignore


class _TreeCells:
    """As `_TreeTotals`, for units with several links.

    Variances are now matrices.  They do not depend on what was observed, so units
    share them if they are measured alike, and contain equally many units of each
    kind (`_Kind`).
    """

    def __init__(self, tree: Tree, mean: np.ndarray, own: np.ndarray,
                 covariances: Sequence[np.ndarray | _Fitted], extra: np.ndarray) -> None:
        self.tree, self._extra = tree, extra
        self.mu, self.inside_mu = mean.copy(), extra.copy()
        self.kind = np.empty(tree.size, dtype=np.int64)
        self.kinds: list[_Kind] = []
        numbers: dict[tuple[int, _Counts], int] = {}
        # Kinds of units and how many -> directions of their sum
        self._spreads: dict[_Counts, np.ndarray] = {}
        # The same -> inverse of the covariance of their sum
        self._inverses: dict[_Counts, np.ndarray] = {}
        self.children = tree.children()
        for units in (*reversed(tree.levels), np.array([tree.root])):
            for unit in units:
                inside = self._count(self.children[unit])
                key = int(own[unit]), inside
                if key not in numbers:
                    numbers[key] = len(self.kinds)
                    self.kinds.append(
                        self._combine(covariances[own[unit]], inside))  # type: ignore
                self.kind[unit] = numbers[key]
                if inside:
                    kind = self.kinds[numbers[key]]
                    self.inside_mu[unit] += self.mu[self.children[unit]].sum(0)
                    excess = self.mu[unit] - self.inside_mu[unit]
                    self.mu[unit] = self.inside_mu[unit] + kind.gain @ excess

    def _count(self, units: Sequence[int] | np.ndarray) -> _Counts:
        """How many there are of each kind of unit."""
        kinds, counts = np.unique(self.kind[list(units)], return_counts=True)
        return tuple(zip(kinds.tolist(), counts.tolist()))

    def _covariance_of(self, counts: _Counts) -> np.ndarray:
        return sum(count * self.kinds[kind].covariance for kind, count in counts)  # type: ignore

    def _combine(self, own: np.ndarray | _Fitted, inside: _Counts) -> _Kind:
        if not inside:
            return own if isinstance(own, _Fitted) else _Kind(own)  # type: ignore
        total = self._covariance_of(inside)
        gain = total @ _inverse(total + own)
        covariance = total - gain @ total
        return _Kind((covariance + covariance.T) / 2, gain, total, _inverse(total))

    def _directions(self, counts: _Counts) -> np.ndarray:
        if counts not in self._spreads:
            if len(self._spreads) >= 64:
                self._spreads.clear()
            covariance = self._covariance_of(counts)
            try:        # this is much quicker, but needs every direction to vary
                directions = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError:
                directions = _directions(covariance, np.diag(covariance).max(initial=0))
            self._spreads[counts] = directions
        return self._spreads[counts]

    def _noise(self, rng: np.random.Generator, counts: _Counts, *shape: int) -> np.ndarray:
        """Draws of what the sum of some units is off by from its mean."""
        directions = self._directions(counts)
        return directions @ rng.standard_normal((*shape[:-1], directions.shape[1], shape[-1]))

    def draw(self, rng: np.random.Generator, n: int, readers: list[_Readers],
             size: int) -> np.ndarray:
        """`n` joint draws of what `readers` make of the links, `size` rows.

        This goes down the tree.  Given the links of a unit, those of each unit in it
        are drawn if they or anything inside are read, and otherwise all at once.
        Units that contain no others are usually many, and little is read of each, so
        only their sum is drawn and then directly what is read (`_draw_last`).
        """
        x = np.empty((size, n))
        reads = {unit: (rows, r.load) for r in readers for unit, rows in zip(r.units, r.rows)}
        needed = np.zeros(self.tree.size, dtype=bool)
        needed[list(reads)] = True
        for units in reversed(self.tree.levels):
            needed[self.tree.parents[units[needed[units]]]] = True
        last = np.ones(self.tree.size, dtype=bool)
        last[self.tree.inner] = False
        width = self.mu.shape[1]

        root = self.tree.root
        todo = [(root, self.mu[root, :, None]
                 + self._noise(rng, ((int(self.kind[root]), 1),), n))]
        while todo:     # depth first, so that few draws are kept at a time
            unit, links = todo.pop()
            if unit in reads:
                rows, load = reads[unit]
                x[rows] = load @ links
            children = np.asarray(self.children[unit], dtype=np.int64)
            if not needed[children].any():
                continue
            single = needed[children]       # which to draw by themselves
            ends = children[last[children]]
            read = [u for u in ends if u in reads]
            together = read and sum(len(reads[u][0]) for u in read) <= 2 * width
            if together:
                if len(ends) == len(children):
                    self._draw_last(rng, x, links - self._extra[unit, :, None], ends, read, reads)
                    continue
                single = single & ~last[children]

            # Independent at first, and then what they are off by is spread
            kind = self.kinds[self.kind[unit]]
            excess = links - self.inside_mu[unit, :, None]
            others = children[~single]
            if together:
                others = others[~last[others]]
                counts = self._count(ends)
                sum_of_ends = self._noise(rng, counts, n)
                excess -= sum_of_ends
            if len(others):
                excess -= self._noise(rng, self._count(others), n)
            parts = []
            for number in np.unique(self.kind[children[single]]):
                units = children[single & (self.kind[children] == number)]
                for some in np.array_split(units, max(1, len(units) * width * n // _AT_ONCE)):
                    noise = self._noise(rng, ((int(number), 1),), len(some), n)
                    excess -= noise.sum(0)
                    parts.append((number, some, noise))
            pull = kind.inverse @ excess
            for number, some, noise in parts:
                noise += self.kinds[number].covariance @ pull
                noise += self.mu[some, :, None]
                todo.extend(zip(some, noise))
            if together:
                # Both were set above, if `together`
                sum_of_ends += self._covariance_of(counts) @ pull  # type: ignore
                sum_of_ends += self.mu[ends].sum(0)[:, None]
                self._draw_last(rng, x, sum_of_ends, ends, read, reads)
        return x

    def _draw_last(self, rng: np.random.Generator, x: np.ndarray, total: np.ndarray,
                   ends: np.ndarray, read: list[Any],
                   reads: Mapping[Any, tuple[np.ndarray, np.ndarray]]) -> None:
        """Fill in what is `read` of units that contain no others, given draws of
        the `total` of the links of all `ends`."""
        counts = self._count(ends)
        if counts not in self._inverses:
            if len(self._inverses) >= 64:
                self._inverses.clear()
            self._inverses[counts] = _inverse(self._covariance_of(counts))
        inverse = self._inverses[counts]
        rows = np.concatenate([reads[u][0] for u in read])
        reach = np.empty((len(rows), len(total)))   # covariance of what is read with `total`
        covariance = np.zeros((len(rows), len(rows)))
        mean = np.empty(len(rows))
        start = 0
        for unit in read:
            load = reads[unit][1]
            some = slice(start, start + len(load))
            reach[some] = load @ self.kinds[self.kind[unit]].covariance
            covariance[some, some] = reach[some] @ load.T
            mean[some] = load @ self.mu[unit]
            start += len(load)
        scale = np.diag(covariance).max()
        gain = reach @ inverse
        covariance -= gain @ reach.T
        directions = _directions(covariance, scale)
        x[rows] = (mean - gain @ self.mu[ends].sum(0))[:, None] + gain @ total
        x[rows] += directions @ rng.standard_normal((directions.shape[1], total.shape[1]))

    def means(self) -> np.ndarray:
        x = self.mu.copy()
        for units in (np.array([self.tree.root]), *self.tree.levels):
            for unit in units:
                children = self.children[unit]
                if len(children):
                    pull = self.kinds[self.kind[unit]].inverse @ (x[unit] - self.inside_mu[unit])
                    for child in children:
                        x[child] += self.kinds[self.kind[child]].covariance @ pull
        return x

    def moments(self, readers: list[_Readers], size: int) -> tuple[np.ndarray, np.ndarray]:
        """The mean and covariance of what `readers` make of the links.  This is
        `_TreeTotals._moments` with matrices for variances."""
        means = self.means()
        mean, covariance = np.empty(size), np.zeros((size, size))
        reach = {}      # unit -> (rows, how much each goes up with each link)
        for r in readers:
            for unit, rows in zip(r.units, r.rows):
                mean[rows] = r.load @ means[unit]
                reach[unit] = rows, r.load.T
        for units in reversed(self.tree.levels):
            above = {}
            for unit in units:
                if unit in reach:
                    above.setdefault(self.tree.parents[unit], []).append(unit)
            for parent, children in above.items():
                ups = []
                for child in children:
                    rows, g = reach.pop(child)
                    ups.append((rows, self.kinds[self.kind[child]].covariance @ g))
                    covariance[np.ix_(rows, rows)] += g.T @ ups[-1][1]
                rows = np.unique(np.concatenate([r for r, _ in ups]))
                up = np.zeros((self.mu.shape[1], len(rows)))
                for some, part in ups:
                    up[:, np.searchsorted(rows, some)] += part
                pulled = self.kinds[self.kind[parent]].inverse @ up
                covariance[np.ix_(rows, rows)] -= up.T @ pulled
                if parent in reach:
                    some, g = reach[parent]
                    every = np.union1d(rows, some)
                    joined = np.zeros((len(pulled), len(every)))
                    joined[:, np.searchsorted(every, rows)] = pulled
                    joined[:, np.searchsorted(every, some)] += g
                    rows, pulled = every, joined
                reach[parent] = rows, pulled
        if reach:
            rows, g = reach[self.tree.root]
            covariance[np.ix_(rows, rows)] += (
                g.T @ self.kinds[self.kind[self.tree.root]].covariance @ g)
        return mean, covariance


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
    def refusal(cls, group: Group) -> str | None:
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
    def solve(cls, group: Group, wanted: list[str]) -> Solution:
        group = group.expanded()
        beliefs = {name: belief(group, name) for name in group.nodes}
        # Every member has a law, as none has a `Conditional`
        return cls.fold(beliefs, group.linears.values(), wanted)  # type: ignore

    @staticmethod
    def fold(beliefs: Mapping[str, Table], linears: Iterable[Linear],
             wanted: Iterable[str]) -> TreeSolution:
        """Solve for whole numbers with `beliefs`, a `Table` for each by name, that the
        sums `linears` tie into one tree.  In the result, `belief.log_mass` tells how
        probable the sums are."""
        root = min(wanted, key=str)
        wanted = set(wanted)
        beliefs = dict(beliefs)

        # Top-down: each sum with the member it was reached from
        linears_at: dict[str, list[Linear]] = {name: [] for name in beliefs}
        for linear in linears:
            for name in linear.terms:
                linears_at[name].append(linear)
        reached = []
        frontier: list[tuple[str, Linear | None]] = [(root, None)]
        while frontier:
            parent, via = frontier.pop()
            for linear in linears_at[parent]:
                if linear is via:
                    continue
                children = [name for name in linear.terms if name != parent]
                reached.append((linear, parent, children))
                frontier.extend((child, linear) for child in children)

        # Bottom-up: fold each sum into the member it was reached from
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
                # which multiplied every probability by the same number
                beliefs[parent].log_mass -= slope * linear.low if slope else 0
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
    name: str | None = None  # at a leaf, the member to draw, if it is wanted
    halves: tuple[_Sum, ...] = ()     # the two nodes this one is the sum of

    @property
    def splits(self) -> int:
        return 1 + sum(half.splits for half in self.halves) if self.halves else 0


def _add_up(sums: Sequence[_Sum]) -> _Sum:
    if len(sums) == 1:
        return sums[0]
    middle = len(sums) // 2
    left, right = _add_up(sums[:middle]), _add_up(sums[middle:])
    return _Sum(left.message.plus(right.message), halves=(left, right))


def _signed(message: Table, sign: int) -> Table:
    return message if sign > 0 else message.negated()


def _tilted(message: Table, slope: float) -> Table:
    return message.tilted(slope) if slope else message


def _centring_tilt(messages: Sequence[Table], total: float) -> float:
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
            slope = float(np.mean(limits))
        else:
            break  # no slope can reach this total
    return slope


class _Step(NamedTuple):
    """Drawing the wanted members of `linear` other than `parent`, given it."""
    linear: Linear
    parent: str
    total: _Sum


class TreeSolution(Solution):
    """The joint posterior of some members of a group, ready to draw from.

    The root is the first wanted member by name, and `belief` its marginal
    posterior, as a `Table`.
    """

    solver = "tree"

    def __init__(self, root: str, belief: Table, steps: Sequence[_Step]) -> None:
        self._root = root
        self.belief = belief
        self._steps = steps
        self._dims = 1 + sum(
            (step.linear.low != step.linear.high) + step.total.splits for step in steps)

    @property
    def dims(self) -> int:
        return self._dims

    @property
    def moments(self) -> tuple[float, float]:
        return self.belief.moments

    def draw(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        return self.transform(rng.random((self.dims, n)))

    def transform(self, u: Iterable[np.ndarray]) -> dict[str, np.ndarray]:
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


# ── priors that depend on another unknown ────────────────────────────────────

def _conditions(group: Group) -> list[str]:
    """The unknowns that priors in a group depend on, in order of appearance."""
    return list(dict.fromkeys(factor.given for factor in group.conditionals.values()))


def _conditional_refusal(group: Group) -> str | None:
    """Why no solver here can handle the conditional priors of a group, or None."""
    given = set(_conditions(group))
    if given & set(group.conditionals):
        return "it takes no priors that depend on a value whose own prior depends on another"
    if any(name in given for linear in group.linears.values() for name in linear.terms):
        return "it takes no sums that include a value that priors depend on"
    for name in given:
        laws = group.laws(name)
        if not laws or not all(map(has_table, laws)):
            return "it needs a prior on whole numbers for each value that priors depend on"
    return None


class MixtureSolver(Solver):
    """Whole numbers as for `TreeSolver`, some with priors that depend on others.

    For any one value of what they depend on, they are ordinary priors, and
    `TreeSolver` applies.  So this solves once for each possible value, or
    combination of values.  The posterior is a mixture of the results, in which each
    counts for as much as it makes what was observed probable.
    """

    name = "mixture"
    conditional = True

    # The most combinations to try
    MOST = 1000

    @classmethod
    def refusal(cls, group: Group) -> str | None:
        reason = _conditional_refusal(group)
        if reason is not None:
            return reason
        given = _conditions(group)
        laws = sorted({factor.law.__name__ for name in group.nodes
                       for factor in group.laws(name) if not has_table(factor)})
        if laws:
            return f"it takes integer-valued noise only, not {', '.join(laws)}"
        others = [name for name in group.nodes if name not in given]
        trees = _tied(others, group.linears.values())
        if sum(len(terms) - 1 for terms in group.linears) != len(others) - len(trees):
            return "it takes only sums that nest like a tree"
        combinations = math.prod(
            min(len(factor.table) for factor in group.conditionals.values()
                if factor.given == name) for name in given)
        if combinations > cls.MOST:
            return (f"there are {combinations:,} combinations of the values that priors "
                    f"depend on, and it tries at most {cls.MOST:,}")
        return None

    @classmethod
    def solve(cls, group: Group, wanted: list[str]) -> Solution:
        group = group.expanded()
        given = _conditions(group)
        possible = []
        for name in given:
            rows = min(len(factor.table) for factor in group.conditionals.values()
                       if factor.given == name)
            table = belief(group, name, 0, rows - 1)
            assert table is not None    # or it is refused
            possible.append([(table.start + i, math.log(w))
                             for i, w in enumerate(table.weights) if w > 0])

        # What does not depend on the choice.  The limits are the same for every
        # choice, so that the masses can be compared
        beliefs = {}
        for name in group.nodes:
            factor = group.conditionals.get(name)
            if name not in given:
                beliefs[name] = belief(group, name) if factor is None else belief(
                    group, name, factor.first, factor.last)
        trees = []
        for names in _tied(beliefs, group.linears.values()):
            linears = [linear for linear in group.linears.values()
                       if next(iter(linear.terms)) in names]
            depends = {group.conditionals[name].given for name in names
                       if name in group.conditionals}
            trees.append((names, linears, [name in depends for name in given],
                          [name for name in wanted if name in names]))

        solved = {}     # trees that do not depend on all of the choice recur
        parts, masses = [], []
        for choice in itertools.product(*possible):
            values = dict(zip(given, (value for value, _ in choice)))
            mass, solutions = sum(weight for _, weight in choice), []
            for i, (names, linears, depends, some) in enumerate(trees):
                key = i, tuple(value if d else None for value, d in zip(values.values(), depends))
                if key not in solved:
                    solved[key] = cls._solve_tree(group, beliefs, names, linears, some, values)
                if solved[key] is None:
                    break
                mass += solved[key].belief.log_mass
                if some:
                    solutions.append(solved[key])
            else:
                parts.append(({name: values[name] for name in wanted if name in values},
                              solutions))
                masses.append(mass)
        if not parts:
            raise Contradiction
        weights = np.exp(np.array(masses) - max(masses))
        keep = np.flatnonzero(weights > 1e-15)
        return MixtureSolution(wanted, weights[keep] / weights[keep].sum(),
                               [parts[i] for i in keep])

    @staticmethod
    def _solve_tree(group: Group, beliefs: Mapping[str, Table | None], names: Sequence[str],
                    linears: Sequence[Linear], wanted: Sequence[str],
                    values: Mapping[str, int]) -> TreeSolution | None:
        """The `TreeSolution` for some values of what priors depend on, or None if
        nothing is possible."""
        try:
            tables = {}
            for name in names:
                tables[name] = beliefs[name]
                factor = group.conditionals.get(name)
                if factor is not None:
                    row = Table(factor.first, factor.table[values[factor.given]])
                    tables[name] = row if tables[name] is None else tables[name].times(row)
            return TreeSolver.fold(tables, linears, wanted or [names[0]])
        except Contradiction:
            return None


def _tied(names: Iterable[str], linears: Iterable[Linear]) -> list[list[str]]:
    """Lists of the names that sums tie together, each on its own if none does."""
    number = {name: i for i, name in enumerate(names)}
    pairs = [(number[a], number[b]) for linear in linears
             for a, b in itertools.pairwise(linear.terms)]
    rows, columns = zip(*pairs) if pairs else ((), ())
    links = scipy.sparse.csr_array(
        (np.ones(len(pairs)), (rows, columns)), shape=(len(number), len(number)))
    count, part = scipy.sparse.csgraph.connected_components(links, directed=False)
    result: list[list[str]] = [[] for _ in range(count)]
    for name, i in zip(number, part):
        result[i].append(name)
    return result


class MixtureSolution(Solution):
    """One of several solutions, each with a probability.  A part is a pair: values by
    name that are certain in it, and independent `Solution`s for the rest."""

    solver = "mixture"

    def __init__(self, wanted: Iterable[str], weights: np.ndarray,
                 parts: Sequence[tuple[dict[str, int], list[TreeSolution]]]) -> None:
        self._wanted, self._weights, self._parts = list(wanted), weights, parts
        self._dims = 1 + max(sum(s.dims for s in solutions) for _, solutions in parts)

    @property
    def dims(self) -> int:
        return self._dims

    @property
    def moments(self) -> tuple[float, float]:
        (name,) = self._wanted
        each = np.array([(certain[name], 0.0) if name in certain else solutions[0].moments
                         for certain, solutions in self._parts])
        mean = self._weights @ each[:, 0]
        return float(mean), float(self._weights @ (each[:, 1] + (each[:, 0] - mean) ** 2))

    def draw(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        return self.transform(rng.random((self.dims, n)))

    def transform(self, u: np.ndarray) -> dict[str, np.ndarray]:
        ends = np.cumsum(self._weights)
        which = np.minimum(np.searchsorted(ends / ends[-1], u[0], side="right"), len(ends) - 1)
        result = {name: np.empty(u.shape[1]) for name in self._wanted}
        for number, (certain, solutions) in enumerate(self._parts):
            some = np.flatnonzero(which == number)
            if not len(some):
                continue
            for name, value in certain.items():
                result[name][some] = value
            first = 1
            for solution in solutions:
                values = solution.transform(u[first:first + solution.dims, some])
                first += solution.dims
                for name in result.keys() & values.keys():   # there may be others
                    result[name][some] = values[name]
        return result


class PropagationSolver(Solver):
    """Counts with discrete Gaussian noise and sums that may overlap, whose priors
    depend on other unknowns.

    This is expectation propagation, at two levels.  Each set of unknowns whose priors
    depend on the same one gets a Gaussian in place of those priors.  It is chosen such
    that the set has the same means and covariances as with the real priors, if
    everything else is taken as it is, which includes the Gaussians of other sets.
    So this is repeated until nothing changes.  To find those moments, every value of
    what the priors depend on is tried, and for each one the same is done
    with a Gaussian for each single prior.
    """

    name = "propagation"
    conditional = True
    approximation = ("puts a Gaussian in the place of each prior, so that draws are not whole "
                     "numbers and can go past their limits")

    ROUNDS = 300
    TOLERANCE = 1e-5    # change of a mean, in standard deviations
    STEP = 0.6          # how far to go towards each new Gaussian

    # The fewest counts to take with an exact sum.  With 4 or fewer, one in ten random
    # cases came out nearly certain when they were not: once less than a step
    # is left between whole numbers, each count confirms the others.  From 5 up, and
    # for sums with noise, standard deviations were mostly right to within 15%.
    FEWEST = 5

    @classmethod
    def refusal(cls, group: Group) -> str | None:
        reason = _conditional_refusal(group)
        if reason is not None:
            return reason
        given = _conditions(group)
        for name in group.nodes:
            if name in given:
                continue
            if name not in group.conditionals and (
                    name in group.ranges or group.prior(name) is not None):
                return "it takes limits and other priors only for values that share one"
            laws = group.laws(name)
            if not laws or any(factor.law is not DiscreteGaussian for factor in laws):
                return "it needs a measurement with discrete Gaussian noise of each value"
            if any(isinstance(factor, Suppressed) for factor in laws):
                return _WITHHELD
            if any(f.params.scale < ContinuousSolver.SMALLEST_SCALE for f in laws):
                return ("it takes whole numbers only if everything measured about each has a "
                        f"combined noise scale of at least {ContinuousSolver.SMALLEST_SCALE}")
        if any(linear.low != linear.high for linear in group.linears.values()):
            return "it takes sums that are known exactly, not within a range"
        if any(len(linear.terms) < cls.FEWEST and all(
                name in group.conditionals for name in linear.terms)
               for linear in group.linears.values()):
            return (f"it takes an exact sum only of {cls.FEWEST} or more values with such "
                    "priors, as it would be far too certain about fewer")
        return None

    @classmethod
    def solve(cls, group: Group, wanted: list[str]) -> Solution:
        group = group.expanded()
        given = _conditions(group)
        if set(given) & set(wanted):
            raise NotImplementedError(
                "The propagation solver cannot give the values that priors depend on")
        names = [name for name in group.nodes if name not in given]
        row_of = {name: i for i, name in enumerate(names)}
        measured = [_single_member(group, name) for name in names]
        mean = np.array([m for m, _ in measured])
        precision = 1 / np.array([v for _, v in measured])
        sums = np.zeros((len(group.linears), len(names)))
        for row, linear in zip(sums, group.linears.values()):
            for name, sign in linear.terms.items():
                row[row_of[name]] = sign
        totals = np.array([linear.low for linear in group.linears.values()], dtype=float)
        sets = [_PriorSet(group, name, row_of) for name in given]
        mean, covariance = _given_sums(np.diag(1 / precision), mean, sums, totals)
        mean, covariance = cls._propagate(mean, covariance, sets)
        some = [row_of[name] for name in wanted]
        return JointSolution(wanted, mean[some], covariance[np.ix_(some, some)])

    @classmethod
    def _propagate(cls, measured: np.ndarray, spread: np.ndarray,
                   sets: Sequence[_PriorSet]) -> tuple[np.ndarray, np.ndarray]:
        """The mean and covariance, from those that the measurements and sums give."""
        mean, covariance = measured, spread
        precision, weighted = np.zeros_like(spread), np.zeros_like(measured)
        for _ in range(cls.ROUNDS):
            new_precision, new_weighted = precision.copy(), weighted.copy()
            for one in sets:
                at = np.ix_(one.members, one.members)
                new_precision[at], new_weighted[one.members] = one.fitting(
                    mean[one.members], covariance[at], precision[at], weighted[one.members])
            step = 1 if len(sets) == 1 else cls.STEP
            while True:     # a shorter step if this one leaves no distribution
                try:
                    p = precision + step * (new_precision - precision)
                    w = weighted + step * (new_weighted - weighted)
                    found = _times_gaussian(measured, spread, p, w)
                    break
                except np.linalg.LinAlgError:
                    step /= 2
            before = mean
            (mean, covariance), precision, weighted = found, p, w
            sd = np.sqrt(np.maximum(np.diag(covariance), _LEAST))
            if np.max(abs(mean - before) / sd, initial=0) < cls.TOLERANCE:
                return mean, covariance
        warnings.warn(
            f"the propagation solver did not settle in {cls.ROUNDS} rounds, so its results may "
            "be less accurate", stacklevel=2)
        return mean, covariance


# Variances are taken to be at least this, as those of whole numbers can be 0
_LEAST = 1e-6


def _times_gaussian(mean: np.ndarray, covariance: np.ndarray, precision: np.ndarray,
                    weighted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean and covariance of a Gaussian after multiplying its density by
    `exp(weighted @ x - x @ precision @ x / 2)`.  It may be fixed in some directions.
    Raises `LinAlgError` if the product is no distribution."""
    root = _directions(covariance, np.diag(covariance).max())
    inner = np.linalg.cholesky(np.eye(root.shape[1]) + root.T @ precision @ root)
    half = scipy.linalg.solve_triangular(inner, root.T, lower=True)
    result = half.T @ half
    return mean + result @ (weighted - precision @ mean), result


class _PriorSet:
    """Unknowns whose priors depend on the same one."""

    SWEEPS = 50

    def __init__(self, group: Group, given: str, row_of: Mapping[str, int]) -> None:
        factors = [f for f in group.conditionals.values() if f.given == given]
        self.members = np.array([row_of[f.name] for f in factors])
        rows = min(len(f.table) for f in factors)
        table = belief(group, given, 0, rows - 1)
        assert table is not None        # or it is refused
        some = table.start + np.flatnonzero(table.weights)
        self.log_weights = np.log(table.weights[some - table.start])
        # For each member, its possible values and their probabilities
        self.tables: list[tuple[np.ndarray, np.ndarray]] = []
        for f in factors:
            low, high = group.range(f.name)
            x = f.first + np.arange(f.table.shape[1])
            inside = (x >= low) & (x <= high)
            self.tables.append((x[inside].astype(float), f.table[some][:, inside]))
        # Where to start: for each choice, a Gaussian in place of each prior
        self._starts = np.zeros((len(some), 2, len(factors)))

    def fitting(self, mean: np.ndarray, covariance: np.ndarray, precision: np.ndarray,
                weighted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The precision and weighted mean of the Gaussian to put in place of these priors,
        given the present posterior, and the ones that led to it."""
        # What everything else says
        others = np.eye(len(mean)) - covariance @ precision
        rest = np.linalg.solve(others, covariance)
        rest = (rest + rest.T) / 2
        center = np.linalg.solve(others, mean - covariance @ weighted)

        # That together with the real priors
        found = [self._given(k, center, rest) for k in range(len(self.log_weights))]
        log_mass = self.log_weights + [mass for mass, _, _ in found]
        if log_mass.max() == -math.inf:
            raise Contradiction
        weights = np.exp(log_mass - log_mass.max())
        weights /= weights.sum()
        fitted = sum(w * m for w, (_, m, _) in zip(weights, found) if w > 0)
        spread = sum(w * (v + np.outer(m - fitted, m - fitted))
                     for w, (_, m, v) in zip(weights, found) if w > 0)

        # The difference between the two, in the directions that are not fixed
        values, vectors = np.linalg.eigh(rest)
        free = values > 1e-10 * values.max()
        values, vectors = values[free], vectors[:, free]
        inverse = np.linalg.inv(
            vectors.T @ spread @ vectors + _LEAST * 1e-3 * np.eye(len(values)))
        return (vectors @ (inverse - np.diag(1 / values)) @ vectors.T,
                vectors @ (inverse @ (vectors.T @ fitted) - (vectors.T @ center) / values))

    def _given(self, k: int, center: np.ndarray,
               rest: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """For one choice of what the priors depend on: the logarithm of how
        probable it makes everything else, and the mean and covariance."""
        if any(not table[k].any() for _, table in self.tables):
            return -math.inf, center, rest
        precision, weighted = self._starts[k]
        size = len(center)
        mean, covariance = _times_gaussian(center, rest, np.diag(precision), weighted)
        for _ in range(self.SWEEPS):
            log_masses, change = np.empty(size), 0.0
            for i, (x, table) in enumerate(self.tables):
                # Without the Gaussian of this member
                variance = max(covariance[i, i], _LEAST)
                left = max(1 / variance - precision[i], 1e-12)
                alone = (mean[i] / variance - weighted[i]) / left
                exponents = -0.5 * (x - alone) ** 2 * left
                top = exponents.max()
                joint = table[k] * np.exp(exponents - top)
                mass = joint.sum()
                if mass == 0:
                    return -math.inf, center, rest
                joint /= mass
                new_mean = joint @ x
                new_variance = max(joint @ (x - new_mean) ** 2, _LEAST)
                new_precision = max(1 / new_variance - left, 0.0)
                new_weighted = new_mean * (left + new_precision) - alone * left
                log_masses[i] = (math.log(mass) + top - 0.5 * math.log(2 * math.pi / left)
                                 - _log_integral(alone, 1 / left, new_precision, new_weighted))
                # Put the new one in
                extra = new_precision - precision[i]
                shift = new_weighted - weighted[i]
                change = max(change, abs(new_mean - mean[i]) / math.sqrt(new_variance))
                column = covariance[:, i].copy()
                scale = 1 + extra * column[i]
                mean = mean + column * (shift - extra * mean[i]) / scale
                covariance = covariance - np.outer(column, column) * extra / scale
                precision[i], weighted[i] = new_precision, new_weighted
            if change < 1e-6:
                break
        # Afresh, without the rounding of all these steps
        mean, covariance = _times_gaussian(center, rest, np.diag(precision), weighted)
        root = _directions(rest, np.diag(rest).max())
        inner = np.eye(root.shape[1]) + (root.T * precision) @ root
        push = weighted - precision * center
        total = (weighted @ center - precision @ center ** 2 / 2
                 + push @ covariance @ push / 2 - np.linalg.slogdet(inner)[1] / 2)
        return log_masses.sum() + total, mean, covariance  # type: ignore


def _log_integral(mean: float, variance: float, precision: float, weighted: float) -> float:
    """The logarithm of the expected `exp(weighted * x - precision * x**2 / 2)`
    for a Gaussian `x`."""
    scale = 1 + variance * precision
    push = weighted - precision * mean
    return (weighted * mean - precision * mean ** 2 / 2 + push ** 2 * variance / scale / 2
            - math.log(scale) / 2)


class NestedPropagationSolver(Solver):
    """As `NestedSolver`, where the smallest units are blocks with a `SharedSize`.

    `propagation.py` puts a Gaussian in the place of the priors of each.  This does what
    `PropagationSolver` does, and gives nearly the same, but it works on one area at
    a time, and saves work on cells that their priors nearly fix.
    """

    name = "nested propagation"
    conditional = True
    nested = True
    approximation = PropagationSolver.approximation

    @classmethod
    def refusal(cls, group: Nested) -> str | None:
        plain, seen, inner = [], set(), set(group.tree.inner.tolist())
        for number, unit in enumerate(group.units):
            block = unit.group
            if not block.dependent:
                plain.append(block)
                continue
            if not isinstance(block, Block):
                return "it takes priors that depend on a size only for whole blocks"
            assert block.kinds is not None      # since it is `dependent`
            if number in inner:
                return "it takes priors only for areas that contain no others"
            cells = block.layout, (block.kinds >= 0).tobytes()
            key = *cells, unit.positions
            if key in seen:
                continue
            seen.add(key)
            reason = _refusal(ContinuousSolver, block.without_prior())
            if reason is None and block.layout.law is not DiscreteGaussian:
                reason = "it takes discrete Gaussian noise only"
            if reason is not None:
                return reason
            try:
                _, left = _in_cells(*cells).members(tuple(p for p in unit.positions if p != KNOWN))
            except NotImplementedError as error:
                return str(error)
            if left.any():
                return _LINKS_FROM_CELLS
        # Few whole numbers with an exact sum: see `PropagationSolver.FEWEST`.  With 5 to 7
        # areas, a third of random cases did not settle or were far too certain
        for number, unit in enumerate(group.units):
            parent = group.parents[number]
            if unit.group.dependent and parent >= 0 and KNOWN in group.units[parent].positions:
                return ("it takes no exact sums of areas with priors, only of larger areas, as "
                        "it could be far too certain")
        return NestedSolver._refusal_of(plain)

    @classmethod
    def solve(cls, group: Nested, wanted: list[str]) -> Solution:
        solution = NestedSolution(group, wanted)
        solution.solver, solution.approximation = cls.name, cls.approximation
        return solution


def _single_member(group: Group, name: str) -> tuple[float, float]:
    """The mean and variance of a member from its Gaussian measurements alone."""
    laws = group.laws(name)
    weights = [1 / factor.params.scale ** 2 for factor in laws]
    variance = 1 / sum(weights)
    # Only a `Suppressed` has no center, and those are refused
    return variance * sum(w * f.center for w, f in zip(weights, laws)), variance  # type: ignore


def _given_sums(covariance: np.ndarray, mean: np.ndarray, sums: np.ndarray,
                totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean and covariance of Gaussians, given that `sums @ x == totals`."""
    if not len(sums):
        return mean, covariance
    reach = covariance @ sums.T
    gain = reach @ _inverse(sums @ reach)
    result = covariance - gain @ reach.T
    return mean + gain @ (totals - sums @ mean), (result + result.T) / 2


class JointSolution(Solution):
    """Jointly Gaussian members, given by their mean and covariance."""

    solver = PropagationSolver.name
    approximation = PropagationSolver.approximation

    def __init__(self, wanted: Iterable[str], mean: np.ndarray, covariance: np.ndarray) -> None:
        self._wanted, self._mean = list(wanted), mean
        self._moments = float(mean[0]), float(covariance[0, 0])
        self._directions = _directions(covariance, np.diag(covariance).max())

    @property
    def dims(self) -> int:
        return self._directions.shape[1]

    @property
    def moments(self) -> tuple[float, float]:
        return self._moments

    def draw(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        return self._values(rng.standard_normal((self.dims, n)))

    def transform(self, u: np.ndarray) -> dict[str, np.ndarray]:
        return self._values(scipy.special.ndtri(u))

    def _values(self, z: np.ndarray) -> dict[str, np.ndarray]:
        return dict(zip(self._wanted, self._mean[:, None] + self._directions @ z))


# Tried in order; the first that accepts a group is used.
SOLVERS: tuple[type[Solver], ...] = (DirectSolver, GaussianSolver, TreeSolver, MixtureSolver)

# Tried after those, for groups that permit it.
APPROXIMATE_SOLVERS: tuple[type[Solver], ...] = (
    ContinuousSolver, PropagationSolver, NestedSolver, NestedPropagationSolver)
