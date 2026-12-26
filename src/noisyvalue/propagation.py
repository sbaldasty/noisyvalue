"""Expectation propagation for areas within areas, as arrays.

The smallest areas have cells whose priors depend on the size of the area.  Here
each area gets a Gaussian in place of those priors.  Everything else is Gaussian
already: what was measured, and that the links of areas add up to those of the area
around them.  So with these in place, one pass up the tree and one pass down give what
all else says about each area.  From that and the real priors follows a better
Gaussian for it, and this is repeated until nothing changes.

`solvers.NestedPropagationSolver` prepares the arrays, and draws from the result.  The
priors can also be learned on the way (`learning.py`).
"""

import concurrent.futures
import math
import os
import warnings
from typing import NamedTuple

import numpy as np
import threadpoolctl

from .gaussian import inverse
from .messages import Contradiction

# Variances of whole numbers can be 0, but these are taken to be at least this
_LEAST = 1e-4

# More did not help on a processor with 16 cores
_THREADS = min(6, os.cpu_count() or 1)


class Measured(NamedTuple):
    """What areas have in common that are measured alike.

    `precision` is that of their cells from their own measurements, and `covariance`
    its inverse.  Their links are `links @ cells` plus a number.  If each link is
    a cell, `cells` has their positions.
    """
    precision: np.ndarray
    covariance: np.ndarray
    links: np.ndarray
    cells: np.ndarray | None

    @property
    def all_cells(self):
        """Whether the links are all of the cells, in some order."""
        return self.cells is not None and (
            len(self.cells) == len(self.precision) == len(np.unique(self.cells)))

    @property
    def link_of_cell(self):
        """Which link each cell is."""
        single = (self.links != 0).sum(1) == 1
        found = (self.links == 1) & single[:, None]
        if not found.any(0).all():
            raise NotImplementedError("each number that gets a learned prior has to be a link")
        return found.argmax(0)

    @classmethod
    def of(cls, precision, links):
        covariance = np.linalg.inv(precision)
        cells = None
        if np.all((links != 0).sum(1) == 1) and np.all(links.sum(1) == 1):
            cells = links.argmax(1)
        return cls(precision, (covariance + covariance.T) / 2, links, cells)

    def link_covariance(self, covariance):
        """Of the links, from that of the cells, for one area or many."""
        if self.cells is not None:
            if len(self.cells) == len(covariance) and np.array_equal(
                    self.cells, np.arange(len(self.cells))):
                return covariance
            return covariance[..., self.cells[:, None], self.cells]
        return self.links @ covariance @ self.links.T


class Area(NamedTuple):
    """An area with priors: its number in the tree, how it is measured (a position in
    a list of `Measured`), `weighted`, which is `precision @ mean` of its cells from
    their own measurements, the plain numbers `offset` in its links, and its prior, a
    `blocks.SharedSize` with the `kinds` of its cells."""
    unit: int
    measured: int
    weighted: np.ndarray
    offset: np.ndarray
    prior: object
    kinds: np.ndarray


class _Site:
    """The Gaussian in place of the priors of an area: `exp(weighted @ x - x @ (
    diag(diagonal) - low @ middle @ low.T) @ x / 2)`."""

    __slots__ = ("diagonal", "low", "middle", "weighted", "around", "mean", "step", "change",
                 "active", "single", "constants", "sizes", "weights")

    def __init__(self, area):
        size = len(area.weighted)
        self.diagonal, self.weighted = np.zeros((2, size))
        self.low, self.middle = np.zeros((size, 0)), np.zeros((0, 0))
        self.around = None      # what everything else says of the mean of the links
        self.mean = None        # of each cell, with the real priors
        self.step, self.change = Propagation.STEP, np.inf
        self.active = np.zeros(size, dtype=bool)    # cells that the priors leave uncertain
        # The sizes that are at all likely, and how much so
        self.sizes = self.weights = None
        # For each of those and each cell, a Gaussian in place of the prior of that cell:
        # its precision and weighted mean, and the logarithm of its factor
        self.single = self.constants = None


class Propagation:
    """All areas, for `fit` to fit, and the result of that.

    `own_mean` and `own` (positions in `covariances`) are what each unit of `tree` that
    is not in `areas` says about its links by itself.  `extra` is as in `nested.Nested`.
    """

    ROUNDS = 100
    TOLERANCE = 0.01    # see `fit`
    STEP = 0.7          # how far to go towards what everything else now says, at most

    def __init__(self, tree, own_mean, own, covariances, extra, areas, measured):
        self.tree, self.extra = tree, extra
        self.own_mean, self.own, self.covariances = own_mean, own, covariances
        self.areas, self.measured = areas, measured
        self.number = {area.unit: i for i, area in enumerate(areas)}
        self.sites = [_Site(area) for area in areas]
        self.children = tree.children()
        self.above = {}     # unit with others in it -> what all but those say of its links
        self._settled = {}  # unit with areas in it -> what was around it when they last
                            # changed, and their sum, if they hardly did
        self.rounds = 0
        self.learner = None     # a `learning.Learner`, if there is something to learn
        self._last = [u for u in tree.inner if any(c in self.number for c in self.children[u])]
        self._kept = {}     # covariances of the links of the areas in one unit

    def link_covariance(self, number):
        """The covariance of the links of an area, as far as it tells itself.  Those of all
        areas in one unit are found together, and kept until others are asked for, as
        all would take too much memory."""
        if number not in self._kept:
            parent = self.tree.parents[self.areas[number].unit]
            together = [number] if parent < 0 else [
                self.number[c] for c in self.children[parent] if c in self.number]
            self._kept = {i: covariance for i, (_, covariance) in self._each(self.links, together)}
        return self._kept[number]

    def link_means(self):
        return np.array([mean for _, mean in self._each(
            lambda i: self.links(i)[0], range(len(self.areas)))])

    @staticmethod
    def _each(f, numbers):
        with threadpoolctl.threadpool_limits(1, "blas"), \
                concurrent.futures.ThreadPoolExecutor(_THREADS) as pool:
            return list(zip(numbers, pool.map(f, numbers)))

    def prepare(self, map_):
        if self._last:
            self._spread(map_, dict(zip(self._last, map_(self._sum_inside, self._last))))

    def improve(self, map_):
        """One round.  Returns the changes of the areas."""
        # All about one unit at once, as the covariances of all areas would take too
        # much memory.  So what is known around it is that of the round before
        if self._last:
            self._spread(map_, dict(zip(self._last, list(map_(self._improve, self._last)))))
        else:           # a single area
            self._fit(0, None, None)
        self.rounds += 1
        return np.array([site.change for site in self.sites])

    def finish(self):
        """Only the Gaussians are needed from here on."""
        self.above = self._fixed = self._settled = self.learner = None

    # ── one area ──

    def cells(self, number):
        """The mean and covariance of the cells of an area, as far as it tells itself."""
        area, site = self.areas[number], self.sites[number]
        precision = self.measured[area.measured].precision.copy()
        at = np.arange(len(precision))
        precision[at, at] += site.diagonal
        if site.low.shape[1]:
            related = site.low @ site.middle @ site.low.T
            for _ in range(8):
                try:
                    np.linalg.cholesky(precision - related)
                    break
                except np.linalg.LinAlgError:
                    # Less related, but with the same precision for each cell
                    diagonal = np.diag(related).copy()
                    related *= 0.6
                    related[at, at] = diagonal
            else:
                related = np.diag(np.minimum(np.diag(related), site.diagonal))
            precision -= related
        covariance = np.linalg.inv(precision)
        covariance = (covariance + covariance.T) / 2
        return covariance @ (area.weighted + site.weighted), covariance

    def links(self, number):
        """The same for its links."""
        area = self.areas[number]
        measured = self.measured[area.measured]
        mean, covariance = self.cells(number)
        return area.offset + measured.links @ mean, measured.link_covariance(covariance)

    # ── areas in one unit ──

    def _links_inside(self, unit):
        return {self.number[c]: self.links(self.number[c])
                for c in self.children[unit] if c in self.number}

    def _sum(self, unit, found):
        return (self.extra[unit] + sum(m for m, _ in found.values()),
                sum(s for _, s in found.values()))

    def _sum_inside(self, unit):
        """The mean and covariance of the sum of the links of the areas in a unit."""
        return self._sum(unit, self._links_inside(unit))

    def _improve(self, unit):
        """Fit the areas in a unit anew.  Returns the sum of their links."""
        _, _, around_mean, around = self.above[unit]
        fixed_mean, fixed = self._fixed[unit]
        now = around_mean - fixed_mean, np.sqrt(np.diag(around + fixed))
        if self.learner is None and unit in self._settled:
            (old_mean, old_sd), sums = self._settled[unit]
            limit = self.TOLERANCE / 2 * old_sd
            if np.all(abs(now[0] - old_mean) <= limit) and np.all(abs(now[1] - old_sd) <= limit):
                return sums
        found = self._links_inside(unit)
        mean, covariance = self._sum(unit, found)
        mean_all, everything = mean + fixed_mean, covariance + fixed
        if self.learner is not None:
            # The best estimate of the links of the unit gives the average area in it
            whole = mean_all + everything @ (inverse(everything + around) @ (around_mean - mean_all))
            self._find_kinds(found, (whole - self.extra[unit]) / len(self.children[unit]))
        # One after the other, each given the new results of those before it.  If all were
        # to make up at once for what their sum is off by, they would overshoot
        change = 0
        for i in list(found):
            m, s = found.pop(i)
            mean_all, everything = mean_all - m, everything - s
            change = max(change, self._fit(i, around_mean - mean_all, around + everything))
            m, s = self.links(i)
            mean_all, everything = mean_all + m, everything + s
        mean, covariance = mean_all - fixed_mean, everything - fixed
        self._settled.pop(unit, None)
        if change < self.TOLERANCE / 2:
            self._settled[unit] = now, (mean, covariance)
        return mean, covariance

    def _find_kinds(self, areas, average):
        for i in areas:
            area = self.areas[i]
            expected = average[self.measured[area.measured].link_of_cell]
            started = self.sites[i].mean is not None
            area.kinds[:] = self.learner.prior.kinds(expected, area.kinds if started else None)

    def _fit(self, number, link_mean, link_covariance):
        """Given what everything else says about the links of an area."""
        area, site = self.areas[number], self.sites[number]
        measured = self.measured[area.measured]
        mean = measured.covariance @ area.weighted
        rest = measured.covariance
        if link_mean is not None:
            if site.around is not None:
                # Go there in steps, but never lag behind by much of how uncertain it is
                # now, or what was a guess at first would later be taken for certain
                limit = _LAG * np.sqrt(np.maximum(np.diag(link_covariance), 0))
                lag = (1 - site.step) * (site.around - link_mean)
                link_mean = link_mean + np.clip(lag, -limit, limit)
            site.around = link_mean
            reach = (measured.covariance[measured.cells] if measured.cells is not None
                     else measured.links @ measured.covariance)
            spread = measured.link_covariance(measured.covariance) + link_covariance
            at = np.arange(len(spread))
            spread[at, at] += 1e-9      # some links may be exactly known
            half = np.linalg.inv(np.linalg.cholesky(spread))
            pull = half @ reach
            rest = rest - pull.T @ pull
            mean += pull.T @ (half @ (link_mean - area.offset - measured.links @ mean))
        means, own = _with_priors(mean, rest, area, site, self.learner)
        if site.mean is not None:
            change = float(np.max(abs(means - site.mean) / np.maximum(np.sqrt(own), 0.1)))
            # Neighbours with two good explanations can swing between them forever
            site.step = (max(0.6 * site.step, 0.05) if change > site.change
                         else min(1.1 * site.step, self.STEP))
            site.change = change
        site.mean = means
        return site.change

    # ── the units around them ──

    def _spread(self, map_, inside):
        """Pass what is known up and down the tree, to find `above`."""
        tree = self.tree
        sums = {u: (self.extra[u].copy(), np.zeros((self.extra.shape[1],) * 2))
                for u in tree.inner}
        for unit, (mean, covariance) in inside.items():
            sums[unit] = mean, covariance
        up = {}

        def rise(unit):
            mean, covariance = self.own_mean[unit], self.covariances[self.own[unit]]
            if unit in sums:
                inner_mean, inner = sums[unit]
                gain = inner @ inverse(inner + covariance)
                mean = inner_mean + gain @ (mean - inner_mean)
                covariance = inner - gain @ inner
                covariance = (covariance + covariance.T) / 2
            return mean, covariance

        for units in reversed(tree.levels):
            units = [u for u in units if u not in self.number]
            for unit, (mean, covariance) in zip(units, map_(rise, units)):
                up[unit] = mean, covariance
                parent = tree.parents[unit]
                sums[parent] = sums[parent][0] + mean, sums[parent][1] + covariance

        def descend(unit):
            mean, covariance = self.own_mean[unit], self.covariances[self.own[unit]]
            parent = tree.parents[unit]
            if parent >= 0:
                all_mean, everything, around_mean, around = self.above[parent]
                around_mean = around_mean - (all_mean - up[unit][0])
                around = around + everything - up[unit][1]
                gain = covariance @ inverse(covariance + around)
                mean = mean + gain @ (around_mean - mean)
                covariance = covariance - gain @ covariance
                covariance = (covariance + covariance.T) / 2
            return *sums[unit], mean, covariance

        # Of units with areas in them, the part of the sum that is of other units
        self._fixed = {u: (sums[u][0] - m, sums[u][1] - s) for u, (m, s) in inside.items()}
        self.above = {}
        for units in (np.array([tree.root]), *tree.levels):
            units = [u for u in units if u in sums]
            self.above.update(zip(units, map_(descend, units)))


def fit(propagations, learner=None):
    """Fit all areas of some `Propagation`s, and with a `learner`, their priors too, which
    are then learned from all together."""
    # The change of an area is that of the mean of its cells, in standard deviations, for
    # the cell where it is largest.  Stop when it typically is at most this, and
    # nowhere more than ten times as much.  Among thousands of areas there are always a
    # few that take very long, and they hardly matter for the others
    tolerance = Propagation.TOLERANCE
    # Many small matrices: threads here, rather than within each operation
    with threadpoolctl.threadpool_limits(1, "blas"), \
            concurrent.futures.ThreadPoolExecutor(_THREADS) as pool:
        for one in propagations:
            one.learner = learner
            one.prepare(pool.map)
        for _ in range(Propagation.ROUNDS):
            each = np.concatenate([one.improve(pool.map) for one in propagations])
            change = float(np.sqrt(np.mean(each ** 2)))
            if learner is not None:
                if learner.update() and change < 5 * tolerance:
                    # From here on, solve for the areas with what was learned
                    learner = None
                    for one in propagations:
                        one.learner = None
            elif change < tolerance and each.max() < 10 * tolerance:
                break
        else:
            warnings.warn(
                f"the priors that depend on sizes did not settle in {Propagation.ROUNDS} "
                "rounds, so results may be less accurate", stacklevel=4)
    for one in propagations:
        one.finish()


# How far what an area is told of those around it may lag behind, in standard deviations
_LAG = 0.3

# A cell is taken to be nearly fixed if its prior leaves at most this share of the variance
_FIXED = 0.03


def _with_priors(center, rest, area, site, learner=None):
    """Update `site`, given the mean and covariance that everything else gives the cells.
    Returns the mean and variance of each cell with the real priors.

    For each size, every cell has a Gaussian in place of its prior, found by expectation
    propagation: it gives the cell the right mean and variance, given the size and what is
    known of all other cells.  How probable each size makes everything else then gives
    its weight.  Most cells are nearly fixed by their priors.  Their Gaussians have one
    precision for all sizes, so that the largest matrix is inverted only once, and
    are only updated once each time, for the next.
    """
    prior = area.prior
    variance = np.maximum(np.diag(rest), 1e-9)
    starting = site.sizes is None
    if starting:
        _start(center, variance, area, site)
    sizes, active, fixed = site.sizes, np.flatnonzero(site.active), np.flatnonzero(~site.active)
    log_weights = np.log(prior.weights[sizes])

    # What the nearly fixed cells say about the others
    precision, weighted = site.single[0][0, fixed], site.single[1][:, fixed]
    means = np.broadcast_to(center, (len(sizes), len(center))).copy()
    if len(fixed):
        inner = rest[np.ix_(fixed, fixed)].copy()
        at = np.arange(len(fixed))
        inner[at, at] += 1 / precision
        inner = np.linalg.inv(inner)
        off = weighted / precision - center[fixed]
        pulled = off @ inner
        log_weights += (site.constants[:, fixed] + weighted ** 2 / precision / 2
                        + 0.5 * np.log(2 * np.pi / precision)).sum(1)
        # For all sizes alike, the determinant of `inner` plays no part
        log_weights -= np.einsum("sc,sc->s", pulled, off) / 2
        means += pulled @ rest[fixed]
        rest = rest - rest[:, fixed] @ inner @ rest[fixed]

    # The others, given those
    some = rest[np.ix_(active, active)]
    centers = means[:, active]
    tau, nu = site.single[0][:, active], site.single[1][:, active]
    for _ in range(8 if starting else 2):
        covariance, _, _, now, _ = _joint(some, centers, tau, nu)
        spread = np.einsum("scc->sc", covariance)
        tau, nu, constants, _ = _refitted(prior, area.kinds[active], sizes, now, spread, tau, nu)
    covariance, gain, pulls, now, log_integral = _joint(some, centers, tau, nu)
    if len(active):
        log_weights += constants.sum(1) + log_integral
    if not np.isfinite(log_weights.max()):
        raise Contradiction
    site.weights = weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    means += pulls @ rest[active]

    # One Gaussian for all sizes.  With `usual` as the precision of the active cells, the
    # covariance is `base`, and with the real priors it is `base + base @ low @ inside @
    # low.T @ base`
    usual = weights @ tau
    base = rest - rest[:, active] @ _reduction(some, usual) @ rest[active]
    count = len(active)
    extra = tau - usual
    shifts = np.zeros((len(weights), len(center)))
    shifts[:, fixed] = weighted
    shifts[:, active] = nu - extra * now
    typical = weights @ shifts
    low = np.zeros((len(center), count + len(weights)))
    low[active, np.arange(count)] = 1
    low[:, count:] = ((shifts - typical) * np.sqrt(weights)[:, None]).T
    # For size s, the covariance is base - base (tau - usual) covariance[s]
    inside = np.zeros((low.shape[1],) * 2)
    inside[:count, :count] = np.einsum(
        "s,sa,sab,sb->ab", weights, extra, covariance, extra) - np.diag(weights @ extra)
    at = np.arange(count, len(inside))
    inside[at, at] = 1
    reached = base @ low
    middle = inside @ np.linalg.inv(np.eye(len(inside)) + low.T @ reached @ inside)
    mean = weights @ means
    site.low, site.middle = low, (middle + middle.T) / 2
    site.diagonal = np.empty(len(center))
    site.diagonal[fixed], site.diagonal[active] = precision, usual
    site.weighted = typical - low @ (site.middle @ (low.T @ mean))
    result = mean, np.diag(base) + np.einsum("ci,ij,cj->c", reached, inside, reached)

    # The nearly fixed cells anew, given all others
    site.single[0][:, active], site.single[1][:, active] = tau, nu
    across = rest[np.ix_(fixed, active)]
    spread = np.diag(rest)[fixed] - np.einsum("sfa,fa->sf", across @ gain, across)
    before = np.broadcast_to(precision, weighted.shape)
    if learner is not None and learner.learn:
        likely = weights > 1e-3
        those = sizes[likely]
        learner.gather(those, weights[likely], [
            part for some, *gaussians in (
                (active, now, np.einsum("scc->sc", covariance), tau, nu),
                (fixed, means[:, fixed], spread, before, weighted))
            for part in _tables(prior, area.kinds[some], *_without(
                *(x[likely] for x in gaussians)), those)])
    after, nu, constants, variances = _refitted(
        prior, area.kinds[fixed], sizes, means[:, fixed], spread, before, weighted, weights)
    site.single[0][:, fixed], site.single[1][:, fixed] = after, nu
    site.constants[:, fixed] = constants
    # Those not so fixed after all stay active, or this might never settle
    around = 1 / np.maximum(1 / np.maximum(weights @ spread, 1e-9) - precision, 1e-9)
    site.active[fixed[weights @ variances > _FIXED * around]] = True
    return result


def _start(center, variance, area, site):
    """Find Gaussians in place of the priors from each cell by itself."""
    prior = area.prior
    shape = len(prior.weights), len(center)
    centers, variances = np.broadcast_to(center, shape), np.broadcast_to(variance, shape)
    log_mass, first, second = _moments(prior, area.kinds, centers, variances, slice(None))
    with np.errstate(divide="ignore"):
        log_weights = np.log(prior.weights) + log_mass.sum(1)
    if log_weights.max() == -np.inf:
        raise Contradiction
    site.sizes = np.flatnonzero(log_weights > log_weights.max() - 60)
    weights = np.exp(log_weights[site.sizes] - log_weights.max())
    weights /= weights.sum()
    site.active = weights @ second[site.sizes] > _FIXED * variance
    site.single = np.zeros((2, len(site.sizes), len(center)))
    site.constants = np.zeros((len(site.sizes), len(center)))
    centers, variances = centers[site.sizes], variances[site.sizes]
    for some, shared in (site.active, None), (~site.active, weights):
        tau, nu, site.constants[:, some], _ = _refitted(
            prior, area.kinds[some], site.sizes, centers[:, some], variances[:, some],
            np.zeros((len(site.sizes), some.sum())), np.zeros((len(site.sizes), some.sum())),
            shared, 1.0)
        site.single[0][:, some], site.single[1][:, some] = tau, nu


def _refitted(prior, kinds, sizes, means, spread, tau, nu, weights=None, step=0.8):
    """Better Gaussians in place of the priors of single cells, given `means` and variances
    `spread` with the present ones (`tau`, `nu`).  With `weights` of the sizes, they
    get one precision for all.  Returns them, the logarithms of their factors, and the
    variances with the real priors."""
    alone, variance = _without(means, spread, tau, nu)
    left = 1 / variance
    log_mass, first, second = _moments(prior, kinds, alone, variance, sizes)
    fitted = np.maximum(second, _LEAST)
    if weights is not None:
        fitted = np.broadcast_to(weights @ fitted, fitted.shape)
        around = np.broadcast_to(weights @ (1 / left), fitted.shape)
        fitted = np.maximum(1 / fitted - 1 / around, 1e-9)
    else:
        fitted = np.maximum(1 / fitted - left, 0)
    tau = tau + step * (fitted - tau)
    nu = nu + step * (first * (left + fitted) - alone * left - nu)
    return tau, nu, log_mass - _log_integral(alone, 1 / left, tau, nu), second


def _without(means, spread, tau, nu):
    """The means and variances of single cells without their Gaussians `tau`, `nu`."""
    spread = np.maximum(spread, 1e-9)
    left = np.maximum(1 / spread - tau, 1e-9)
    return (means / spread - nu) / left, 1 / left


def _reduction(covariance, tau):
    """The matrix `g` for which `covariance - covariance @ g @ covariance` is what is left
    after multiplying the density by `exp(-x @ diag(tau) @ x / 2)`; also for many `tau`."""
    root = np.sqrt(tau)
    inner = root[..., :, None] * covariance * root[..., None, :] + np.eye(len(covariance))
    return root[..., :, None] * np.linalg.inv(inner) * root[..., None, :]


def _joint(covariance, centers, tau, nu):
    """Gaussians with one covariance and `centers`, each multiplied by its own
    `exp(nu @ x - x @ diag(tau) @ x / 2)`: the covariances, what `_reduction` gives,
    `pulls` such that the means are `centers + pulls @ covariance`, those means, and the logarithms of the integrals."""
    gain = _reduction(covariance, tau)
    push = nu - tau * centers
    # (1 + tau C)^-1 push, as 1 - g C
    pulls = push - np.einsum("sab,sb->sa", gain, push @ covariance)
    result = covariance - covariance @ gain @ covariance
    root = np.sqrt(tau)
    inner = root[:, :, None] * covariance * root[:, None, :] + np.eye(len(covariance))
    log_integral = (np.sum(nu * centers - tau * centers ** 2 / 2, axis=1)
                    + np.sum(push * (pulls @ covariance), axis=1) / 2
                    - np.linalg.slogdet(inner)[1] / 2)
    return result, gain, pulls, centers + pulls @ covariance, log_integral


def _log_integral(mean, variance, precision, weighted):
    """The logarithm of the expected `exp(weighted * x - precision * x**2 / 2)` for a
    Gaussian `x`."""
    scale = 1 + variance * precision
    push = weighted - precision * mean
    return (weighted * mean - precision * mean ** 2 / 2 + push ** 2 * variance / scale / 2
            - np.log(scale) / 2)


def _windows(prior, kinds, centers, variances, sizes):
    """Cells with their real priors, given a Gaussian for each cell (a column) and size (a
    row), as tables: for some cells at a time, which ones, their values, and by cell, value
    and size, how far those are from the center and their probabilities, up to a factor
    whose logarithm comes last."""
    top = prior.tables.shape[1] - 1      # kinds x values x sizes
    center = centers - prior.first
    reach = int(math.ceil(6 * math.sqrt(variances.max(initial=0)))) + 1
    begin = np.maximum(np.clip(np.rint(center.min(0)), 0, top).astype(np.int64) - reach, 0)
    end = np.clip(np.rint(center.max(0)), 0, top).astype(np.int64) + reach
    # Most cells are near 0, and then there are half as many values
    low = end - begin <= reach + 2
    for some in (np.flatnonzero(low), np.flatnonzero(~low)):
        if not len(some):
            continue
        x = begin[some, None] + np.arange(int((end - begin)[some].max()) + 1)
        outside = x > top
        x[outside] = 0
        table = prior.tables[kinds[some, None], x]
        table = table[:, :, sizes]
        middle = center[:, some].T[:, None]                 # cells x 1 x sizes
        steps = x[:, :, None] - middle
        exponents = -0.5 * steps ** 2 / variances[:, some].T[:, None]
        exponents[outside] = -np.inf
        highest = exponents.max(1, keepdims=True)
        yield some, x, steps, table * np.exp(exponents - highest), highest[:, 0]


def _tables(prior, kinds, centers, variances, sizes):
    """The kinds, values and probabilities of cells, as `learning.Learner` takes them."""
    if len(kinds):
        for some, x, _, joint, _ in _windows(prior, kinds, centers, variances, sizes):
            mass = joint.sum(1, keepdims=True)
            yield kinds[some], x, joint / np.where(mass > 0, mass, 1)


def _moments(prior, kinds, centers, variances, sizes):
    """Of cells with their real priors, given a Gaussian for each cell (a column) and size
    (a row): the logarithm of the total probability, the mean and the variance."""
    result = np.zeros((3, *centers.shape))
    if not len(kinds):
        return result
    for some, _, steps, joint, highest in _windows(prior, kinds, centers, variances, sizes):
        with np.errstate(divide="ignore", invalid="ignore"):
            mass = joint.sum(1)
            first = np.einsum("cxs,cxs->cs", joint, steps) / mass
            second = np.einsum("cxs,cxs->cs", joint, steps ** 2) / mass
            result[0][:, some] = (np.log(mass) + highest).T - 0.5 * np.log(
                2 * np.pi * variances[:, some])
        possible = mass > 0
        result[1][:, some] = np.where(possible, first, 0).T + centers[:, some]
        result[2][:, some] = np.where(possible, second - first ** 2, 1).T
    return result
