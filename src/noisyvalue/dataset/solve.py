"""Turn a measurement plus evidence into posteriors, one area at a time.

Two things live here.  `NoiseFamily` names how a release's noise works and
owns the closed forms that go with it -- a discrete Gaussian measurement has a
conditional pair distribution that a Laplace one would not, so that formula
belongs to the family, not to the solver.  `solve` does the reconciliation:
it walks the evidence, decides for every cell whether it is pinned, bounded,
or tied to a neighbour, and reports what it had to weaken.

The ladder, for a block of cells whose total the evidence pins exactly:

| free cells | construction |
| --- | --- |
| 0 | nothing to do |
| total is 0 | all pinned to zero |
| 1 | point mass at the block total |
| 2 | the family's conditional pair -- closed form, stays anti-correlated |
| 3 or more | `strategy`, which by default is `ExactTotal` |

`ExactTotal` ties the cells with `assume_sum`, so they add up to the total in
every draw.  It declines blocks where that would do more harm than good (see
the class), and then the total is kept as an upper bound on each cell.  Such a
weakening is reported (`View.unused_evidence`), never silent.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ..assume import assume_flat, assume_sum
from ..core import NoisyInt
from ..graph import Constant, operate
from ..groups import observed, suppressed
from ..laws import DiscreteGaussian, DiscreteLaplace
from ..messages import belief
from .evidence import BoundedHistogram, ExactHistogram, ZeroRegion

if TYPE_CHECKING:
    import numpy.typing as npt

    from ..laws import LocationScaleLattice
    from ..operations import Real
    from .catalog import Binning, Measurement, Values
    from .evidence import Block, Evidence


# ── node constructions ───────────────────────────────────────────────────────

def exact_count(pinned: Real) -> NoisyInt:
    """A `NoisyInt` with no uncertainty left: evidence pins the true count.

    The measurement it replaces is dropped rather than kept as the observed
    value, since the posterior is a point mass and the noisy number is known
    to be wrong.
    """
    return NoisyInt(int(pinned), Constant(int(pinned)))


class NoiseFamily:
    """How a release noised its measurements, and what that buys."""

    name = "unknown"

    def cell(self, obs: Real, variance: float, lo: Real | None = None, hi: Real | None = None,
             name: str | None = None) -> NoisyInt:
        """Posterior for one measured cell, truncated to `[lo, hi]`.

        `name`, when given, names the unknown true value.  The
        sampler collects unknowns by name, so two cells built with the same
        name -- and, necessarily, the same measurement -- are one quantity
        to it: a dataset whose cells have stable identities can
        keep repeated reads of one physical cell consistent this way,
        without holding the built values anywhere.
        """
        raise NotImplementedError

    def pair(self, obs_a: int, obs_b: int, variance: float, total: int, lo: np.ndarray,
             hi: np.ndarray) -> tuple[NoisyInt, NoisyInt] | None:
        """Two cells conditioned on their exact sum, or None if no closed form.

        `lo` and `hi` hold the bounds of each cell, possibly infinite.
        """
        return None

    def expected_total(self, obs: npt.ArrayLike, variance: float, lo: np.ndarray, hi: np.ndarray,
                       tilt: float) -> float | None:
        """The mean sum of independent cells, each with its posterior on
        `[lo, hi]` reweighted by `exp(tilt * true value)`.

        This is how a known total acts on its cells: it amounts to the tilt at
        which this mean equals the total.  Returns None if not supported.
        """
        return None


class LatticeFamily(NoiseFamily):
    """Shared cell construction for noise living on the integer lattice.

    A cell is an unknown with one measurement, a flat prior, and perhaps a
    range.  A concrete family
    names its noise law, how the release's variance maps to the law's scale
    parameter, and how far outside the centre a bound is provably inert.
    """

    law_cls: ClassVar[type[LocationScaleLattice]]

    # A bound this far outside the posterior's centre is not merely unlikely
    # to bind, it is *provably* inert: the law's `_pmf` only ever puts
    # support on a grid of `grid_width(scale)` either side, so a bound beyond
    # that leaves the sampled distribution bit-for-bit unchanged. Dropping it
    # saves a `Range` factor, and so work when sampling and saving.  This
    # matters because evidence is applied generically -- a query that marginalizes an axis away picks up
    # the sum of every category bound on it, a real but useless number a
    # per-dataset rule would simply not have bothered to compute.
    INERT_SCALES: ClassVar[float]
    INERT_FLOOR: ClassVar[float] = 60.0

    def scale_from_variance(self, variance: float) -> float:
        """The law's scale parameter for a noise law of this variance."""
        raise NotImplementedError

    def cell(self, obs: Real, variance: float, lo: Real | None = None, hi: Real | None = None,
             name: str | None = None) -> NoisyInt:
        obs = int(obs)
        scale = self.scale_from_variance(float(variance))
        if lo is not None and hi is not None and lo == hi:
            return exact_count(lo)
        lo, hi = self._drop_inert(obs, scale, lo, hi)
        return NoisyInt(obs, observed(
            (obs, self.law_cls, dict(loc=0, scale=scale)),
            low=-math.inf if lo is None else int(lo),
            high=math.inf if hi is None else int(hi), name=name))

    def _drop_inert(self, obs: int, scale: float, lo: Real | None,
                    hi: Real | None) -> tuple[Real | None, Real | None]:
        """Discard bounds that lie outside the sampled support entirely."""
        centre = obs
        if lo is not None:
            centre = max(centre, lo)
        if hi is not None:
            centre = min(centre, hi)
        slack = max(self.INERT_FLOOR, self.INERT_SCALES * scale)
        if lo is not None and lo < centre - slack:
            lo = None
        if hi is not None and hi > centre + slack:
            hi = None
        return lo, hi

    def expected_total(self, obs: npt.ArrayLike, variance: float, lo: np.ndarray, hi: np.ndarray,
                       tilt: float) -> float | None:
        scale = self.scale_from_variance(float(variance))
        obs, lo, hi = (np.asarray(a, dtype=float)[:, None] for a in (obs, lo, hi))
        width = self.law_cls.grid_width(scale)
        true = np.clip(obs, lo, hi) + np.arange(-width, width + 1)
        log_pmf = self.law_cls.log_density(true, obs, scale) + tilt * (true - obs)
        log_pmf = np.where((true >= lo) & (true <= hi), log_pmf, -np.inf)
        pmf = np.exp(log_pmf - log_pmf.max(axis=1, keepdims=True))
        return float(np.sum((pmf * true).sum(axis=1) / pmf.sum(axis=1)))

    def suppressed(self, threshold: Real, variance: float, lo: Real = 0, hi: Real | None = None,
                   name: str | None = None) -> NoisyInt:
        """Flat-prior posterior for a cell whose noisy count stayed *below*
        `threshold` -- the information carried by a row's absence from a
        release that publishes only noisy counts at or above it.

        The pmf is proportional to F_noise(threshold - 1 - t) on `[lo, hi]`:
        essentially uniform below the threshold with the noise's upper tail
        as a shoulder.  There is no released number, so the observation is
        fabricated as the posterior median (roughly threshold/2); compose it
        with care.
        """
        scale = self.scale_from_variance(float(variance))
        node = suppressed(
            int(threshold) - 1, self.law_cls, dict(loc=0, scale=scale),
            low=int(lo), high=math.inf if hi is None else int(hi), name=name)
        table = belief(node.group, node.name)
        assert table is not None    # it has a law
        median = table.start + np.searchsorted(np.cumsum(table.weights), 0.5)
        return NoisyInt(int(median), node)


class DiscreteGaussianFamily(LatticeFamily):
    """The 2020 DAS mechanism: each query noised independently, discrete Gaussian."""

    name = "discrete gaussian"
    law_cls = DiscreteGaussian
    # the law's grid spans 6 sd either side, so 8 is safely beyond it
    INERT_SCALES = 8.0

    def scale_from_variance(self, variance: float) -> float:
        return math.sqrt(float(variance))

    def pair(self, obs_a: int, obs_b: int, variance: float, total: int, lo: np.ndarray,
             hi: np.ndarray) -> tuple[NoisyInt, NoisyInt] | None:
        """Two cells with a known exact sum, as one unknown measured twice.

        As b = total - a, the measurement obs_b = b + noise is also one of a,
        namely total - obs_b.  Two Gaussian measurements of one number merge
        into a single one, on the integers too (`factors.Likelihood.combined`),
        and b = total - a exactly (perfect negative correlation).  Of the
        blocks of several cells, only this one comes down to one unknown.
        """
        obs_a, obs_b, total = int(obs_a), int(obs_b), int(total)
        # Each bound on b is also one on a
        a_lo, a_hi = max(lo[0], total - hi[1]), min(hi[0], total - lo[1])
        if a_lo > a_hi:
            return None
        noise = dict(loc=0, scale=self.scale_from_variance(variance))
        a = observed(
            (obs_a, self.law_cls, noise), (total - obs_b, self.law_cls, noise),
            low=int(a_lo) if math.isfinite(a_lo) else -math.inf,
            high=int(a_hi) if math.isfinite(a_hi) else math.inf)
        return NoisyInt(obs_a, a), NoisyInt(obs_b, operate("subtract", total, a))


class DiscreteLaplaceFamily(LatticeFamily):
    """The geometric mechanism of pure epsilon-DP releases, e.g. Wikimedia's
    pageview data: integer noise with pmf proportional to exp(-|k|/scale),
    where scale = sensitivity / epsilon.

    As for every family, `cell` takes the noise's true sampling variance;
    `variance_from_scale` converts a release's published scale, and the two
    conversions are exact inverses.  There is no `pair` closed form: two
    geometric-noised cells conditioned on their exact sum follow a
    piecewise-geometric law that is not again a lattice location-scale
    family, so exact totals over pairs go to the block strategy like any
    larger block.
    """

    name = "discrete laplace"
    law_cls = DiscreteLaplace
    # the law's grid spans 30 scales either side, so 32 is safely beyond it
    INERT_SCALES = 32.0

    @staticmethod
    def variance_from_scale(scale: float) -> float:
        """Sampling variance of two-sided geometric noise with this scale."""
        p = math.exp(-1.0 / float(scale))
        return 2.0 * p / (1.0 - p) ** 2

    def scale_from_variance(self, variance: float) -> float:
        # invert 2p/(1-p)^2 = v for p in (0, 1), then scale = -1/log(p)
        v = float(variance)
        p = (v + 1.0 - math.sqrt(2.0 * v + 1.0)) / v
        return -1.0 / math.log(p)


# ── strategies for larger blocks ─────────────────────────────────────────────

class BlockStrategy:
    """What to do with an exact block total the closed forms cannot use."""

    name = "abstract"

    def build(self, family: NoiseFamily, obs: Sequence[int], variance: float, total: int,
              lo: np.ndarray, hi: np.ndarray, nonnegative: bool) -> dict[int, NoisyInt] | None:
        """Return {position within the block: NoisyInt}, or None to weaken.

        Every cell must be included, and must respect its `lo` and `hi`, which
        may be infinite.
        """
        raise NotImplementedError


class BoundOnly(BlockStrategy):
    """Keep the block total as an upper bound and say so."""

    name = "bound only"

    def build(self, family: NoiseFamily, obs: Sequence[int], variance: float, total: int,
              lo: np.ndarray, hi: np.ndarray, nonnegative: bool) -> dict[int, NoisyInt] | None:
        return None


class ExactTotal(BlockStrategy):
    """Tie the cells so that they add up to the total.  The default.

    The joint posterior is exact for the flat prior, but a flat prior over
    hundreds of cells sharing a small total is a strong claim: it says that
    nearly all of them are nearly empty.  It then overrules the measurement of
    a cell that really is large.  In simulated Census blocks of that kind, 95%
    intervals covered such cells less than half the time, against 97% with the
    total as a bound.

    The harm follows the *pull*, the number of noise standard deviations by
    which the total shifts each measurement.  A block is declined when its pull
    exceeds `max_pull`, unless it has no more than `small` cells, where the
    same simulations found no harm.  At the default limits coverage of every
    size of cell stayed at 92% or more.

    Declined blocks keep good intervals for single cells, but sums of many of
    their cells come out far too high.  If sums are what you need, pass
    `max_pull=math.inf`.
    """

    name = "exact total"

    def __init__(self, max_pull: float = 1.0, small: int = 8) -> None:
        self.max_pull = max_pull
        self.small = small

    def build(self, family: NoiseFamily, obs: Sequence[int], variance: float, total: int,
              lo: np.ndarray, hi: np.ndarray, nonnegative: bool) -> dict[int, NoisyInt] | None:
        hi = np.minimum(hi, total) if nonnegative else hi
        if np.any(lo > hi) or not np.sum(lo) <= total <= np.sum(hi):
            return None
        if len(obs) > self.small and not self._pulls_gently(
                family, obs, variance, total, lo, hi):
            return None
        cells = [
            family.cell(o, variance, lo=_finite(l), hi=_finite(h))
            for o, l, h in zip(obs, lo, hi)]
        try:
            assume_sum(total, cells)
            # `max_pull` is what makes that choice safe
            assume_flat(*cells)
        except (ValueError, NotImplementedError):
            # A total too unlikely to compute, or a law that cannot be tied
            return None
        return dict(enumerate(cells))

    def _pulls_gently(self, family: NoiseFamily, obs: Sequence[int], variance: float, total: int,
                      lo: np.ndarray, hi: np.ndarray) -> bool:
        if self.max_pull == math.inf:
            return True
        # A tilt of t shifts a measurement by t * variance
        tilt = self.max_pull / math.sqrt(variance)
        least, most = (family.expected_total(obs, variance, lo, hi, t) for t in (-tilt, tilt))
        return least is not None and most is not None and least <= total <= most


def _finite(bound: float) -> int | None:
    """A bound as `NoiseFamily.cell` takes it, None for an infinite one."""
    return int(bound) if math.isfinite(bound) else None


# ── the solver ───────────────────────────────────────────────────────────────

class Resolution:
    """Per-cell plan for one measurement in one area.

    `exact` holds a pinned true value or NaN, `lo`/`hi` the interval a free
    cell is truncated to, and `prebuilt` the cells a joint construction has
    already produced.  `notes` records every place the evidence was not used
    at full strength.
    """

    def __init__(self, shape: Iterable[int], nonnegative: bool) -> None:
        self.shape = tuple(shape)
        self.nonnegative = nonnegative
        self.exact = np.full(self.shape, np.nan)
        self.lo = np.full(self.shape, 0.0 if nonnegative else -np.inf)
        self.hi = np.full(self.shape, np.inf)
        self.prebuilt: dict[int, NoisyInt] = {}
        self.notes: list[dict[str, Any]] = []

    def note(self, kind: str, source: str, cells: int | np.integer, detail: str = "") -> None:
        self.notes.append({
            "kind": kind, "source": source, "cells": int(cells), "detail": detail})


def solve(measurement: Measurement, values: Values | None, variance: float,
          evidence: Sequence[Evidence] = (), *, nonnegative: bool = True,
          family: NoiseFamily | None = None, strategy: BlockStrategy | None = None) -> Resolution:
    """Reconcile one measured array with the evidence bearing on it."""
    family = family or DiscreteGaussianFamily()
    strategy = strategy or ExactTotal()
    binnings = measurement.binnings
    shape = measurement.shape

    resolution = Resolution(shape, nonnegative)
    if values is not None and len(values) != math.prod(shape):
        raise ValueError(
            f"measurement {measurement.name!r}: {len(values)} cells do not "
            f"match its shape {shape}")

    for item in evidence:
        if isinstance(item, BoundedHistogram):
            _apply_bounds(resolution, item, binnings)
    for item in evidence:
        if isinstance(item, ZeroRegion):
            _apply_zeros(resolution, item, binnings)
    # Bounds that meet leave nothing to estimate
    met = np.isnan(resolution.exact) & (resolution.lo == resolution.hi)
    resolution.exact[met] = resolution.lo[met]
    for item in evidence:
        if isinstance(item, ExactHistogram):
            _apply_totals(resolution, item, binnings, values, variance,
                          family, strategy)
    return resolution


def _apply_bounds(resolution: Resolution, item: BoundedHistogram,
                  binnings: Sequence[Binning]) -> None:
    lo, hi = item.bounds(binnings)
    known_lo, known_hi = ~np.isnan(lo), ~np.isnan(hi)
    resolution.lo[known_lo] = np.maximum(resolution.lo[known_lo], lo[known_lo])
    resolution.hi[known_hi] = np.minimum(resolution.hi[known_hi], hi[known_hi])
    mute = np.count_nonzero(~known_hi & ~known_lo)
    if mute:
        resolution.note("bounds not applicable", item.describe(), mute,
                        "the coarsening does not account for every cell covered")


def _apply_zeros(resolution: Resolution, item: ZeroRegion, binnings: Sequence[Binning]) -> None:
    mask = item.pinned(binnings)
    resolution.exact[mask] = 0.0


def _apply_totals(resolution: Resolution, item: ExactHistogram, binnings: Sequence[Binning],
                  values: Values | None, variance: float, family: NoiseFamily,
                  strategy: BlockStrategy) -> None:
    exact = resolution.exact.reshape(-1)
    lo = resolution.lo.reshape(-1)
    hi = resolution.hi.reshape(-1)
    nonnegative = resolution.nonnegative
    tied = set(resolution.prebuilt)

    for block in item.blocks(binnings, resolution.shape):
        cells = block.cells
        pinned = ~np.isnan(exact[cells])
        free = cells[~pinned]
        if free.size == 0:
            continue
        if block.total is None:
            resolution.note("evidence unused", block.source, len(cells),
                            "the coarsening says nothing about these cells")
            continue

        remaining = block.total - int(np.nansum(exact[cells]))
        if remaining < 0:
            resolution.note("inconsistent total", block.source, len(cells),
                            "pinned cells already exceed the block total")
            continue

        if any(int(cell) in tied for cell in free):
            _weaken(resolution, block, free, hi, remaining,
                    "cells already tied by earlier evidence")
            continue
        if not block.exact:
            detail = ("the measurement covers only part of the block"
                      if block.contained else "partitions are incomparable here")
            _weaken(resolution, block, free, hi, remaining, detail)
            continue

        if remaining == 0 and nonnegative:
            exact[free] = 0.0
        elif free.size == 1:
            exact[free[0]] = remaining
        elif values is None:
            # Other evidence may still pin these; if not, `build_values` complains
            _weaken(resolution, block, free, hi, remaining,
                    "the cells have no measurement to divide the total by")
        else:
            obs = [int(values[cell]) for cell in free]
            built = None
            if free.size == 2:
                pair = family.pair(obs[0], obs[1], variance, remaining, lo[free], hi[free])
                built = None if pair is None else dict(enumerate(pair))
            if built is None:
                built = strategy.build(
                    family, obs, variance, remaining, lo[free], hi[free], nonnegative)
            if built is None:
                _weaken(resolution, block, free, hi, remaining,
                        f"block of {free.size} free cells; strategy is "
                        f"{strategy.name!r}")
            else:
                for offset, value in built.items():
                    resolution.prebuilt[int(free[offset])] = value
                    tied.add(int(free[offset]))


def _weaken(resolution: Resolution, block: Block, free: np.ndarray, hi: np.ndarray,
            remaining: int, detail: str) -> None:
    """Record a total we could not impose, keeping it as a bound if we can."""
    if resolution.nonnegative and block.contained:
        hi[free] = np.minimum(hi[free], remaining)
        kind = "exact total weakened to a bound"
    else:
        kind = "exact total unused"
    resolution.note(kind, block.source, len(free), detail)


# ── materialization ──────────────────────────────────────────────────────────

def build_values(resolution: Resolution, values: Values | None, variance: float,
                 family: NoiseFamily | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Realize a resolution as parallel observation and node-root arrays."""
    family = family or DiscreteGaussianFamily()
    exact = resolution.exact.reshape(-1)
    lo = resolution.lo.reshape(-1)
    hi = resolution.hi.reshape(-1)
    n = exact.size

    obs_out = np.empty(n, dtype="int64")
    roots_out = np.empty(n, dtype=object)
    for flat in range(n):
        if flat in resolution.prebuilt:
            value = resolution.prebuilt[flat]
        elif not math.isnan(exact[flat]):
            value = exact_count(int(exact[flat]))
        elif values is None:
            raise ValueError(
                "this measurement has no released query, so every cell must be "
                f"pinned by evidence; cell {flat} was left free")
        else:
            value = family.cell(
                int(values[flat]), variance,
                lo=None if lo[flat] == -np.inf else int(lo[flat]),
                hi=None if hi[flat] == np.inf else int(hi[flat]))
        obs_out[flat] = value._obs
        roots_out[flat] = value._root
    return obs_out, roots_out
