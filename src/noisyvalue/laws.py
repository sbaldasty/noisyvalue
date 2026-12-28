"""Probability laws.

A law is a stateless distribution family, used as a class: `Gaussian`,
`Binomial`.  Its parameter values live apart from it in a `Params` record,
whose type the law names: `Gaussian.Params` is `LocationScale`, shared with
the other location-scale laws.  Neither knows about the node graph or about
what is being modeled: factors (`factors.py`) and `Draw` nodes (`graph.py`)
are what use laws, each with parameters of their own.

A record holds whatever the context calls for: plain numbers or other nodes
in a `Draw`, and once evaluated, numbers or broadcastable NumPy arrays for
`sample` and numbers for `quantile`.

A law is untruncated.  So `sample`, `quantile` and `tabulate` take
the ends of a range as arguments, `low` and `high`, and give the law
restricted to it.

To add a law, subclass `Law` with a `Params` type and `_sample`, plus
`quantile(params, u, low, high)` if it is to be plotted; to save values that
use it, also give it a `LawSerializer` (see `io.py`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
import scipy.integrate
import scipy.stats

if TYPE_CHECKING:
    import numpy.typing as npt

    # The shape to draw, or None for that of the parameters
    type Size = int | tuple[int, ...] | None


# A parameter value: a plain number or a node inside the graph, a number or
# NumPy array once evaluated.
Param = Any


def _float_arrays(*arrays: npt.ArrayLike) -> tuple[np.ndarray, ...]:
    return np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in arrays))


def _normalized_pmf(log_pmf: np.ndarray) -> np.ndarray:
    """A pmf from unnormalized log masses, shifted first so the largest
    mass is exp(0) and nothing underflows to an all-zero table."""
    pmf = np.exp(log_pmf - log_pmf.max())
    return pmf / pmf.sum()


@dataclass(frozen=True, eq=False)
class Params:
    """Base class for parameter records; each subclass is a frozen dataclass
    naming the parameters of one or more laws.  `eq=False` because fields may
    hold arrays, for which dataclass equality is meaningless."""

    def as_dict(self) -> dict[str, Param]:
        """The parameters by name, in field order."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def replace(self, **params: Param) -> Self:
        """A copy with some parameters replaced."""
        return dataclasses.replace(self, **params)

    def map(self, fn: Callable[[Param], Param]) -> Self:
        """A copy with `fn` applied to every parameter, in field order."""
        return self.replace(**{k: fn(v) for k, v in self.as_dict().items()})


@dataclass(frozen=True, eq=False)
class LocationScale(Params):
    """A location and scale."""

    loc: Param
    scale: Param


@dataclass(frozen=True, eq=False)
class Trials(Params):
    """A number of trials and the success probability of each."""

    trials: Param
    prob: Param


@dataclass(frozen=True, eq=False)
class Weights(Params):
    """How likely each of the consecutive integers from `start` is, as an
    array that need not add up to 1."""

    start: Param
    weights: Param


class Law:
    """Base class for laws.  A law is used as a class, never instantiated:
    it holds no state, and its methods take the parameters as a `Params`
    record of the type named by the law's `Params` attribute.
    `integer_valued` says whether every draw is a whole number.

    A law may also define `tabulate(params, low=-inf, high=inf)`, returning
    consecutive integers and their probabilities, which lets its values take
    part in `assume_sum` and the like.  Both give the law restricted to
    `[low, high]`, as `sample` does.

    Two more are optional: `support(params)`, for a law of whole numbers with
    finitely many, and `log_cdf(params, x)` with `grid_width(scale)`, for noise
    that decides what a release suppresses."""

    # The type of its records.  Methods here take them as `Any`, as each law
    # names its own type.
    Params: ClassVar[Any] = None
    integer_valued: ClassVar[bool] = False

    # The optional ones.  A law without one has no such attribute.
    tabulate: ClassVar[Callable[..., tuple[np.ndarray, np.ndarray]]]
    log_cdf: ClassVar[Callable[[Any, np.ndarray | float], np.ndarray]]
    grid_width: ClassVar[Callable[[float], int]]

    @classmethod
    def sample(cls, params: Any, rng: np.random.Generator, size: Size = None, low: float = -np.inf,
               high: float = np.inf) -> np.ndarray:
        """Draw one value per element of the broadcast parameters, from the
        law restricted to `[low, high]`.

        With `size`, the parameters are first broadcast to that shape, so
        constant parameters give `size` independent draws.  The result is a
        float array (0-d for scalar parameters), NaN wherever a parameter
        combination is invalid or leaves nothing in `[low, high]`.
        """
        if size is not None:
            params = params.map(
                lambda v: np.broadcast_to(np.asarray(v, dtype=float), size))
        return cls._sample(params, float(low), float(high), rng)

    @classmethod
    def _sample(cls, params: Any, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
        """Draws at `params` (float arrays, broadcast) within the floats
        `low` and `high`, which may be infinite."""
        raise NotImplementedError

    @classmethod
    def quantile(cls, params: Any, u: npt.ArrayLike, low: float = -np.inf,
                 high: float = np.inf) -> np.ndarray | float:
        """Values at the quantiles `u` of the law restricted to `[low,
        high]`, which plotting uses."""
        raise NotImplementedError(f"{cls.__name__} has no quantile method, so it cannot be plotted")

    @classmethod
    def moments(cls, params: Any, low: float = -np.inf,
                high: float = np.inf) -> tuple[float, float]:
        """The mean and variance, restricted to `[low, high]`."""
        raise NotImplementedError

    @classmethod
    def support(cls, params: Any) -> tuple[float, float]:
        """The smallest and largest possible value."""
        return -np.inf, np.inf

    @classmethod
    def describe(cls, params: Params) -> str:
        """The law at these parameters, for error messages."""
        args = ", ".join(
            f"{k}={v}" if isinstance(v, (int, float)) else f"{k}=..."
            for k, v in params.as_dict().items())
        return f"{cls.__name__}({args})"


class Gaussian(Law):
    """A Gaussian."""

    Params = LocationScale

    @classmethod
    def _sample(cls, params: LocationScale, low: float | np.ndarray, high: float | np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
        loc, scale, low, high = _float_arrays(params.loc, params.scale, low, high)
        valid = np.isfinite(loc) & (scale > 0) & (low <= high)
        unbounded = valid & np.isneginf(low) & np.isposinf(high)
        if np.all(unbounded):
            return np.asarray(rng.normal(loc, scale), dtype=float)
        result = np.full(loc.shape, np.nan, dtype=float)
        if np.any(unbounded):
            result[unbounded] = rng.normal(loc[unbounded], scale[unbounded])
        bounded = valid & ~unbounded
        if np.any(bounded):
            l, s = loc[bounded], scale[bounded]
            a, b = (low[bounded] - l) / s, (high[bounded] - l) / s
            result[bounded] = scipy.stats.truncnorm.rvs(
                a, b, loc=l, scale=s, random_state=rng)
        return result

    @classmethod
    def quantile(cls, params: LocationScale, u: npt.ArrayLike, low: float = -np.inf,
                 high: float = np.inf) -> np.ndarray | float:
        params, low, high = params.map(float), float(low), float(high)
        a = -np.inf if low == -np.inf else (low - params.loc) / params.scale
        b = np.inf if high == np.inf else (high - params.loc) / params.scale
        return scipy.stats.truncnorm.ppf(u, a, b, loc=params.loc, scale=params.scale)

    @classmethod
    def moments(cls, params: LocationScale, low: float = -np.inf,
                high: float = np.inf) -> tuple[float, float]:
        params = params.map(float)
        a, b = (low - params.loc) / params.scale, (high - params.loc) / params.scale
        mean, variance = scipy.stats.truncnorm.stats(
            a, b, loc=params.loc, scale=params.scale, moments="mv")
        return float(mean), float(variance)


class Laplace(Law):
    """A Laplace.  Truncated sampling and quantiles go through the
    inverse CDF (scipy has no two-sided truncated Laplace); the CDF and its inverse are the closed forms below."""

    Params = LocationScale

    @staticmethod
    def _cdf(x: Any, loc: Any, scale: Any) -> np.ndarray:
        z = (x - loc) / scale
        return np.where(z <= 0, 0.5 * np.exp(z), 1.0 - 0.5 * np.exp(-z))

    @staticmethod
    def _ppf(u: npt.ArrayLike, loc: Any, scale: Any) -> np.ndarray | float:
        u = np.asarray(u, dtype=float)
        return loc - scale * np.sign(u - 0.5) * np.log1p(-2.0 * np.abs(u - 0.5))

    @classmethod
    def _sample(cls, params: LocationScale, low: float | np.ndarray, high: float | np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
        loc, scale, low, high = _float_arrays(params.loc, params.scale, low, high)
        valid = np.isfinite(loc) & (scale > 0) & (low <= high)
        safe_loc = np.where(valid, loc, 0.0)
        safe_scale = np.where(valid, scale, 1.0)
        safe_low = np.where(np.isneginf(low), 0.0, low)
        safe_high = np.where(np.isposinf(high), 0.0, high)
        lo_cdf = np.where(np.isneginf(low), 0.0, cls._cdf(safe_low, safe_loc, safe_scale))
        hi_cdf = np.where(np.isposinf(high), 1.0, cls._cdf(safe_high, safe_loc, safe_scale))
        u = rng.uniform(lo_cdf, hi_cdf)
        result = cls._ppf(u, safe_loc, safe_scale)
        return np.where(valid, result, np.nan)

    @classmethod
    def quantile(cls, params: LocationScale, u: npt.ArrayLike, low: float = -np.inf,
                 high: float = np.inf) -> np.ndarray | float:
        params, low, high = params.map(float), float(low), float(high)
        lo_cdf = 0.0 if low == -np.inf else float(cls._cdf(low, params.loc, params.scale))
        hi_cdf = 1.0 if high == np.inf else float(cls._cdf(high, params.loc, params.scale))
        u = np.asarray(u, dtype=float)
        v = lo_cdf + u * (hi_cdf - lo_cdf)
        return cls._ppf(v, params.loc, params.scale)

    @classmethod
    def moments(cls, params: LocationScale, low: float = -np.inf,
                high: float = np.inf) -> tuple[float, float]:
        params = params.map(float)
        a, b = (low - params.loc) / params.scale, (high - params.loc) / params.scale
        peak = min(max(0.0, a), b)
        # Nothing is left 60 scales from the likeliest point
        sides = (max(a, peak - 60), peak), (peak, min(b, peak + 60))

        def integral(f: Callable[[float], float]) -> float:
            return sum(scipy.integrate.quad(
                lambda z: f(z) * np.exp(abs(peak) - abs(z)), *side, limit=200)[0]
                for side in sides)

        total = integral(lambda z: 1.0)
        mean = integral(lambda z: z) / total
        variance = integral(lambda z: (z - mean) ** 2) / total
        return params.loc + params.scale * mean, params.scale ** 2 * variance


class TabulatedLattice(Law):
    """A law on the integer lattice given by a finite pmf table per
    parameter combination.  Subclasses supply `_valid(params)` and
    `_pmf(params) -> (support, probabilities)`, both given floats; sampling
    and quantiles read that one table, so they are exact for the law as
    tabulated.  Both also take the ends of the range to restrict the law
    to, as floats."""

    integer_valued = True

    @classmethod
    def _valid(cls, params: Any, low: float, high: float) -> bool:
        raise NotImplementedError

    @classmethod
    def _pmf(cls, params: Any, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    @classmethod
    def _sample(cls, params: Any, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
        """Each distinct parameter combination is tabulated once and all its
        draws are taken in one `rng.choice`; combinations failing `_valid`
        yield NaN.  So the cost scales with the number of distinct
        combinations, not the number of draws: one for independent noise,
        few for a lattice location fed by an integer-valued parent."""
        names = list(params.as_dict())
        arrays = _float_arrays(*params.as_dict().values())
        shape = arrays[0].shape
        rows = np.stack([a.reshape(-1) for a in arrays], axis=1)
        result = np.full(rows.shape[0], np.nan)
        if rows.shape[0] == 0:
            return result.reshape(shape)

        def draw(combo: np.ndarray, idx: slice | np.ndarray, size: int) -> None:
            one = params.replace(**{n: float(x) for n, x in zip(names, combo)})
            if cls._valid(one, low, high):
                k, p = cls._pmf(one, low, high)
                if p.sum() > 0:
                    result[idx] = rng.choice(k, size=size, p=p / p.sum())

        if np.all(rows == rows[0]):
            draw(rows[0], slice(None), rows.shape[0])
            return result.reshape(shape)
        combos, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        order = np.argsort(inverse, kind="stable")
        splits = np.cumsum(np.bincount(inverse, minlength=len(combos)))[:-1]
        for combo, idx in zip(combos, np.split(order, splits)):
            draw(combo, idx, len(idx))
        return result.reshape(shape)

    @classmethod
    def tabulate(cls, params: Any, low: float = -np.inf,
                 high: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        params, low, high = params.map(float), float(low), float(high)
        if not cls._valid(params, low, high):
            raise ValueError(f"cannot tabulate {cls.describe(params)} in [{low}, {high}]")
        return cls._pmf(params, low, high)

    @classmethod
    def quantile(cls, params: Any, u: npt.ArrayLike, low: float = -np.inf,
                 high: float = np.inf) -> np.ndarray | float:
        k, pmf = cls.tabulate(params, low, high)
        pmf = pmf / pmf.sum()
        cdf = np.cumsum(pmf)
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        idx = np.minimum(np.searchsorted(cdf, u), len(k) - 1)
        values = k[idx].astype(float)
        return values if values.ndim else float(values)

    @classmethod
    def moments(cls, params: Any, low: float = -np.inf,
                high: float = np.inf) -> tuple[float, float]:
        k, pmf = cls.tabulate(params, low, high)
        pmf = pmf / pmf.sum()
        mean = pmf @ k
        return float(mean), float(pmf @ (k - mean) ** 2)


class Binomial(TabulatedLattice):
    """Successes in `trials` independent trials of probability `prob`."""

    Params = Trials

    @classmethod
    def support(cls, params: Trials) -> tuple[float, float]:
        return 0, params.trials

    @classmethod
    def _sample(cls, params: Trials, low: float, high: float,
                rng: np.random.Generator) -> np.ndarray:
        if np.isfinite(low) or np.isfinite(high):
            return super()._sample(params, low, high, rng)
        n, p = _float_arrays(params.trials, params.prob)
        valid = np.isfinite(n) & (n >= 0) & np.isfinite(p) & (p >= 0) & (p <= 1)
        result = np.asarray(rng.binomial(
            # Not whole if it comes from `solvers.ContinuousSolver`
            np.rint(np.where(valid, n, 0)).astype(int),
            np.where(valid, p, 0.5)), dtype=float)
        return np.where(valid, result, np.nan)

    @classmethod
    def _valid(cls, params: Trials, low: float, high: float) -> bool:
        n, p = params.trials, params.prob
        return bool(np.isfinite(n) and n >= 0 and 0 <= p <= 1
                    and max(np.ceil(low), 0) <= min(np.floor(high), n))

    @classmethod
    def _pmf(cls, params: Trials, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        n = int(params.trials)
        k = np.arange(max(0, np.ceil(low)), min(n, np.floor(high)) + 1).astype(np.int64)
        pmf = scipy.stats.binom.pmf(k, n, params.prob)
        with np.errstate(invalid="ignore"):
            return k, pmf / pmf.sum()


class LocationScaleLattice(TabulatedLattice):
    """Noise discretized onto the integer lattice.  Subclasses supply the
    grid width and log density."""

    Params = LocationScale

    @classmethod
    def grid_width(cls, scale: float) -> int:
        raise NotImplementedError

    @classmethod
    def log_density(cls, k: np.ndarray, loc: np.ndarray | float, scale: float) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def _valid(cls, params: LocationScale, low: float, high: float) -> bool:
        return bool(np.isfinite(params.loc) and np.isfinite(params.scale)
                    and params.scale > 0 and np.ceil(low) <= np.floor(high))

    @classmethod
    def _pmf(cls, params: LocationScale, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        loc, scale = params.loc, params.scale
        width = cls.grid_width(scale)
        # Nudge center inside [low, high] to capture mass near the closer boundary
        k_center = int(np.round(loc))
        if np.isfinite(low):
            k_center = max(k_center, int(np.ceil(low)))
        if np.isfinite(high):
            k_center = min(k_center, int(np.floor(high)))
        lo, hi = k_center - width, k_center + width
        if np.isfinite(low):
            lo = max(lo, int(np.ceil(low)))
        if np.isfinite(high):
            hi = min(hi, int(np.floor(high)))
        k = np.arange(lo, hi + 1)
        return k, _normalized_pmf(cls.log_density(k, loc, scale))


class DiscreteGaussian(LocationScaleLattice):
    @classmethod
    def grid_width(cls, scale: float) -> int:
        return int(np.ceil(max(50.0, 6.0 * abs(scale))))

    @classmethod
    def log_density(cls, k: np.ndarray, loc: np.ndarray | float, scale: float) -> np.ndarray:
        return -0.5 * ((k - loc) ** 2) / (scale ** 2)

    @classmethod
    def log_cdf(cls, params: LocationScale, x: np.ndarray | float) -> np.ndarray:
        k, pmf = cls.tabulate(params)
        below = np.concatenate([[0.0], np.cumsum(pmf)])
        with np.errstate(divide="ignore"):
            return np.log(below[np.searchsorted(k, x, side="right")])


class DiscreteLaplace(LocationScaleLattice):
    @classmethod
    def grid_width(cls, scale: float) -> int:
        # Exponential tails are heavier than Gaussian's, so this needs a
        # bigger multiple of scale for comparable truncation error.
        return int(np.ceil(max(50.0, 30.0 * abs(scale))))

    @classmethod
    def log_density(cls, k: np.ndarray, loc: np.ndarray | float, scale: float) -> np.ndarray:
        return -np.abs(k - loc) / scale

    @classmethod
    def log_cdf(cls, params: LocationScale, x: np.ndarray | float) -> np.ndarray:
        # exact two-sided geometric CDF with p = exp(-1/scale):
        # F(x) = p^(-x) / (1+p) for x < 0, and 1 - p^(x+1) / (1+p) above
        x, scale = np.asarray(x, dtype=float) - params.loc, params.scale
        p = np.exp(-1.0 / scale)
        below = x / scale - np.log1p(p)
        # the branch is evaluated everywhere before `where` selects, so clamp
        # its argument into the region where it is defined
        above = np.log1p(-np.exp(-(np.maximum(x, 0.0) + 1.0) / scale)
                         / (1.0 + p))
        return np.where(x < 0, below, above)


class Tabulated(TabulatedLattice):
    """Any distribution over consecutive integers, as given or as learned."""

    Params = Weights

    @classmethod
    def support(cls, params: Weights) -> tuple[float, float]:
        return params.start, params.start + len(params.weights) - 1

    @classmethod
    def sample(cls, params: Weights, rng: np.random.Generator, size: Size = None,
               low: float = -np.inf, high: float = np.inf) -> np.ndarray:
        k, pmf = cls.tabulate(params, low, high)
        return rng.choice(k, size=size, p=pmf).astype(float)

    @classmethod
    def tabulate(cls, params: Weights, low: float = -np.inf,
                 high: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        k = params.start + np.arange(len(params.weights))
        inside = (k >= low) & (k <= high)
        weights = params.weights[inside]
        if not weights.sum() > 0:
            raise ValueError(f"cannot tabulate {cls.describe(params)} in [{low}, {high}]")
        return k[inside], weights / weights.sum()
