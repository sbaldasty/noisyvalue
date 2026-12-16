"""Probability laws for noise nodes.

A law is a stateless distribution family, used as a class: `Gaussian`,
`Binomial`.  Its parameter values live apart from it in a `Params` record,
whose type the law names: `Gaussian.Params` is `LocationScale`, shared with
the other location-scale laws.  Neither knows about the node graph; a
`NoiseNode` pairs a law with its parameters.

A record holds whatever the context calls for: SymPy expressions inside a
`NoiseNode` (possibly over other nodes' symbols), floats or broadcastable
NumPy arrays for `sample`, anything `float()` accepts for `quantile`.  SymPy
numbers such as `sp.Float(2)` or `-sp.oo` count as numeric.

To add a law, subclass `Law` with a `Params` type and `_sample`, plus either
`quantile(params, u)` or `sympy_rv(params)` if it is to be plotted; to save
values that use it, also give it a `LawSerializer` (see `io.py`).
"""

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.stats
from sympy.stats import Laplace as SympyLaplace
from sympy.stats import Normal
from sympy.stats.frv_types import BinomialDistribution, rv


# A parameter value: a SymPy expression inside the graph, a float or NumPy
# array once evaluated.
Param = Any


def _float_arrays(*arrays):
    return np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in arrays))


def _normalized_pmf(log_pmf):
    """A pmf from unnormalized log masses, shifted first so the largest
    mass is exp(0) and nothing underflows to an all-zero table."""
    pmf = np.exp(log_pmf - log_pmf.max())
    return pmf / pmf.sum()


@dataclass(frozen=True, eq=False)
class Params:
    """Base class for parameter records; each subclass is a frozen dataclass
    naming the parameters of one or more laws.  `eq=False` because fields may
    hold arrays, for which dataclass equality is meaningless."""

    def as_dict(self):
        """The parameters by name, in field order."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def replace(self, **params):
        """A copy with some parameters replaced."""
        return dataclasses.replace(self, **params)

    def map(self, fn):
        """A copy with `fn` applied to every parameter, in field order."""
        return self.replace(**{k: fn(v) for k, v in self.as_dict().items()})


@dataclass(frozen=True, eq=False)
class LocationScale(Params):
    """A location and scale, truncated to `[low, high]`; pass `-oo`/`oo` for
    an unbounded side.  The bounds have no defaults: truncation is always an
    explicit choice here, and convenience defaults belong to the `core.py`
    API layer."""

    loc: Param
    scale: Param
    low: Param
    high: Param


@dataclass(frozen=True, eq=False)
class Trials(Params):
    """A number of trials and the success probability of each."""

    trials: Param
    prob: Param


@dataclass(frozen=True, eq=False)
class Censored(Params):
    """A censoring cutoff and the scale of the noise behind it, on the
    support `[low, high]` -- see `LocationScale` for the bounds."""

    cutoff: Param
    scale: Param
    low: Param
    high: Param


class Law:
    """Base class for laws.  A law is used as a class, never instantiated:
    it holds no state, and its methods take the parameters as a `Params`
    record of the type named by the law's `Params` attribute.
    `integer_valued` says whether every draw is a whole number.

    A law may also define `quantile(params, u)`, which plotting uses, and
    `tabulate(params)`, returning consecutive integers and their
    probabilities, which lets its values take part in `assume_sum` and the
    like."""

    Params = None
    integer_valued = False

    @classmethod
    def sample(cls, params, rng, size=None):
        """Draw one value per element of the broadcast parameters.

        With `size`, the parameters are first broadcast to that shape, so
        constant parameters give `size` independent draws.  The result is a
        float array (0-d for scalar parameters), NaN wherever a parameter
        combination is invalid.
        """
        if size is not None:
            params = params.map(
                lambda v: np.broadcast_to(np.asarray(v, dtype=float), size))
        return cls._sample(params, rng)

    @classmethod
    def _sample(cls, params, rng):
        raise NotImplementedError

    @classmethod
    def sympy_rv(cls, params):
        """This law as a SymPy random variable, for laws without `quantile`."""
        raise NotImplementedError

    @classmethod
    def describe(cls, params):
        """The law at these parameters, for error messages."""
        args = ", ".join(f"{k}={v!r}" for k, v in params.as_dict().items())
        return f"{cls.__name__}({args})"


class Gaussian(Law):
    """A Gaussian, truncated to `[low, high]`."""

    Params = LocationScale

    @classmethod
    def sympy_rv(cls, params):
        return Normal("x", params.loc, params.scale)

    @classmethod
    def _sample(cls, params, rng):
        loc, scale, low, high = _float_arrays(params.loc, params.scale, params.low, params.high)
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
    def quantile(cls, params, u):
        params = params.map(float)
        a = -np.inf if params.low == -np.inf else (params.low - params.loc) / params.scale
        b = np.inf if params.high == np.inf else (params.high - params.loc) / params.scale
        return scipy.stats.truncnorm.ppf(u, a, b, loc=params.loc, scale=params.scale)


class Laplace(Law):
    """A Laplace, truncated to `[low, high]`.  Truncated sampling and
    quantiles go through the inverse CDF (scipy has no two-sided truncated
    Laplace); the CDF and its inverse are the closed forms below."""

    Params = LocationScale

    @classmethod
    def sympy_rv(cls, params):
        return SympyLaplace("x", params.loc, params.scale)

    @staticmethod
    def _cdf(x, loc, scale):
        z = (x - loc) / scale
        return np.where(z <= 0, 0.5 * np.exp(z), 1.0 - 0.5 * np.exp(-z))

    @staticmethod
    def _ppf(u, loc, scale):
        # sympy 1.14's LaplaceDistribution._quantile returns None, so
        # `sympy.stats.quantile` falls back to an unsolvable integral;
        # this closed form is used instead, both directly (unbounded case)
        # and as the inner inversion for the truncated case below.
        u = np.asarray(u, dtype=float)
        return loc - scale * np.sign(u - 0.5) * np.log1p(-2.0 * np.abs(u - 0.5))

    @classmethod
    def _sample(cls, params, rng):
        loc, scale, low, high = _float_arrays(params.loc, params.scale, params.low, params.high)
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
    def quantile(cls, params, u):
        params = params.map(float)
        lo_cdf = 0.0 if params.low == -np.inf else float(cls._cdf(params.low, params.loc, params.scale))
        hi_cdf = 1.0 if params.high == np.inf else float(cls._cdf(params.high, params.loc, params.scale))
        u = np.asarray(u, dtype=float)
        v = lo_cdf + u * (hi_cdf - lo_cdf)
        return cls._ppf(v, params.loc, params.scale)


class Binomial(Law):
    Params = Trials
    integer_valued = True

    @classmethod
    def sympy_rv(cls, params):
        return rv("x", BinomialDistribution, params.trials, params.prob, check=False)

    @classmethod
    def _sample(cls, params, rng):
        n, p = _float_arrays(params.trials, params.prob)
        valid = np.isfinite(n) & (n >= 0) & np.isfinite(p) & (p >= 0) & (p <= 1)
        result = np.asarray(rng.binomial(
            np.where(valid, n, 0).astype(int),
            np.where(valid, p, 0.5)), dtype=float)
        return np.where(valid, result, np.nan)

    @classmethod
    def tabulate(cls, params):
        k = np.arange(int(params.trials) + 1)
        return k, scipy.stats.binom.pmf(k, int(params.trials), params.prob)


class TabulatedLattice(Law):
    """A law on the integer lattice given by a finite pmf table per
    parameter combination.  Subclasses supply `_valid(params)` and
    `_pmf(params) -> (support, probabilities)`, both given floats; sampling
    and quantiles read that one table, so they are exact for the law as
    tabulated."""

    integer_valued = True

    @classmethod
    def _valid(cls, params):
        raise NotImplementedError

    @classmethod
    def _pmf(cls, params):
        raise NotImplementedError

    @classmethod
    def _sample(cls, params, rng):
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

        def draw(combo, idx, size):
            one = params.replace(**{n: float(x) for n, x in zip(names, combo)})
            if cls._valid(one):
                k, p = cls._pmf(one)
                result[idx] = rng.choice(k, size=size, p=p)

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
    def tabulate(cls, params):
        params = params.map(float)
        if not cls._valid(params):
            raise ValueError(f"cannot tabulate {cls.describe(params)}")
        return cls._pmf(params)

    @classmethod
    def quantile(cls, params, u):
        k, pmf = cls.tabulate(params)
        cdf = np.cumsum(pmf)
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        idx = np.minimum(np.searchsorted(cdf, u), len(k) - 1)
        values = k[idx].astype(float)
        return values if values.ndim else float(values)


class LocationScaleLattice(TabulatedLattice):
    """Noise discretized onto the integer lattice, truncated to `[low,
    high]`.  Subclasses supply the grid width and log density."""

    Params = LocationScale

    @classmethod
    def grid_width(cls, scale):
        raise NotImplementedError

    @classmethod
    def log_density(cls, k, loc, scale):
        raise NotImplementedError

    @classmethod
    def _valid(cls, params):
        return bool(np.isfinite(params.loc) and np.isfinite(params.scale)
                    and params.scale > 0 and params.low <= params.high)

    @classmethod
    def _pmf(cls, params):
        loc, scale, low, high = params.loc, params.scale, params.low, params.high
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
    def grid_width(cls, scale):
        return int(np.ceil(max(50.0, 6.0 * abs(scale))))

    @classmethod
    def log_density(cls, k, loc, scale):
        return -0.5 * ((k - loc) ** 2) / (scale ** 2)


class DiscreteLaplace(LocationScaleLattice):
    @classmethod
    def grid_width(cls, scale):
        # Exponential tails are heavier than Gaussian's, so this needs a
        # bigger multiple of scale for comparable truncation error.
        return int(np.ceil(max(50.0, 30.0 * abs(scale))))

    @classmethod
    def log_density(cls, k, loc, scale):
        return -np.abs(k - loc) / scale


class CensoredLattice(TabulatedLattice):
    """A count observed only through the fact that its noisy measurement
    stayed at or below `cutoff`.

    Under a flat prior the posterior is pmf(k) proportional to
    F_noise(cutoff - k) on `[low, high]`: essentially uniform below the
    cutoff, rolling off through the noise's upper tail around it.  This is
    the posterior of a *suppressed* cell in a thresholded release, where a
    row's absence says its noisy count fell short.  `low` must be finite --
    the pmf tends to a constant as k -> -oo, so the flat prior is proper
    only on a bounded-below support.  Subclasses name the noise law whose
    CDF shapes the shoulder (`noise_law`).
    """

    Params = Censored

    noise_law = None

    @classmethod
    def noise_log_cdf(cls, x, scale):
        """log P(noise <= x), vectorized over x."""
        raise NotImplementedError

    @classmethod
    def _pmf(cls, params):
        # beyond the noise law's own grid width the shoulder carries no
        # sampled mass, so the support can stop there
        hi = int(np.floor(params.cutoff)) + cls.noise_law.grid_width(params.scale)
        if np.isfinite(params.high):
            hi = min(hi, int(np.floor(params.high)))
        k = np.arange(int(np.ceil(params.low)), hi + 1)
        return k, _normalized_pmf(cls.noise_log_cdf(params.cutoff - k, params.scale))

    @classmethod
    def _valid(cls, params):
        return bool(np.isfinite(params.cutoff) and np.isfinite(params.scale)
                    and params.scale > 0 and np.isfinite(params.low)
                    and params.low <= params.high)


class GaussianCensored(CensoredLattice):
    noise_law = DiscreteGaussian

    @classmethod
    def noise_log_cdf(cls, x, scale):
        # continuous-Gaussian approximation with continuity correction;
        # exact to ~1e-3 at the scales any release uses
        return scipy.stats.norm.logcdf((np.asarray(x, dtype=float) + 0.5) / scale)


class LaplaceCensored(CensoredLattice):
    noise_law = DiscreteLaplace

    @classmethod
    def noise_log_cdf(cls, x, scale):
        # exact two-sided geometric CDF with p = exp(-1/scale):
        # F(x) = p^(-x) / (1+p) for x < 0, and 1 - p^(x+1) / (1+p) above
        x = np.asarray(x, dtype=float)
        p = np.exp(-1.0 / scale)
        below = x / scale - np.log1p(p)
        # the branch is evaluated everywhere before `where` selects, so clamp
        # its argument into the region where it is defined
        above = np.log1p(-np.exp(-(np.maximum(x, 0.0) + 1.0) / scale)
                         / (1.0 + p))
        return np.where(x < 0, below, above)
