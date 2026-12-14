"""Probability laws for noise nodes.

A law is a distribution family together with its parameter values, as a
frozen dataclass whose fields are the parameters: `Gaussian(loc=0, scale=1,
low=-oo, high=oo)`.  Laws know nothing about the node graph.  The same class
holds different kinds of values depending on where it is used:

- inside a `NoiseNode`, SymPy expressions (possibly over other nodes' symbols);
- for sampling, floats or NumPy arrays that broadcast against each other;
- for `quantile`, anything `float()` accepts.

Numeric methods (`sample`, `quantile`) only work once every field is numeric;
SymPy numbers such as `sp.Float(2)` or `-sp.oo` count as numeric.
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
class Law:
    """Base class for laws; concrete laws are frozen dataclasses whose
    fields are their parameters.  `eq=False` because fields may hold arrays,
    for which dataclass equality is meaningless."""

    @property
    def params(self):
        """The parameters as a dict, in field order."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def replace(self, **params):
        """A copy with some parameters replaced."""
        return dataclasses.replace(self, **params)

    def as_floats(self):
        """A copy with every parameter converted by `float()` (`±oo` becomes
        `±inf`)."""
        return self.replace(**{k: float(v) for k, v in self.params.items()})

    def sample(self, rng, size=None):
        """Draw one value per element of the broadcast parameters.

        With `size`, the parameters are first broadcast to that shape, so
        constant parameters give `size` independent draws.  The result is a
        float array (0-d for scalar parameters), NaN wherever a parameter
        combination is invalid.
        """
        law = self
        if size is not None:
            law = self.replace(**{
                k: np.broadcast_to(np.asarray(v, dtype=float), size)
                for k, v in self.params.items()})
        return law._sample(rng)

    def _sample(self, rng):
        raise NotImplementedError

    def sympy_rv(self):
        """This law as a SymPy random variable, for laws without `quantile`."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class Gaussian(Law):
    """A Gaussian, truncated to `[low, high]`; pass `-oo`/`oo` for an
    unbounded side.  The bounds have no defaults: truncation is always an
    explicit choice here, and convenience defaults belong to the `core.py`
    API layer."""

    loc: Param
    scale: Param
    low: Param
    high: Param

    def sympy_rv(self):
        return Normal("x", self.loc, self.scale)

    def _sample(self, rng):
        loc, scale, low, high = _float_arrays(self.loc, self.scale, self.low, self.high)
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

    def quantile(self, u):
        law = self.as_floats()
        a = -np.inf if law.low == -np.inf else (law.low - law.loc) / law.scale
        b = np.inf if law.high == np.inf else (law.high - law.loc) / law.scale
        return scipy.stats.truncnorm.ppf(u, a, b, loc=law.loc, scale=law.scale)


@dataclass(frozen=True, eq=False)
class Laplace(Law):
    """A Laplace, truncated to `[low, high]` -- see `Gaussian` for the
    truncation convention.  Truncated sampling and quantiles go through the
    inverse CDF (scipy has no two-sided truncated Laplace); the CDF and its
    inverse are the closed forms below."""

    loc: Param
    scale: Param
    low: Param
    high: Param

    def sympy_rv(self):
        return SympyLaplace("x", self.loc, self.scale)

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

    def _sample(self, rng):
        loc, scale, low, high = _float_arrays(self.loc, self.scale, self.low, self.high)
        valid = np.isfinite(loc) & (scale > 0) & (low <= high)
        safe_loc = np.where(valid, loc, 0.0)
        safe_scale = np.where(valid, scale, 1.0)
        safe_low = np.where(np.isneginf(low), 0.0, low)
        safe_high = np.where(np.isposinf(high), 0.0, high)
        lo_cdf = np.where(np.isneginf(low), 0.0, self._cdf(safe_low, safe_loc, safe_scale))
        hi_cdf = np.where(np.isposinf(high), 1.0, self._cdf(safe_high, safe_loc, safe_scale))
        u = rng.uniform(lo_cdf, hi_cdf)
        result = self._ppf(u, safe_loc, safe_scale)
        return np.where(valid, result, np.nan)

    def quantile(self, u):
        law = self.as_floats()
        lo_cdf = 0.0 if law.low == -np.inf else float(self._cdf(law.low, law.loc, law.scale))
        hi_cdf = 1.0 if law.high == np.inf else float(self._cdf(law.high, law.loc, law.scale))
        u = np.asarray(u, dtype=float)
        v = lo_cdf + u * (hi_cdf - lo_cdf)
        return self._ppf(v, law.loc, law.scale)


@dataclass(frozen=True, eq=False)
class Binomial(Law):
    trials: Param
    prob: Param

    def sympy_rv(self):
        return rv("x", BinomialDistribution, self.trials, self.prob, check=False)

    def _sample(self, rng):
        n, p = _float_arrays(self.trials, self.prob)
        valid = np.isfinite(n) & (n >= 0) & np.isfinite(p) & (p >= 0) & (p <= 1)
        result = np.asarray(rng.binomial(
            np.where(valid, n, 0).astype(int),
            np.where(valid, p, 0.5)), dtype=float)
        return np.where(valid, result, np.nan)


@dataclass(frozen=True, eq=False)
class TabulatedLattice(Law):
    """A law on the integer lattice given by a finite pmf table per
    parameter combination.  Subclasses supply `_valid()` and
    `_pmf() -> (support, probabilities)`, both reading float parameters;
    sampling and quantiles read that one table, so they are exact for the
    law as tabulated."""

    def _valid(self):
        raise NotImplementedError

    def _pmf(self):
        raise NotImplementedError

    def _sample(self, rng):
        """Each distinct parameter combination is tabulated once and all its
        draws are taken in one `rng.choice`; combinations failing `_valid()`
        yield NaN.  So the cost scales with the number of distinct
        combinations, not the number of draws: one for independent noise,
        few for a lattice location fed by an integer-valued parent."""
        names = list(self.params)
        arrays = _float_arrays(*self.params.values())
        shape = arrays[0].shape
        rows = np.stack([a.reshape(-1) for a in arrays], axis=1)
        result = np.full(rows.shape[0], np.nan)
        if rows.shape[0] == 0:
            return result.reshape(shape)

        def draw(combo, idx, size):
            law = self.replace(**{n: float(x) for n, x in zip(names, combo)})
            if law._valid():
                k, p = law._pmf()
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

    def quantile(self, u):
        law = self.as_floats()
        if not law._valid():
            raise ValueError(f"cannot take quantiles of {law!r}")
        k, pmf = law._pmf()
        cdf = np.cumsum(pmf)
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        idx = np.minimum(np.searchsorted(cdf, u), len(k) - 1)
        values = k[idx].astype(float)
        return values if values.ndim else float(values)


@dataclass(frozen=True, eq=False)
class LocationScaleLattice(TabulatedLattice):
    """Noise discretized onto the integer lattice, truncated to `[low,
    high]` -- see `Gaussian` for the truncation convention.  Subclasses
    supply the grid width and log density."""

    loc: Param
    scale: Param
    low: Param
    high: Param

    @classmethod
    def grid_width(cls, scale):
        raise NotImplementedError

    @classmethod
    def log_density(cls, k, loc, scale):
        raise NotImplementedError

    def _valid(self):
        return bool(np.isfinite(self.loc) and np.isfinite(self.scale)
                    and self.scale > 0 and self.low <= self.high)

    def _pmf(self):
        loc, scale, low, high = self.loc, self.scale, self.low, self.high
        width = self.grid_width(scale)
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
        return k, _normalized_pmf(self.log_density(k, loc, scale))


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


@dataclass(frozen=True, eq=False)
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
    CDF shapes the shoulder (`noise_law`, a class attribute, not a field).
    """

    cutoff: Param
    scale: Param
    low: Param
    high: Param

    noise_law = None

    @classmethod
    def noise_log_cdf(cls, x, scale):
        """log P(noise <= x), vectorized over x."""
        raise NotImplementedError

    def _pmf(self):
        # beyond the noise law's own grid width the shoulder carries no
        # sampled mass, so the support can stop there
        hi = int(np.floor(self.cutoff)) + self.noise_law.grid_width(self.scale)
        if np.isfinite(self.high):
            hi = min(hi, int(np.floor(self.high)))
        k = np.arange(int(np.ceil(self.low)), hi + 1)
        return k, _normalized_pmf(self.noise_log_cdf(self.cutoff - k, self.scale))

    def _valid(self):
        return bool(np.isfinite(self.cutoff) and np.isfinite(self.scale)
                    and self.scale > 0 and np.isfinite(self.low)
                    and self.low <= self.high)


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
