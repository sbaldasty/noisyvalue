"""Interpreting additive-noise releases as `NoisyValue`s, independent of
whichever DP library performed the release.

`observe_release` turns one released number plus its mechanism's public
metadata (family, scale, discreteness) into a `NoisyValue` whose posterior
combines that measurement with a flat prior.
`SharedLatentRegistry` gives statistics stable identities across releases so
repeated measurements of one statistic combine.  Backends --
`noisyvalue.opendp`, `noisyvalue.dduo` -- perform the release and call into
this module; nothing here depends on any DP library.
"""

import math

from .assume import assume_sums, learn
from .core import NoisyFloat, NoisyInt
from .factors import Likelihood
from .groups import Group, observed
from .laws import DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace
from .priors import require_priors
from .solvers import solve


_LAWS = {
    ("gaussian", True): DiscreteGaussian,
    ("gaussian", False): Gaussian,
    ("laplace", True): DiscreteLaplace,
    ("laplace", False): Laplace,
}


# A support bound this far outside the posterior's centre lies beyond the
# noise's sampled/informative range entirely, so it is dropped as provably
# inert (same reasoning as `dataset.solve.LatticeFamily._drop_inert`).
_INERT_FLOOR = 60.0
_INERT_SCALES = {"gaussian": 8.0, "laplace": 32.0}


def _measured(mechanism, discrete, obs, scale, low=None, high=None):
    """The unknown behind one released number.

    `low`/`high` are prior knowledge that the true value cannot fall outside
    them (e.g. zero as a lower bound for counts, or a released statistic's own
    declared sensitivity bounds).
    """
    to_number = int if discrete else float
    obs, scale = to_number(obs), float(scale)
    slack = max(_INERT_FLOOR, _INERT_SCALES[mechanism] * scale)
    if low is None or low < obs - slack:
        low = -math.inf
    if high is None or high > obs + slack:
        high = math.inf
    return observed(
        (obs, _LAWS[(mechanism, discrete)], dict(loc=0, scale=scale)),
        low=to_number(low) if math.isfinite(low) else low,
        high=to_number(high) if math.isfinite(high) else high)


def _issue(obs, node, discrete):
    cls = NoisyInt if discrete else NoisyFloat
    return cls(obs, node)


def observe_release(obs, *, mechanism, scale, discrete=None, low=None, high=None):
    """Interpret one already-released number as a `NoisyValue`.

    `mechanism` is `"gaussian"` or `"laplace"`; `discrete` selects the
    integer-lattice law and defaults to whether `obs` is an integer;
    `low`/`high` are prior knowledge that the true value cannot fall outside
    them, e.g. zero as a lower bound for counts, or declared sensitivity
    bounds on a released statistic.  The value is unshared -- use a
    `SharedLatentRegistry` to give repeated measurements of one statistic a
    common identity.
    """
    if mechanism not in ("gaussian", "laplace"):
        raise ValueError(f"Unknown mechanism: {mechanism!r}")
    if discrete is None:
        discrete = isinstance(obs, int)
    node = _measured(mechanism, discrete, obs, scale, low=low, high=high)
    return _issue(obs, node, discrete)


class SharedLatentRegistry:
    """Stable identities for released statistics, so repeated measurements
    of one statistic share a posterior.

    Each key stands for one unknown true value.  Every value issued for it is
    that unknown, so all of them are equal in every draw, and whatever is
    learned about the key later tightens every previously issued value in place:
    a registry's values are live views of what is known about each statistic,
    not snapshots of the release that produced them.

    Measurements combine if one of the solvers (`solvers.py`) can do so: any
    number of them for whole-number statistics, whatever the mechanisms, and
    Gaussian ones for others.  Anything else is refused and changes nothing.
    """

    def __init__(self):
        self._nodes = {}
        self._discrete = {}
        self._folded = set()    # (total, set of parts) for `add_sum_estimate`
        self._assumed = set()   # the same for `assume_sums`

    def observe(self, key, obs, *, mechanism, scale, discrete=None, low=None, high=None):
        """Record a release of the statistic `key` and return its value.

        `low`/`high` bound the support (see `observe_release`); they are
        fixed by the key's first observation and ignored afterwards.
        """
        if mechanism not in ("gaussian", "laplace"):
            raise ValueError(f"Unknown mechanism: {mechanism!r}")
        if discrete is None:
            discrete = isinstance(obs, int)
        if key not in self._nodes:
            self._nodes[key] = _measured(mechanism, discrete, obs, scale, low=low, high=high)
            self._discrete[key] = discrete
        elif self._discrete[key] != discrete:
            kinds = {True: "whole number", False: "real number"}
            raise ValueError(
                f"Key {key!r} was first observed as a {kinds[not discrete]}, so a "
                f"{kinds[discrete]} cannot be a measurement of the same statistic")
        else:
            self._learn(key, mechanism, obs, 0, scale)
        return _issue(obs, self._nodes[key], discrete)

    def add_estimate(self, key, center, variance):
        """Add an independent unbiased estimate of `key`, with Gaussian error.

        The estimate must be independent of every measurement already made of
        the key.  It enters as numbers, so if it was computed from other noisy
        values, their correlation with this key is not represented.  For a sum
        of other statistics, see `add_sum_estimate` and `assume_sums`.
        """
        if variance <= 0:
            raise ValueError(f"Estimate variance must be positive: {variance}")
        self._require(key)
        # On the integers the observed number must be one, and `loc` has the rest
        obs = round(center) if self._discrete[key] else center
        self._learn(key, "gaussian", obs, obs - center, math.sqrt(variance))

    def add_sum_estimate(self, total, parts):
        """Add the sum of the measurements of some statistics as an estimate of
        their `total`, all given by key.

        Only the total learns from it: the parts stay as they are, and do not
        add up to it in every draw.  In return, it disregards the parts' `low`
        and `high`, so it stays unbiased for many small counts, where
        `assume_sums` does not.  The sum's error is taken to be Gaussian.
        """
        parts = list(parts)
        self._refuse_known(total, parts, self._folded | self._assumed)
        nodes = [self._require(key) for key in parts]
        moments = [solve(Group([node], node.group.measurements[node.name])).moments
                   for node in nodes]
        self.add_estimate(total, *map(sum, zip(*moments)))
        self._folded.add((total, frozenset(parts)))

    def assume_sums(self, parts):
        """Assume that statistics are sums of others, given as a dict from the
        key of each total to the keys of its parts.

        This is `noisyvalue.assume_sums`, with its requirements: the parts
        inform the total and the other way around, and they add up in every
        draw.  Either all sums are assumed or none, and repeating it is
        harmless.

        Take care with many small counts known to be at least 0.  Their flat
        priors would make their sum lean high, and with it the total, by far
        more than its interval admits, so computing them asks for a prior
        first (`noisyvalue.assume_alike`).  `add_sum_estimate` avoids that.
        """
        parts = {total: list(keys) for total, keys in parts.items()}
        for total, keys in parts.items():
            self._refuse_known(total, keys, self._folded)

        def value(key):
            return _issue(0, self._require(key), self._discrete[key])

        assume_sums({total: value(total) for total in parts},
                    {total: list(map(value, keys)) for total, keys in parts.items()})

        self._assumed.update((total, frozenset(keys)) for total, keys in parts.items())

    @staticmethod
    def _refuse_known(total, parts, known):
        if (total, frozenset(parts)) in known:
            raise ValueError(
                f"The sum of {parts} already informs {total!r}; adding the same "
                "evidence another time would double-count it")

    def posterior(self, key, *, approximate=False):
        """(mean, variance) of the statistic's current posterior.
        `approximate` is as in `noisyvalue.sample_noisy_values`."""
        node = self._require(key)
        require_priors([node], [node.group])
        return solve(node.group, [node.name], approximate).moments

    def current(self, key, *, approximate=False):
        """A fresh value viewing `key`'s current posterior.

        Its observation is the posterior mean (rounded for discrete
        statistics), which is generally *not* any single released number.
        """
        mean, _ = self.posterior(key, approximate=approximate)
        discrete = self._discrete[key]
        return _issue(round(mean) if discrete else mean, self._nodes[key], discrete)

    def _require(self, key):
        if key not in self._nodes:
            raise KeyError(f"No statistic observed under key {key!r}")
        return self._nodes[key]

    def _learn(self, key, mechanism, obs, loc, scale):
        discrete = self._discrete[key]
        obs = int(obs) if discrete else float(obs)
        law = _LAWS[(mechanism, discrete)]
        params = law.Params(loc=loc, scale=float(scale))
        learn(self._nodes[key], lambda name: Likelihood(name, obs, law, params))
