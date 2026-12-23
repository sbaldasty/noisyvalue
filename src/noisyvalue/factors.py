"""Factors: what is known about random sources, beyond their own laws.

A factor is a nonnegative function of one or more random sources (noise
nodes, given by name).  What is believed about the sources is their laws
multiplied by every factor, rescaled to total 1.  The law of a noise node is
the first factor of that source: for an observed value, `obs - noise`, it is
the likelihood of the observation.  The assumptions add the others:

- `Range`: a source lies in a range (`assume_between`)
- `Prior`: how common each value of a source is (`assume_prior`, `assume_alike`)
- `Linear`: a signed sum of sources lies in a range (`assume_sum`,
  `assume_equal`, and `assume_between` of a sum)

A flat prior is no factor at all.  Factors are written in terms of the noise,
since that is what the node graph draws; `assume.py` translates statements
about values, which are linear functions of the noise, into them.  A `Group`
(`groups.py`) holds the sources that factors tie together and solves them.
"""

from typing import NamedTuple

import numpy as np

from .operations import number


class Linear:
    """`low <= sum(sign * source) <= high`, over noise nodes by name.

    `terms` maps each name to a sign of 1 or -1.  `low` and `high` are plain
    numbers, possibly infinite, and equal for an exact sum.
    """

    def __init__(self, terms, low, high):
        self.terms = dict(terms)
        self.low = low
        self.high = high

    @property
    def names(self):
        return tuple(self.terms)

    def renamed(self, names):
        return Linear({names[name]: sign for name, sign in self.terms.items()}, self.low, self.high)

    def __repr__(self):
        terms = " ".join(f"{'+' if s > 0 else '-'} {x}" for x, s in self.terms.items())
        return f"Linear({self.low} <= {terms.lstrip('+ ')} <= {self.high})"


class Range:
    """`low <= source <= high`, for the noise node called `name`.  The ends are
    plain numbers, possibly infinite.

    A source with nothing but ranges is drawn from its own law, restricted to
    them.
    """

    def __init__(self, name, low, high):
        self.name = name
        self.low = number(low)
        self.high = number(high)

    @property
    def names(self):
        return (self.name,)

    def renamed(self, names):
        return Range(names[self.name], self.low, self.high)

    def weights(self, k):
        return ((k >= float(self.low)) & (k <= float(self.high))).astype(float)

    def __repr__(self):
        return f"Range({self.low} <= {self.name} <= {self.high})"


class Prior:
    """Weights of the consecutive integers from `start`, for one integer-valued
    noise node; values outside them are impossible."""

    def __init__(self, name, start, weights):
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 1 or len(weights) == 0 or np.any(weights < 0):
            raise ValueError("A prior needs nonnegative weights")
        self.name = name
        self.start = int(start)
        self.weights_table = weights

    @property
    def names(self):
        return (self.name,)

    def renamed(self, names):
        return Prior(names[self.name], self.start, self.weights_table)

    def weights(self, k):
        index = np.asarray(k) - self.start
        size = len(self.weights_table)
        inside = (index >= 0) & (index < size)
        return np.where(inside, self.weights_table[np.clip(index, 0, size - 1)], 0.0)

    def __repr__(self):
        end = self.start + len(self.weights_table) - 1
        return f"Prior({self.name} in {self.start}..{end})"


class Pmf(NamedTuple):
    """Probabilities of the consecutive integers in `values`."""
    values: np.ndarray
    weights: np.ndarray


def learn_prior(likelihoods, *, low=0, high=None, bins=25, iterations=2000):
    """One distribution that the true values behind `likelihoods` are drawn
    from, as a `Pmf`.

    Each likelihood is a pair `(start, weights)`: how probable that value's
    measurement is for each true value from `start`.  The result makes the
    measurements most probable together (empirical Bayes, by EM).  It is
    piecewise uniform, in about `bins` pieces that are narrow near `low` and
    wider further out, up to `high` (default: as far as any likelihood
    reaches).  It is a point estimate, whose own uncertainty is not carried
    forward.
    """
    likelihoods = [(int(a), np.asarray(w, dtype=float)) for a, w in likelihoods]
    if not likelihoods:
        raise ValueError("Requires at least one value")
    if high is None:
        high = max(a + len(w) - 1 for a, w in likelihoods)
    if high < low:
        raise ValueError(f"No values in [{low}, {high}]")
    edges = low + np.unique(np.round(np.r_[0, 1, np.geomspace(2, high - low + 1, bins)]))
    edges = edges.astype(np.int64)
    sizes = np.diff(edges)

    # Each value's average likelihood within each piece
    table = np.empty((len(likelihoods), len(sizes)))
    for row, (a, weights) in zip(table, likelihoods):
        cumulative = np.r_[0.0, np.cumsum(weights)]
        position = np.clip(edges - a, 0, len(weights))
        row[:] = (cumulative[position[1:]] - cumulative[position[:-1]]) / sizes
    table = table[table.max(axis=1) > 0]
    if len(table) == 0:
        raise ValueError(f"No value can lie in [{low}, {high}]")
    table /= table.max(axis=1, keepdims=True)

    mass = np.full(len(sizes), 1 / len(sizes))
    for _ in range(iterations):
        responsibility = table * mass
        responsibility /= responsibility.sum(axis=1, keepdims=True)
        updated = responsibility.mean(axis=0)
        done = np.abs(updated - mass).max() < 1e-10
        mass = updated
        if done:
            break
    values = np.arange(edges[0], edges[-1])
    piece = np.searchsorted(edges, values, side="right") - 1
    return Pmf(values, mass[piece] / sizes[piece])
