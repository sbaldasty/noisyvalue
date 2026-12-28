"""Learning what areas have in common, from their own noisy measurements.

A city block is of some size compared with those around it, and people of one kind are
as common in it as in those around it, more or less.  How different the sizes of blocks
are, and what "more or less" means, is the same question for every block, and
thousands of blocks answer it well even though each is measured poorly.  The answer is an
`AreaPrior`.  `learn_area_prior` finds it and gives it to the areas.

What is expected of a count is its average over the areas around, times the size of its own
area.  Those averages are taken from the measurements too, of the larger area that
contains them.

This is empirical Bayes: the prior is the one that makes the measurements most probable,
by expectation maximization, together with the expectation propagation that solves for the
areas (`propagation.py`).  It is a point estimate, whose own uncertainty is not carried
forward, and the measurements it comes from are used again when it is combined with them.
"""

import math
import threading

import numpy as np

from .blocks import Block, SharedSize
from .nested import KNOWN

# The more values, the larger the tables.  Priors hardly matter for such large counts
MAX_COUNT = 50_000


class AreaPrior:
    """How counts in areas are distributed around what is expected of them.

    `sizes` are possible sizes of an area compared with the average of those around it,
    each twice the one before, and `weights` says how common they are.  `rates` are
    expected counts, each twice the one before too, and row `k` of `counts` has the
    probabilities of a count of which `rates[k]` is expected, in total for each piece of
    whole numbers from `edges[i]` up to but not including `edges[i + 1]`.  Within a piece
    all are equally probable.
    """

    sizes = 2.0 ** np.arange(-5, 6)
    TAIL = 1e-6
    LOWEST = -11        # the logarithm of the lowest rate, to base 2

    def __init__(self, weights, edges, counts):
        self.weights = np.array(weights, dtype=float)
        self.edges = np.array(edges, dtype=np.int64)
        self.counts = np.array(counts, dtype=float)
        if (self.weights.shape != self.sizes.shape
                or self.counts.shape[1:] != (len(self.edges) - 1,)):
            raise ValueError("An area prior needs a weight for each size, and a column of "
                             "counts for each piece")
        self.rates = 2.0 ** (self.LOWEST + np.arange(len(self.counts)))

    @classmethod
    def guess(cls, high):
        """Where to start, for counts of up to `high`."""
        width, edges = 12, list(range(13))
        while edges[-1] <= high:
            width *= 1.25
            edges.append(max(edges[-1] + 1, round(width)))
        rates = 2.0 ** np.arange(cls.LOWEST, max(math.ceil(math.log2(high + 1)), 0) + 1)
        middle = (np.array(edges[:-1]) + np.array(edges[1:]) - 1) / 2
        some = np.minimum(rates, 0.9) * np.minimum(1, 0.4 + rates / 9)      # more than none
        counts = np.exp(-middle / np.maximum(rates / some, 0.5)[:, None]) * np.diff(edges)
        counts[:, 0] = 0
        counts *= (some / counts.sum(1))[:, None]
        counts[:, 0] = 1 - some
        # Nothing is impossible, only very rare
        tail = np.diff(edges) / (1 + middle) ** 2
        counts = (1 - cls.TAIL) * counts + cls.TAIL * tail / tail.sum()
        weights = np.exp(-0.5 * (np.log2(cls.sizes) / 1.5) ** 2)
        return cls(weights / weights.sum(), edges, counts)

    def __repr__(self):
        sizes = ", ".join(f"{s:g}: {w:.0%}" for s, w in zip(self.sizes, self.weights) if w > 0.005)
        return f"<AreaPrior for counts below {self.edges[-1]:,}; sizes {sizes}>"

    # A count is of kind `k` if `rates[k - middle]` is expected at size 1.  There are
    # some more at both ends, for which that is only so at other sizes

    @property
    def _middle(self):
        return len(self.sizes) // 2

    def _rows(self):
        """For each kind and size, the row of `counts`."""
        kinds = np.arange(len(self.counts) + 2 * self._middle)
        rows = kinds[:, None] + np.arange(len(self.sizes)) - 2 * self._middle
        return np.clip(rows, 0, len(self.counts) - 1)

    def kinds(self, expected, before=None):
        """The kind of each count, from what is `expected` of it at size 1.  A kind from
        `before` is kept unless another fits clearly better, so that it settles."""
        exact = (np.log2(np.maximum(expected, 2.0 ** (self.LOWEST - self._middle)))
                 - self.LOWEST + self._middle)
        exact = np.clip(exact, 0, len(self.counts) + 2 * self._middle - 1)
        kinds = np.rint(exact).astype(np.int64)
        return kinds if before is None else np.where(abs(exact - before) < 0.75, before, kinds)

    def shared_size(self):
        """The same as a table for each kind, the form that `blocks.Block` takes."""
        widths = np.diff(self.edges)
        each = np.repeat(self.counts / widths, widths, axis=1)
        return SharedSize(self.weights, 0, each[self._rows()].transpose(0, 2, 1))


class Learner:
    """Collects, while areas are being fitted, what a better prior would be.

    `prior` is the current one and `shared` its tables, both changed in place by `update`.
    Unless `learn`, only the kinds of counts are found.
    """

    # The largest change of a probability that does not matter, times the root of how many
    # counts it is learned from.  Even if those were known, it would be off by up to 0.5.
    # Going on for longer fits noise: in simulations, errors slowly went up again
    TOLERANCE = 0.6

    def __init__(self, prior, learn=True):
        self.prior, self.learn = prior, learn
        self.shared = prior.shared_size()
        self._start = prior.counts.copy()
        self._rows = prior._rows()
        self._lock = threading.Lock()
        self.pieces = np.repeat(np.arange(len(prior.edges) - 1), np.diff(prior.edges))
        self._clear()

    def _clear(self):
        self._counts = np.zeros_like(self._start)
        self._weights = np.zeros_like(self.prior.weights)

    def gather(self, sizes, weights, found):
        """Take note of one area.  `weights` are the probabilities of its `sizes`, and
        `found` has, for some of its counts, their kinds, values, and probabilities by
        count, value and size, with a sum of 1 over the values."""
        counts = np.zeros(self._counts.size)
        for kinds, values, probable in found:
            at = (self._rows[kinds[:, None], sizes][:, None] * self._counts.shape[1]
                  + self.pieces[values][:, :, None])
            counts += np.bincount(at.ravel(), (probable * weights).ravel(), len(counts))
        with self._lock:
            self._counts += counts.reshape(self._counts.shape)
            self._weights[sizes] += weights

    def update(self):
        """Learn from everything gathered.  Returns whether the prior hardly changed."""
        if not self.learn:
            return True
        prior, seen = self.prior, self._counts.sum(1, keepdims=True)
        areas = self._weights.sum()
        # As if one more count had been seen for each rate, as was guessed at the start.
        # That decides for rates that no count has
        counts = (self._counts + self._start) / (seen + 1)
        weights = (self._weights + 1 / len(self._weights)) / (areas + 1)
        change = max(np.max(abs(counts - prior.counts) * np.sqrt(seen + 1)),
                     np.max(abs(weights - prior.weights)) * math.sqrt(areas))
        prior.counts[:], prior.weights[:] = counts, weights
        new = prior.shared_size()
        self.shared.weights[:], self.shared.tables[:] = new.weights, new.tables
        self._clear()
        self.change = float(change)
        return change < self.TOLERANCE


def learn_area_prior(groups, prior=None):
    """Give the links of the smallest areas in some `nested.Nested` groups a prior, and
    return it.

    It is learned from all of them together, unless a `prior` is given.  The groups must be
    new: no values may have been made from them yet.
    """
    from .solvers import fit_areas      # which needs this module's results

    units = [unit for group in groups for unit in group.smallest]
    blocks = [unit.group for unit in units]
    if not blocks:
        raise ValueError("There are no areas within others to learn a prior from")
    if not all(isinstance(block, Block) for block in blocks):
        raise NotImplementedError(
            "a prior of areas needs at least two measurements of each that overlap")
    if any(block.dependent or block.nodes for block in blocks):
        raise ValueError("A prior can only be given to areas that have none and are not in use")

    learn = prior is None
    if learn:
        high = 20 + _highest(units, 8)
        if high > MAX_COUNT:
            raise NotImplementedError(
                f"counts of up to {high:,.0f} are too large to learn a prior for (at most "
                f"{MAX_COUNT:,})")
        prior = AreaPrior.guess(high)
    elif _highest(units, 3) >= prior.edges[-1]:
        # It says that larger counts are impossible
        raise ValueError(
            f"This prior is for counts below {prior.edges[-1]:,}, but some here may be as large "
            f"as {_highest(units, 3):,.0f}. Learn one from areas that have such counts too")
    learner = Learner(prior, learn)
    for block, unit in zip(blocks, units):
        kinds = np.full(block.layout.size, -1)
        kinds[[p for p in unit.positions if p != KNOWN]] = 0    # found below
        block.give_prior(learner.shared, kinds)
    fit_areas(groups, learner)
    return prior


def _highest(units, deviations):
    """How large a count with a prior may be, by its own measurements."""
    return max(float(np.max((block.layout.centers(block.obs) + deviations * np.sqrt(
        block.layout.variance))[[p for p in unit.positions if p != KNOWN]]))
        for unit in units for block in [unit.group])
