"""Tables of probabilities, and the arithmetic of combining them.

These are the messages that `solvers.TreeSolver` passes along sums.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .factors import Prior

if TYPE_CHECKING:
    from .factors import LawFactor, Linear
    from .groups import Group


class Contradiction(ValueError):
    """The factors of a group leave no possible value, or none whose
    probability is large enough to compute.  `factor` is the `Linear` at
    which that showed, if any."""

    factor: Linear | None = None


class Table:
    """A distribution over one unknown, or over a partial sum of unknowns:
    probabilities of the consecutive integers from `start`.

    They are rescaled to total 1.  `log_mass` is the logarithm of what the total was
    before, all operations included: how probable everything that went into
    this table is.  It is only for comparing tables made in the same way."""

    # Smaller probabilities are dropped.  The product of two kept ones is still
    # an ordinary number; below about 1e-308 arithmetic is many times slower.
    TINY = 1e-150

    # Most table entries `draw_part` works on at once
    CHUNK = 4_000_000

    def __init__(self, start: int, weights: np.ndarray, log_mass: float = 0.0) -> None:
        total = weights.sum()
        nonzero = np.flatnonzero(weights > self.TINY * total)
        if nonzero.size == 0 or not np.isfinite(total):
            raise Contradiction
        self.log_mass = log_mass + float(np.log(total))
        first, last = nonzero[0], nonzero[-1]
        self.start = int(start) + int(first)
        self.weights = weights[first:last + 1] / total
        # Accumulated from both ends, so neither tail is lost to rounding.
        self._below = np.concatenate([[0.0], np.cumsum(self.weights)])
        self._above = np.concatenate([np.cumsum(self.weights[::-1])[::-1], [0.0]])

    def times(self, other: Table) -> Table:
        """The product of two beliefs about one unknown."""
        start = max(self.start, other.start)
        end = min(self.start + len(self.weights), other.start + len(other.weights))
        if start >= end:
            raise Contradiction
        return Table(start, self.weights[start - self.start:end - self.start]
                     * other.weights[start - other.start:end - other.start],
                     self.log_mass + other.log_mass)

    def negated(self) -> Table:
        return Table(-(self.start + len(self.weights) - 1), self.weights[::-1], self.log_mass)

    def plus(self, other: Table) -> Table:
        """The sum of two independent quantities."""
        return Table(self.start + other.start, np.convolve(self.weights, other.weights),
                     self.log_mass + other.log_mass)

    def given_sum(self, sign: int, other: Table, low: float, high: float) -> Table:
        """This quantity `x`, given `low <= sign * x + other <= high`."""
        x = self.start + np.arange(len(self.weights))
        first, end = other._range(low - sign * x, high - sign * x)
        if low == high:
            padded = np.append(other.weights, 0.0)
            mass = np.where(end > first, padded[first], 0.0)
        else:
            mass = np.where(
                other._below[first] > 0.5,
                other._above[first] - other._above[end],
                other._below[end] - other._below[first])
        return Table(self.start, self.weights * np.maximum(mass, 0.0),
                     self.log_mass + other.log_mass)

    def tilted(self, slope: float) -> Table:
        """This distribution reweighted by `exp(slope * value)`."""
        exponents = slope * np.arange(len(self.weights))
        # Zero weights stay zero whatever their exponent
        highest = exponents[self.weights > 0].max()
        exponents -= highest
        with np.errstate(over="ignore", invalid="ignore"):
            weights = np.where(self.weights > 0, self.weights * np.exp(exponents), 0.0)
        return Table(self.start, weights, self.log_mass + highest + slope * self.start)

    @property
    def moments(self) -> tuple[float, float]:
        """The mean and variance."""
        offset = np.arange(len(self.weights))
        mean = self.weights @ offset
        return self.start + mean, self.weights @ (offset - mean) ** 2

    def draw(self, u: np.ndarray) -> np.ndarray:
        """Values at the quantiles `u`; uniform `u` gives random draws."""
        return self.draw_between(-np.inf, np.inf, u)

    def draw_between(self, low: float | np.ndarray, high: float | np.ndarray,
                     u: np.ndarray) -> np.ndarray:
        """As `draw`, restricted to `[low, high]`, which may vary per draw."""
        first, end = self._range(low, high)
        from_below = self._below[first] + u * (self._below[end] - self._below[first])
        from_above = self._above[first] - u * (self._above[first] - self._above[end])
        index = np.where(
            self._below[first] > 0.5,
            np.searchsorted(-self._above, -from_above, side="right") - 1,
            np.searchsorted(self._below, from_below, side="right") - 1)
        return self.start + np.clip(index, first, end - 1)

    def draw_part(self, rest: Table, total: np.ndarray, u: np.ndarray) -> np.ndarray:
        """As `draw`, given that this plus the independent `rest` is `total`."""
        # One row of conditional probabilities per distinct total
        totals, row = np.unique(np.asarray(total).astype(int), return_inverse=True)
        order = np.argsort(row, kind="stable")
        chunk = max(1, self.CHUNK // len(self.weights))
        ends = np.searchsorted(row[order], np.arange(0, len(totals) + chunk, chunk))
        result = np.empty(len(row), dtype=int)
        for i, (first, end) in enumerate(zip(ends[:-1], ends[1:])):
            draws = order[first:end]
            result[draws] = self._draw_rows(
                rest, totals[i * chunk:(i + 1) * chunk], row[draws] - i * chunk, u[draws])
        return result

    def _draw_rows(self, rest: Table, totals: np.ndarray, row: np.ndarray,
                   u: np.ndarray) -> np.ndarray:
        other = totals[:, None] - self.start - np.arange(len(self.weights)) - rest.start
        inside = (other >= 0) & (other < len(rest.weights))
        joint = self.weights * np.where(
            inside, rest.weights[np.clip(other, 0, len(rest.weights) - 1)], 0.0)
        # Scaled first, as products of two small weights may be tiny
        joint /= joint.max(axis=1, keepdims=True)
        cdf = np.cumsum(joint, axis=1)
        cdf /= cdf[:, -1:]
        last = len(self.weights) - 1 - np.argmax(joint[:, ::-1] > 0, axis=1)
        # Offsetting each row by its number makes one sorted array of them all
        flat = (cdf + np.arange(len(totals))[:, None]).ravel()
        index = np.searchsorted(flat, row + u, side="right") - row * len(self.weights)
        return self.start + np.clip(index, 0, last[row])

    def _range(self, low: float | np.ndarray,
               high: float | np.ndarray) -> tuple[Any, Any]:
        """Positions `[first, end)` of the integers in `[low, high]`, as arrays or,
        for a single range, as numbers."""
        size = len(self.weights)
        first = np.clip(np.ceil(np.asarray(low, dtype=float)) - self.start, 0, size)
        end = np.clip(np.floor(np.asarray(high, dtype=float)) - self.start + 1, 0, size)
        return first.astype(int), np.maximum(first, end).astype(int)


def has_table(factor: LawFactor) -> bool:
    """Whether a `LawFactor` can be written as a `Table`."""
    return hasattr(factor.law, "tabulate")


def belief(group: Group, name: str, low: float = -np.inf, high: float = np.inf) -> Table | None:
    """What a member's own factors say about it, as a `Table`, or None if it has
    none with a law.  `low` and `high` limit it further.

    Its range is passed to the laws rather than used to cut their tables, since
    a table spans only so far from the law's centre.
    """
    factors = group.laws(name)
    least, most = map(float, group.range(name))
    low, high = max(low, least), min(high, most)
    for factor in factors:
        if isinstance(factor, Prior):
            least, most = factor.law.support(factor.params)
            low, high = max(low, least), min(high, most)
    product = None
    for factor in factors:
        try:
            table = Table(*factor.tabulate(low, high))
        except Contradiction:
            raise
        except ValueError as error:
            raise Contradiction from error
        product = table if product is None else product.times(table)
    return product
