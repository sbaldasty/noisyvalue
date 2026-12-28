"""Factors: what is known about unknown true values.

A factor is a nonnegative function of one or more unknowns, given by name.
What is believed about the unknowns is all their factors multiplied together,
rescaled to total 1.  Nothing else is known, so nothing else needs saying:

- `Likelihood`: a noisy measurement of an unknown (`observe`)
- `Suppressed`: a noisy measurement that is only known to be small
- `Prior`: how common each value of an unknown is (`assume_prior`,
  `assume_alike`, and values drawn from a law, as in `NoisyFloat.gaussian`)
- `Conditional`: the same, but dependent on the value of another unknown
  (`assume_shared_size`)
- `Range`: an unknown lies in a range (`assume_between`)
- `Linear`: a signed sum of unknowns lies in a range (`assume_sum`,
  `assume_equal`, and `assume_between` of a sum)

- `Flat`: every value of an unknown is equally likely, on purpose
  (`assume_flat`)

Without a prior an unknown is treated as if it were `Flat`, except that some
computations then ask for a decision (`priors.py`).  A `Group` (`groups.py`) holds unknowns and
their factors, and `solvers.py` solves for them.  The first three involve a law
(`laws.py`), at parameters that are plain numbers.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .laws import DiscreteGaussian, Gaussian
from .operations import number

if TYPE_CHECKING:
    import numpy.typing as npt

    from .laws import Law, Params, Size
    from .operations import Real


class Factor:
    """Base class.  `names` are the unknowns that a factor is about."""

    name: str       # but a `Linear` has only `names`

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name,)

    def renamed(self, names: Mapping[str, str]) -> Factor:
        """This factor about other unknowns, given as a dict by old name."""
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__, name=names[self.name])
        return new

    def same(self, other: Factor) -> bool:
        """Whether two factors say the same."""
        return type(self) is type(other) and all(
            np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
            for a, b in zip(self._content(), other._content(), strict=True))

    def _content(self) -> Iterator[Any]:
        for value in self.__dict__.values():
            yield from value.as_dict().values() if hasattr(value, "as_dict") else (value,)


class LawFactor(Factor):
    """A factor of one unknown that is shaped by a law.

    Its methods give the distribution of the unknown if this were its only
    factor besides the range `[low, high]`.  `tabulate`, for laws of whole
    numbers, returns the first value and the probabilities from there on; it
    raises `ValueError` if none are possible.
    """

    law: type[Law]
    params: Any     # a `Params` record of the type that `law` names

    def tabulate(self, low: float, high: float) -> tuple[int, np.ndarray]:
        raise NotImplementedError

    def in_law(self, low: float, high: float) -> tuple[float, int, float, float]:
        """The unknown in terms of its law: `(shift, sign, low, high)`, such
        that it is `shift + sign * z` for a `z` drawn from the law restricted to
        that range."""
        raise NotImplementedError

    def sample(self, rng: np.random.Generator, size: Size, low: float, high: float) -> np.ndarray:
        shift, sign, low, high = self.in_law(low, high)
        return shift + sign * self.law.sample(self.params, rng, size=size, low=low, high=high)


class Prior(LawFactor):
    """The unknown is distributed as `law`."""

    def __init__(self, name: str, law: type[Law], params: Params) -> None:
        self.name = name
        self.law = law
        self.params = params

    def tabulate(self, low: float, high: float) -> tuple[int, np.ndarray]:
        support, weights = self.law.tabulate(self.params, low, high)
        return int(support[0]), weights

    def in_law(self, low: float, high: float) -> tuple[float, int, float, float]:
        return 0, 1, low, high

    def quantile(self, u: npt.ArrayLike, low: float, high: float) -> np.ndarray | float:
        return self.law.quantile(self.params, u, low, high)

    def moments(self, low: float, high: float) -> tuple[float, float]:
        return self.law.moments(self.params, low, high)

    @property
    def center(self) -> float:
        return self.params.loc

    def __repr__(self) -> str:
        return f"Prior({self.name} ~ {self.law.describe(self.params)})"


class Conditional(Factor):
    """How common each value of the unknown `name` is, given the unknown `given`.

    Both are whole numbers.  If `given` is `k`, from 0 up, then the unknown is
    `first + i` with probability `table[k, i]`.  Several unknowns with the same
    `given` tell something about it, and through it about each other.  So
    this is not a `Draw`, whose value is never observed.
    """

    def __init__(self, name: str, given: str, first: int, table: np.ndarray) -> None:
        self.name = name
        self.given = given
        self.first = int(first)
        self.table = table

    @property
    def names(self) -> tuple[str, ...]:
        return self.name, self.given

    @property
    def last(self) -> int:
        return self.first + self.table.shape[1] - 1

    def renamed(self, names: Mapping[str, str]) -> Conditional:
        return Conditional(names[self.name], names[self.given], self.first, self.table)

    def __repr__(self) -> str:
        return (f"Conditional({self.name} in [{self.first}, {self.last}] | "
                f"{self.given} in [0, {len(self.table) - 1}])")


class Flat(Factor):
    """The unknown has a flat prior by choice, rather than for lack of one.

    Being constant it changes no distribution.  It records the decision.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"Flat({self.name})"


class Likelihood(LawFactor):
    """The unknown was measured as `obs`, which is off by noise distributed as
    `law`: the likelihood of the true value `x` is that of noise `obs - x`."""

    def __init__(self, name: str, obs: Real, law: type[Law], params: Params) -> None:
        self.name = name
        self.obs = number(obs)
        self.law = law
        self.params = params

    def tabulate(self, low: float, high: float) -> tuple[int, np.ndarray]:
        support, weights = self.law.tabulate(self.params, self.obs - high, self.obs - low)
        # `obs` is whole if the law can be tabulated
        return self.obs - int(support[-1]), weights[::-1]  # type: ignore

    def in_law(self, low: float, high: float) -> tuple[float, int, float, float]:
        return self.obs, -1, self.obs - high, self.obs - low

    def quantile(self, u: npt.ArrayLike, low: float, high: float) -> np.ndarray | float:
        return self.obs - self.law.quantile(self.params, u, self.obs - high, self.obs - low)

    def moments(self, low: float, high: float) -> tuple[float, float]:
        mean, variance = self.law.moments(self.params, self.obs - high, self.obs - low)
        return self.obs - mean, variance

    @property
    def center(self) -> float:
        return self.obs - self.params.loc

    def combined(self, other: Likelihood | Suppressed) -> Likelihood | None:
        """Two measurements of one unknown as a single one, or None if that is
        not a measurement with noise of the same law.  It is for Gaussian
        noise, on the integers too."""
        if (type(other) is not Likelihood or other.law is not self.law
                or self.law not in (Gaussian, DiscreteGaussian)):
            return None
        a, b = 1 / self.params.scale ** 2, 1 / other.params.scale ** 2
        center = (a * self.center + b * other.center) / (a + b)
        return Likelihood(self.name, self.obs, self.law, self.law.Params(
            loc=self.obs - center, scale=1 / math.sqrt(a + b)))

    def __repr__(self) -> str:
        return f"Likelihood({self.obs} - {self.name} ~ {self.law.describe(self.params)})"


class Suppressed(LawFactor):
    """A noisy measurement of the unknown was at most `cutoff`, and withheld.

    That is how a release with a threshold leaves out a row.  Alone it is
    nearly flat below the cutoff and so needs a lower end from elsewhere to be
    a distribution.  `law` must have a `log_cdf`.
    """

    def __init__(self, name: str, cutoff: Real, law: type[Law], params: Params) -> None:
        self.name = name
        self.cutoff = number(cutoff)
        self.law = law
        self.params = params

    def tabulate(self, low: float, high: float) -> tuple[int, np.ndarray]:
        if not math.isfinite(low):
            raise ValueError("A suppressed value needs a lower bound")
        # Further above the cutoff, no noise the law gives is low enough
        reach = math.floor(self.cutoff - self.params.loc) + self.law.grid_width(self.params.scale)
        k = np.arange(math.ceil(low), math.floor(min(high, reach)) + 1)
        if len(k) == 0:
            raise ValueError(f"No suppressed value in [{low}, {high}]")
        log_weights = self.law.log_cdf(self.params, self.cutoff - k)
        if log_weights.max() == -math.inf:
            raise ValueError(f"No suppressed value in [{low}, {high}]")
        weights = np.exp(log_weights - log_weights.max())
        return int(k[0]), weights / weights.sum()

    def __repr__(self) -> str:
        return f"Suppressed({self.name} + {self.law.describe(self.params)} <= {self.cutoff})"


class Range(Factor):
    """`low <= x <= high` for the unknown `x`.  The ends are plain numbers,
    possibly infinite."""

    def __init__(self, name: str, low: Real, high: Real) -> None:
        self.name = name
        self.low = number(low)
        self.high = number(high)

    def __repr__(self) -> str:
        return f"Range({self.low} <= {self.name} <= {self.high})"


class Linear(Factor):
    """`low <= sum(sign * x) <= high`, over several unknowns.

    `terms` maps the name of each to a sign of 1 or -1.  `low` and `high` are
    plain numbers, possibly infinite, and equal for an exact sum.
    """

    def __init__(self, terms: Mapping[str, int], low: float, high: float) -> None:
        self.terms = dict(terms)
        self.low = low
        self.high = high

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.terms)

    def renamed(self, names: Mapping[str, str]) -> Linear:
        return Linear({names[name]: sign for name, sign in self.terms.items()}, self.low, self.high)

    def __repr__(self) -> str:
        terms = " ".join(f"{'+' if s > 0 else '-'} {x}" for x, s in self.terms.items())
        return f"Linear({self.low} <= {terms.lstrip('+ ')} <= {self.high})"


class Pmf(NamedTuple):
    """Probabilities of the consecutive integers in `values`."""
    values: np.ndarray
    weights: np.ndarray


def learn_prior(likelihoods: Iterable[tuple[int, npt.ArrayLike]], *, low: int = 0,
                high: int | None = None, bins: int = 25, iterations: int = 2000) -> Pmf:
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
