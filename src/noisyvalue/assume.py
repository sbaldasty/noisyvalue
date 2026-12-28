"""Learning more about noisy values that already exist.

An assumption is not attached to one `NoisyValue`.  It is a fact about the
unknown true values underneath: a factor (see `factors.py`) that joins what is
known about them, and every value built from them reflects it: after
`assume_between(x, 0, 10)`, a value `x + 1` computed earlier lies in `[1, 11]`.
The functions here return nothing for that reason.  Observations never change,
and an assumption that cannot be made raises an error and changes nothing.

Assumptions may come in any order.  Each puts the unknowns it mentions into a
group (see `groups.py`) with its factor, and so do later ones about the same
values, as long as one of the solvers (`solvers.py`) can combine them all.
Without a prior (`assume_prior`, `assume_alike`), every true value is taken to
be equally likely.  An unlinked set of
values must really be independent: that is checked against the unknowns the
values are built from, so it cannot notice a dependence the library was
never told about, such as two separate reads of one Census cell.

Because the effect reaches every holder of a value, including whoever called
the function that made the assumption, use `copy` first to keep the state of
knowledge from before.
"""

from __future__ import annotations

import copy as _copy
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, overload

import numpy as np

from . import util
from .core import NoisyFloat, NoisyInt, NoisyNumber, NoisyValue, is_int_like
from .expressions import exact, linear_form
from .factors import Conditional, Flat, Linear, Prior, Range, learn_prior
from .graph import Draw, Name, Operation, Unknown, walk
from .groups import Group, groups_of
from .laws import Tabulated, Weights
from .messages import Contradiction, belief, has_table
from .operations import number
from .solvers import solve
from .sources import sources_of

if TYPE_CHECKING:
    import numpy.typing as npt

    from .core import _V, Number
    from .expressions import Exact
    from .factors import Factor
    from .graph import Node
    from .operations import Real

    # Consecutive integers and their weights
    type _Weighted = tuple[npt.ArrayLike, npt.ArrayLike]
    # A sum of noisy numbers, each with its sign
    type _Signed = Sequence[tuple[int, NoisyNumber]]

    class _HasItems(Protocol):
        def items(self) -> Iterable[tuple[Any, Any]]: ...

    # A dict, a `Series`, or pairs of a key and its value, as from a `groupby`
    type _ByKey = _HasItems | Iterable[tuple[Any, Any]]


_CONTRADICTION = (
    "This contradicts what is already known: it leaves no possible value with "
    "a probability that can be computed")

_SECOND_PRIOR = "This value already has a prior, and can have only one"

# Stands for the absence of a key, as any ordinary value might be one
_NO_KEY = object()


def assume_between(value: NoisyNumber, low: Real = -math.inf, high: Real = math.inf) -> None:
    """Assume that the true value of `value` lies in `[low, high]`.

    Both ends are included.  Assumptions accumulate: a second range narrows
    the first, and the order does not matter.  The observation is left alone,
    even if it lies outside the range.

    `value` may be a linear function of one observed value, such as `x` or
    `2 * x + 1`.  With whole-number values it may also be a sum or difference
    of several: `assume_between(y - x, 0)` says that `y` is at least `x`.

    Raises `NotImplementedError` if `value` is not of that form, for example
    `x.exp()`, or a value whose noise scale is itself noisy, and
    `ValueError` if the range contradicts what is already known.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> x = nv.NoisyInt.observe(2, nv.DiscreteGaussian, scale=3)
    >>> y = x + 1
    >>> nv.assume_between(x, 0, 10)
    >>> draws = nv.sample_noisy_values(y, n=5000, rng=0)[0].draws
    >>> int(draws.min()), int(draws.max())
    (1, 11)
    """
    util.require_instance(NoisyNumber, value)
    low, high = _bound(low), _bound(high)
    if low > high:
        raise ValueError(f"The range [{low}, {high}] is empty")

    (form,) = _linear_forms([[(1, value)]])
    if not form.slopes and not low <= form.offset <= high:
        raise ValueError(f"The value is known to be {form.offset}, outside [{low}, {high}]")
    plan = _Plan()
    plan.add(form, low, high)
    plan.carry_out()


def assume_sum(total: Number, parts: Iterable[Number]) -> None:
    """Assume that the true value of `total` is the sum of those of `parts`.

    Everything involved is updated: the parts inform the total, the total
    informs the parts, and from then on they add up in every draw.  `total` or
    any part may be a plain number, so `assume_sum(100, [a, b])` says that the
    sum is known exactly.  Totals may themselves be parts of other totals.

    With integer-valued noise, the sums must nest like a tree.  Row and column
    totals of one table do not, for example.  With `Gaussian` noise, sums may
    overlap in any way, but then the values cannot have ranges.  Mixtures of the
    two, and other continuous noise, are not supported (see `solvers.py`).
    Repeating an assumption is harmless.

    Sums of whole numbers with discrete Gaussian noise may overlap too, if no
    value has a range, but such values can only be computed approximately.  That
    takes permission where it is done, as in `sample_noisy_values(...,
    approximate=True)`.  They are then treated as continuous, so draws are not
    whole numbers, and `x == y` or `x > 5` should not be relied on.

    To assume many sums, `assume_sums` is much faster than a loop.

    Raises `NotImplementedError` for values that do not qualify, and
    `ValueError` if the sum contradicts what is already known.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> observe = lambda n: nv.NoisyInt.observe(n, nv.DiscreteGaussian, scale=3)
    >>> a, b, total = observe(10), observe(20), observe(36)
    >>> nv.assume_sum(total, [a, b])
    >>> draws = [s.draws for s in nv.sample_noisy_values(a, b, total, n=5000, rng=0)]
    >>> bool((draws[0] + draws[1] == draws[2]).all())
    True
    >>> [round(float(d.mean())) for d in draws]
    [12, 22, 34]
    """
    _assume_zero([_sum_difference(total, parts)])


def assume_sums(totals: _ByKey, parts: _ByKey) -> None:
    """Assume many sums at once: each of `totals` is the sum of its `parts`.

    `totals` gives one value for each key, and `parts` several values for each
    of the same keys.  Each may be a dict or a pandas `Series`, or yield pairs
    of a key and its value or values, as a pandas `groupby` of one column does:

        assume_sums(counties.set_index("geoid")["value"],
                    tracts.groupby("county")["value"])

    The result is that of calling `assume_sum` once per key, but everything is
    solved once at the end rather than after every sum.  For a hierarchy, such
    as a state, its counties and their tracts, make one call per level.

    Either every sum is assumed or, if any of them cannot be, none is, and the
    error names the key.  A key without a total or without parts is an error,
    but a part missing from an otherwise complete sum cannot be noticed.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> observe = lambda n: nv.NoisyInt.observe(n, nv.DiscreteGaussian, scale=3)
    >>> a, b, c, d = observe(10), observe(20), observe(30), observe(40)
    >>> nv.assume_sums({"north": 36, "south": 70}, {"north": [a, b], "south": [c, d]})
    >>> north, south = nv.sample_noisy_values(a + b, c + d, n=5000, rng=0)
    >>> set(north.draws.tolist()), set(south.draws.tolist())
    ({36}, {70})
    """
    totals, parts = _by_key(totals, "totals"), _by_key(parts, "parts")
    for present, absent, kind in ((totals, parts, "parts"), (parts, totals, "total")):
        missing = [key for key in present if key not in absent]
        if missing:
            listed = ", ".join(map(repr, missing[:5])) + (", ..." if len(missing) > 5 else "")
            raise ValueError(f"No {kind} given for {len(missing)} of the keys: {listed}")

    differences = []
    for key in totals:
        with _about(key):
            differences.append(_sum_difference(totals[key], parts[key]))
    _assume_zero(differences, keys=list(totals))


def assume_equal(a: Number, b: Number) -> None:
    """Assume that the true values of `a` and `b` are the same.

    Use this for two independent measurements of one thing: afterwards both
    have the posterior that combines them.  Either may be a plain number.  The
    requirements are those of `assume_sum`.

    This is not `a == b`, which asks how likely it is that they are equal.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> a = nv.NoisyInt.observe(70, nv.DiscreteGaussian, scale=3)
    >>> b = nv.NoisyInt.observe(76, nv.DiscreteLaplace, scale=3)
    >>> nv.assume_equal(a, b)
    >>> a_draws, b_draws = (s.draws for s in nv.sample_noisy_values(a, b, n=5000, rng=0))
    >>> bool((a_draws == b_draws).all())
    True
    """
    _assume_zero([[(1, _as_number(a)), (-1, _as_number(b))]])


def assume_prior(value: NoisyNumber, prior: _Weighted) -> None:
    """Assume how common each true value of `value` is, before measurement.

    `prior` is a pair of consecutive integers and their weights, such as a
    law's `tabulate` or `assume_alike`'s learning gives; values outside them
    are impossible.  Without a prior, every true value is equally likely.
    `value` must be an observed whole number with integer-valued noise, or
    such a value plus or minus a whole number.  A value takes one prior: a
    second is refused, since priors multiply and repeating one would count
    it twice.  A value drawn from a law, as by `NoisyInt.binomial`, has that
    law as its prior already.

    Examples
    --------
    >>> import numpy as np
    >>> import noisyvalue as nv
    >>> x = nv.NoisyInt.observe(9, nv.DiscreteGaussian, scale=100)
    >>> nv.assume_prior(x, (np.arange(1, 7), np.full(6, 1 / 6)))
    >>> sorted(set(nv.sample_noisy_values(x, n=2000, rng=0)[0].draws.tolist()))
    [1, 2, 3, 4, 5, 6]
    """
    util.require_instance(NoisyNumber, value)
    values, weights = _prior_table(prior)
    (form,) = _linear_forms([[(1, value)]])
    plan = _Plan()
    plan.add_prior(form, values, weights)
    plan.carry_out()


def assume_alike(values: Iterable[NoisyNumber], *, low: int = 0, high: int | None = None,
                 bins: int = 25) -> None:
    """Assume that the true values are drawn from one distribution, and learn
    it from their measurements.

    The distribution that makes the measurements most probable together
    (`factors.learn_prior`) becomes each value's prior.  It is piecewise
    uniform, in about `bins` pieces from `low` up to `high` (default: as far
    as any measurement reaches).  Use it for many values of one kind, such
    as the census blocks of a state: a flat prior says that each block is as
    likely to hold ten thousand people as ten, and summed over many blocks
    that opinion outweighs the measurements.

    Learning looks at each value's own measurements and range only, not at
    sums, and its result is a point estimate whose own uncertainty is not
    carried forward.  The requirements on each value are those of
    `assume_prior`.  Either every value gets the prior or none does.

    Examples
    --------
    >>> import numpy as np
    >>> import noisyvalue as nv
    >>> rng = np.random.default_rng(0)
    >>> truth = rng.choice([0, 200], size=500)
    >>> values = [nv.NoisyInt.observe(int(t + rng.normal(0, 30)), nv.DiscreteGaussian, scale=30)
    ...           for t in truth]
    >>> nv.assume_alike(values)
    >>> draws = nv.sample_noisy_values(values[0], n=2000, rng=0)[0].draws
    >>> int(truth[0]), round(float(np.median(draws)))
    (200, 205)
    """
    values = list(values)
    if not values:
        raise ValueError("Requires at least one value")
    for value in values:
        util.require_instance(NoisyNumber, value)
    plan = _Plan()
    forms = _linear_forms([[(1, value)] for value in values])
    likelihoods = []
    for form in forms:
        node, slope, offset = _prior_target(form)
        table = belief(node.group, node.name)
        assert table is not None    # as every observed unknown has a law
        likelihoods.append(_mapped(table.start, table.weights, slope, offset))
    pmf = learn_prior(likelihoods, low=low, high=high, bins=bins)
    for form in forms:
        plan.add_prior(form, pmf.values, pmf.weights)
    plan.carry_out()


def assume_shared_size(values: Iterable[NoisyNumber], expected: Iterable[float],
                       sizes: Iterable[npt.ArrayLike],
                       counts: Callable[[float], _Weighted]) -> None:
    """Assume that some counts grow together, in proportion to an unknown size.

    An example is the people of each age and race in a city block: whoever
    knows that there are many adults expects more children too.  Beforehand,
    the block is of each of `sizes` with the given weights.  Given its size, the counts
    are independent, and the mean of each is its `expected` value times the size.

    Parameters
    ----------
    values : noisy whole numbers, with the same requirements as in `assume_prior`.
        This becomes the prior of each.
    expected : for each value, a positive number: its mean at size 1.
    sizes : a pair of possible sizes, as positive numbers, and their weights.
    counts : a function that takes a mean and returns the distribution of a count with
        that mean, as a pair of consecutive integers and their weights.

    With few sizes, and sums that nest, this is solved exactly by trying each.
    Otherwise, sample with `approximate=True`.

    Examples
    --------
    >>> import numpy as np
    >>> import noisyvalue as nv
    >>> from scipy.stats import poisson
    >>> adults = nv.NoisyInt.observe(38, nv.DiscreteGaussian, scale=3)
    >>> children = nv.NoisyInt.observe(9, nv.DiscreteGaussian, scale=20)    # hardly known
    >>> k = np.arange(200)
    >>> nv.assume_shared_size([adults, children], expected=[10, 10], sizes=([1, 2, 4], [1, 1, 1]),
    ...                       counts=lambda mean: (k, poisson.pmf(k, mean)))
    >>> round(float(nv.sample_noisy_values(children, n=20000, rng=0)[0].mean()))
    37
    """
    values, expected = list(values), [float(e) for e in expected]
    if not values:
        raise ValueError("Requires at least one value")
    if len(values) != len(expected):
        raise ValueError(f"There are {len(values)} values but {len(expected)} expected counts")
    for value in values:
        util.require_instance(NoisyNumber, value)
    try:
        sizes, weights = (np.asarray(part, dtype=float) for part in sizes)
    except (TypeError, ValueError):
        raise TypeError("`sizes` is a pair of possible sizes and their weights") from None
    if sizes.ndim != 1 or len(sizes) == 0 or sizes.shape != weights.shape:
        raise ValueError("`sizes` needs one weight for each size")
    if not (np.all(np.isfinite(sizes) & (sizes > 0)) and
            all(math.isfinite(e) and e > 0 for e in expected)):
        raise ValueError("Sizes and expected counts must be positive numbers")
    _, weights = _prior_table((np.arange(len(sizes)), weights))

    tables = {}     # expected count -> first value, and a row of probabilities for each size
    for mean in set(expected):
        rows = [_prior_table(counts(mean * size)) for size in sizes]
        first = min(int(x[0]) for x, _ in rows)
        table = np.zeros((len(rows), max(int(x[-1]) for x, _ in rows) - first + 1))
        for row, (x, w) in zip(table, rows):
            row[int(x[0]) - first:int(x[-1]) - first + 1] = w / w.sum()
        tables[mean] = first, table

    plan = _Plan()
    plan.add_shared(_linear_forms([[(1, value)] for value in values]), weights,
                    [tables[mean] for mean in expected])
    plan.carry_out()


def assume_flat(*values: NoisyValue) -> None:
    """Choose a flat prior: every true value is equally likely beforehand.

    That is also what happens without a prior, but where several values have
    limits, combining them asks for a decision (`priors.py`), and this is one.
    It suits limits that matter little, or few values.  For many values that are
    small compared to their noise, `assume_alike` is usually better: flat
    priors from 0 up make the sum of such values far too high.

    It applies to every unknown the values are made from that has no other
    prior.  Whole columns may be given: `assume_flat(*frame["value"])`.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> a, b = (nv.NoisyInt.observe(n, nv.DiscreteGaussian, scale=3) for n in (2, 4))
    >>> nv.assume_between(a, 0)
    >>> nv.assume_between(b, 0)
    >>> nv.assume_flat(a, b)
    >>> int(nv.sample_noisy_values(a + b, n=20000, rng=0)[0].draws.min())
    0
    """
    values = util.as_nonempty_tuple(values, NoisyValue)
    unknowns = sources_of([v._root for v in values]).unknowns
    for group in groups_of(unknowns.values()):
        if group.placeholder is not None:
            continue    # it has no limits, and cannot get any
        new = group.editable()
        for name in group.nodes:
            if name in unknowns:
                new.add(Flat(name))
        new.attach()


@overload
def copy(value: _V, /) -> _V: ...  # type: ignore
@overload
def copy(*values: _V) -> tuple[_V, ...]: ...
def copy(*values: NoisyValue) -> NoisyValue | tuple[NoisyValue, ...]:
    """Independent copies of noisy values, as currently known.

    The copies keep the observations, the distributions, and the correlations
    among themselves, but share no randomness with the originals, so later
    assumptions about one set do not affect the other.  For the same reason
    `x - copy(x)` is not zero.  Values that should stay correlated must be
    copied in one call.  Returns a single value for a single argument and a
    tuple otherwise.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> x = nv.NoisyInt.observe(2, nv.DiscreteGaussian, scale=3)
    >>> before = nv.copy(x)
    >>> nv.assume_between(x, 0)
    >>> a, b = nv.sample_noisy_values(before, x, n=5000, rng=0)
    >>> bool(a.draws.min() < 0), bool(b.draws.min() < 0)
    (True, False)
    """
    values = util.as_nonempty_tuple(values, NoisyValue)
    roots = [v._root for v in values]
    groups = groups_of(walk(*roots))
    nodes = walk(*roots, *(n for group in groups for n in group.nodes.values()))

    # By name rather than node, since nodes sharing a name are one quantity
    # and must stay so.
    names = {node.name: Name.fresh() for node in nodes if isinstance(node, (Unknown, Draw))}
    copies: dict[int, Any] = {}
    for node in nodes:
        if isinstance(node, Operation):
            new = Operation(node.name, [copies[id(arg)] for arg in node.args])
        elif isinstance(node, Unknown):
            new = Unknown(names[node.name])
        elif isinstance(node, Draw):
            new = _copy.copy(node)
            new.name = names[node.name]
            new.params = node.params.map(lambda p: copies.get(id(p), p))
        else:
            new = node
        copies[id(node)] = new

    for group in groups:
        group.copied({name: copies[id(n)] for name, n in group.nodes.items()}).attach()

    result = tuple(type(v)(v._obs, copies[id(v._root)]) for v in values)
    return result[0] if len(result) == 1 else result


def _prior_table(prior: _Weighted) -> tuple[np.ndarray, np.ndarray]:
    try:
        values, weights = prior
    except (TypeError, ValueError):
        raise TypeError("A prior is a pair of consecutive integers and their weights") from None
    values = np.asarray(values)
    weights = np.asarray(weights, dtype=float)
    if (values.ndim != 1 or len(values) == 0 or values.shape != weights.shape
            or not np.all(np.diff(values) == 1) or not np.all(values == np.round(values))):
        raise ValueError("A prior's values must be consecutive integers, one per weight")
    if not (np.all(np.isfinite(weights)) and np.all(weights >= 0) and weights.sum() > 0):
        raise ValueError("A prior's weights must be finite, nonnegative, and not all zero")
    return values.astype(np.int64), weights


def _bound(x: Any) -> Exact:
    if isinstance(x, NoisyValue):
        raise TypeError("The ends of a range must be plain numbers, not noisy values")
    try:
        x = number(x)
    except TypeError:
        raise TypeError(f"The ends of a range must be real numbers, got {x!r}") from None
    if math.isnan(x):
        raise ValueError("The ends of a range must be real numbers, got nan")
    return exact(x)


def _ceil(x: Exact) -> Exact:
    return math.ceil(x) if math.isfinite(x) else x


def _floor(x: Exact) -> Exact:
    return math.floor(x) if math.isfinite(x) else x


def _as_number(x: Any) -> NoisyNumber:
    if isinstance(x, NoisyNumber):
        return x
    if isinstance(x, NoisyValue):
        raise TypeError(f"Expected a number, got {type(x).__name__}")
    try:
        usable = not isinstance(x, str) and np.isfinite(float(x))
    except (TypeError, ValueError):
        usable = False
    if not usable:
        raise TypeError(f"Expected a number, got {x!r}")
    return (NoisyInt if is_int_like(x) else NoisyFloat).lift(x)


def _sum_difference(total: Number, parts: Iterable[Number]) -> _Signed:
    """`total` minus the sum of `parts`, as signed values."""
    if isinstance(parts, (NoisyValue, str)):
        raise TypeError("The parts of a sum must be a collection of values")
    parts = list(parts)
    if not parts:
        raise ValueError("Requires at least one part")
    return [(1, _as_number(total)), *((-1, _as_number(p)) for p in parts)]


def _by_key(values: Any, name: str) -> dict[Any, Any]:
    pairs = values.items() if hasattr(values, "items") else values
    result = {}
    for pair in pairs:
        if not (isinstance(pair, tuple) and len(pair) == 2):
            raise TypeError(f"`{name}` must give values by key, as a dict does")
        key, value = pair
        if key in result:
            raise ValueError(f"`{name}` has more than one entry for {key!r}")
        result[key] = value
    return result


@contextmanager
def _about(key: Any) -> Iterator[None]:
    """Name the key in any error about one of several assumptions."""
    try:
        yield
    except (TypeError, ValueError, NotImplementedError) as error:
        if key is _NO_KEY:
            raise
        kind = next(k for k in (TypeError, NotImplementedError, ValueError)
                    if isinstance(error, k))
        raise kind(f"In the sum for {key!r}: {error}") from None


class _LinearForm(NamedTuple):
    """`sum(slope * x) + offset`, over unknowns by name, whose nodes are in `nodes`.  The
    numbers are as in a `LinearForm`."""
    slopes: dict[str, Exact]
    offset: Exact
    nodes: dict[str, Unknown]


def _linear_forms(differences: Sequence[_Signed],
                  keys: Sequence[Any] | None = None) -> list[_LinearForm]:
    """Each list of `(sign, noisy number)` pairs as a `_LinearForm`.

    Raises `NotImplementedError` if one is not of this form.
    """
    roots = {id(v._root): v._root for pairs in differences for _, v in pairs}
    unknowns = sources_of(roots.values()).unknowns
    forms = []
    for key, pairs in zip(keys or [_NO_KEY] * len(differences), differences):
        slopes: dict[str, Exact] = {}
        offsets: list[Exact] = []
        with _about(key):
            for sign, value in pairs:
                if any(isinstance(node, Draw) for node in value._root.closure()):
                    raise NotImplementedError(
                        "Cannot make this assumption about a value whose "
                        "distribution depends on other noisy values")
                linear = linear_form(value._root)
                if linear is None:
                    raise NotImplementedError(
                        "Cannot make this assumption about a nonlinear function of "
                        "noisy values; make it about the values themselves instead")
                offset, terms = linear
                offsets.append(sign * offset)
                for name, slope in terms.items():
                    slopes[name] = slopes.get(name, 0) + sign * slope
        slopes = {s: slope for s, slope in slopes.items() if slope != 0}
        forms.append(_LinearForm(slopes, sum(offsets), {s: unknowns[s] for s in slopes}))
    return forms


def _assume_zero(differences: Sequence[_Signed], keys: Sequence[Any] | None = None) -> None:
    plan = _Plan()
    keys = keys or [_NO_KEY] * len(differences)
    for key, form in zip(keys, _linear_forms(differences, keys)):
        with _about(key):
            if not form.slopes and form.offset != 0:
                raise ValueError(f"The two sides are known to differ by {abs(form.offset)}")
            plan.add(form, 0, 0, key)
    plan.carry_out()


class _Plan:
    """Assumptions to be made together, or not at all.

    `add` and `add_prior` check each one without changing anything, and
    `carry_out` changes what is known.  In between, the plan holds new groups
    for the unknowns involved, with all their factors, which are attached only
    at the end.
    """

    def __init__(self) -> None:
        self._groups: dict[str, Group] = {}   # name -> new Group, for the unknowns involved
        # Terms of a sum -> the key it was added for
        self._keys: dict[Any, Any] = {}
        # Terms of the sums that closed a loop
        self._loops: set[frozenset[tuple[str, int]]] = set()

    def add(self, form: _LinearForm, low: Exact, high: Exact, key: Any = _NO_KEY) -> None:
        """Plan for `low <= form <= high`."""
        if len(form.slopes) == 1:
            self._narrow(form, low, high)
        elif form.slopes:
            self._link(form, low, high, key)

    def add_prior(self, form: _LinearForm, values: np.ndarray, weights: np.ndarray) -> None:
        """Plan for the prior `weights` of `values` on the true value `form`,
        an integer plus or minus one integer-valued unknown."""
        node, slope, offset = _prior_target(form)
        group = self._group_of(node)
        if group.has_prior(node.name):
            raise ValueError(_SECOND_PRIOR)
        # The form is slope * x + offset, and so x is slope * (form - offset)
        start, weights = _mapped(int(values[0]), weights, slope, -slope * offset)
        group.add(Prior(node.name, Tabulated, Weights(start, weights)))

    def add_shared(self, forms: Sequence[_LinearForm], weights: np.ndarray,
                   tables: Sequence[tuple[int, np.ndarray]]) -> None:
        """Plan for a new unknown from 0 up with the prior `weights`, on which the
        priors of the values `forms` depend.  `tables` has for each a first value and
        the probabilities from there on, in a row for each value of the unknown."""
        shared = Unknown()
        group = Group([shared], [Prior(shared.name, Tabulated, Weights(0, weights))])
        self._groups[shared.name] = group
        targets = [_prior_target(form) for form in forms]
        if len({node.name for node, _, _ in targets}) < len(targets):
            raise ValueError(_SECOND_PRIOR)
        merged = self._merge([group, *(self._group_of(node) for node, _, _ in targets)])
        for (node, slope, offset), (first, table) in zip(targets, tables):
            first, turned = _mapped(first, table.T, slope, -slope * offset)
            merged.add(Conditional(node.name, shared.name, first, turned.T))

    def carry_out(self) -> None:
        groups = list({id(g): g for g in self._groups.values()}.values())
        for group in groups:
            if group.only_law is None:
                self._solve(group)
        for group in groups:
            group.attach()

    def _narrow(self, form: _LinearForm, low: Exact, high: Exact) -> None:
        """Add a range on the only unknown of `form`."""
        ((name, slope),) = form.slopes.items()
        node = form.nodes[name]
        ends = (low - form.offset) / slope, (high - form.offset) / slope
        node_low, node_high = ends if slope > 0 else ends[::-1]
        group = self._group_of(node)
        if group.integer_valued(name):
            node_low, node_high = _ceil(node_low), _floor(node_high)
        group.add(Range(name, node_low, node_high))
        if not _possible(group, name):
            raise ValueError(_CONTRADICTION)

    def _link(self, form: _LinearForm, low: Exact, high: Exact, key: Any) -> None:
        """Tie the unknowns of `form` into one group."""
        scale = min(abs(slope) for slope in form.slopes.values())
        terms = {name: slope / scale for name, slope in form.slopes.items()}
        if any(abs(slope) != 1 for slope in terms.values()):
            raise NotImplementedError(
                "Cannot make this assumption about a sum that counts some "
                "unknowns more than others, as in `x + 2 * y`")
        low, high = (low - form.offset) / scale, (high - form.offset) / scale

        # One sign convention, so that a repeated sum is recognized
        if terms[min(terms, key=str)] < 0:
            terms = {name: -sign for name, sign in terms.items()}
            low, high = -high, -low
        terms = {name: int(sign) for name, sign in terms.items()}
        groups = [self._group_of(node) for node in form.nodes.values()]
        if all(group.integer_valued(name) for group, name in zip(groups, form.nodes)):
            low, high = _ceil(low), _floor(high)
        low, high = float(low), float(high)
        groups = list({id(g): g for g in groups}.values())
        same = frozenset(terms.items())
        if same not in groups[0].linears and len(groups) < len(terms):
            self._loops.add(same)

        merged = self._merge(groups)
        merged.add(Linear(terms, low, high))
        if merged.linears[same].low > merged.linears[same].high:
            raise ValueError(_CONTRADICTION)
        self._keys[same] = key

    def _merge(self, groups: Iterable[Group]) -> Group:
        """Make one of some of the new groups."""
        groups = list({id(g): g for g in groups}.values())
        # Into the largest, so that building up a big group stays cheap
        merged = max(groups, key=lambda g: g.size)
        for group in groups:
            if group is not merged:
                merged.absorb(group)
                self._groups.update(dict.fromkeys(group.nodes, merged))
        return merged

    def _group_of(self, node: Unknown) -> Group:
        """The new group of `node`, which starts as a copy of its current one."""
        if node.name not in self._groups:
            group = node.group.editable()
            self._groups.update(dict.fromkeys(group.nodes, group))
        return self._groups[node.name]

    def _solve(self, group: Group) -> None:
        try:
            solve(group, group.askable, approximate=True)
        except NotImplementedError as error:
            closing = [terms for terms in group.linears if terms in self._loops]
            with _about(self._keys[closing[0]] if closing else _NO_KEY):
                raise NotImplementedError(f"Cannot make this assumption. {error}") from None
        except Contradiction as error:
            terms = frozenset(error.factor.terms.items()) if error.factor else None
            with _about(self._keys.get(terms, _NO_KEY)):
                raise ValueError(_CONTRADICTION) from None


def learn(node: Unknown, make_factor: Callable[[str], Factor]) -> None:
    """Add the factor that `make_factor` gives for the name of the unknown
    `node`.  Every value built from it reflects that."""
    group = node.group.editable()
    group.add(make_factor(node.name))
    if group.only_law is None:
        try:
            solve(group, group.askable, approximate=True)
        except Contradiction:
            raise ValueError(_CONTRADICTION) from None
    group.attach()


def _prior_target(form: _LinearForm) -> tuple[Unknown, int, int]:
    """The unknown `x` that a prior on `form` is about, with the slope of 1 or
    -1 and the integer offset of `form = slope * x + offset`."""
    if len(form.slopes) != 1:
        raise NotImplementedError("Cannot assume a prior for a value that is not observed")
    ((name, slope),) = form.slopes.items()
    if abs(slope) != 1 or not form.offset.is_integer():
        raise NotImplementedError(
            "Cannot assume a prior for a value other than an observed whole "
            "number, plus or minus a whole number")
    node = form.nodes[name]
    if not all(map(has_table, node.group.laws(name))):
        raise NotImplementedError(
            "Cannot assume a prior for a value with continuous noise: only "
            "integer-valued noise is supported")
    if node.group.has_prior(name):
        raise ValueError(_SECOND_PRIOR)
    return node, int(slope), int(form.offset)


def _mapped(start: int, weights: np.ndarray, slope: int, offset: int) -> tuple[int, np.ndarray]:
    """The distribution of `slope * k + offset`, for a slope of 1 or -1, given
    that of `k`: weights of consecutive integers from `start`."""
    if slope > 0:
        return start + offset, weights
    return offset - (start + len(weights) - 1), weights[::-1]


def _possible(group: Group, name: str) -> bool:
    """Whether a member's own factors leave it any value that can be computed.

    That is exact for laws with a table.  For others, trial draws catch what
    comparing the ends would miss, such as a range so deep in a tail that
    its probability rounds to zero."""
    low, high = group.range(name)
    if low > high:
        return False
    laws = group.laws(name)
    if all(map(has_table, laws)):
        try:
            belief(group, name)
        except Contradiction:
            return False
        return True
    (factor,) = laws
    with np.errstate(all="ignore"):
        draws = factor.sample(np.random.default_rng(0), (32,), low, high)
    slack = 1e-9 * max(1.0, *(abs(float(b)) for b in (low, high) if math.isfinite(b)))
    return bool(np.all(np.isfinite(draws)
                       & (draws >= float(low) - slack)
                       & (draws <= float(high) + slack)))
