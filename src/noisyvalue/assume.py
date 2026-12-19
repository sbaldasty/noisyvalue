"""Learning more about noisy values that already exist.

An assumption is not attached to one `NoisyValue`.  It is a fact about the
random sources underneath: a factor (see `factors.py`) that joins what is known
about them, and every value built from them reflects it: after `assume_between(x, 0, 10)`, a value
`x + 1` computed earlier lies in `[1, 11]`.  The functions here return nothing
for that reason.  Observations never change, and an assumption that cannot be
made raises an error and changes nothing.

Assumptions may come in any order.  Each puts the sources it mentions into a
group (see `groups.py`) with its factor, and so do later ones about the same
values, as long as every new sum links values that were not already linked.
Without a prior (`assume_prior`, `assume_alike`), every true value is taken to
be equally likely.  An unlinked set of
values must really be independent: that is checked against the random sources
the values are built from, so it cannot notice a dependence the library was
never told about, such as two separate reads of one Census cell.

Because the effect reaches every holder of a value, including whoever called
the function that made the assumption, use `copy` first to keep the state of
knowledge from before.
"""

import copy as _copy
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import sympy as sp

from . import util
from .core import NoisyFloat, NoisyInt, NoisyNumber, NoisyValue, is_int_like
from .graph import DerivedNode, Name, Node, NoiseNode
from .factors import Linear, Prior, Range, learn_prior
from .groups import Contradiction, Group, groups_of
from .latents import (
    linear_terms, replace_latents, sampler_inputs_from_roots, solve_theta_substitutions)


_CONTRADICTION = (
    "This contradicts what is already known: it leaves no possible value with "
    "a probability that can be computed")

_ZERO = sp.Integer(0)

# Stands for the absence of a key, as any ordinary value might be one
_NO_KEY = object()


def assume_between(value, low=-sp.oo, high=sp.oo):
    """Assume that the true value of `value` lies in `[low, high]`.

    Both ends are included.  Assumptions accumulate: a second range narrows
    the first, and the order does not matter.  The observation is left alone,
    even if it lies outside the range.

    `value` may be a linear function of one observed value, such as `x` or
    `2 * x + 1`.  With integer-valued noise it may also be a sum or difference
    of several: `assume_between(y - x, 0)` says that `y` is at least `x`.

    Raises `NotImplementedError` if `value` is not of that form, for example
    `x.exp()`, or a value whose noise scale is itself noisy, and `ValueError` if the range contradicts what is already known.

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


def assume_sum(total, parts):
    """Assume that the true value of `total` is the sum of those of `parts`.

    Everything involved is updated: the parts inform the total, the total
    informs the parts, and from then on they add up in every draw.  `total` or
    any part may be a plain number, so `assume_sum(100, [a, b])` says that the
    sum is known exactly.  Totals may themselves be parts of other totals.

    The noise must be integer-valued, and the values not already linked by
    other assumptions or a shared source, since the result is only exact for
    sums that nest like a tree.  Row and column totals of one table do not, for
    example.  Repeating an assumption is harmless.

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


def assume_sums(totals, parts):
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


def assume_equal(a, b):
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


def assume_prior(value, prior):
    """Assume how common each true value of `value` is, before measurement.

    `prior` is a pair of consecutive integers and their weights, such as a
    law's `tabulate` or `assume_alike`'s learning gives; values outside them
    are impossible.  Without a prior, every true value is equally likely.
    `value` must be an observed whole number with integer-valued noise, or
    such a value plus or minus a whole number.  A value takes one prior: a
    second is refused, since priors multiply and repeating one would count
    it twice.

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
    if len(form.slopes) != 1:
        raise NotImplementedError("Cannot assume a prior for a value that is not observed")
    plan = _Plan()
    plan.add_prior(form, values, weights)
    plan.carry_out()


def assume_alike(values, *, low=0, high=None, bins=25):
    """Assume that the true values are drawn from one distribution, and learn
    it from their measurements.

    The distribution that makes the measurements most probable together
    (`factors.learn_prior`) becomes each value's prior.  It is piecewise
    uniform, in about `bins` pieces from `low` up to `high` (default: as far
    as any measurement reaches).  Use it for many values of one kind, such
    as the census blocks of a state: a flat prior says that each block is as
    likely to hold ten thousand people as ten, and summed over many blocks
    that opinion outweighs the measurements.

    Learning looks at each value's own law and ranges only, not at sums or
    priors, and its result is a point estimate whose own uncertainty is not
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
    (200, 206)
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
        if len(form.slopes) != 1:
            raise NotImplementedError("Cannot assume a prior for a value that is not observed")
        symbol, slope = plan._single_source(form, "a prior")
        node = form.nodes[symbol]
        if not hasattr(node.law, "tabulate"):
            raise NotImplementedError(
                f"Cannot learn a prior for a {node.law.__name__} value: only "
                "integer-valued noise is supported")
        params = node.params if node.group is None else node.group.params(symbol)
        support, weights = node.law.tabulate(params.map(float))
        offset = int(form.offset)
        # The true value is offset + slope * noise
        if slope > 0:
            likelihoods.append((offset + int(support[0]), weights))
        else:
            likelihoods.append((offset - int(support[-1]), weights[::-1]))
    pmf = learn_prior(likelihoods, low=low, high=high, bins=bins)
    for form in forms:
        plan.add_prior(form, pmf.values, pmf.weights)
    plan.carry_out()


def copy(*values):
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
    nodes = {id(n): n for v in values for n in v._root.closure()}
    groups = groups_of(nodes.values())
    nodes.update((id(n), n) for group in groups for n in group.nodes.values())

    # Keyed by symbol rather than node, since nodes sharing a symbol are one
    # random variable and must stay so.
    symbols = {
        n.expr: sp.Symbol(Name.fresh())
        for n in nodes.values() if not isinstance(n, DerivedNode)}
    rename = lambda expr: expr.xreplace(symbols)

    copies = {}

    def copied(node):
        if id(node) not in copies:
            new = _copy.copy(node)
            new.expr = rename(node.expr)
            new.deps = util.as_tuple([copied(d) for d in node.deps], Node)
            if isinstance(node, DerivedNode):
                new.constraints = frozenset(rename(c) for c in node.constraints)
            elif isinstance(node, NoiseNode):
                new.params = node.params.map(rename)
            copies[id(node)] = new
        return copies[id(node)]

    for group in groups:
        Group([copied(n) for n in group.nodes.values()],
              [factor.renamed(symbols) for factor in group.factors]).attach()

    result = tuple(type(v)(v._obs, copied(v._root)) for v in values)
    return result[0] if len(result) == 1 else result


def _prior_table(prior):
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


def _bound(x):
    if isinstance(x, NoisyValue):
        raise TypeError("The ends of a range must be plain numbers, not noisy values")
    x = sp.sympify(x)
    if not x.is_extended_real:
        raise ValueError(f"The ends of a range must be real numbers, got {x}")
    return x


def _as_number(x):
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


def _sum_difference(total, parts):
    """`total` minus the sum of `parts`, as signed values."""
    if isinstance(parts, (NoisyValue, str)):
        raise TypeError("The parts of a sum must be a collection of values")
    parts = list(parts)
    if not parts:
        raise ValueError("Requires at least one part")
    return [(1, _as_number(total)), *((-1, _as_number(p)) for p in parts)]


def _by_key(values, name):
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
def _about(key):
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
    """`sum(slope * symbol) + offset`, over independent random sources, whose
    nodes are in `nodes`."""
    slopes: dict
    offset: object
    nodes: dict


def _linear_forms(differences, keys=None):
    """Each list of `(sign, noisy number)` pairs as a `_LinearForm`.

    Raises `NotImplementedError` if one is not of this form.
    """
    roots = {id(v._root): v._root for pairs in differences for _, v in pairs}
    inputs = sampler_inputs_from_roots(roots.values())
    latents = solve_theta_substitutions(inputs.thetas, inputs.theta_eqns)
    sources = inputs.independent_noise
    forms = []
    for key, pairs in zip(keys or [_NO_KEY] * len(differences), differences):
        slopes = {}
        offsets = []
        with _about(key):
            for sign, value in pairs:
                expr = sp.expand(replace_latents(value.expr, latents))
                if not expr.free_symbols <= sources.keys():
                    raise NotImplementedError(
                        "Cannot make this assumption about a value whose "
                        "distribution depends on other noisy values")
                linear = linear_terms(expr)
                if linear is None:
                    raise NotImplementedError(
                        "Cannot make this assumption about a nonlinear function of "
                        "noisy values; make it about the values themselves instead")
                offset, terms = linear
                offsets.append(sign * offset)
                for symbol, slope in terms.items():
                    slopes[symbol] = slopes.get(symbol, 0) + sign * slope
        slopes = {s: slope for s, slope in slopes.items() if slope != 0}
        forms.append(_LinearForm(slopes, sp.Add(*offsets), {s: sources[s] for s in slopes}))
    return forms


def _assume_zero(differences, keys=None):
    plan = _Plan()
    keys = keys or [_NO_KEY] * len(differences)
    for key, form in zip(keys, _linear_forms(differences, keys)):
        with _about(key):
            if not form.slopes and form.offset != 0:
                raise ValueError(f"The two sides are known to differ by {abs(form.offset)}")
            plan.add(form, _ZERO, _ZERO, key)
    plan.carry_out()


class _Cluster:
    """Sources tied together, directly or not, and the factors about them."""

    def __init__(self, nodes, factors=()):
        self.nodes = {node.expr: node for node in nodes}
        self.facts = {}    # terms of a Linear -> the Linear
        self.ranges = {}   # symbol -> (low, high), all its ranges in one
        self.priors = {}   # symbol -> its Prior
        for factor in factors:
            if isinstance(factor, Linear):
                self.facts[frozenset(factor.terms.items())] = factor
            elif isinstance(factor, Range):
                self.narrow(factor.symbol, factor.low, factor.high)
            else:
                self.priors[factor.symbol] = factor

    def narrow(self, symbol, low, high):
        before = self.ranges.get(symbol, (-sp.oo, sp.oo))
        self.ranges[symbol] = sp.Max(before[0], low), sp.Min(before[1], high)

    @property
    def size(self):
        return len(self.nodes) + len(self.facts)

    def group(self):
        return Group(self.nodes.values(), [
            *self.facts.values(),
            *(Range(symbol, *ends) for symbol, ends in self.ranges.items()),
            *self.priors.values()])


class _Plan:
    """Assumptions to be made together, or not at all.

    `add` and `add_prior` check each one without changing anything, and
    `carry_out` changes the sources.  In between, the plan holds the clusters
    that the sources involved end up in, with all their factors.
    """

    def __init__(self):
        self._clusters = {}   # symbol -> _Cluster, for the sources involved
        self._keys = {}       # terms of a fact -> the key it was added for

    def add(self, form, low, high, key=_NO_KEY):
        """Plan for `low <= form <= high`."""
        if len(form.slopes) == 1:
            self._narrow(form, low, high)
        elif form.slopes:
            self._link(form, low, high, key)

    def add_prior(self, form, values, weights):
        """Plan for the prior `weights` of `values` on the true value `form`,
        an integer plus or minus one integer-valued source."""
        symbol, slope = self._single_source(form, "a prior")
        node = form.nodes[symbol]
        if not hasattr(node.law, "tabulate"):
            raise NotImplementedError(
                f"Cannot assume a prior for a {node.law.__name__} value: only "
                "integer-valued noise is supported")
        cluster = self._cluster_of(node)
        if symbol in cluster.priors:
            raise ValueError(
                "This value already has a prior; use `copy` to try another")
        # The noise is (true value - offset) / slope
        offset = int(form.offset)
        if slope > 0:
            prior = Prior(symbol, int(values[0]) - offset, weights)
        else:
            prior = Prior(symbol, offset - int(values[-1]), weights[::-1])
        cluster.priors[symbol] = prior

    def carry_out(self):
        clusters = {id(c): c for c in self._clusters.values()}
        groups = [c.group() for c in clusters.values()]
        for group in groups:
            if not group.lone:
                self._solve(group)
        for group in groups:
            group.attach()

    def _single_source(self, form, what):
        ((symbol, slope),) = form.slopes.items()
        if abs(slope) != 1 or not form.offset.is_Integer:
            raise NotImplementedError(
                f"Cannot assume {what} for a value other than an observed "
                "whole number, plus or minus a whole number")
        return symbol, int(slope)

    def _narrow(self, form, low, high):
        """Add a range on the only source of `form`."""
        ((symbol, slope),) = form.slopes.items()
        node = form.nodes[symbol]
        bounded = {"low", "high"} <= node.params.as_dict().keys()
        if not (bounded or hasattr(node.law, "tabulate")):
            raise NotImplementedError(
                f"Cannot assume a range for a {node.law.__name__} value: the law "
                "has no bounds to tighten")
        ends = (low - form.offset) / slope, (high - form.offset) / slope
        node_low, node_high = ends if slope > 0 else ends[::-1]
        if node.law.integer_valued:
            node_low, node_high = sp.ceiling(node_low), sp.floor(node_high)
        cluster = self._cluster_of(node)
        cluster.narrow(symbol, node_low, node_high)
        new_low, new_high = cluster.ranges[symbol]
        if new_low > new_high:
            raise ValueError(_CONTRADICTION)
        if bounded:
            params = node.params.replace(
                low=sp.Max(node.params.low, new_low), high=sp.Min(node.params.high, new_high))
            _check_possible(node.law, params)

    def _link(self, form, low, high, key):
        """Tie the sources of `form` into one cluster."""
        scale = min(abs(slope) for slope in form.slopes.values())
        terms = {symbol: slope / scale for symbol, slope in form.slopes.items()}
        if any(abs(slope) != 1 for slope in terms.values()):
            raise NotImplementedError(
                "Cannot make this assumption about a sum that counts some random "
                "sources more than others, as in `x + 2 * y`")
        low, high = (low - form.offset) / scale, (high - form.offset) / scale

        # One sign convention, so that a repeated fact is recognized
        if terms[min(terms, key=str)] < 0:
            terms = {symbol: -sign for symbol, sign in terms.items()}
            low, high = -high, -low
        terms = {symbol: int(sign) for symbol, sign in terms.items()}
        low, high = float(sp.ceiling(low)), float(sp.floor(high))

        clusters = [self._cluster_of(node) for node in form.nodes.values()]
        clusters = list({id(c): c for c in clusters}.values())
        same = frozenset(terms.items())
        known = clusters[0].facts.get(same)
        if known is not None:
            low, high = max(known.low, low), min(known.high, high)
        elif len(clusters) < len(terms):
            raise NotImplementedError(
                "Cannot make this assumption because some of the values are "
                "already linked to each other by others; only sums that nest "
                "like a tree are supported")

        # Into the largest, so that building up a big cluster stays cheap
        merged = max(clusters, key=lambda c: c.size)
        for cluster in clusters:
            if cluster is not merged:
                merged.nodes.update(cluster.nodes)
                merged.facts.update(cluster.facts)
                merged.ranges.update(cluster.ranges)
                merged.priors.update(cluster.priors)
                self._clusters.update(dict.fromkeys(cluster.nodes, merged))
        merged.facts[same] = Linear(terms, low, high)
        self._keys[same] = key

    def _cluster_of(self, node):
        if node.expr not in self._clusters:
            group = node.group
            cluster = _Cluster([node]) if group is None else _Cluster(
                group.nodes.values(), group.factors)
            self._clusters.update(dict.fromkeys(cluster.nodes, cluster))
        return self._clusters[node.expr]

    def _solve(self, group):
        try:
            group.solve()
        except Contradiction as error:
            terms = frozenset(error.fact.terms.items()) if error.fact else None
            with _about(self._keys.get(terms, _NO_KEY)):
                raise ValueError(_CONTRADICTION) from None


def _check_possible(law, params):
    """Refuse parameters that leave the law nothing it can sample.

    Trial draws catch what comparing the bounds would miss, such as a range
    so deep in a tail that its probability rounds to zero."""
    if params.low <= params.high:
        with np.errstate(all="ignore"):
            draws = law.sample(params.map(float), np.random.default_rng(0), size=(32,))
        slack = 1e-9 * max(1.0, *(abs(float(b)) for b in (params.low, params.high) if b.is_finite))
        if np.all(np.isfinite(draws)
                  & (draws >= float(params.low) - slack)
                  & (draws <= float(params.high) + slack)):
            return
    raise ValueError(_CONTRADICTION)
