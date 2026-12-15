"""Learning more about noisy values that already exist.

An assumption is not attached to one `NoisyValue`.  It is a fact about the
random sources underneath, so it updates those sources in place, and every
value built from them reflects it: after `assume_between(x, 0, 10)`, a value
`x + 1` computed earlier lies in `[1, 11]`.  The functions here return nothing
for that reason.  Observations never change.

Because the effect reaches every holder of a value, including whoever called
the function that made the assumption, use `copy` first to keep the state of
knowledge from before.
"""

import copy as _copy

import numpy as np
import sympy as sp

from . import util
from .core import NoisyNumber, NoisyValue
from .graph import DerivedNode, Name, Node, NoiseNode
from .latents import sampler_inputs_from_roots, solve_theta_substitutions


def assume_between(value, low=-sp.oo, high=sp.oo):
    """Assume that the true value of `value` lies in `[low, high]`.

    Both ends are included.  Assumptions accumulate: a second range narrows
    the first, and the order does not matter.  The observation is left alone,
    even if it lies outside the range.

    `value` must depend on a single random source, and linearly: an observed
    value `x` qualifies, and so does `2 * x + 1`, but not `x + y` or
    `x.exp()`.  That source must not depend on others (as it does when the
    noise scale is itself noisy) and its law must have bounds to tighten,
    which a binomial does not.

    Raises `NotImplementedError` if `value` is not of that form, and
    `ValueError` if the range contradicts what is already known.  In either
    case nothing is changed.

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

    inputs = sampler_inputs_from_roots([value._root])
    expr = value.expr.subs(solve_theta_substitutions(inputs.thetas, inputs.theta_eqns))
    if not expr.free_symbols:
        if not low <= expr <= high:
            raise ValueError(f"The value is known to be {expr}, outside [{low}, {high}]")
        return

    node, slope, offset = _single_source(expr, inputs)
    ends = (low - offset) / slope, (high - offset) / slope
    node_low, node_high = ends if slope > 0 else ends[::-1]
    if node.law.integer_valued:
        node_low, node_high = sp.ceiling(node_low), sp.floor(node_high)
    params = node.params.replace(
        low=sp.Max(node.params.low, node_low),
        high=sp.Min(node.params.high, node_high))
    _check_possible(node.law, params, f"[{low}, {high}]")
    node.params = params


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

    result = tuple(type(v)(v._obs, copied(v._root)) for v in values)
    return result[0] if len(result) == 1 else result


def _bound(x):
    if isinstance(x, NoisyValue):
        raise TypeError("The ends of a range must be plain numbers, not noisy values")
    x = sp.sympify(x)
    if not x.is_extended_real:
        raise ValueError(f"The ends of a range must be real numbers, got {x}")
    return x


def _single_source(expr, inputs):
    """The independent source behind `expr`, with `expr == slope * source + offset`."""
    if len(expr.free_symbols) > 1:
        raise NotImplementedError(
            "Cannot assume a range for a value that combines several random sources")
    (symbol,) = expr.free_symbols
    node = inputs.independent_noise.get(symbol)
    if node is None:
        raise NotImplementedError(
            "Cannot assume a range for a value whose distribution depends on "
            "other noisy values")
    if not expr.is_polynomial(symbol) or sp.degree(expr, symbol) != 1:
        raise NotImplementedError(
            "Cannot assume a range for a nonlinear function of a noisy value; "
            "assume it for the value itself instead")
    if not {"low", "high"} <= node.params.as_dict().keys():
        raise NotImplementedError(
            f"Cannot assume a range for a {node.law.__name__} value: the law "
            "has no bounds to tighten")
    slope = expr.coeff(symbol, 1)
    return node, slope, expr.coeff(symbol, 0)


def _check_possible(law, params, shown):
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
    raise ValueError(
        f"The range {shown} contradicts what is already known: it leaves no "
        f"possible value with a probability that can be computed")
