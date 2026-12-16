"""Learning more about noisy values that already exist.

An assumption is not attached to one `NoisyValue`.  It is a fact about the
random sources underneath, so it updates those sources in place, and every
value built from them reflects it: after `assume_between(x, 0, 10)`, a value
`x + 1` computed earlier lies in `[1, 11]`.  The functions here return nothing
for that reason.  Observations never change, and an assumption that cannot be
made raises an error and changes nothing.

Assumptions may come in any order.  Each joins the values it mentions into a
group (see `groups.py`), and so do later ones about the same values, as long as
every new fact links values that were not already linked.  An unlinked set of
values must really be independent: that is checked against the random sources
the values are built from, so it cannot notice a dependence the library was
never told about, such as two separate reads of one Census cell.

Because the effect reaches every holder of a value, including whoever called
the function that made the assumption, use `copy` first to keep the state of
knowledge from before.
"""

import copy as _copy

import numpy as np
import sympy as sp

from . import util
from .core import NoisyFloat, NoisyInt, NoisyNumber, NoisyValue, is_int_like
from .graph import DerivedNode, Name, Node, NoiseNode
from .groups import Contradiction, Fact, Group, groups_of
from .latents import sampler_inputs_from_roots, solve_theta_substitutions


_CONTRADICTION = (
    "This contradicts what is already known: it leaves no possible value with "
    "a probability that can be computed")


def assume_between(value, low=-sp.oo, high=sp.oo):
    """Assume that the true value of `value` lies in `[low, high]`.

    Both ends are included.  Assumptions accumulate: a second range narrows
    the first, and the order does not matter.  The observation is left alone,
    even if it lies outside the range.

    `value` may be a linear function of one observed value, such as `x` or
    `2 * x + 1`.  With integer-valued noise it may also be a sum or difference
    of several: `assume_between(y - x, 0)` says that `y` is at least `x`.

    Raises `NotImplementedError` if `value` is not of that form, for example
    `x.exp()`, a binomial on its own, or a value whose noise scale is itself
    noisy, and `ValueError` if the range contradicts what is already known.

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

    form = _LinearForm([(1, value)])
    if not form.slopes and not low <= form.offset <= high:
        raise ValueError(f"The value is known to be {form.offset}, outside [{low}, {high}]")
    _bound_form(form, low, high)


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
    parts = list(parts)
    if not parts:
        raise ValueError("Requires at least one part")
    form = _LinearForm([(1, _as_number(total)), *((-1, _as_number(p)) for p in parts)])
    _assume_zero(form)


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
    _assume_zero(_LinearForm([(1, _as_number(a)), (-1, _as_number(b))]))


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
              [fact.renamed(symbols) for fact in group.facts]).attach()

    result = tuple(type(v)(v._obs, copied(v._root)) for v in values)
    return result[0] if len(result) == 1 else result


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
    return (NoisyInt if is_int_like(x) else NoisyFloat).lift(x)


class _LinearForm:
    """A signed sum of noisy numbers as `sum(slope * symbol) + offset`.

    The symbols are those of independent random sources, whose nodes are in
    `nodes`.  Raises `NotImplementedError` if the sum is not of this form.
    """

    def __init__(self, signed_values):
        inputs = sampler_inputs_from_roots([v._root for _, v in signed_values])
        latents = solve_theta_substitutions(inputs.thetas, inputs.theta_eqns)
        self.slopes = {}
        self.offset = sp.Integer(0)
        for sign, value in signed_values:
            expr = sp.expand(value.expr.subs(latents))
            for symbol in expr.free_symbols:
                if symbol not in inputs.independent_noise:
                    raise NotImplementedError(
                        "Cannot make this assumption about a value whose "
                        "distribution depends on other noisy values")
                slope = expr.coeff(symbol, 1)
                # The coefficient of x in x * y is y; leave such terms behind
                if slope.is_number:
                    self.slopes[symbol] = self.slopes.get(symbol, 0) + sign * slope
                    expr -= slope * symbol
            expr = sp.expand(expr)
            if expr.free_symbols:
                raise NotImplementedError(
                    "Cannot make this assumption about a nonlinear function of "
                    "noisy values; make it about the values themselves instead")
            self.offset += sign * expr
        self.slopes = {s: slope for s, slope in self.slopes.items() if slope != 0}
        self.nodes = {s: inputs.independent_noise[s] for s in self.slopes}


def _assume_zero(form):
    if not form.slopes and form.offset != 0:
        raise ValueError(f"The two sides are known to differ by {abs(form.offset)}")
    _bound_form(form, sp.Integer(0), sp.Integer(0))


def _bound_form(form, low, high):
    if len(form.slopes) > 1:
        _link(form, low, high)
    elif form.slopes:
        _truncate(form, low, high)


def _truncate(form, low, high):
    """Make `low <= form <= high` hold by tightening its only source."""
    ((symbol, slope),) = form.slopes.items()
    node = form.nodes[symbol]
    if not {"low", "high"} <= node.params.as_dict().keys():
        raise NotImplementedError(
            f"Cannot assume a range for a {node.law.__name__} value: the law "
            "has no bounds to tighten")
    ends = (low - form.offset) / slope, (high - form.offset) / slope
    node_low, node_high = ends if slope > 0 else ends[::-1]
    if node.law.integer_valued:
        node_low, node_high = sp.ceiling(node_low), sp.floor(node_high)
    before = node.params
    params = before.replace(
        low=sp.Max(before.low, node_low), high=sp.Min(before.high, node_high))
    _check_possible(node.law, params)

    node.params = params
    if node.group is not None:
        try:
            _solve(node.group)
        except Exception:
            node.params = before
            raise


def _link(form, low, high):
    """Make `low <= form <= high` hold by tying its sources into one group."""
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
    fact = Fact({symbol: int(sign) for symbol, sign in terms.items()},
                float(sp.ceiling(low)), float(sp.floor(high)))

    groups = groups_of(form.nodes.values())
    facts = [f for group in groups for f in group.facts]
    same = [f for f in facts if f.terms == fact.terms]
    if same:
        (known,) = same
        facts.remove(known)
        fact = Fact(fact.terms, max(known.low, fact.low), min(known.high, fact.high))
    else:
        loose = sum(node.group is None for node in form.nodes.values())
        if len(groups) + loose < len(form.nodes):
            raise NotImplementedError(
                "Cannot make this assumption because some of the values are "
                "already linked to each other by earlier ones; only sums that "
                "nest like a tree are supported")

    members = dict(form.nodes)
    for group in groups:
        members.update(group.nodes)
    group = Group(members.values(), [*facts, fact])
    _solve(group)
    group.attach()


def _solve(group):
    try:
        group.solve()
    except Contradiction:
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
