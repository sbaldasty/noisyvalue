"""`observe` and the `assume_*` functions, built on factors: a sketch.

The same calls as `noisyvalue.observe` and `noisyvalue.assume_*`, reduced to
the factor prototype in `factors.py`, to see whether noisy values could sit on
top of factors.

- `observe` makes a variable for the true value, in a model of its own, with
  one `Measured` factor.  The flat prior is the absence of any other factor.
- Arithmetic with `+` and `-` gives a `Quantity`: whole-number coefficients on
  variables plus a constant.  It is a computation, not a factor; it can be
  negative, as any computed value can.
- Every `assume_*` says that some quantity lies in a range.  That becomes one
  factor (`Between` for one variable, `Linear` for several), and the models of
  the variables involved are merged first, as groups are today.
- A learned prior (`assume_alike`) is more factors of the same kind.

Assumptions are checked as they are made: one that closes a loop or
contradicts what is known is refused and changes nothing.
"""

import numpy as np

from . import util
from .factors import Between, Linear, Model, Prior, learn_prior
from .factors import Measured as _Measured


class Quantity:
    """A whole number known only through factors.

    `terms` maps variables to whole-number coefficients, and `offset` is a
    constant: the quantity is their sum.  `obs` is what was observed for it,
    computed the same way from the observed numbers.
    """

    def __init__(self, terms, offset, obs):
        self.terms = {v: c for v, c in terms.items() if c != 0}
        self.offset = offset
        self.obs = obs

    def _combine(self, other, sign):
        if isinstance(other, Quantity):
            terms = dict(self.terms)
            for v, c in other.terms.items():
                terms[v] = terms.get(v, 0) + sign * c
            return Quantity(terms, self.offset + sign * other.offset, self.obs + sign * other.obs)
        if isinstance(other, (int, np.integer)):
            return Quantity(self.terms, self.offset + sign * other, self.obs + sign * other)
        return NotImplemented

    def __add__(self, other):
        return self._combine(other, 1)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, -1)

    def __rsub__(self, other):
        return (-self)._combine(other, 1)

    def __neg__(self):
        return Quantity({v: -c for v, c in self.terms.items()}, -self.offset, -self.obs)

    def __repr__(self):
        return f"~{self.obs}"

    def marginal(self):
        """The exact `Marginal`; only for a single variable, so far."""
        if len(self.terms) != 1 or list(self.terms.values()) != [1] or self.offset:
            raise NotImplementedError("Only a single observed value has a marginal; use sample")
        (v,) = self.terms
        return v.model.marginal(v)


def observe(obs, noise, /, **params):
    """A whole number known only through the noisy number `obs`: a new
    variable with a `Measured` factor, and nothing else (a flat prior)."""
    model = Model()
    v = model.variable()
    model.add(_Measured(v, obs, noise, **params))
    return Quantity({v: 1}, 0, int(obs))


def assume_between(value, low, high):
    """`low <= value <= high`."""
    _assume([(value, low, high)])


def assume_sum(total, parts):
    """`total` is the sum of `parts`."""
    _assume([(total - sum(parts), 0, 0)])


def assume_equal(a, b):
    """`a` and `b` are equal."""
    _assume([(a - b, 0, 0)])


def assume_sums(totals, parts):
    """Each total is the sum of the parts with its key, all or none.

    `totals` maps keys to quantities and `parts` maps the same keys to lists
    of them.
    """
    if totals.keys() != parts.keys():
        raise ValueError("Totals and parts need the same keys")
    _assume([(totals[k] - sum(parts[k]), 0, 0) for k in totals])


def assume_prior(value, pmf):
    """Before measurement, `value` takes each value with the probability `pmf`
    gives (a `Pmf`, or consecutive integers and their weights)."""
    v = _single(value)
    v.model.add(Prior(v, pmf))


def assume_alike(values, **options):
    """The true values are draws from one unknown distribution, which is
    learned from their measurements (see `factors.learn_prior`) and added to
    each as a prior."""
    variables = [_single(value) for value in values]
    model = _merged(variables)
    pmf = learn_prior(model, variables, **options)
    model.add(*[Prior(v, pmf) for v in variables])


def sample(*values, n, rng=None):
    """`n` joint draws of each value, as an integer array of shape
    `(len(values), n)`."""
    rng = util.generator(rng)
    variables = list({v: None for value in values for v in value.terms})
    by_model = {}
    for v in variables:
        by_model.setdefault(id(v.model), (v.model, []))[1].append(v)
    draws = {}
    for model, some in by_model.values():
        draws.update(model.sample(n, rng, variables=some))
    rows = []
    for value in values:
        row = np.full(n, value.offset, dtype=np.int64)
        for v, c in value.terms.items():
            row += c * draws[v]
        rows.append(row)
    return np.array(rows)


# ── reducing assumptions to factors ──────────────────────────────────────────

def _assume(ranges):
    """Add one factor per `(quantity, low, high)`, all or none."""
    factors = [f for f in (_factor(*r) for r in ranges) if f is not None]
    if not factors:
        return
    model = _merged([v for f in factors for v in f.variables])
    model.add(*factors)


def _factor(value, low, high):
    """The factor saying `low <= value <= high`, or None if it says nothing."""
    if not isinstance(value, Quantity):
        raise TypeError(f"Expected a quantity, got {value!r}")
    if any(c not in (1, -1) for c in value.terms.values()):
        raise NotImplementedError("Only coefficients of 1 or -1 are supported")
    low, high = low - value.offset, high - value.offset
    if not value.terms:
        if not low <= 0 <= high:
            raise ValueError("The assumption is false whatever the values")
        return None
    if len(value.terms) == 1:
        ((v, c),) = value.terms.items()
        return Between(v, low, high) if c > 0 else Between(v, -high, -low)
    return Linear(value.terms, low, high)


def _merged(variables):
    """One model holding all `variables`, made by merging theirs."""
    models = list({id(v.model): v.model for v in variables}.values())
    models.sort(key=lambda m: -len(m._variables))
    for other in models[1:]:
        models[0].absorb(other)
    return models[0]


def _single(value):
    if len(value.terms) != 1 or list(value.terms.values()) != [1] or value.offset:
        raise TypeError("Expected an observed value, not a computed one")
    (v,) = value.terms
    return v

