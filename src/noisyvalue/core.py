import dataclasses
import operator as op
import sympy as sp
import numpy as np

from sympy import Abs
from sympy import And
from sympy import Eq
from sympy import Max
from sympy import Min
from sympy import Ne
from sympy import Not
from sympy import Or
from sympy import Piecewise
from sympy import Pow
from sympy import Rational
from sympy import sympify

from . import util
from .graph import DerivedNode
from .graph import Node
from .graph import NoiseNode
from .groups import bounded, range_of
from .laws import Binomial
from .laws import DiscreteGaussian
from .laws import DiscreteLaplace
from .laws import Gaussian
from .laws import Laplace
from .laws import Law
from .laws import LocationScale


def _draw_one(node, params, rng):
    """One draw of `node` at concrete `params`, within its range, refusing
    the NaN that `sample` returns for an invalid parameter combination."""
    low, high = range_of(node)
    value = node.law.sample(params, rng, low=low, high=high).item()
    if np.isnan(value):
        raise ValueError(f"cannot draw from {node.law.describe(params)} in [{low}, {high}]")
    return value


def _truncated(law, low=-sp.oo, high=sp.oo, **params):
    """A new noise node for `law`, restricted to `[low, high]`: a range
    factor, since laws have no bounds of their own."""
    ends = []
    for end in (low, high):
        if isinstance(end, NoisyValue) or sympify(end).free_symbols:
            raise TypeError("The ends of a range of noise must be plain numbers")
        ends.append(sympify(end))
    return bounded(NoiseNode(law, **params), *ends)


# What a law's parameters default to when noise is described by name.
_NOISE_DEFAULTS = {"loc": 0, "low": -sp.oo, "high": sp.oo}


def _noise_node(noise, params):
    """The node for noise given as a law and its parameters, or as a node.
    `low` and `high`, unless the law has such parameters, restrict it."""
    if isinstance(noise, NoiseNode):
        if params:
            raise TypeError("A NoiseNode already has its parameters")
        return noise
    if not (isinstance(noise, type) and issubclass(noise, Law)):
        raise TypeError(f"Expected a law such as Gaussian, got {noise!r}")
    names = {f.name for f in dataclasses.fields(noise.Params)}
    defaults = {k: v for k, v in _NOISE_DEFAULTS.items() if k in names}
    params = {k: v._root if isinstance(v, NoisyValue) else v for k, v in params.items()}
    params = {**defaults, **params}
    if {"low", "high"} & names:
        return NoiseNode(noise, **params)
    return _truncated(noise, **params)


class NoisyValue:
    """An observation paired with a symbolic posterior over its true value.

    Every noisy value carries its full probabilistic provenance as a DAG of
    `Node`s, so values built from one another stay correlated under joint
    sampling. Arithmetic on the subclasses composes the observed scalar and
    the symbolic expression in tandem. Use `sample_noisy_values` to draw from
    the posterior.

    Examples
    --------
    >>> from noisyvalue import NoisyFloat, sample_noisy_values
    >>> x = NoisyFloat.gaussian(10, 2, obs=11.5)
    >>> y = 2 * x + 1
    >>> y
    ~24.0
    >>> sample_noisy_values(y, n=1000, rng=0)[0].draws.shape
    (1000,)
    """
    def __init__(self, obs, root):
        util.require_instance(Node, root)
        """`obs` is the observed scalar; `root` is the `Node` carrying its provenance."""
        self._obs = obs
        self._root = root

    def __repr__(self):
        """Show the observation, prefixed with `~` to mark it as noisy."""
        return f"~{self._obs}"

    def __float__(self):
        """The observed value as a `float`; the posterior is ignored."""
        return float(self._obs)

    def __int__(self):
        """The observed value as an `int`; the posterior is ignored."""
        return int(self._obs)

    def __bool__(self):
        """Truth of the observed value; the posterior is ignored."""
        return bool(self._obs)

    @property
    def expr(self):
        """The SymPy expression for this value in terms of its nodes' symbols."""
        return self._root.expr

    def bin_op(self, x, out_cls, obs_op, expr_op=None, rev=False):
        x = type(self).lift(x, accept=NoisyValue)
        lhs = x if rev else self
        rhs = self if rev else x

        if expr_op is None:
            expr_op = obs_op

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            obs = obs_op(lhs._obs, rhs._obs)

        expr = expr_op(lhs.expr, rhs.expr)
        root = DerivedNode.operational(expr, deps=[lhs._root, rhs._root])
        return out_cls(obs, root)

    def unary_op(self, out_cls, obs_op, expr_op):
        root = DerivedNode.operational(expr_op(self.expr), deps=[self._root])
        return out_cls(obs_op(self._obs), root)

    @classmethod
    def lift(cls, value, accept=None):
        """Wrap a plain `value` as a constant of this class.

        A value that is already an instance of `accept` (default `cls`) is
        returned unchanged. Raises `TypeError` if `accept` is not a
        `NoisyValue` subclass.

        Examples
        --------
        >>> from noisyvalue import NoisyFloat
        >>> NoisyFloat.lift(3)
        ~3.0
        """
        accept = cls if accept is None else accept
        if not isinstance(accept, type) or not issubclass(accept, NoisyValue):
            raise TypeError(f"Expected accept to be subclass of NoisyValue, got {accept!r}")
        return value if isinstance(value, accept) else cls(value, DerivedNode(value))


class NoisyNumber(NoisyValue):
    """Numeric noisy value: supports arithmetic, comparisons and `guarded`.

    Operations between two integers stay integer (`NoisyInt`), except true
    division and powers, which give `NoisyFloat`. Comparisons give `NoisyBool`.

    Examples
    --------
    >>> from noisyvalue import NoisyInt
    >>> count = NoisyInt.binomial(10, 0.5, obs=4)
    >>> type(count + 1).__name__, type(count + 1.5).__name__
    ('NoisyInt', 'NoisyFloat')
    >>> count / 2
    ~2.0
    >>> count > 3
    ~True
    """
    def __init__(self, obs, root):
        super().__init__(obs, root)

    @classmethod
    def observe(cls, obs, noise, /, **params):
        """A true value known only through the noisy number `obs`.

        Says that `obs` is the true value plus a draw of `noise`, with nothing
        else known about the true value (a flat prior). `noise` is a law such
        as `Gaussian`, with its parameters by name; `loc` defaults to 0 and
        the noise is unbounded unless `low` or `high` is given. Parameters may
        themselves be noisy values. A `NoiseNode` is accepted in place of a
        law and its parameters.

        `low` and `high` here bound the *noise*. To bound the true value, use
        `assume_between` afterwards.

        Examples
        --------
        >>> from noisyvalue import Gaussian, NoisyFloat, sample_noisy_values
        >>> x = NoisyFloat.observe(5.0, Gaussian, scale=2)
        >>> x
        ~5.0
        >>> lo, hi = sample_noisy_values(x, n=20000, rng=0)[0].credible_interval(0.95)
        >>> round(float(lo), 1), round(float(hi), 1)
        (1.1, 8.9)
        """
        node = _noise_node(noise, params)
        return cls(obs, DerivedNode(sympify(obs) - node.expr, deps=(node,)))

    @classmethod
    def draw(cls, true_value, noise, /, *, rng=None, **params):
        """Simulate an observation of `true_value` and interpret it via `observe`.

        The observation is `true_value` plus a draw of `noise`, which is given
        as for `observe`. `rng` is a seed or generator, as accepted by
        `util.generator`. The result does not remember `true_value`.

        Examples
        --------
        >>> from noisyvalue import Gaussian, NoisyFloat
        >>> NoisyFloat.draw(3.0, Gaussian, scale=1, rng=1)
        ~3.345584192064786
        """
        node = _noise_node(noise, params)
        concrete = node.params.replace(
            **{k: v._obs for k, v in params.items() if isinstance(v, NoisyValue)})
        noise = _draw_one(node, concrete, util.generator(rng))
        return cls.observe(true_value + noise, node)

    def __abs__(self):
        return self.unary_op(type(self), abs, Abs)

    def __add__(self, other):
        return self.bin_op(other, _numeric_result_cls(self, other), op.add)

    def __radd__(self, other):
        return self.bin_op(other, _numeric_result_cls(self, other), op.add, rev=True)

    def __sub__(self, other):
        return self.bin_op(other, _numeric_result_cls(self, other), op.sub)

    def __rsub__(self, other):
        return self.bin_op(other, _numeric_result_cls(self, other), op.sub, rev=True)

    def __mul__(self, other):
        return self.bin_op(other, _numeric_result_cls(self, other), op.mul)

    def __rmul__(self, other):
        return self.bin_op(other, _numeric_result_cls(self, other), op.mul, rev=True)

    def __truediv__(self, other):
        return self.bin_op(other, NoisyFloat, np.divide, op.truediv)

    def __rtruediv__(self, other):
        return self.bin_op(other, NoisyFloat, np.divide, op.truediv, rev=True)

    def __pow__(self, other):
        return self.bin_op(other, NoisyFloat, np.power, Pow)

    def __rpow__(self, other):
        return self.bin_op(other, NoisyFloat, np.power, Pow, rev=True)

    def __lt__(self, other):
        return self.bin_op(other, NoisyBool, op.lt)

    def __le__(self, other):
        return self.bin_op(other, NoisyBool, op.le)

    def __gt__(self, other):
        return self.bin_op(other, NoisyBool, op.gt)

    def __ge__(self, other):
        return self.bin_op(other, NoisyBool, op.ge)

    # `op.eq` on SymPy expressions asks whether they are the same formula and
    # answers with a plain bool, so the symbolic side needs `Eq` / `Ne`.

    def __eq__(self, other):
        """Whether the two true values are equal, as a `NoisyBool`.

        The observation compares the observed numbers; the posterior gives the
        probability that the true values coincide, as with the other
        comparisons. Integers can coincide by chance, and so can floats with
        point masses, such as `noisy_max(x, 0)`. Independent continuous values
        are equal with probability zero, while a value always equals itself.

        The comparison is exact, so rounding error counts as a difference:
        `x.exp().log() == x` is false in many draws. To compare computed
        floats, use a tolerance, as in `abs(x - y) < 1e-9`.

        Because `==` does not return a plain `bool`, noisy values are
        unhashable: they cannot be dictionary keys or set members. Raises
        `TypeError` if `other` is a `NoisyBool` or a plain `bool`.

        Examples
        --------
        >>> from noisyvalue import NoisyInt, sample_noisy_values
        >>> count = NoisyInt.binomial(2, 0.5, obs=1)
        >>> count == 1
        ~True
        >>> batch = sample_noisy_values(count == 1, n=20000, rng=0)[0]
        >>> round(float(batch.mean()), 1)
        0.5
        """
        _refuse_boolean(other)
        return self.bin_op(other, NoisyBool, op.eq, Eq)

    def __ne__(self, other):
        """Whether the two true values differ, as a `NoisyBool`.

        The complement of `==`; see `__eq__` for how equality is decided.

        Examples
        --------
        >>> from noisyvalue import NoisyInt
        >>> NoisyInt.binomial(2, 0.5, obs=1) != 1
        ~False
        """
        _refuse_boolean(other)
        return self.bin_op(other, NoisyBool, op.ne, Ne)

    def guarded(self, guard, fallback=sp.nan):
        """Restrict this value to the event `guard`.

        Where `guard` (a `NoisyBool` or plain bool) holds the result equals this
        value; elsewhere it equals `fallback`. The observation is `fallback` if
        the observed guard is false.

        Examples
        --------
        >>> from noisyvalue import NoisyFloat
        >>> x = NoisyFloat.gaussian(0, 1, obs=2.0)
        >>> x.guarded(x > 0, fallback=0)
        ~2.0
        >>> x.guarded(x < 0, fallback=0)
        ~0.0
        """
        guard = NoisyBool.lift(guard)
        fallback = sympify(fallback)

        obs = self._obs if bool(guard) else fallback
        expr = Piecewise(
            (self.expr, guard.expr),
            (fallback, True))

        root = DerivedNode.operational(expr, deps=[self._root, guard._root])
        return type(self)(obs, root)


class NoisyFloat(NoisyNumber):
    """Real-valued noisy value, with `exp`, `log`, `sqrt` and rounding.

    Examples
    --------
    >>> from noisyvalue import NoisyFloat
    >>> NoisyFloat.gaussian(0, 1, obs=2.0).exp().log()
    ~2.0
    """
    def __init__(self, obs, root):
        super().__init__(float(obs), root)

    def exp(self):
        return self.unary_op(NoisyFloat, np.exp, sp.exp)

    def log(self):
        return self.unary_op(NoisyFloat, np.log, sp.log)

    def round_nearest(self):
        """Round to the nearest integer, with halves rounding up, as a `NoisyInt`."""
        obs = np.floor(self._obs + 0.5)
        expr = sp.floor(self.expr + Rational(1, 2))
        root = DerivedNode.operational(expr, deps=[self._root])
        return NoisyInt(obs, root)

    def sqrt(self):
        return self.unary_op(NoisyFloat, np.sqrt, sp.sqrt)

    @classmethod
    def gaussian(cls, loc, scale, low=-sp.oo, high=sp.oo, obs=None, rng=None):
        """A normally distributed noisy value, optionally truncated to `[low, high]`.

        `loc` and `scale` may be numbers or noisy values, giving hierarchical
        noise. If `obs` is omitted it is drawn using `rng`.

        Examples
        --------
        >>> from noisyvalue import NoisyFloat
        >>> NoisyFloat.gaussian(0, 1, obs=0.3)
        ~0.3
        >>> float(NoisyFloat.gaussian(0, 1, low=0, rng=0)) >= 0
        True
        """
        loc = NoisyFloat.lift(loc)
        scale = NoisyFloat.lift(scale)
        node = _truncated(Gaussian, low, high, loc=loc._root, scale=scale._root)
        if obs is None:
            obs = _draw_one(
                node, LocationScale(loc=float(loc), scale=float(scale)), util.generator(rng))
        return cls(obs, node)

    @classmethod
    def laplace(cls, loc, scale, low=-sp.oo, high=sp.oo, obs=None, rng=None):
        """A Laplace distributed noisy value, optionally truncated to `[low, high]`.

        `loc` and `scale` may be numbers or noisy values, giving hierarchical
        noise. If `obs` is omitted it is drawn using `rng`.

        Examples
        --------
        >>> from noisyvalue import NoisyFloat
        >>> NoisyFloat.laplace(0, 1, low=0, obs=0.5)
        ~0.5
        """
        loc = NoisyFloat.lift(loc)
        scale = NoisyFloat.lift(scale)
        node = _truncated(Laplace, low, high, loc=loc._root, scale=scale._root)
        if obs is None:
            obs = _draw_one(
                node, LocationScale(loc=float(loc), scale=float(scale)), util.generator(rng))
        return cls(obs, node)


class NoisyInt(NoisyNumber):
    """Integer-valued noisy value, with constructors for discrete noise."""
    def __init__(self, obs, root):
        super().__init__(int(obs), root)

    def __index__(self):
        return self._obs

    @classmethod
    def observe(cls, obs, noise, /, **params):
        """As `NoisyNumber.observe`, for an integer plus integer-valued noise.

        Raises `ValueError` if `obs` is not a whole number or `noise` is a
        continuous law; use `NoisyFloat` for those.

        Examples
        --------
        >>> from noisyvalue import DiscreteGaussian, NoisyInt
        >>> NoisyInt.observe(72, DiscreteGaussian, scale=3)
        ~72
        """
        node = _noise_node(noise, params)
        if not node.law.integer_valued:
            raise ValueError(
                f"{node.law.__name__} noise is not integer-valued; use a "
                "discrete law, or NoisyFloat.observe")
        if int(obs) != float(obs):
            raise ValueError(f"Expected a whole number, got {obs}; use NoisyFloat.observe")
        return super().observe(int(obs), node)

    @classmethod
    def binomial(cls, n, p, obs=None, rng=None):
        """A binomial noisy value: successes in `n` trials of probability `p`.

        `n` and `p` may be numbers or noisy values. If `obs` is omitted it is
        drawn using `rng`.

        Examples
        --------
        >>> from noisyvalue import NoisyInt
        >>> NoisyInt.binomial(10, 0.5, obs=4)
        ~4
        >>> 0 <= int(NoisyInt.binomial(10, 0.5, rng=0)) <= 10
        True
        """
        n = NoisyInt.lift(n)
        p = NoisyFloat.lift(p)
        node = NoiseNode(Binomial, trials=n._root, prob=p._root)
        if obs is None:
            rng = util.generator(rng)
            obs = rng.binomial(int(n), float(p))
        return cls(obs, node)

    @classmethod
    def discrete_gaussian(cls, scale, loc=sp.Integer(0), low=-sp.oo, high=sp.oo, obs=None, rng=None):
        """A discrete Gaussian noisy value on the integers, optionally truncated to `[low, high]`.

        `scale` may be a number or a noisy value. If `obs` is omitted it is
        drawn using `rng`.

        Examples
        --------
        >>> from noisyvalue import NoisyInt
        >>> NoisyInt.discrete_gaussian(3, obs=2)
        ~2
        """
        scale = NoisyFloat.lift(scale)
        node = _truncated(DiscreteGaussian, low, high, loc=loc, scale=scale._root)
        if obs is None:
            obs = int(_draw_one(
                node, LocationScale(loc=loc, scale=float(scale)), util.generator(rng)))
        return cls(obs, node)

    @classmethod
    def discrete_laplace(cls, scale, loc=sp.Integer(0), low=-sp.oo, high=sp.oo, obs=None, rng=None):
        """A discrete Laplace noisy value on the integers, optionally truncated to `[low, high]`.

        `scale` may be a number or a noisy value. If `obs` is omitted it is
        drawn using `rng`.

        Examples
        --------
        >>> from noisyvalue import NoisyInt
        >>> NoisyInt.discrete_laplace(2, obs=-1)
        ~-1
        """
        scale = NoisyFloat.lift(scale)
        node = _truncated(DiscreteLaplace, low, high, loc=loc, scale=scale._root)
        if obs is None:
            obs = int(_draw_one(
                node, LocationScale(loc=loc, scale=float(scale)), util.generator(rng)))
        return cls(obs, node)


class NoisyBool(NoisyValue):
    """Boolean noisy value, combined with `&`, `|` and `~`.

    `==` and `!=` ask whether two events agree or disagree, giving another
    `NoisyBool`. There is no ordering, so `<` and the like raise `TypeError`.

    Examples
    --------
    >>> from noisyvalue import NoisyFloat
    >>> x = NoisyFloat.gaussian(0, 1, obs=2.0)
    >>> (x > 0) & ~(x > 5)
    ~True
    >>> (x > 0) == (x > 5)
    ~False
    """
    def __init__(self, obs, root):
        super().__init__(bool(obs), root)

    @classmethod
    def lift(cls, value, accept=None):
        """Wrap a plain boolean, or the number 0 or 1, as a constant `NoisyBool`.

        A value that is already an instance of `accept` (default `cls`) is
        returned unchanged. Raises `TypeError` for anything else.

        Examples
        --------
        >>> from noisyvalue import NoisyBool
        >>> NoisyBool.lift(True)
        ~True
        """
        if not isinstance(value, NoisyValue):
            value = _plain_bool(value)
        return super().lift(value, accept=accept)

    def __eq__(self, other):
        """Whether two events agree: both hold or neither does.

        The observation compares the observed truth values; the posterior
        gives the probability that the true ones agree. Comparing with a plain
        `True` gives an event equivalent to this one. Raises `TypeError` if
        `other` is a number other than 0 or 1, noisy or not.

        As for numbers, defining `==` this way makes a `NoisyBool` unhashable.

        Examples
        --------
        >>> from noisyvalue import NoisyFloat, sample_noisy_values
        >>> x = NoisyFloat.gaussian(0, 1, obs=1.0)
        >>> y = NoisyFloat.gaussian(0, 1, obs=-2.0)
        >>> same_sign = (x > 0) == (y > 0)
        >>> same_sign
        ~False
        >>> batch = sample_noisy_values(same_sign, n=20000, rng=0)[0]
        >>> round(float(batch.mean()), 1)
        0.5
        """
        _refuse_number(other)
        return self.bin_op(other, NoisyBool, op.eq, Eq)

    def __ne__(self, other):
        """Whether exactly one of two events holds (exclusive or).

        The complement of `==`; see `__eq__`.

        Examples
        --------
        >>> from noisyvalue import NoisyFloat
        >>> x = NoisyFloat.gaussian(0, 1, obs=2.0)
        >>> (x > 0) != (x > 5)
        ~True
        """
        _refuse_number(other)
        return self.bin_op(other, NoisyBool, op.ne, Ne)

    def __and__(self, other):
        return self.bin_op(other, NoisyBool, op.and_, And)

    def __rand__(self, other):
        return self.bin_op(other, NoisyBool, op.and_, And, rev=True)

    def __or__(self, other):
        return self.bin_op(other, NoisyBool, op.or_, Or)

    def __ror__(self, other):
        return self.bin_op(other, NoisyBool, op.or_, Or, rev=True)

    def __invert__(self):
        return self.unary_op(NoisyBool, op.not_, Not)


def _plain_bool(value):
    """`value` as a `bool`, if it is one or is the number 0 or 1."""
    if np.ndim(value) == 0 and value in (True, False):
        return bool(value)
    raise TypeError(f"Expected a boolean, got {value!r}")


# SymPy never counts a number as equal to a boolean, so a mixed comparison
# would look reasonable in the observation and be false in every draw.

def _refuse_boolean(other):
    if isinstance(other, (NoisyBool, bool, np.bool_)):
        raise TypeError(f"Cannot compare a noisy number with the boolean {other!r}")


def _refuse_number(other):
    if isinstance(other, NoisyNumber):
        raise TypeError(f"Cannot compare a NoisyBool with the noisy number {other!r}")


def is_int_like(x):
    """Whether `x` is a `NoisyInt` or a plain (non-bool) integer."""
    if isinstance(x, NoisyInt):
        return True
    if isinstance(x, NoisyValue):
        return False
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _numeric_result_cls(a, b):
    return NoisyInt if is_int_like(a) and is_int_like(b) else NoisyFloat


def _fold_numbers(values, op):
    # Accept either several values or one iterable
    if len(values) == 1:
        try:
            values = tuple(values[0])
        except TypeError:
            pass
    if not values:
        raise ValueError("Requires at least one value")

    # Lift everything first so a plain float is never coerced to the int type
    values = [(NoisyInt if is_int_like(v) else NoisyFloat).lift(v, accept=NoisyNumber)
              for v in values]
    result = values[0]
    for value in values[1:]:
        result = result.bin_op(value, _numeric_result_cls(result, value), op)
    return result


def noisy_min(*values):
    """Minimum of noisy values, as a new noisy value.

    Accepts several values or a single iterable, like the built-in `min`.
    The posterior of the result reflects the uncertainty about which
    input is smallest, not just the observed winner. The result is a
    `NoisyInt` if every input is an integer, otherwise a `NoisyFloat`.
    Raises `ValueError` if there are no inputs.

    Examples
    --------
    >>> from noisyvalue import NoisyInt, noisy_min
    >>> a = NoisyInt.discrete_gaussian(3, obs=2)
    >>> noisy_min(a, 5)
    ~2
    >>> noisy_min([a, 5.5])
    ~2.0
    """
    return _fold_numbers(values, Min)


def noisy_max(*values):
    """Maximum of noisy values, as a new noisy value.

    Accepts several values or a single iterable, like the built-in `max`.
    The posterior of the result reflects the uncertainty about which
    input is largest, not just the observed winner. The result is a
    `NoisyInt` if every input is an integer, otherwise a `NoisyFloat`.
    Raises `ValueError` if there are no inputs.

    Examples
    --------
    >>> from noisyvalue import NoisyInt, noisy_max
    >>> a = NoisyInt.discrete_gaussian(3, obs=2)
    >>> noisy_max(a, 5)
    ~5
    >>> noisy_max([a, 5.5])
    ~5.5
    """
    return _fold_numbers(values, Max)
