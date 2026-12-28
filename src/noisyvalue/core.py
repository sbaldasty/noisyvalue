from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, Self, TypeVar, overload

import numpy as np

from . import util
from .graph import Constant, Draw, Node, operate
from .groups import observed, random_source
from .laws import Binomial
from .laws import DiscreteGaussian
from .laws import DiscreteLaplace
from .laws import Gaussian
from .laws import Laplace
from .laws import Law
from .operations import compute_number, number

if TYPE_CHECKING:
    from .laws import Params
    from .operations import Real
    from .util import Seed

    # A number that may be noisy
    type Number = NoisyNumber | Real

    _V = TypeVar("_V", bound="NoisyValue")

    class _IntArithmetic(Protocol):
        """Whole with whole numbers, and otherwise not."""
        @overload
        def __call__(self, other: NoisyInt | int | np.integer) -> NoisyInt: ...  # type: ignore
        @overload
        def __call__(self, other: Number) -> NoisyFloat: ...


def _draw_one(law: type[Law], params: Params, low: Any, high: Any,
              rng: np.random.Generator) -> float:
    """One draw of `law` at concrete `params` in `[low, high]`, refusing the
    NaN that `sample` returns for an invalid parameter combination."""
    value = law.sample(params, rng, low=low, high=high).item()
    if np.isnan(value):
        raise ValueError(f"cannot draw from {law.describe(params)} in [{low}, {high}]")
    return value


def _plain_ends(low: Any, high: Any) -> tuple[Any, Any]:
    if isinstance(low, NoisyValue) or isinstance(high, NoisyValue):
        raise TypeError("The ends of a range of noise must be plain numbers")
    return low, high


def _from_law(cls: type[_V], law: type[Law], low: Real, high: Real, obs: Real | None, rng: Seed,
              **params: Number) -> _V:
    """A value of class `cls` drawn from `law` restricted to `[low, high]`,
    with parameters that may be noisy.  Unless `obs` is given it is drawn too,
    at the observed parameters."""
    low, high = _plain_ends(low, high)
    node = random_source(law, _roots(params), low, high)
    if obs is None:
        obs = _draw_one(law, _observed_params(law, params), low, high, util.generator(rng))
    return cls(obs, node)


def _roots(params: Mapping[str, Number]) -> dict[str, Node | Real]:
    return {k: v._root if isinstance(v, NoisyValue) else v for k, v in params.items()}


def _observed_params(law: type[Law], params: Mapping[str, Number]) -> Params:
    return law.Params(**{
        k: v._obs if isinstance(v, NoisyValue) else v for k, v in params.items()})


def _noise(law: type[Law], params: Mapping[str, Number]) -> tuple[dict[str, Any], Any, Any]:
    """The parameters of noise given by name, with `loc` 0 by default, and the
    ends of its range, which are given along with them."""
    if not (isinstance(law, type) and issubclass(law, Law)):
        raise TypeError(f"Expected a law such as Gaussian, got {law!r}")
    params = dict(params)
    low, high = _plain_ends(params.pop("low", -math.inf), params.pop("high", math.inf))
    if "loc" in {f.name for f in dataclasses.fields(law.Params)}:
        params.setdefault("loc", 0)
    return params, low, high


class NoisyValue:
    """An observation paired with a posterior over its true value.

    Every noisy value carries its full probabilistic provenance as a graph of
    `Node`s (see `graph.py`), so values built from one another stay correlated under joint
    sampling. Arithmetic on the subclasses composes the observed scalar and
    the graph in tandem. Use `sample_noisy_values` to draw from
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
    def __init__(self, obs: Any, root: Node) -> None:
        util.require_instance(Node, root)
        """`obs` is the observed scalar; `root` is the `Node` carrying its provenance."""
        self._obs = obs
        self._root = root

    def __repr__(self) -> str:
        """Show the observation, prefixed with `~` to mark it as noisy."""
        return f"~{self._obs}"

    def __float__(self) -> float:
        """The observed value as a `float`; the posterior is ignored."""
        return float(self._obs)

    def __int__(self) -> int:
        """The observed value as an `int`; the posterior is ignored."""
        return int(self._obs)

    def __bool__(self) -> bool:
        """Truth of the observed value; the posterior is ignored."""
        return bool(self._obs)

    def bin_op(self, x: Any, out_cls: type[_V], operation: str, rev: bool = False) -> _V:
        """The named operation (see `operations.py`) on this value and `x`."""
        if not isinstance(x, NoisyValue):
            x = self._lift_operand(x)
        lhs, rhs = (x, self) if rev else (self, x)
        return _combined(out_cls, operation, lhs, rhs)

    def unary_op(self, out_cls: type[_V], operation: str) -> _V:
        return _combined(out_cls, operation, self)

    @classmethod
    def _lift_operand(cls, value: Any) -> NoisyValue:
        """A plain operand of `bin_op` as a noisy value."""
        return cls.lift(value)

    @classmethod
    def lift(cls, value: Any, accept: type[NoisyValue] | None = None) -> Self:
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
        if not isinstance(accept, type) or not issubclass(accept, NoisyValue):  # type: ignore
            raise TypeError(f"Expected accept to be subclass of NoisyValue, got {accept!r}")
        # Of class `cls`, unless `accept` allows for others
        return value if isinstance(value, accept) else cls(value, Constant(value))  # type: ignore


def _combined(cls: type[_V], operation: str, *values: NoisyValue) -> _V:
    """The value of class `cls` given by an operation on noisy values, for the
    observations and the posterior alike."""
    return cls(compute_number(operation, *(v._obs for v in values)),
               operate(operation, *(v._root for v in values)))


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
    def __init__(self, obs: Real, root: Node) -> None:
        super().__init__(obs, root)

    @classmethod
    def observe(cls, obs: Real, noise: type[Law], /, **params: Number) -> Self:
        """A true value known only through the noisy number `obs`.

        Says that `obs` is the true value plus a draw of `noise`, with nothing
        else known about the true value (a flat prior). `noise` is a law such
        as `Gaussian`, with its parameters by name; `loc` defaults to 0 and
        the noise is unbounded unless `low` or `high` is given. Parameters may
        themselves be noisy values.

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
        params, low, high = _noise(noise, params)
        roots = _roots(params)
        if any(isinstance(v, Node) and not isinstance(v, Constant) for v in roots.values()):
            # With a flat prior, a measurement says nothing about how noisy it
            # was.  So the noise can be drawn, and the true value follows
            noise_drawn = Draw(noise, low=low, high=high, **roots)  # type: ignore
            return cls(obs, operate("subtract", obs, noise_drawn))
        # Whole-number noise around another number: the unknown stays whole
        whole = math.floor(obs) if noise.integer_valued else obs
        node = observed((whole, noise, roots), low=whole - high, high=whole - low)
        return cls(obs, node if whole == obs else operate("add", node, obs - whole))  # type: ignore

    @classmethod
    def draw(cls, true_value: Real, noise: type[Law], /, *, rng: Seed = None,
             **params: Number) -> Self:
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
        given, low, high = _noise(noise, params)
        error = _draw_one(
            noise, _observed_params(noise, given), low, high, util.generator(rng))
        return cls.observe(true_value + error, noise, **params)

    @classmethod
    def _lift_operand(cls, value: Any) -> NoisyValue:
        # By the operand's own type, so that 1.5 is not cut to an integer
        return (NoisyInt if is_int_like(value) else NoisyFloat).lift(value)

    def __abs__(self) -> Self:
        return self.unary_op(type(self), "absolute")

    def __add__(self, other: Number) -> NoisyInt | NoisyFloat:
        return self.bin_op(other, _numeric_result_cls(self, other), "add")

    def __radd__(self, other: Number) -> NoisyInt | NoisyFloat:
        return self.bin_op(other, _numeric_result_cls(self, other), "add", rev=True)

    def __sub__(self, other: Number) -> NoisyInt | NoisyFloat:
        return self.bin_op(other, _numeric_result_cls(self, other), "subtract")

    def __rsub__(self, other: Number) -> NoisyInt | NoisyFloat:
        return self.bin_op(other, _numeric_result_cls(self, other), "subtract", rev=True)

    def __mul__(self, other: Number) -> NoisyInt | NoisyFloat:
        return self.bin_op(other, _numeric_result_cls(self, other), "multiply")

    def __rmul__(self, other: Number) -> NoisyInt | NoisyFloat:
        return self.bin_op(other, _numeric_result_cls(self, other), "multiply", rev=True)

    def __truediv__(self, other: Number) -> NoisyFloat:
        return self.bin_op(other, NoisyFloat, "divide")

    def __rtruediv__(self, other: Number) -> NoisyFloat:
        return self.bin_op(other, NoisyFloat, "divide", rev=True)

    def __pow__(self, other: Number) -> NoisyFloat:
        return self.bin_op(other, NoisyFloat, "power")

    def __rpow__(self, other: Number) -> NoisyFloat:
        return self.bin_op(other, NoisyFloat, "power", rev=True)

    def __lt__(self, other: Number) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "less")

    def __le__(self, other: Number) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "less_equal")

    def __gt__(self, other: Number) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "greater")

    def __ge__(self, other: Number) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "greater_equal")

    def __eq__(self, other: Number) -> NoisyBool:  # type: ignore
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
        return self.bin_op(other, NoisyBool, "equal")

    def __ne__(self, other: Number) -> NoisyBool:  # type: ignore
        """Whether the two true values differ, as a `NoisyBool`.

        The complement of `==`; see `__eq__` for how equality is decided.

        Examples
        --------
        >>> from noisyvalue import NoisyInt
        >>> NoisyInt.binomial(2, 0.5, obs=1) != 1
        ~False
        """
        _refuse_boolean(other)
        return self.bin_op(other, NoisyBool, "not_equal")

    def guarded(self, guard: NoisyBool | bool, fallback: Real = math.nan) -> Self:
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
        fallback = number(fallback)
        return type(self)(
            self._obs if bool(guard) else fallback,
            operate("where", guard._root, self._root, fallback))


class NoisyFloat(NoisyNumber):
    """Real-valued noisy value, with `exp`, `log`, `sqrt` and rounding.

    Examples
    --------
    >>> from noisyvalue import NoisyFloat
    >>> NoisyFloat.gaussian(0, 1, obs=2.0).exp().log()
    ~2.0
    """
    _obs: float

    if TYPE_CHECKING:       # more precisely than for any `NoisyNumber`
        def __add__(self, other: Number) -> NoisyFloat: ...
        def __radd__(self, other: Number) -> NoisyFloat: ...
        def __sub__(self, other: Number) -> NoisyFloat: ...
        def __rsub__(self, other: Number) -> NoisyFloat: ...
        def __mul__(self, other: Number) -> NoisyFloat: ...
        def __rmul__(self, other: Number) -> NoisyFloat: ...

    def __init__(self, obs: Real, root: Node) -> None:
        super().__init__(float(obs), root)

    def exp(self) -> NoisyFloat:
        return self.unary_op(NoisyFloat, "exp")

    def log(self) -> NoisyFloat:
        return self.unary_op(NoisyFloat, "log")

    def round_nearest(self) -> NoisyInt:
        """Round to the nearest integer, with halves rounding up, as a `NoisyInt`."""
        return (self + 0.5).unary_op(NoisyInt, "floor")

    def sqrt(self) -> NoisyFloat:
        return self.unary_op(NoisyFloat, "sqrt")

    @classmethod
    def gaussian(cls, loc: Number, scale: Number, low: Real = -math.inf, high: Real = math.inf,
                 obs: Real | None = None, rng: Seed = None) -> Self:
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
        return _from_law(cls, Gaussian, low, high, obs, rng, loc=loc, scale=scale)

    @classmethod
    def laplace(cls, loc: Number, scale: Number, low: Real = -math.inf, high: Real = math.inf,
                obs: Real | None = None, rng: Seed = None) -> Self:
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
        return _from_law(cls, Laplace, low, high, obs, rng, loc=loc, scale=scale)


class NoisyInt(NoisyNumber):
    """Integer-valued noisy value, with constructors for discrete noise."""
    _obs: int

    if TYPE_CHECKING:       # more precisely than for any `NoisyNumber`
        __add__: _IntArithmetic  # type: ignore
        __radd__: _IntArithmetic  # type: ignore
        __sub__: _IntArithmetic  # type: ignore
        __rsub__: _IntArithmetic  # type: ignore
        __mul__: _IntArithmetic  # type: ignore
        __rmul__: _IntArithmetic  # type: ignore

    def __init__(self, obs: Real, root: Node) -> None:
        super().__init__(int(obs), root)

    def __index__(self) -> int:
        return self._obs

    @classmethod
    def observe(cls, obs: Real, noise: type[Law], /, **params: Number) -> Self:
        """As `NoisyNumber.observe`, for an integer plus integer-valued noise.

        Raises `ValueError` if `obs` is not a whole number or `noise` is a
        continuous law; use `NoisyFloat` for those.

        Examples
        --------
        >>> from noisyvalue import DiscreteGaussian, NoisyInt
        >>> NoisyInt.observe(72, DiscreteGaussian, scale=3)
        ~72
        """
        _noise(noise, params)
        if not noise.integer_valued:
            raise ValueError(
                f"{noise.__name__} noise is not integer-valued; use a "
                "discrete law, or NoisyFloat.observe")
        if int(obs) != float(obs):
            raise ValueError(f"Expected a whole number, got {obs}; use NoisyFloat.observe")
        return super().observe(int(obs), noise, **params)

    @classmethod
    def binomial(cls, n: Number, p: Number, obs: Real | None = None, rng: Seed = None) -> Self:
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
        if obs is None:
            obs = util.generator(rng).binomial(int(n), float(p))
        return cls(obs, random_source(Binomial, dict(trials=n._root, prob=p._root)))

    @classmethod
    def discrete_gaussian(cls, scale: Number, loc: Number = 0, low: Real = -math.inf,
                          high: Real = math.inf, obs: Real | None = None, rng: Seed = None) -> Self:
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
        return _from_law(cls, DiscreteGaussian, low, high, obs, rng, loc=loc, scale=scale)

    @classmethod
    def discrete_laplace(cls, scale: Number, loc: Number = 0, low: Real = -math.inf,
                         high: Real = math.inf, obs: Real | None = None, rng: Seed = None) -> Self:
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
        return _from_law(cls, DiscreteLaplace, low, high, obs, rng, loc=loc, scale=scale)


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
    _obs: bool

    def __init__(self, obs: Real | np.bool_, root: Node) -> None:
        super().__init__(bool(obs), root)

    @classmethod
    def lift(cls, value: Any, accept: type[NoisyValue] | None = None) -> Self:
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

    def __eq__(  # type: ignore
            self, other: NoisyBool | bool | np.bool_ | int) -> NoisyBool:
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
        return self.bin_op(other, NoisyBool, "equal")

    def __ne__(  # type: ignore
            self, other: NoisyBool | bool | np.bool_ | int) -> NoisyBool:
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
        return self.bin_op(other, NoisyBool, "not_equal")

    def __and__(self, other: NoisyBool | bool | np.bool_ | int) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "and")

    def __rand__(self, other: NoisyBool | bool | np.bool_ | int) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "and", rev=True)

    def __or__(self, other: NoisyBool | bool | np.bool_ | int) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "or")

    def __ror__(self, other: NoisyBool | bool | np.bool_ | int) -> NoisyBool:
        return self.bin_op(other, NoisyBool, "or", rev=True)

    def __invert__(self) -> NoisyBool:
        return self.unary_op(NoisyBool, "not")


def _plain_bool(value: Any) -> bool:
    """`value` as a `bool`, if it is one or is the number 0 or 1."""
    if np.ndim(value) == 0 and value in (True, False):
        return bool(value)
    raise TypeError(f"Expected a boolean, got {value!r}")


# NumPy counts True as 1, so a mixed comparison would be answered, if rarely
# as meant.

def _refuse_boolean(other: object) -> None:
    if isinstance(other, (NoisyBool, bool, np.bool_)):
        raise TypeError(f"Cannot compare a noisy number with the boolean {other!r}")


def _refuse_number(other: object) -> None:
    if isinstance(other, NoisyNumber):
        raise TypeError(f"Cannot compare a NoisyBool with the noisy number {other!r}")


def is_int_like(x: object) -> bool:
    """Whether `x` is a `NoisyInt` or a plain (non-bool) integer."""
    if isinstance(x, NoisyInt):
        return True
    if isinstance(x, NoisyValue):
        return False
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _numeric_result_cls(a: object, b: object) -> type[NoisyInt] | type[NoisyFloat]:
    return NoisyInt if is_int_like(a) and is_int_like(b) else NoisyFloat


def _fold_numbers(values: Sequence[Any], operation: str) -> NoisyInt | NoisyFloat:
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
        result = result.bin_op(value, _numeric_result_cls(result, value), operation)
    return result


def noisy_min(*values: Number | Iterable[Number]) -> NoisyInt | NoisyFloat:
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
    return _fold_numbers(values, "minimum")


def noisy_max(*values: Number | Iterable[Number]) -> NoisyInt | NoisyFloat:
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
    return _fold_numbers(values, "maximum")
