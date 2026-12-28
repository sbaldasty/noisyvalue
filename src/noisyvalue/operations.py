"""The operations that noisy values can be combined with.

Each is a NumPy function under a name.  The same function computes the
observed value, every draw, and points of a quadrature grid, so they cannot
disagree, and the name is what a saved file records.  To add an operation,
add it to `OPERATIONS`.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Callable
from functools import reduce
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from fractions import Fraction

    # What `number` turns into a plain number.  Those are annotated as `float`,
    # which for type checkers includes `int` and `bool`.
    type Real = float | Fraction | np.integer | np.floating


def _folded(fn: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    """`fn`, of two arguments, as a function of any number of them."""
    return lambda *args: reduce(fn, args)


# "add", "and", "or", "minimum" and "maximum" take any number of arguments.
OPERATIONS: dict[str, Callable[..., Any]] = {
    "add": _folded(np.add),
    "subtract": np.subtract,
    "multiply": np.multiply,
    "divide": np.divide,
    "floor_divide": np.floor_divide,
    "remainder": np.remainder,
    # Integers to negative powers are an error in NumPy
    "power": lambda a, b: np.power(np.asarray(a, dtype=float), b),
    "absolute": np.absolute,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "floor": np.floor,
    "minimum": _folded(np.minimum),
    "maximum": _folded(np.maximum),
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "equal": np.equal,
    "not_equal": np.not_equal,
    "and": _folded(np.logical_and),
    "or": _folded(np.logical_or),
    "not": np.logical_not,
    "where": np.where,
}

# Between Python integers these are exact at any size, unlike NumPy's.
_EXACT: dict[str, Callable[..., Any]] = {
    "add": _folded(operator.add),
    "subtract": operator.sub,
    "multiply": operator.mul,
    "minimum": min,
    "maximum": max,
    "absolute": abs,
}


def number(x: object) -> float:
    """`x` as a plain `bool`, `int` or `float`.  Raises `TypeError` for
    anything but a real number, noisy values included."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Rational) and x.denominator == 1:
        return int(x)  # type: ignore
    if isinstance(x, numbers.Real):
        return float(x)
    raise TypeError(f"Expected a real number, got {x!r}")


def compute(operation: str, *args: Any) -> Any:
    """The named operation on NumPy arrays or numbers.  Impossible results,
    such as the logarithm of -1, are NaN or infinite, without a warning."""
    with np.errstate(all="ignore"):
        return OPERATIONS[operation](*args)


def compute_number(operation: str, *args: float) -> float:
    """The named operation on plain numbers, as a plain number: an `int` if
    all of them are and the result is whole."""
    whole = all(type(x) is int for x in args)
    if whole and operation in _EXACT:
        return _EXACT[operation](*args)
    result = compute(operation, *(float(x) if type(x) is int else x for x in args))
    result = number(np.asarray(result)[()])
    if whole and type(result) is float and math.isfinite(result) and result.is_integer():
        return int(result)
    return result
