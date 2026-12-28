from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from numpy.random import Generator

if TYPE_CHECKING:
    # What `generator` makes a random generator from
    type Seed = (int | np.integer | Sequence[int] | np.random.SeedSequence
                 | np.random.BitGenerator | Generator | None)

    _T = TypeVar("_T")


def as_nonempty_tuple(xs: Sequence[Any], cls: type[_T]) -> tuple[_T, ...]:
    if len(xs) == 0:
        raise ValueError("Expected at least one item")
    return as_tuple(xs, cls)

def as_tuple(xs: Iterable[Any], cls: type[_T]) -> tuple[_T, ...]:
    if not all(isinstance(x, cls) for x in xs):
        raise TypeError(f"Expected all items to be {cls.__name__}")
    return tuple(xs)

def generator(rng: Seed) -> Generator:
    return rng if isinstance(rng, Generator) else np.random.default_rng(rng)

def require_instance(accept: type[_T], obj: object) -> _T:
    if not isinstance(obj, accept):
        raise TypeError(f"Expected {accept.__name__}, got {type(obj).__name__}")
    return obj

def require_subclass(accept: type[_T], cls: type) -> type[_T]:
    if not issubclass(cls, accept):
        raise TypeError(f"Expected {accept.__name__}, got {cls.__name__}")
    return cls
