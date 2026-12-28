"""What type checkers should make of the public API.  Checked by pyright, never run."""
from typing import assert_type

import numpy as np

import noisyvalue as nv
from noisyvalue import NoisyBool, NoisyFloat, NoisyInt


def arithmetic(i: NoisyInt, x: NoisyFloat, big: np.int64) -> None:
    assert_type(i + 1, NoisyInt)
    assert_type(1 - i, NoisyInt)
    assert_type(i * i, NoisyInt)
    assert_type(i + big, NoisyInt)
    assert_type(i + 1.5, NoisyFloat)
    assert_type(i + x, NoisyFloat)
    assert_type(x + i, NoisyFloat)
    assert_type(2 * x, NoisyFloat)
    assert_type(i / 2, NoisyFloat)
    assert_type(abs(i), NoisyInt)
    assert_type((x + 1).exp().round_nearest(), NoisyInt)


def comparisons(i: NoisyInt, x: NoisyFloat) -> None:
    assert_type(i > 3, NoisyBool)
    assert_type(i == 3, NoisyBool)
    assert_type(x != i, NoisyBool)
    assert_type((i > 3) & ~(x < 2), NoisyBool)
    assert_type(x.guarded(x > 0, 0), NoisyFloat)


def values(i: NoisyInt, x: NoisyFloat) -> None:
    assert_type(NoisyInt.observe(5, nv.DiscreteGaussian, scale=3), NoisyInt)
    assert_type(NoisyFloat.observe(5, nv.Gaussian, scale=x), NoisyFloat)
    assert_type(NoisyFloat.gaussian(i, 1.5, low=0, rng=0), NoisyFloat)
    assert_type(nv.copy(i), NoisyInt)
    assert_type(nv.copy(i, i), tuple[NoisyInt, ...])
    nv.assume_sum(100, [i, i, 3])
    nv.assume_sums({"a": i}, {"a": [i, i]})
    nv.assume_prior(i, (np.arange(3), [1, 1, 1]))
    nv.sample_noisy_values(i, x, i > x, rng=0)[0].credible_interval(0.9)


def mistakes(i: NoisyInt, x: NoisyFloat) -> None:
    i + "1"  # type: ignore
    (i > 3) < True  # type: ignore
    i.exp()  # type: ignore
    nv.assume_between(3, 0, 1)  # type: ignore
    nv.assume_sum(i, x)  # type: ignore
