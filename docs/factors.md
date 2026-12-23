# Factors

The true values behind noisy values are *unknowns*. What noisyvalue knows about
them is a product of *factors*. A factor is a nonnegative function of one or
more unknowns; the belief about all of them is every factor multiplied
together, rescaled to total 1.

| Factor | Says | Added by |
|---|---|---|
| `Likelihood` | a noisy measurement of a true value | `observe` |
| `Suppressed` | a noisy measurement was withheld for being small | absent Wikimedia rows |
| `Range` | a true value lies in a range | `assume_between` |
| `Prior` | how common each true value is | `assume_prior`, `assume_alike`, and constructors such as `NoisyInt.binomial(10, 0.5)` |
| `Linear` | a signed sum of true values lies in a range | `assume_sum`, `assume_sums`, `assume_equal` |

A flat prior is no factor at all. Computations such as `a - b` or
`noisy_max(a, b)` are not factors either: they are evaluated on draws of the
unknowns, and may be negative or anything else.

Several measurements of one unknown are simply several factors. For example, if
`a + b` is known to be 25, a measurement of `b` as 20 is also a measurement of
`a` as 5, so the two together are one unknown measured twice.

## Evidence, and randomness that comes after

A number drawn from a law whose parameters are themselves noisy, such as
`NoisyInt.binomial(count, 0.3)` or `NoisyFloat.gaussian(mean, 1)` with a noisy
`count` or `mean`, is not an unknown but a *draw*. With unknowns `x`, draws `z`
and results `y`, the model is

- `p(x)` proportional to the product of all factors
- `z` drawn from its law given `x`, one draw after another
- `y = f(x, z)`, computed

Nothing is observed about `z`, so it says nothing about `x`: summed over all `z`,
its probabilities are 1. The unknowns can therefore be solved for first, and on
their own.

This is why the limits of a draw are not a `Range`. In
`child = NoisyFloat.gaussian(parent, 1, low=0)` the limit describes how `child`
is generated, whatever `parent` is, and `parent` keeps its distribution. *Learning*
that an unrestricted `child` is at least 0 would make larger values of `parent`
more likely. Such evidence about a draw is not supported: `assume_between` and
the others refuse it.

The one other use of draws is a measurement whose noise has a noisy scale. With
a flat prior on the true value, the measurement says nothing about the scale, so
the noise can be drawn, and the true value is the measurement minus that.

## Values have factors, not distributions

Nothing gives one value a distribution of its own. Its distribution follows
from every factor connected to it, and so a flat prior on each of several values
is an opinion about their sum. Two dice:

```python
import numpy as np
import noisyvalue as nv
from noisyvalue import DiscreteGaussian, NoisyInt

die = (np.arange(1, 7), np.full(6, 1 / 6))
a = NoisyInt.observe(3, DiscreteGaussian, scale=1000)   # barely measured
b = NoisyInt.observe(3, DiscreteGaussian, scale=1000)
nv.assume_prior(a, die)
nv.assume_prior(b, die)
total = nv.sample_noisy_values(a + b, n=36000, rng=0)[0].draws
np.bincount(total)[2:] / 1000   # about 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1
```

Eighteen census blocks, each measured at 35 with noise of standard deviation 89
and known to be at least 0, imply a block group far larger than 18 × 35:

```python
blocks = [NoisyInt.observe(35, DiscreteGaussian, scale=89) for _ in range(18)]
for block in blocks:
    nv.assume_between(block, 0)
float(nv.sample_noisy_values(sum(blocks), n=4000, rng=0)[0].mean())   # about 1,530
```

Each block's posterior leans above its measurement, because of the limit at 0,
and eighteen such leans add up. With a precise measurement of the block group
(`assume_sum`), the total comes out right, but the flat prior still makes large
blocks look nearly impossible. A prior learned from many blocks
(`assume_alike`) fixes both. On real Vermont PL94 blocks linked to their
tracts, 95% intervals for held-out block groups covered the measured value 84%
of the time with flat priors and 92% with a learned prior.

## How factors are solved

A `Group` holds the unknowns that factors tie together, and the factors. Its
`Linear` factors must form a tree: following them from unknown to unknown never
leads back to the start. On a tree the posterior is exact, by message passing:
the factors of each unknown alone make a table of probabilities, and
the tables are combined along the sums. An assumption that would close a loop,
such as the row *and* column totals of one table, is refused.

An unknown with a single measurement or prior, and perhaps a range, is drawn from
that law directly, truncated to the range. That keeps the common case fast, and
works for continuous laws too. Assumed priors and sums need integer-valued noise.

Every assumption is checked before it is made: one that closes a loop or
contradicts what is known raises an error and changes nothing. A value takes
one prior; a second is refused, since priors multiply and repeating one would
count it twice.

::: noisyvalue.factors
