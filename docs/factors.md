# Factors

What noisyvalue knows about the random sources behind noisy values is a
product of *factors*. A factor is a nonnegative function of one or more
sources; the belief about all of them is every factor multiplied together,
rescaled to total 1.

| Factor | Says | Added by |
|---|---|---|
| a noise node's own law | how the released number was noised (the likelihood) | `observe` |
| `Range` | a true value lies in a range | `assume_between` |
| `Prior` | how common each true value is | `assume_prior`, `assume_alike` |
| `Linear` | a signed sum of true values lies in a range | `assume_sum`, `assume_sums`, `assume_equal` |

A flat prior is no factor at all. Computations such as `a - b` or
`noisy_max(a, b)` are not factors either: they are evaluated on draws of the
sources, and may be negative or anything else.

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

A `Group` holds the sources that factors tie together, and the factors. Its
`Linear` factors must form a tree: following them from source to source never
leads back to the start. On a tree the posterior is exact, by message passing:
each source's own law and one-source factors make a table of probabilities, and
the tables are combined along the sums. An assumption that would close a loop,
such as the row *and* column totals of one table, is refused.

A source whose only factors are ranges is drawn from its own law, truncated to
them, exactly as before factors existed. That keeps the common case fast, and
works for continuous laws too. Priors and sums need integer-valued noise.

Every assumption is checked before it is made: one that closes a loop or
contradicts what is known raises an error and changes nothing. A value takes
one prior; a second is refused, since priors multiply and repeating one would
count it twice.

::: noisyvalue.factors
