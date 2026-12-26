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
| `Conditional` | how common each true value is, given another unknown | `assume_shared_size` |
| `Flat` | every value is equally likely, by choice | `assume_flat` |
| `Linear` | a signed sum of true values lies in a range | `assume_sum`, `assume_sums`, `assume_equal` |

`Flat` is constant and changes no distribution; it records a decision (see below).
Computations such as `a - b` or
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

A `Conditional` looks similar, but is for the opposite case: a count whose prior depends on
another unknown, and that *is* observed. Say that the people of each age in a city block have
a prior that depends on the block's size, which nobody measured. Many adults make a
large size likely, and that makes more children likely. `assume_shared_size` says this. The size is an
unknown like any other, with a `Prior` of its own, and each count has a `Conditional`.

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
nv.assume_flat(*blocks)
float(nv.sample_noisy_values(sum(blocks), n=4000, rng=0)[0].mean())   # about 1,530
```

Each block's posterior leans above its measurement, because of the limit at 0,
and eighteen such leans add up. With a precise measurement of the block group
(`assume_sum`), the total comes out right, but the flat prior still makes large
blocks look nearly impossible. A prior learned from many blocks
(`assume_alike`) fixes both.

So a flat prior is never assumed silently where this can happen: computing
something from several values that have limits but no prior is an error until you
choose one, with `assume_alike`, `assume_prior`, or as here `assume_flat`. Limits
more than five noise scales from the measurement do not count, and nor does a
single value by itself (`priors.py`).

On real Vermont PL94 blocks linked to their
tracts, 95% intervals for held-out block groups covered the measured value 84%
of the time with flat priors and 92% with a learned prior.

## How factors are solved

A `Group` holds the unknowns that factors tie together, and the factors.
Different groups are independent, so each is solved on its own, by the first
solver that accepts it:

| Solver | Accepts | How |
|---|---|---|
| `direct` | one unknown with one law, and perhaps a range | draws from that law, restricted to the range |
| `gaussian` | `Gaussian` unknowns tied by exact sums, which may overlap | linear algebra |
| `tree` | whole numbers tied by sums or ranges of sums that nest like a tree | tables of probabilities, combined along the sums |
| `mixture` | the same, with priors that depend on a few other unknowns | the tree solver, once for each value of those, weighted by how probable each makes the measurements |

All four are exact, up to rounding and the far tails that tables leave out.
Nothing falls back on an approximation by itself. If the counts of one table are
tied to both its row *and* its column totals, for example, sampling them is an
error that gives the reason of each solver: only the tree solver takes whole
numbers, and those sums do not nest.

An approximation can be permitted where values are computed, as in
`sample_noisy_values(x, approximate=True)`. Assumptions only say what is known, so
they do not mention it. If no exact solver accepts a group, the `continuous`
solver then treats discrete Gaussian noise as continuous
and uses the same linear algebra as `gaussian`. Means and intervals come out
nearly right for noise of scale 0.8 or more, and sums hold in every draw. But draws
are no longer whole numbers, so `x == y` and `x > 5` should not be relied on. It
refuses ranges such as "at least 0", rather than ignore them.

The `propagation` solver is for priors that depend on other unknowns, where sums overlap or there
are too many combinations of values to try. It puts a Gaussian in the place of the priors that share an unknown,
chosen to give the same means and covariances, and repeats that until nothing changes. In
about 700 small random cases that the mixture solver can do exactly, means were nearly always within 0.1 standard
deviations, and standard deviations mostly within 15%, at worst 40% too large. It refuses an exact sum of fewer than five such
values, for which it can be far too certain. Its draws are not whole numbers, and can go below 0.

The `nested propagation` solver does the same for areas within areas, such as all blocks of a
county. It works on one block at a time, and does the careful calculation only for cells that
their priors do not nearly fix, about 30 of 252 in a Census block.

`nv.explain(x, y)` shows how values would be computed:

```text
tree solver, exact: 2 unknowns in 1 independent group
direct solver, exact: 1 unknown in 1 independent group
then, given the unknowns: 1 draw
```

The stages feed each other in one direction. Solved unknowns become the
parameters of draws, draws become the parameters of further draws, and
operations are computed on all of them. What travels is draws, not
distributions, and nothing travels back, because nothing is observed about a
draw.

## Many groups at once

Groups that differ only by a shift, such as a thousand cells with the same noise,
are drawn in one NumPy call. Where many groups also have the same sums, as census
blocks do, a `Block` stores each as an array of its measurements, and all of them
share the rest. That is only a way to store and compute: the unknowns are the same
scalars with the same factors, and an assumption about one of them turns its
block into an ordinary group.

## Areas within areas

Blocks add up to their block group, those to a tract, and so on, and each area is
measured by itself. All of a state is then one group, too large to solve at once. A
`Nested` group keeps the areas apart as *units*, tied only through some of their numbers, the
*links*: the total, or every cell of a table such as race by age. `NestedSolver` goes
through them in three steps:

1. Solve each unit by itself, which gives an estimate of its links.
2. Go up the tree: combine the estimate of each unit's links with the sum of those inside it.
3. Go down: given the links of the area around them, share out what the units inside
   differ from it, more to those known less precisely.

With several links, "how precisely" is a matrix of covariances. It does not depend on
the numbers observed, so units that were measured alike share it.

The rest of a unit then follows its links. For Gaussian noise this gives exactly what
solving for everything at once would, in time proportional to the number of units.

## What is checked

Every assumption is checked before it is made: one that no solver can handle, not even approximately, or
that contradicts what is known, raises an error and changes nothing. A value
takes one prior; a second is refused, since priors multiply and repeating one
would count it twice.

## Rewriting graphs

A graph can be rewritten into one that takes less work, in two senses:

- **The same function.** `x - x` is 0 in every draw, whatever `x` is. Such a
  rewrite is about one expression, holds forever, and can be made at any time.
- **The same distribution.** If `x` and `y` are independent Gaussians, `x + y` can be
  replaced by a single Gaussian `w`. No draw of `w` is a sum of draws of `x` and `y`;
  only the distribution agrees. That is wrong as soon as `x` is also wanted by
  itself, or something is assumed about it later.

So the second kind is only made while planning a computation, when everything
that is wanted together is known, and never changes a value (`rewrites.py`).

::: noisyvalue.factors
