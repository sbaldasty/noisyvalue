# Factors (prototype)

`noisyvalue.factors` is an experiment in describing what we know as *factors*.
It sits beside `observe` and the `assume_*` functions and does not interact
with noisy values.

A **variable** is an unknown integer. A **factor** is a nonnegative function of
one or more variables. What is believed about all the variables together is the
product of every factor, rescaled to total 1. Each thing noisyvalue can say is
one kind of factor:

| Factor | Says | Today's counterpart |
|---|---|---|
| `Measured(x, obs, law, **params)` | `obs` was released after adding noise | `NoisyInt.observe` |
| `Between(x, low, high)` | the true value is in a range | `assume_between` |
| `Prior(x, pmf)` | how common each value is | none: always flat |
| `Sum(total, parts)`, `Equal(a, b)`, `Linear(terms, low, high)` | a signed sum lies in a range | `assume_sum`, `assume_equal` |

A flat prior is no factor at all.

## Variables have factors, not distributions

```python
import math
import numpy as np
from noisyvalue import DiscreteGaussian
from noisyvalue.factors import Model, Measured, Between, Prior, Sum, Pmf, learn_prior

m = Model()
a, b, total = m.variable("a"), m.variable("b"), m.variable("total")
die = Pmf(np.arange(1, 7), np.full(6, 1 / 6))
m.add(Prior(a, die), Prior(b, die), Sum(total, [a, b]))
m.marginal(total)       # 2 to 12, with 7 the most likely
```

`total` has no factor of its own, yet its marginal is far from flat: the
factors on its parts decide it. The same happens to a block group whose blocks
each have a flat prior and a lower limit of 0:

```python
m = Model()
blocks = m.variables("block", 18)
group = m.variable("block_group")
for block in blocks:
    m.add(Measured(block, 35, DiscreteGaussian, scale=89), Between(block, 0, math.inf))
m.add(Sum(group, blocks))
m.marginal(group)       # mean about 1,530, though every block was measured at 35

m.add(Measured(group, 630, DiscreteGaussian, scale=1.75))
m.marginal(group)       # 630 ± 1.75: the precise measurement wins
m.marginal(blocks[0]).probability(200)   # about 0.0003: large blocks look nearly impossible
```

## A learned prior is one more factor

`learn_prior` finds the distribution of true values that best explains the
measurements of many alike variables. Adding it back is the same as adding any
other factor:

```python
pmf = learn_prior(m, blocks)
m.add(*[Prior(block, pmf) for block in blocks])
```

On real Vermont PL94 blocks linked to their tracts, 95% intervals for held-out
block groups covered the measured value 84% of the time with flat priors and 92%
of the time with a learned prior. The intervals averaged 414 and 500 people
wide.

## `observe` and `assume_*` on top

`noisyvalue.factored` rebuilds the familiar calls on these factors, as a sketch
of how noisy values could sit on top of them:

```python
from noisyvalue.factored import observe, assume_between, assume_sum, assume_alike, sample

x = observe(72, DiscreteGaussian, scale=3)   # a variable with one Measured factor
a = observe(30, DiscreteGaussian, scale=3)
b = observe(45, DiscreteGaussian, scale=3)
assume_between(x, 0, 75)                     # adds Between(x, 0, 75)
assume_sum(x, [a, b])                        # merges the three models, adds Sum
sample(x, a - b, n=1000)                     # a - b is a computation, not a factor
```

`observe` makes a variable, in a model of its own, with one `Measured` factor.
`+` and `-` build quantities: computations that may be negative, never
factors. Every `assume_*` says that some quantity lies in a range, which
becomes one factor, after the models of its variables are merged. An
assumption that closes a loop or contradicts what is known is refused and
changes nothing.

## What it can and cannot do

- **Exact on trees.** `marginal` and `sample` reuse the message passing of
  `groups.py`. A factor that would connect two variables a second way (a loop)
  is refused when it is added.
- **Integers only,** with coefficients of 1 or -1 in linear factors.
- **Ranges come from neighbours.** A variable with no measurement or prior gets
  its possible values from the factors around it. If they do not bound it,
  `marginal` says so (`Unbounded`) rather than guessing.
- **Checked as added.** `Model.add` solves each connected group it touches and
  refuses factors that contradict the others; `check=False` skips that.
- **A learned prior is a point estimate.** Its own uncertainty is not carried
  forward, and it is learned from the measurements alone, ignoring sums.

::: noisyvalue.factors

::: noisyvalue.factored
