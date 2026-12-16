# Assumptions

Start from what was reported and how it was noised, then add what else you know.

```python
import noisyvalue as nv

x = nv.NoisyInt.observe(72, nv.DiscreteGaussian, scale=3)   # 72 = true value + noise
nv.assume_between(x, 0, 75)                                 # the true value is in this range

a = nv.NoisyInt.observe(30, nv.DiscreteGaussian, scale=3)
b = nv.NoisyInt.observe(45, nv.DiscreteGaussian, scale=3)
nv.assume_sum(x, [a, b])                                    # the true values add up
```

## Many sums at once

`assume_sums` takes totals and parts by key. For a hierarchy, make one call per
level:

```python
nv.assume_sums(counties.set_index("geoid")["value"], tracts.groupby("county")["value"])
nv.assume_sums(tracts.set_index("geoid")["value"], blocks.groupby("tract")["value"])
```

## A caution about many small parts

Before any assumption, every true value is taken to be equally likely. Requiring
many parts to be at least 0 *and* to share a modest total then says that most of
them are small, and that can overrule the measurement of one that is not. In a
simulation of census blocks holding 35 people on average, measured with a noise
standard deviation of 89, 95% intervals covered the blocks of 200 people or more
only 41% of the time. Without the lower limit of 0, coverage was 94% for blocks
of every size, with intervals three times as wide. It matters when the noise is
large compared to a typical part.

::: noisyvalue.assume
