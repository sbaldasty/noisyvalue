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

Before any assumption, every true value is taken to be equally likely. That is
an opinion about everything computed from many values: flat priors on many
small parts, each at least 0, say that their total is large and that a few of
them are huge. Measurements outweigh that opinion when their noise is small
compared to the values, but not when it is large, as for census blocks holding
35 people on average, measured with a noise standard deviation of 89.

Computing something from several values that have limits but no prior is therefore
an error until you choose one. `assume_flat(*values)` keeps flat priors on purpose.
`assume_alike` replaces them with one learned from the values
themselves, which suits many values of one kind, such as the blocks of a state:

```python
nv.assume_alike(blocks["value"])
```

In a simulation of such blocks, each tied to its block group's total, 95%
intervals covered the truth this often:

| Prior | half a block group | its largest block | blocks over 100 people |
|---|---|---|---|
| flat, at least 0 | 89% | 84% | 98% |
| flat, no lower limit | 94% | 24% | 6% |
| learned (`assume_alike`) | 96% | 91% | 99% |

See [Factors](../factors.md) for why.

## Counts that grow together

`assume_shared_size` is for several counts about one thing, such as the people of each age in one city block.
A large block is large in many of them at once, so each count tells something about the others:

```python
nv.assume_shared_size(
    [adults, children], expected=[30, 10],              # means in a block of size 1
    sizes=([0.25, 1, 4], [0.3, 0.4, 0.3]),              # possible sizes, and how common they are
    counts=lambda mean: (k, scipy.stats.poisson.pmf(k, mean)))
```

For now, sizes and the distribution of counts have to be given; they are not learned.

::: noisyvalue.assume
