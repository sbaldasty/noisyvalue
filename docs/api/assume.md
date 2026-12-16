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

::: noisyvalue.assume
