import numpy as np

from . import util
from .core import NoisyValue
from .plan import Plan


def _cast_draws(arr, dtype):
    arr = np.asarray(arr)
    if np.issubdtype(dtype, np.integer) and np.isnan(arr).any():
        raise ValueError(
            f"NaN in draws cannot be cast to {dtype.__name__}; an upstream noise "
            "source likely produced an invalid parameter (e.g. a probability "
            "outside [0, 1])"
        )
    if np.issubdtype(dtype, np.integer) and arr.dtype.kind == "f":
        whole = np.rint(arr)
        if not np.all(np.abs(arr - whole) <= 1e-6):
            # From `solvers.ContinuousSolver`; cutting off decimals would lean low
            return arr
        arr = whole
    return arr.astype(dtype)


def noisy_value_sampler(*vals):
    """Prepare a reusable joint sampler for one or more noisy values.

    The returned object caches the setup work and can be reused for
    repeated `sample` calls with different sample sizes or RNG seeds. It is a
    snapshot: assumptions made about the values afterwards (see
    `noisyvalue.assume`) do not affect it, so prepare a new one to see them.
    """
    return NoisyValueSampler(util.as_nonempty_tuple(vals, NoisyValue))


def sample_noisy_values(*vals, n=1000, rng=None):
    """Jointly sample one or more noisy values.

    Unknowns and draws that values share are sampled once per draw and reused,
    which preserves the dependence between the values.
    """
    sampler = noisy_value_sampler(*vals)
    return sampler.sample(n=n, rng=rng)


class NoisyValueSampler:
    """Draws from the `plan` made for some values (see `plan.py`)."""

    def __init__(self, vals):
        self._dtypes = tuple(type(v._obs) for v in vals)
        self.plan = Plan(vals)

    def sample(self, n=1000, rng=None):
        rng = util.generator(rng)

        if n <= 0:
            return tuple(SampleBatch(np.array([], dtype=dtype)) for dtype in self._dtypes)

        return tuple(
            SampleBatch(_cast_draws(np.broadcast_to(values, (n,)), dtype))
            for values, dtype in zip(self.plan.sample(rng, n), self._dtypes))


class SampleBatch:
    def __init__(self, draws):
        draws = np.asarray(draws)
        if draws.ndim != 1:
            raise ValueError(f"Expected 1D draws array, got shape {draws.shape}")
        self.draws = draws

    def credible_interval(self, p=0.95):
        alpha = (1.0 - p) / 2.0
        return np.nanquantile(self.draws, [alpha, 1.0 - alpha], method="linear")

    def mean(self):
        return np.mean(self.draws)
