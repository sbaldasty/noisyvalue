import numpy as np

from . import util
from .consolidate import consolidate
from .core import NoisyValue
from .expressions import Evaluation
from .groups import solve_sources
from .sources import sources_of


def _cast_draws(arr, dtype):
    arr = np.asarray(arr)
    if np.issubdtype(dtype, np.integer) and np.isnan(arr).any():
        raise ValueError(
            f"NaN in draws cannot be cast to {dtype.__name__}; an upstream noise "
            "source likely produced an invalid parameter (e.g. a probability "
            "outside [0, 1])"
        )
    return arr.astype(dtype)


def noisy_value_sampler(*vals):
    """Prepare a reusable joint sampler for one or more noisy values.

    The returned object caches the setup work and can be reused for
    repeated `sample` calls with different sample sizes or RNG seeds. It is a
    snapshot: assumptions made about the values afterwards (see
    `noisyvalue.assume`) do not affect it, so prepare a new one to see them.
    """
    vals = util.as_nonempty_tuple(vals, NoisyValue)
    vals = consolidate(*vals)

    return NoisyValueSampler(vals)


def sample_noisy_values(*vals, n=1000, rng=None):
    """Jointly sample one or more noisy values.

    Shared random sources are sampled once per draw, then reused across all requested values to preserve dependencies.
    """
    sampler = noisy_value_sampler(*vals)
    return sampler.sample(n=n, rng=rng)


class NoisyValueSampler:
    def __init__(self, vals):
        self._vals = tuple(vals)
        roots = [v._root for v in self._vals]
        # Noise without parents is drawn first, through its solved forms (see
        # `groups.solve_sources`).  Then every other node is evaluated for all
        # draws at once, after the ones it depends on, noise with parents
        # included.
        self._sources = solve_sources(sources_of(roots).independent.values())
        self._evaluation = Evaluation(roots)

    def sample(self, n=1000, rng=None):
        dtypes = tuple(type(value._obs) for value in self._vals)
        rng = util.generator(rng)

        if n <= 0:
            return tuple(SampleBatch(np.array([], dtype=dtype)) for dtype in dtypes)

        draws = {}
        for source in self._sources:
            draws.update(source.draw(rng, n))
        return tuple(
            SampleBatch(_cast_draws(np.broadcast_to(values, (n,)), dtype))
            for values, dtype in zip(self._evaluation.run(draws, rng, n), dtypes))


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
