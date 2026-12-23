import numpy as np
import sympy as sp

from . import util
from .core import NoisyValue
from .sources import linear_terms
from .sources import sources_of
from .consolidate import consolidate
from .graph import topological_sort_law_nodes
from .groups import range_of, solve_sources


def _cast_draws(arr, dtype):
    arr = np.asarray(arr)
    if np.issubdtype(dtype, np.integer) and np.isnan(arr).any():
        raise ValueError(
            f"NaN in draws cannot be cast to {dtype.__name__}; an upstream noise "
            "source likely produced an invalid parameter (e.g. a probability "
            "outside [0, 1])"
        )
    return arr.astype(dtype)


def _compiled(expr):
    """A function from draws, a dict of arrays by symbol, to the value of `expr`.

    Linear expressions, which nearly all are, skip `lambdify`: it costs about
    a millisecond each time, and there may be many thousands of them.
    """
    linear = linear_terms(expr)
    if linear is not None and all(
            c.is_extended_real for c in (linear[0], *linear[1].values())):
        offset, terms = linear
        offset = int(offset) if offset.is_Integer else float(offset)
        terms = [(symbol, float(coeff)) for symbol, coeff in terms.items()]

        def evaluate(draws):
            total = offset
            for symbol, coeff in terms:
                total = total + (draws[symbol] if coeff == 1 else coeff * draws[symbol])
            return total

        return evaluate

    symbols = sorted(expr.free_symbols, key=str)
    fn = sp.lambdify(symbols, expr, modules="numpy")
    return lambda draws: fn(*(draws[s] for s in symbols))


def noisy_value_sampler(*vals):
    """Prepare a reusable joint sampler for one or more noisy values.

    The returned object caches symbolic setup work and can be reused for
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
        sources = sources_of([v._root for v in self._vals])

        # Noise without parents first, through its solved forms (see
        # `groups.solve_sources`).  Then dependent noise, every node after its
        # parents and within its range.  Each such node's parameters compile
        # to a function of the symbols drawn before it, so one draw call per node covers all `n` samples.
        self._sources = solve_sources(sources.independent.values())
        self._noise_entries = tuple(
            (node, node.params.map(_compiled), *map(float, range_of(node)))
            for node in topological_sort_law_nodes(sources.dependent.values()))
        self._eval_fns = tuple(_compiled(v.expr) for v in self._vals)

    def sample(self, n=1000, rng=None):
        dtypes = tuple(type(value._obs) for value in self._vals)
        rng = util.generator(rng)

        if n <= 0:
            return tuple(SampleBatch(np.array([], dtype=dtype)) for dtype in dtypes)

        draws = {}
        for source in self._sources:
            draws.update(source.draw(rng, n))
        for node, param_fns, low, high in self._noise_entries:
            params = param_fns.map(lambda fn: fn(draws))
            draws[node.expr] = node.law.sample(params, rng, size=(n,), low=low, high=high)

        return tuple(
            SampleBatch(_cast_draws(np.broadcast_to(fn(draws), (n,)), dtype))
            for fn, dtype in zip(self._eval_fns, dtypes)
        )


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
