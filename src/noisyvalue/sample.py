import numpy as np
import sympy as sp
from sympy import sympify

from . import util
from .core import NoisyValue
from .latents import linear_terms
from .latents import replace_latents
from .latents import solve_theta_substitutions
from .latents import sampler_inputs_from_roots
from .consolidate import consolidate
from .graph import topological_sort_law_nodes
from .groups import drawn_alone, groups_of, range_of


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

    inputs = sampler_inputs_from_roots([v._root for v in vals])

    theta_substitutions = solve_theta_substitutions(inputs.thetas, inputs.theta_eqns)
    value_exprs = tuple(value.expr for value in vals)

    return NoisyValueSampler(
        vals,
        exprs=value_exprs,
        subs=theta_substitutions,
        independent_noise=inputs.independent_noise,
        law_nodes=inputs.law_nodes,
    )


def sample_noisy_values(*vals, n=1000, rng=None):
    """Jointly sample one or more noisy values.

    Shared latent variables and shared noise symbols are sampled once per draw,
    then reused across all requested values to preserve dependencies.
    """
    sampler = noisy_value_sampler(*vals)
    return sampler.sample(n=n, rng=rng)


class NoisyValueSampler:
    def __init__(self, vals, exprs, subs, independent_noise, law_nodes=()):
        self._vals = tuple(vals)
        subs = dict(subs)

        # Groups first, each drawn whole, except those that are one source
        # with ranges, drawn from its law restricted to them.  Then independent noise
        # (constant parameters), then dependent noise with every node after
        # its parents.  Each node's parameters (latents substituted out)
        # compile to a function of the symbols drawn before it, so one draw
        # call per node covers all `n` samples.
        self._groups = tuple(
            group.solve([sym for sym in group.nodes if sym in independent_noise])
            for group in groups_of(independent_noise.values()) if not group.lone)
        noise_nodes = (tuple(node for node in independent_noise.values() if drawn_alone(node))
                       + topological_sort_law_nodes(law_nodes))
        compiled = lambda expr: _compiled(replace_latents(sympify(expr), subs))
        self._noise_entries = tuple(
            (node, node.params.map(compiled), *map(float, range_of(node)))
            for node in noise_nodes)
        self._eval_fns = tuple(compiled(expr) for expr in exprs)

    def sample(self, n=1000, rng=None):
        dtypes = tuple(type(value._obs) for value in self._vals)
        rng = util.generator(rng)

        if n <= 0:
            return tuple(SampleBatch(np.array([], dtype=dtype)) for dtype in dtypes)

        draws = {}
        for group in self._groups:
            draws.update(group.draw(rng, n))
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
