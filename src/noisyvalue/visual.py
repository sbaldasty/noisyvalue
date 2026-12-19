import numpy as np
import sympy as sp

from sympy.stats import quantile

from .groups import drawn_alone, groups_of, range_of
from .latents import sampler_inputs_from_roots
from .latents import solve_theta_substitutions


def _weighted_quantile(values, weights, q):
    if len(values) == 0:
        raise ValueError("Cannot compute quantiles of an empty sample")

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if values.shape != weights.shape:
        raise ValueError("values and weights must have the same shape")

    total = float(np.sum(weights))
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("weights must sum to a positive finite value")

    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = np.cumsum(weights) / total

    q = float(np.clip(q, 0.0, 1.0))
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(values) - 1)
    return float(values[idx])


def _unit_interval_nodes(quadrature_points, eps=1e-8):
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_points)

    # Map Gauss-Legendre nodes from [-1, 1] to [0, 1].
    u = 0.5 * (nodes + 1.0)
    return np.clip(u, eps, 1.0 - eps), 0.5 * weights


def _quantile_nodes_for_law(law, params, u, low=-sp.oo, high=sp.oo):
    # A law may supply its own closed-form quantile, for distributions
    # sympy cannot invert.
    if hasattr(law, "quantile"):
        return np.asarray(law.quantile(params, u, low, high), dtype=float)
    if low != -sp.oo or high != sp.oo:
        raise ValueError(
            f"Cannot plot {law.__name__} restricted to a range: the law has no quantile")

    qfun = quantile(law.sympy_rv(params))
    rv_values = []
    for ui in u:
        try:
            rv_values.append(float(sp.N(qfun(float(ui)))))
        except Exception as exc:
            raise ValueError(
                f"Could not evaluate quantile for noise law {law.describe(params)}. "
                "This method requires continuous distributions with numeric quantiles."
            ) from exc

    return np.asarray(rv_values, dtype=float)


def _compute_posterior_quadrature_points(noisy_value, quadrature_points=17, max_grid_points=300000):
    if quadrature_points < 2:
        raise ValueError("quadrature_points must be at least 2")

    inputs = sampler_inputs_from_roots([noisy_value._root])
    independent_noise = inputs.independent_noise
    sol = solve_theta_substitutions(inputs.thetas, inputs.theta_eqns)

    value_expr = noisy_value.expr
    needed_symbols = set(value_expr.free_symbols)
    for rhs in sol.values():
        needed_symbols |= sp.sympify(rhs).free_symbols

    dependent_symbols = {node.expr for node in inputs.law_nodes} & needed_symbols
    if dependent_symbols:
        raise ValueError(
            "Deterministic quadrature does not support dependent (hierarchical) noise; "
            f"found {sorted(map(str, dependent_symbols))}. Use sample_noisy_values instead."
        )

    integration_syms = sorted(needed_symbols & inputs.independent_noise_symbols, key=str)

    if not integration_syms:
        value = float(value_expr)
        return np.asarray([value], dtype=float), np.asarray([1.0], dtype=float)

    # One axis per independent symbol, and as many per group as it takes to
    # draw the needed members jointly
    plain_syms = [sym for sym in integration_syms if drawn_alone(independent_noise[sym])]
    groups = [
        group.solve([sym for sym in integration_syms if sym in group.nodes])
        for group in groups_of(independent_noise[sym] for sym in integration_syms)
        if not group.lone]
    n_axes = len(plain_syms) + sum(group.dims for group in groups)
    total_points = quadrature_points ** n_axes
    if total_points > max_grid_points:
        raise ValueError(
            "Deterministic quadrature grid is too large for this expression. "
            f"Requested {total_points} points; lower quadrature_points or simplify expression."
        )

    # Every grid point, as one position per axis
    grid = np.indices((quadrature_points,) * n_axes).reshape(n_axes, -1)
    u, u_weights = _unit_interval_nodes(quadrature_points)
    point_weights = np.prod(u_weights[grid], axis=0)

    sym_to_values = {}
    for sym, positions in zip(plain_syms, grid):
        node = independent_noise[sym]
        nodes = _quantile_nodes_for_law(node.law, node.params, u, *range_of(node))
        sym_to_values[sym] = nodes[positions]
    axis = len(plain_syms)
    for group in groups:
        sym_to_values.update(group.transform(u[grid[axis:axis + group.dims]]))
        axis += group.dims

    z_values = np.empty(total_points, dtype=float)
    for point_index in range(total_points):
        draws = {sym: sym_to_values[sym][point_index] for sym in integration_syms}

        theta_values = {theta: float(rhs.subs(draws)) for theta, rhs in sol.items()}
        value = float(value_expr.subs(theta_values).subs(draws))

        z_values[point_index] = value

    weight_sum = float(np.sum(point_weights))
    if weight_sum <= 0.0 or not np.isfinite(weight_sum):
        raise ValueError("Quadrature weights are invalid")

    point_weights /= weight_sum
    return z_values, point_weights


def _estimate_weighted_density(values, weights, grid_size=500, bandwidth=None, tail_quantile=0.002):
    if grid_size < 50:
        raise ValueError("grid_size must be at least 50")

    lo = _weighted_quantile(values, weights, tail_quantile)
    hi = _weighted_quantile(values, weights, 1.0 - tail_quantile)
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("Density bounds are not finite")

    if hi <= lo:
        # (near-)point mass, e.g. a narrow lattice posterior: centre a unit
        # window on it rather than starting the window at it
        lo, hi = lo - 0.5, lo + 0.5

    spread = hi - lo
    lo -= 0.05 * spread
    hi += 0.05 * spread
    grid = np.linspace(lo, hi, grid_size)

    mu = float(np.sum(weights * values))
    var = float(np.sum(weights * (values - mu) ** 2))
    std = float(np.sqrt(max(var, 1e-16)))
    n_eff = 1.0 / float(np.sum(weights**2))

    if bandwidth is None:
        bandwidth = 1.06 * std * (n_eff ** (-1.0 / 5.0))
    # a kernel narrower than the grid spacing falls between grid points and
    # renders as nothing
    bandwidth = float(max(bandwidth, 2.0 * (grid[1] - grid[0])))

    delta = (grid[:, None] - values[None, :]) / bandwidth
    kernels = np.exp(-0.5 * delta * delta) / np.sqrt(2.0 * np.pi)
    density = np.sum(weights[None, :] * kernels, axis=1) / bandwidth
    density = np.asarray(density, dtype=float)

    # Normalize numerically to protect against truncation and finite grid effects.
    area = float(np.trapezoid(density, grid))
    if area > 0.0 and np.isfinite(area):
        density /= area

    return grid, density


def plot(
    *noisy_values,
    grid_size=500,
    quadrature_points=17,
    max_grid_points=300000,
    bandwidth=None,
    tail_quantile=0.002,
    ax=None,
):
    """
    Plot posterior densities of each NoisyFloat's composed expression.

    This is deterministic (no Monte Carlo): it approximates integration over all
    noise symbols using tensor-product Gauss-Legendre quadrature in quantile
    space, then uses weighted KDE to render a smooth density curve.
    """
    if not noisy_values:
        raise ValueError("plot requires at least one NoisyFloat")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plot") from exc

    created_fig = False
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
        created_fig = True

    curves = []
    for idx, noisy_value in enumerate(noisy_values, start=1):
        value_expr = noisy_value.expr
        z_values, z_weights = _compute_posterior_quadrature_points(
            noisy_value,
            quadrature_points=quadrature_points,
            max_grid_points=max_grid_points,
        )
        x_grid, density = _estimate_weighted_density(
            z_values,
            z_weights,
            grid_size=grid_size,
            bandwidth=bandwidth,
            tail_quantile=tail_quantile,
        )

        label = f"expr_{idx}: {sp.sstr(value_expr)}"
        ax.plot(x_grid, density, linewidth=2.0, label=label)
        curves.append(
            {
                "noisy_value": noisy_value,
                "x": x_grid,
                "density": density,
                "quadrature_values": z_values,
                "quadrature_weights": z_weights,
            }
        )

    ax.set_xlabel("Expression value")
    ax.set_ylabel("Posterior density")
    ax.set_title("Posterior Densities of Composed Expressions")
    if len(curves) > 1:
        ax.legend(loc="best")

    if created_fig:
        plt.tight_layout()

    return {"ax": ax, "curves": curves}
