"""Helpers for reading the symbolic expressions in a node DAG.

Shared by sampling, consolidation, assumptions, and visualization, which all
need to turn the latents and constraints under some root nodes into symbolic
substitutions, and to recognize expressions that are linear in their symbols.
"""
import sympy as sp

from typing import NamedTuple

from sympy import Add, Eq, Equality, Integer, Mul, Symbol
from sympy import sympify

from .graph import NoiseNode
from .groups import drawn_alone, groups_of, own_params


def solve_theta_substitutions(thetas, eqns):
    """Solve latent symbols symbolically from their constraint equations.

    `eqns` may mix `Equality` objects and bare expressions; the latter are
    treated as `expr == 0`. Returns a dict mapping each symbol in `thetas` to
    an expression over the remaining (noise) symbols, or `{}` if there are no
    latents. Raises `ValueError` if the system has no solution or leaves any
    latent underidentified. If `sympy.solve` returns several solutions, the
    first is used.
    """
    if not thetas:
        return {}

    equations = []
    for eq in eqns:
        eq = sympify(eq)
        if isinstance(eq, Equality):
            equations.append(eq)
        else:
            equations.append(Eq(eq, 0))
    theta_list = list(thetas)

    sol = sp.solve(equations, theta_list, dict=True)
    if not sol:
        raise ValueError(f"Could not solve latent variables from constraints: {thetas}")
    chosen = sol[0]
    missing = set(thetas) - set(chosen.keys())
    if missing:
        raise ValueError(f"Latent variables are underidentified: {missing}")

    return chosen


def replace_latents(expr, substitutions):
    """`expr` with the latents in it replaced by their solutions."""
    used = expr.free_symbols & substitutions.keys() if substitutions else ()
    return expr.xreplace({s: substitutions[s] for s in used}) if used else expr


def coeff_and_symbol(expr):
    """Return (coefficient, symbol) if expr is c*sym or sym, else (None, None)."""
    if isinstance(expr, Symbol):
        return Integer(1), expr
    if isinstance(expr, Mul):
        nums = [a for a in expr.args if a.is_number]
        others = [a for a in expr.args if not a.is_number]
        if len(others) == 1 and isinstance(others[0], Symbol):
            return Mul(*nums), others[0]
    return None, None


def linear_terms(expr):
    """Split `expr` into `(offset, {symbol: coefficient})`.

    Returns None unless `expr` is visibly a sum of multiples of symbols: it is
    not expanded first, so `2 * (x + 1)` may not be recognized.
    """
    offset, terms = [], {}
    for arg in Add.make_args(expr):
        coeff, symbol = coeff_and_symbol(arg)
        if symbol is not None:
            terms[symbol] = coeff
        elif arg.is_number:
            offset.append(arg)
        else:
            return None
    return Add(*offset), terms


def filter_theta_equations(eqns, thetas, independent_noise_symbols):
    """Keep only equations suitable for solving latent symbols.

    We keep equations whose non-latent free symbols are all independent noise
    symbols (plain symbols of noise nodes with no dependencies).
    """
    thetas = set(thetas)
    theta_eqns = []
    for eqn in eqns:
        eqn = sympify(eqn)
        non_latent_symbols = eqn.free_symbols - thetas
        if not non_latent_symbols:
            theta_eqns.append(eqn)
            continue
        if non_latent_symbols.issubset(independent_noise_symbols):
            theta_eqns.append(eqn)
    return tuple(theta_eqns)


class SamplerInputs(NamedTuple):
    """Everything a sampler needs from the DAGs under some root nodes.

    - `thetas`: the set of latent symbols across all roots.
    - `theta_eqns`: constraint equations usable for solving the latents, i.e.
      those whose non-latent symbols are all independent noise symbols (see
      `filter_theta_equations`).
    - `law_nodes`: dependent noise nodes (those with `deps`), sorted by
      symbol name.
    - `independent_noise_symbols`: the symbols of noise nodes with no deps.
    - `independent_noise`: the same noise nodes, keyed by their symbol. Those
      with a `group` are independent of everything but their group, and must be
      drawn through it.
    """
    thetas: set
    theta_eqns: tuple
    law_nodes: tuple
    independent_noise_symbols: set
    independent_noise: dict


def _same_distribution(a, b):
    if a.law is not b.law or a.params.as_dict() != b.params.as_dict():
        return False
    if a.group is b.group:
        return True
    # Two reads of one cell each come with a range of their own: alike if
    # each is drawn alone, from equal truncations
    return (drawn_alone(a) and drawn_alone(b)
            and own_params(a).as_dict() == own_params(b).as_dict())


def _register(node, known_nodes):
    known = known_nodes.setdefault(node.expr, node)
    if known is not node and not _same_distribution(known, node):
        raise ValueError(
            f"Two versions of the random source {node.expr} are in use: "
            f"{known.law.describe(known.params)} and "
            f"{node.law.describe(node.params)}. This happens when data is read "
            "again after an assumption was made about it; use the values from "
            "one read, or `noisyvalue.copy` to keep them apart")


def sampler_inputs_from_roots(roots):
    """Collect a `SamplerInputs` from the DAGs under `roots`.

    Walks the closure of every root node, so nodes shared between roots are
    counted once. Raises `ValueError` if two nodes claim one symbol but
    describe different distributions.
    """
    all_thetas = set()
    all_eqns = set()
    noise_nodes = {}

    for root in roots:
        all_thetas |= root.latent_symbols()
        all_eqns.update(root.all_constraints())
        for node in root.closure():
            if isinstance(node, NoiseNode):
                _register(node, noise_nodes)

    # Members that no root reaches still shape the posterior of those it does
    everything = dict(noise_nodes)
    for group in groups_of(noise_nodes.values()):
        for node in group.nodes.values():
            _register(node, everything)

    dependent_law_nodes = {sym: n for sym, n in noise_nodes.items() if n.deps}
    independent_noise = {sym: n for sym, n in noise_nodes.items() if not n.deps}
    independent_noise_symbols = set(independent_noise.keys())
    theta_eqns = filter_theta_equations(all_eqns, all_thetas, independent_noise_symbols)

    ordered_law_nodes = tuple(
        dependent_law_nodes[sym] for sym in sorted(dependent_law_nodes, key=str)
    )
    return SamplerInputs(
        thetas=all_thetas,
        theta_eqns=theta_eqns,
        law_nodes=ordered_law_nodes,
        independent_noise_symbols=independent_noise_symbols,
        independent_noise=independent_noise,
    )
