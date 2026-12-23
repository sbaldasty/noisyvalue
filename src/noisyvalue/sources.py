"""Finding the random sources under noisy values, and reading expressions.

Shared by sampling, consolidation, assumptions, and visualization, which all
need the noise nodes that some values are built from, and to recognize
expressions that are linear in their symbols.
"""
from typing import NamedTuple

from sympy import Add, Integer, Mul, Symbol

from .graph import NoiseNode
from .groups import groups_of, same_source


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


class Sources(NamedTuple):
    """The noise nodes under some root nodes, by symbol.

    - `independent`: those without parents (`deps`). One with a `group` is
      independent of everything but its group, and must be drawn through it.
    - `dependent`: those with parents, sorted by symbol name.
    """
    independent: dict
    dependent: dict


def _register(node, known_nodes):
    known = known_nodes.setdefault(node.expr, node)
    if known is not node and not same_source(known, node):
        raise ValueError(
            f"Two versions of the random source {node.expr} are in use: "
            f"{known.law.describe(known.params)} and "
            f"{node.law.describe(node.params)}. This happens when data is read "
            "again after an assumption was made about it; use the values from "
            "one read, or `noisyvalue.copy` to keep them apart")


def sources_of(roots):
    """Collect the `Sources` under `roots`.

    Walks the closure of every root node, so nodes shared between roots are
    counted once. Raises `ValueError` if two nodes claim one symbol but
    describe different distributions.
    """
    found = {}
    for root in roots:
        for node in root.closure():
            if isinstance(node, NoiseNode):
                _register(node, found)

    # Members that no root reaches still shape the posterior of those it does
    everything = dict(found)
    for group in groups_of(found.values()):
        for node in group.nodes.values():
            _register(node, everything)

    return Sources(
        independent={s: node for s, node in found.items() if not node.deps},
        dependent={s: found[s] for s in sorted(found, key=str) if found[s].deps})
