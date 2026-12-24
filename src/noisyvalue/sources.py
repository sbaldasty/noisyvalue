"""Finding the random quantities under noisy values."""

from typing import NamedTuple

from .graph import Draw, Unknown, same_function, walk
from .groups import groups_of, same_unknown


class Sources(NamedTuple):
    """The random nodes under some root nodes, by name: the `unknowns`, and the
    `draws` made given them, each after those it depends on."""
    unknowns: dict
    draws: dict


def _same_draw(a, b):
    return a.law is b.law and (a.low, a.high) == (b.low, b.high) and all(
        map(same_function, a.params.as_dict().values(), b.params.as_dict().values()))


def _register(node, known_nodes):
    known = known_nodes.setdefault(node.name, node)
    same = same_unknown if isinstance(node, Unknown) else _same_draw
    if known is not node and not (type(known) is type(node) and same(known, node)):
        raise ValueError(
            f"Two versions of the random source {node.name} are in use. This "
            "happens when data is read again after an assumption was made about "
            "it; use the values from one read, or `noisyvalue.copy` to keep them "
            "apart")


def sources_of(roots):
    """Collect the `Sources` under `roots`.

    Nodes shared between roots are counted once. Raises `ValueError` if two
    nodes claim one name but describe different distributions.
    """
    unknowns, draws = {}, {}
    for node in walk(*roots):
        if isinstance(node, Unknown):
            _register(node, unknowns)
        elif isinstance(node, Draw):
            _register(node, draws)

    # Members that no root reaches still shape the posterior of those it does
    everything = dict(unknowns)
    for group in groups_of(unknowns.values()):
        for node in group.nodes.values():
            _register(node, everything)
        if group.layout is not None:
            # On behalf of the members without a node
            _register(group.placeholder, everything)
    return Sources(unknowns, draws)
