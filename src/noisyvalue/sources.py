"""Finding the random sources under noisy values."""

from typing import NamedTuple

from .graph import NoiseNode, walk
from .groups import groups_of, same_source


class Sources(NamedTuple):
    """The noise nodes under some root nodes, by name.

    - `independent`: those without parents (`deps`). One with a `group` is
      independent of everything but its group, and must be drawn through it.
    - `dependent`: those with parents, each after the noise it depends on.
    """
    independent: dict
    dependent: dict


def _register(node, known_nodes):
    known = known_nodes.setdefault(node.name, node)
    if known is not node and not same_source(known, node):
        raise ValueError(
            f"Two versions of the random source {node.name} are in use: "
            f"{known.law.describe(known.params)} and "
            f"{node.law.describe(node.params)}. This happens when data is read "
            "again after an assumption was made about it; use the values from "
            "one read, or `noisyvalue.copy` to keep them apart")


def sources_of(roots):
    """Collect the `Sources` under `roots`.

    Nodes shared between roots are counted once. Raises `ValueError` if two
    nodes claim one name but describe different distributions.
    """
    found = {}
    for node in walk(*roots):
        if isinstance(node, NoiseNode):
            _register(node, found)

    # Members that no root reaches still shape the posterior of those it does
    everything = dict(found)
    for group in groups_of(found.values()):
        for node in group.nodes.values():
            _register(node, everything)

    return Sources(
        independent={name: node for name, node in found.items() if not node.deps},
        dependent={name: node for name, node in found.items() if node.deps})
