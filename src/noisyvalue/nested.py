"""Groups tied together level by level, as areas within areas.

A county's total is the sum of its tracts' totals, and theirs of their block
groups'.  The same goes for the people of each age and race.  A `Nested` group
holds one group for each area, its *unit*, and says that some of its numbers, its
*links*, add up all the way: only the total, or each cell of a table.  Units are
tied to each other through their links only, which is what makes it possible to
solve for a hundred thousand of them together (`solvers.NestedSolver`).

As with a `Block`, this is a way to store ordinary factors: those of the units,
and one `Linear` per link for each unit that contains others.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .blocks import Block
from .factors import Linear
from .graph import Name, Unknown
from .groups import Group

if TYPE_CHECKING:
    import numpy.typing as npt

    from .factors import Factor, Likelihood, Suppressed
    from .propagation import Propagation

# The most unknowns to create one by one
MAX_EXPANDED = 50_000


# The position of a link that is known exactly
KNOWN = -1


class Unit(NamedTuple):
    """One area.  Its link `k` is the unknown at `positions[k]` of `group` plus the
    plain number `offsets[k]`, or only that number where the position is `KNOWN`.
    An ordinary group has a single unknown, at 0."""
    group: Group
    positions: tuple[int, ...]
    offsets: tuple[float, ...]


class Nested(Group):
    """`units` whose links add up.

    `parents[i]` is the unit that unit `i` lies in, or -1 for the one that contains
    all others.  Link `k` of a unit that contains others is the sum of theirs and
    of `extra[i, k]`, for whatever in it is known exactly and is no unit.
    """

    ranges = {}
    priors = {}
    conditionals = {}

    def __init__(self, units: Iterable[Unit], parents: npt.ArrayLike,
                 extra: npt.ArrayLike | None = None, base: str | None = None) -> None:
        self.units = tuple(units)
        self.parents = np.asarray(parents, dtype=np.int64)
        self.links = len(self.units[0].positions)
        if any(len(u.positions) != self.links or len(u.offsets) != self.links
               for u in self.units):
            raise ValueError("Units must all have the same links")
        shape = len(self.units), self.links
        self.extra = (np.zeros(shape) if extra is None
                      else np.asarray(extra, float).reshape(shape))
        self.tree = Tree(self.parents)
        # A finished `Propagation` of it, which takes long
        self.fit: Propagation | None = None
        self.nodes = {}
        # Number of the unit by name, for nodes created so far
        self._unit_of: dict[str, int] = {}
        for number, unit in enumerate(self.units):
            for node in unit.group.nodes.values():
                node.group = self
                self.created(node, number)
            if isinstance(unit.group, Block):
                unit.group.owner = self, number
            elif len(unit.group.nodes) != 1:
                raise ValueError("A unit is a Block or a single unknown")
        self.placeholder = Unknown(Name.fresh() if base is None else base)
        self.placeholder.group = self

    def created(self, node: Unknown, number: int) -> None:
        """Take note of a node in a unit."""
        self.nodes[node.name] = node
        self._unit_of[node.name] = number

    def locate(self, name: str) -> tuple[int, int]:
        """The number of the unit that an unknown is in, and its position there."""
        number = self._unit_of[name]
        group = self.units[number].group
        return number, group.position(name) if isinstance(group, Block) else 0

    @property
    def smallest(self) -> list[Unit]:
        """Units with no units inside that are not completely known: those to give priors."""
        inner = set(self.tree.inner.tolist())
        return [unit for i, unit in enumerate(self.units)
                if i not in inner and any(p != KNOWN for p in unit.positions)]

    @property
    def members(self) -> int:
        return sum(unit.group.members for unit in self.units)

    @property
    def factors(self) -> tuple[Factor, ...]:
        return self.expanded().factors

    @property
    def dependent(self) -> bool:
        return any(unit.group.dependent for unit in self.units)

    @property
    def linears(self) -> dict[frozenset[tuple[str, int]], Linear]:  # type: ignore
        return self.expanded().linears

    @property
    def measurements(  # type: ignore
            self) -> dict[str, tuple[Likelihood | Suppressed, ...]]:
        return self.expanded().measurements

    @property
    def lone(self) -> bool:
        return False

    def integer_valued(self, name: str) -> bool:
        group = self.units[self._unit_of[name]].group
        return group.integer_valued(name)

    def expanded(self) -> Group:
        if self.members > MAX_EXPANDED:
            raise NotImplementedError(
                f"These values are tied to {self.members:,} others across levels, too many "
                "to assume anything more about them")
        everything = Group(())
        linked = []         # for each unit, the names of its links, or None if known
        for unit in self.units:
            part = unit.group.expanded()
            everything.absorb(part)
            names = list(part.nodes)
            linked.append([None if p == KNOWN else names[p] for p in unit.positions])
        for parent in self.tree.inner:
            children = np.flatnonzero(self.parents == parent)
            for k in range(self.links):
                value = float(self.units[parent].offsets[k] - self.extra[parent, k]
                              - sum(self.units[c].offsets[k] for c in children))
                terms = {linked[c][k]: 1 for c in children}
                terms[linked[parent][k]] = -1
                terms.pop(None, None)
                if terms:
                    everything.add(Linear(terms, value, value))
        return everything

    def editable(self) -> Group:
        return self.expanded()

    def copied(self, nodes: Mapping[str, Unknown]) -> Nested:
        units = []
        for unit in self.units:
            group = unit.group
            units.append(unit._replace(
                group=group.copied({name: nodes[name] for name in group.nodes})))
        return Nested(units, self.parents, self.extra)


class Tree:
    """Which unit lies in which, from the number of each one's parent."""

    def __init__(self, parents: np.ndarray) -> None:
        self.parents = parents
        self.size = len(parents)
        if not np.all((parents >= -1) & (parents < self.size)) or np.sum(parents < 0) != 1:
            raise ValueError("Units must all lie within a single one")
        depth = np.where(parents < 0, 0, -1)
        while np.any(depth < 0):
            ready = (depth < 0) & (depth[parents] >= 0)
            if not ready.any():
                raise ValueError("Units cannot lie within each other")
            depth[ready] = depth[parents[ready]] + 1
        self.root = int(np.flatnonzero(parents < 0)[0])
        below = parents[parents >= 0]
        self.inner = np.unique(below)
        order = np.argsort(depth, kind="stable")
        # The units at each depth, from the root's children on
        self.levels = np.split(order, np.cumsum(np.bincount(depth))[:-1])[1:]

    def children(self) -> list[Sequence[int] | np.ndarray]:
        """For each unit, the numbers of those directly inside it."""
        result: list[Sequence[int] | np.ndarray] = [()] * self.size
        order = np.argsort(self.parents, kind="stable")
        order = order[self.parents[order] >= 0]
        above, starts = np.unique(self.parents[order], return_index=True)
        for unit, children in zip(above, np.split(order, starts[1:])):
            result[unit] = children
        return result


def as_nested(units: Sequence[Unit], parents: npt.ArrayLike, extra: np.ndarray) -> list[Nested]:
    """One `Nested` for each unit that lies in no other, with all that lie in it.
    A unit all by itself keeps the group it has, and is not among those returned."""
    parents = np.asarray(parents, dtype=np.int64)
    top = np.where(parents < 0, np.arange(len(parents)), parents)
    while np.any(top[top] != top):
        top = top[top]
    result = []
    order = np.argsort(top, kind="stable")
    for inside in np.split(order, np.flatnonzero(np.diff(top[order])) + 1):
        if len(inside) > 1:
            local = np.full(len(parents), -1)
            local[inside] = np.arange(len(inside))
            above = parents[inside]
            result.append(Nested(
                [units[i] for i in inside], np.where(above < 0, -1, local[above]), extra[inside]))
    return result
