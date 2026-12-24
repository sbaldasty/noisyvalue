"""Groups tied together level by level, as areas within areas.

A county's total is the sum of its tracts' totals, and theirs of their block
groups'.  A `Nested` group holds one group for each area, its *unit*, and says
that the totals add up all the way.  Each unit is tied to the others through its
total only, which is what makes it possible to solve for a hundred thousand of
them together (`solvers.NestedSolver`).

As with a `Block`, this is a way to store ordinary factors: those of the units,
and one `Linear` for each unit that contains others.
"""

from typing import NamedTuple

import numpy as np

from .blocks import Block
from .factors import Linear
from .graph import Name, Unknown
from .groups import Group

# The most unknowns to create one by one
MAX_EXPANDED = 50_000


class Unit(NamedTuple):
    """One area.  Its total is the unknown at `position` of `group`, plus the plain
    number `offset`.  An ordinary group has a single unknown, at 0."""
    group: Group
    position: int
    offset: float


class Nested(Group):
    """`units` whose totals add up.

    `parents[i]` is the unit that unit `i` lies in, or -1 for the one that contains
    all others.  The total of a unit that contains others is the sum of theirs and
    of `extra[i]`, for whatever in it is known exactly and is no unit.
    """

    ranges = {}
    priors = {}

    def __init__(self, units, parents, extra=None, base=None):
        self.units = tuple(units)
        self.parents = np.asarray(parents, dtype=np.int64)
        self.extra = np.zeros(len(self.units)) if extra is None else np.asarray(extra, float)
        self.tree = Tree(self.parents)
        self.nodes = {}
        self._unit_of = {}      # name -> number of the unit, for nodes created so far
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

    def created(self, node, number):
        """Take note of a node in a unit."""
        self.nodes[node.name] = node
        self._unit_of[node.name] = number

    def locate(self, name):
        """The number of the unit that an unknown is in, and its position there."""
        number = self._unit_of[name]
        group = self.units[number].group
        return number, group.position(name) if isinstance(group, Block) else 0

    @property
    def members(self):
        return sum(unit.group.members for unit in self.units)

    @property
    def factors(self):
        return self.expanded().factors

    @property
    def linears(self):
        return self.expanded().linears

    @property
    def measurements(self):
        return self.expanded().measurements

    @property
    def lone(self):
        return False

    def integer_valued(self, name):
        group = self.units[self._unit_of[name]].group
        return group.integer_valued(name)

    def expanded(self):
        if self.members > MAX_EXPANDED:
            raise NotImplementedError(
                f"These values are tied to {self.members:,} others across levels, too many "
                "to assume anything more about them")
        everything = Group(())
        totals = []
        for unit in self.units:
            part = unit.group.expanded()
            everything.absorb(part)
            totals.append(list(part.nodes)[unit.position])
        for parent in self.tree.inner:
            children = np.flatnonzero(self.parents == parent)
            value = float(self.units[parent].offset - self.extra[parent]
                          - sum(self.units[c].offset for c in children))
            everything.add(Linear(
                {totals[parent]: -1, **{totals[c]: 1 for c in children}}, value, value))
        return everything

    def editable(self):
        return self.expanded()

    def copied(self, nodes):
        units = []
        for unit in self.units:
            group = unit.group
            units.append(unit._replace(
                group=group.copied({name: nodes[name] for name in group.nodes})))
        return Nested(units, self.parents, self.extra)


class Tree:
    """Which unit lies in which, from the number of each one's parent."""

    def __init__(self, parents):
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


def as_nested(units, parents, extra):
    """One `Nested` for each unit that lies in no other, with all that lie in it.
    A unit all by itself keeps the group it has."""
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
