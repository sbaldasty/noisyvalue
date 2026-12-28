"""Groups stored as arrays, for many alike.

The blocks of a state are each measured in the same way: the same sums of the
same cells, with the same noise.  Only the numbers differ.  A `Block` is a
`Group` that keeps its numbers in an array and shares everything else, its
`Layout`, with others.

This changes how the factors are stored, not what they say: a block's unknowns
are ordinary ones, with a `Likelihood` for each measurement and a `Linear` for
each sum.  But each `Unknown` is only created when it is asked for, as most
never are, and solvers can work on the arrays.  Whatever needs the factors
themselves gets them from `expanded`, an ordinary `Group`; an assumption about
an unknown puts that in the block's place.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse

from .factors import Conditional, Likelihood, Linear, Prior
from .graph import Name, Unknown
from .groups import Group
from .laws import Tabulated, Weights

if TYPE_CHECKING:
    import numpy.typing as npt

    from .factors import Suppressed
    from .laws import Law
    from .nested import Nested
    from .solvers import Solver


class Layout:
    """What blocks have in common.

    There are `size` unknowns.  Measurement `i` is of unknown `measured[i]`,
    with noise from `law` of scale `scales[i]`, and every unknown has at least
    one.  `sums` is a sparse matrix of signs, 1 or -1, with a row for each sum
    of unknowns that is known exactly.
    """

    def __init__(self, size: int, law: type[Law], measured: npt.ArrayLike, scales: npt.ArrayLike,
                 sums: Any) -> None:
        self.size = int(size)
        self.law = law
        self.measured = np.asarray(measured, dtype=np.int64)
        self.scales = np.asarray(scales, dtype=float)
        self.sums = scipy.sparse.csr_array(sums, dtype=float)
        weights = 1 / self.scales ** 2
        self.variance = 1 / np.bincount(self.measured, weights, self.size)
        self._weights = weights * self.variance[self.measured]
        # Why a solver cannot handle such blocks, or None
        self.refusals: dict[type[Solver], str | None] = {}

    def centers_of(self, obs: np.ndarray) -> np.ndarray:
        """`centers` for many blocks, one per row."""
        combine = scipy.sparse.csr_array(
            (self._weights, (self.measured, np.arange(len(self.measured)))),
            shape=(self.size, len(self.measured)))
        return (combine @ obs.T.astype(float)).T

    def centers(self, obs: np.ndarray) -> np.ndarray:
        """The best estimate of each unknown from its own measurements."""
        return np.bincount(self.measured, self._weights * obs, self.size)


class SharedSize:
    """The prior of counts that share an unknown size, for many blocks.

    `weights` says how common each size is.  The counts are of several kinds, and
    `tables[k, i, s]` is the probability that one of kind `k` is `first + i` at size `s`.
    """

    def __init__(self, weights: npt.ArrayLike, first: int, tables: npt.ArrayLike) -> None:
        self.weights = np.asarray(weights, dtype=float)
        self.first = int(first)
        self.tables = np.asarray(tables, dtype=float)
        if self.tables.ndim != 3 or self.weights.shape != self.tables.shape[2:]:
            raise ValueError("Tables must have a column for each size")


class Block(Group):
    """A `Group` with the given `Layout`.  `obs` are its measurements, and
    `totals` the values of its sums.  If its members have a `prior`, a `SharedSize`,
    `kinds` has the kind of each, or -1 for a member that has none."""

    ranges = {}
    priors = {}
    conditionals = {}

    layout: Layout

    def __init__(self, layout: Layout, obs: np.ndarray, totals: np.ndarray, base: str | None = None,
                 prior: SharedSize | None = None, kinds: npt.ArrayLike | None = None) -> None:
        self.layout = layout  # type: ignore
        self.obs = obs
        self.totals = totals
        self.prior_of_all = prior
        self.kinds = None if prior is None else np.asarray(kinds, dtype=np.int64)
        self.base = Name.fresh() if base is None else base     # starts the members' names
        self.nodes = {}         # name -> Unknown, for those created so far
        self._positions: dict[str, int] = {}    # name -> position, for the same
        self._names: dict[int, str] = {}        # and the other way around
        self._expanded: Group | None = None
        # The `Nested` this is a unit of, and its number there
        self.owner: tuple[Nested, int] | None = None
        self.placeholder = Unknown(self.base)
        self.placeholder.group = self

    def give_prior(self, prior: SharedSize, kinds: npt.ArrayLike) -> None:
        """As if made with these.  Only for a block that nothing was made from yet."""
        if self.nodes or self._expanded is not None:
            raise ValueError("This block is in use, so its factors cannot change")
        self.prior_of_all, self.kinds = prior, np.asarray(kinds, dtype=np.int64)

    def node(self, position: int) -> Unknown:
        """The unknown at a position."""
        name = self._names.get(position)
        if name is None:
            node = Unknown(f"{self.base}[{position}]")
            node.group = self
            self.place(node, position)
            if self.owner is not None:
                node.group, number = self.owner
                node.group.created(node, number)
            return node
        return self.nodes[name]

    def place(self, node: Unknown, position: int) -> None:
        """Let `node` be the unknown at a position that has none yet."""
        self.nodes[node.name] = node
        self._positions[node.name] = position
        self._names[position] = node.name

    def position(self, name: str) -> int:
        return self._positions[name]

    @property
    def members(self) -> int:
        return self.layout.size

    def expanded(self) -> Group:
        if self._expanded is None:
            layout = self.layout
            nodes = [self.node(i) for i in range(layout.size)]
            group = Group(nodes)
            for i, obs, scale in zip(layout.measured, self.obs, layout.scales):
                group.add(Likelihood(
                    nodes[i].name, int(obs) if layout.law.integer_valued else float(obs),
                    layout.law, layout.law.Params(loc=0, scale=float(scale))))
            sums = layout.sums
            for row, total in enumerate(self.totals):
                part = slice(sums.indptr[row], sums.indptr[row + 1])
                group.add(Linear(
                    {nodes[i].name: int(sign)
                     for i, sign in zip(sums.indices[part], sums.data[part])},
                    float(total), float(total)))
            prior = self.prior_of_all
            if prior is not None:
                size = Unknown(f"{self.base}[size]")
                group.absorb(Group([size], [Prior(
                    size.name, Tabulated, Weights(0, prior.weights))]))
                for node, kind in zip(nodes, self.kinds):  # type: ignore
                    if kind >= 0:
                        group.add(Conditional(
                            node.name, size.name, prior.first, prior.tables[kind].T))
            self._expanded = group
        return self._expanded

    def editable(self) -> Group:
        return self.expanded().editable()

    def copied(self, nodes: Mapping[str, Unknown]) -> Block:
        new = Block(self.layout, self.obs, self.totals,
                    prior=self.prior_of_all, kinds=self.kinds)
        for name, node in self.nodes.items():
            new.place(nodes[name], self._positions[name])
        return new

    # What a `Group` keeps, for whoever asks

    @property
    def dependent(self) -> bool:
        return self.prior_of_all is not None

    def without_prior(self) -> Block:
        return Block(self.layout, self.obs, self.totals)

    @property
    def linears(self) -> dict[frozenset[tuple[str, int]], Linear]:  # type: ignore
        return self.expanded().linears

    @property
    def measurements(  # type: ignore
            self) -> dict[str, tuple[Likelihood | Suppressed, ...]]:
        return self.expanded().measurements

    def integer_valued(self, name: str) -> bool:
        return self.layout.law.integer_valued

    @property
    def lone(self) -> bool:
        return False
