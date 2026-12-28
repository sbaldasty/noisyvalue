"""Several measurements of one area, as measurements of the same cells.

A release may tabulate the same people many times over: by race, by age, by
both, and in total, each with noise of its own.  `Reconciler` takes the cells
of the finest of those measurements as the unknowns.  Every number of another
measurement is then a noisy measurement of a sum of them, so all of them inform
each other and add up in every draw.

Of the evidence it uses structural zeros and exact totals, but no limits.  The
sums overlap, and the solver for that (`solvers.ContinuousSolver`) cannot hold
values to a range, not even to be at least 0.  In exchange, estimates of sums
are unbiased, whereas flat priors from 0 up would make them far too high.  What
was left out is noted.

Most areas of a state are measured alike and have the same cells pinned.  How
their numbers relate is worked out once for all of them, as a `_Plan`, and an
area then only stores its numbers (`blocks.Block`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

from ..blocks import Block, Layout
from ..graph import Constant, operate
from ..groups import observed
from ..nested import KNOWN, Unit
from .evidence import BoundedHistogram, ExactHistogram, ZeroRegion
from .solve import Resolution, _apply_bounds, _apply_zeros

if TYPE_CHECKING:
    from ..graph import Node, Unknown
    from .catalog import Measurement, MeasurementRow
    from .evidence import Evidence
    from .solve import LatticeFamily

    # Some cells, and their exact sum
    type Tie = tuple[np.ndarray, int]

MAX_CELLS = 100_000


class Reconciler:
    """Prepared for some measurements of one universe, to `solve` areas."""

    def __init__(self, measurements: Iterable[Measurement], family: LatticeFamily) -> None:
        self.measurements = list(measurements)
        self.family = family
        self._plans: dict[tuple[Any, ...], _Plan] = {}
        self.finest = max(self.measurements, key=lambda m: m.cells)
        if self.finest.cells > MAX_CELLS:
            raise ValueError(
                f"{self.finest.name!r} has {self.finest.cells:,} cells per area, too many "
                f"to reconcile (at most {MAX_CELLS:,}); name coarser measurements")
        # The finest first, as every cell needs a measurement
        self.ordered = [self.finest, *(m for m in self.measurements if m is not self.finest)]
        # For each measurement, where each of the finest cells belongs, or -1
        self.places = {m.name: self._place(m) for m in self.measurements}

    def _place(self, measurement: Measurement) -> np.ndarray:
        places = np.zeros((1,) * len(self.finest.shape), dtype=np.int64)
        outside = np.zeros_like(places, dtype=bool)
        for axis, (fine, coarse) in enumerate(zip(self.finest.binnings, measurement.binnings)):
            groups = [frozenset(g) for g in fine.partition.groups]
            into = np.full(len(groups), -1)
            for position, group in enumerate(coarse.partition.groups):
                inside = [i for i, g in enumerate(groups) if g <= frozenset(group)]
                if sum(len(groups[i]) for i in inside) != len(group):
                    raise ValueError(
                        f"{measurement.name!r} is not made up of cells of "
                        f"{self.finest.name!r}, so they cannot be reconciled. Include a "
                        "measurement that is at least as fine as all the others")
                into[inside] = position
            into = into.reshape((-1,) + (1,) * (len(self.finest.shape) - axis - 1))
            places = places * len(coarse.partition.groups) + np.maximum(into, 0)
            outside = outside | (into < 0)
        return np.where(outside, -1, places).reshape(-1)

    def solve(self, rows: Mapping[str, MeasurementRow], evidence: Sequence[Evidence] = ()) -> Area:
        """One area, as an `Area`.  `rows` are the `MeasurementRow`s by name; one
        for the finest measurement is needed, and others may be missing."""
        resolution, ties = self._pin(evidence)
        exact = resolution.exact.reshape(-1)
        free = np.isnan(exact)
        values: dict[str, np.ndarray] = {}
        variances: dict[str, float] = {}
        for m in self.ordered:
            if m.name in rows:
                values[m.name] = np.asarray(rows[m.name].values)
                variances[m.name] = float(rows[m.name].variance)
                if len(values[m.name]) != m.cells:
                    raise ValueError(f"measurement {m.name!r}: {len(values[m.name])} cells do "
                                     "not match its shape")

        tied = [cells for cells, _ in ties]
        key = tuple(variances.items()), free.tobytes(), tuple(c.tobytes() for c in tied)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = _Plan(self, variances, np.flatnonzero(free), tied)
        pinned = np.where(free, 0, exact).astype(np.int64)
        return Area(plan, values, pinned, [total for _, total in ties], resolution.notes)

    def _pin(self, evidence: Sequence[Evidence]) -> tuple[Resolution, list[Tie]]:
        """What the evidence says about the finest cells: those it leaves only
        one value, and sums of others that it gives exactly."""
        binnings, shape = self.finest.binnings, self.finest.shape
        # Counts are at least 0, so an upper limit of 0 pins them
        resolution = Resolution(shape, True)
        for item in evidence:
            if isinstance(item, BoundedHistogram):
                _apply_bounds(resolution, item, binnings)
        for item in evidence:
            if isinstance(item, ZeroRegion):
                _apply_zeros(resolution, item, binnings)
        met = np.isnan(resolution.exact) & (resolution.lo == resolution.hi)
        resolution.exact[met] = resolution.lo[met]

        exact = resolution.exact.reshape(-1)
        ties: list[Tie] = []
        for item in evidence:
            if not isinstance(item, ExactHistogram):
                continue
            for block in item.blocks(binnings, shape):
                cells = block.cells[np.isnan(exact[block.cells])]
                if not len(cells):
                    continue
                if block.total is None or not block.exact:
                    resolution.note("evidence unused", block.source, len(cells),
                                    "it does not give the total of whole cells")
                    continue
                total = block.total - int(np.nansum(exact[block.cells]))
                if total == 0 or len(cells) == 1:
                    exact[cells] = total
                else:
                    ties.append((cells, total))
        # A later total may have pinned cells of an earlier one
        ties = [(cells[np.isnan(exact[cells])], total - int(np.nansum(exact[cells])))
                for cells, total in ties]
        ties = [(cells, total) for cells, total in ties if len(cells)]
        limited = np.isnan(resolution.exact) & (
            (resolution.lo > 0) | np.isfinite(resolution.hi))
        if limited.any():
            resolution.note("limits not imposed", "", np.count_nonzero(limited),
                            "reconciled measurements cannot hold cells to a range")
        return resolution, ties


class _Plan:
    """How the numbers of an area relate, for areas in which the same cells are
    `free` and the same measurements were released, with the same `variances`.

    The unknowns are the free cells, and each different sum of several of them
    that was measured.  `tied` are the cells of each sum that is known exactly.
    """

    def __init__(self, reconciler: Reconciler, variances: Mapping[str, float], free: np.ndarray,
                 tied: Sequence[np.ndarray]) -> None:
        self.reconciler = reconciler
        self.variances = variances
        self.tie_of: dict[bytes, int] = {}      # cells as bytes -> position in `tied`
        for i, cells in enumerate(tied):
            self.tie_of.setdefault(cells.tobytes(), i)
        self.unknown_of: dict[bytes, int] = {}  # cells as bytes -> number of the unknown
        # measurement -> {place: its free cells, if any}
        self.cells: dict[str, dict[int, np.ndarray]] = {}
        sums: list[tuple[np.ndarray, int | None]] = [(cells, None) for cells in tied]
        # For each number that is used
        measured: list[int] = []
        taken: list[int] = []
        scales: list[float] = []
        start = 0
        for m in reconciler.ordered:
            self.cells[m.name] = self._by_place(reconciler.places[m.name], free)
            if m.name not in variances:
                continue
            scale = reconciler.family.scale_from_variance(variances[m.name])
            for place, cells in self.cells[m.name].items():
                key = cells.tobytes()
                if key in self.tie_of:
                    continue    # a noisy measurement of a known number
                if key not in self.unknown_of:
                    self.unknown_of[key] = len(self.unknown_of)
                    if len(cells) > 1:
                        sums.append((cells, self.unknown_of[key]))
                measured.append(self.unknown_of[key])
                taken.append(start + place)
                scales.append(scale)
            start += m.cells
        self._split(sums, np.array(measured, int), np.array(taken, int), np.array(scales))

    @staticmethod
    def _by_place(places: np.ndarray, free: np.ndarray) -> dict[int, np.ndarray]:
        inside = free[places[free] >= 0]
        inside = inside[np.argsort(places[inside], kind="stable")]
        found, starts = np.unique(places[inside], return_index=True)
        return dict(zip(found.tolist(), np.split(inside, starts[1:])))

    def _split(self, sums: Sequence[tuple[np.ndarray, int | None]], measured: np.ndarray,
               taken: np.ndarray, scales: np.ndarray) -> None:
        """Divide the unknowns into `parts` that are tied together."""
        rows: list[int] = []
        columns: list[int] = []
        signs: list[float] = []
        for row, (cells, unknown) in enumerate(sums):
            rows += [row] * len(cells)
            columns += [self.unknown_of[cell.tobytes()] for cell in cells[:, None]]
            signs += [1.0] * len(cells)
            if unknown is not None:
                rows.append(row)
                columns.append(unknown)
                signs.append(-1.0)
        size = len(self.unknown_of)
        matrix = scipy.sparse.csr_array((signs, (rows, columns)), shape=(len(sums), size))
        _, part = scipy.sparse.csgraph.connected_components(abs(matrix).T @ abs(matrix))
        part_of_sum = part[matrix.indices[matrix.indptr[:-1]]]

        # unknown -> its part, and position there
        self.place_of: list[tuple[int, int]] = [(-1, -1)] * size
        self.parts: list[tuple[Layout | None, np.ndarray, np.ndarray, np.ndarray]] = []
        for number in range(part.max(initial=-1) + 1):
            unknowns = np.flatnonzero(part == number)
            local = np.full(size, -1)
            local[unknowns] = np.arange(len(unknowns))
            for unknown in unknowns:
                self.place_of[unknown] = number, int(local[unknown])
            used = np.flatnonzero(local[measured] >= 0)
            tying = np.flatnonzero(part_of_sum == number)
            layout = None
            if len(tying):
                layout = Layout(len(unknowns), self.reconciler.family.law_cls,
                                local[measured[used]], scales[used], matrix[tying][:, unknowns])
            self.parts.append((layout, taken[used], scales[used], tying))


class Area:
    """The reconciled measurements of one area.  `notes` tell what evidence was
    not used, and `variances` are those of the measurements by name."""

    def __init__(self, plan: _Plan, values: Mapping[str, np.ndarray], pinned: np.ndarray,
                 totals: Sequence[int], notes: list[dict[str, Any]]) -> None:
        self.variances = plan.variances
        self.notes = notes
        self._plan = plan
        self._totals = totals
        self._pinned = pinned if pinned.any() else None
        ordered = [m for m in plan.reconciler.ordered if m.name in values]
        self._values = np.concatenate([values[m.name] for m in ordered])
        if abs(self._values).max(initial=0) < 2 ** 31:
            self._values = self._values.astype(np.int32)    # there may be many areas
        self._starts = dict(zip(
            (m.name for m in ordered), np.cumsum([0, *(m.cells for m in ordered)]).tolist()))

        # What is measured is the free cells only
        known = np.concatenate([self._pinned_by_place(m) for m in ordered])
        self._parts: list[Block | Unknown] = []
        for layout, taken, scales, tying in plan.parts:
            obs = (self._values[taken] - known[taken]).astype(self._values.dtype)
            if layout is None:
                law = plan.reconciler.family.law_cls
                self._parts.append(observed(
                    *((int(o), law, dict(loc=0, scale=float(s))) for o, s in zip(obs, scales))))
            else:
                self._parts.append(Block(layout, obs, np.array(
                    [totals[i] if i < len(totals) else 0 for i in tying], dtype=float)))

    @property
    def nodes(self) -> int:
        """How many unknowns have a node so far."""
        return sum(len(p.nodes) if isinstance(p, Block) else 1 for p in self._parts)

    def unit(self, measurement: Measurement) -> Unit | np.ndarray:
        """This area as a `nested.Unit` that is linked to others through every number
        of a measurement, or if they are all known exactly, those plain numbers."""
        known = self._pinned_by_place(measurement)
        positions = [KNOWN] * measurement.cells
        numbers: set[int] = set()
        for place, cells in self._plan.cells[measurement.name].items():
            tie = self._plan.tie_of.get(cells.tobytes())
            if tie is not None:
                known[place] += int(self._totals[tie])
                continue
            unknown = self._plan.unknown_of.get(cells.tobytes())
            if unknown is None:
                raise NotImplementedError(
                    f"areas can only be linked through numbers that were measured in each, "
                    f"and {measurement.name!r} was not")
            number, positions[place] = self._plan.place_of[unknown]
            numbers.add(number)
        if not numbers:
            return known
        if len(numbers) > 1:
            raise NotImplementedError(
                f"the numbers of {measurement.name!r} are not tied to each other, so areas "
                "cannot be linked through all of them. Reconcile a measurement of their "
                "total too")
        part = self._parts[numbers.pop()]
        return Unit(part if isinstance(part, Block) else part.group,
                    tuple(positions), tuple(known.tolist()))

    def _pinned_by_place(self, measurement: Measurement) -> np.ndarray:
        """The sum of the known cells in each place of a measurement."""
        if self._pinned is None:
            return np.zeros(measurement.cells, dtype=np.int64)
        places = self._plan.reconciler.places[measurement.name]
        return np.bincount(places[places >= 0], self._pinned[places >= 0],
                           measurement.cells).astype(np.int64)

    def _unknown(self, cells: np.ndarray) -> Unknown:
        number, position = self._plan.place_of[self._plan.unknown_of[cells.tobytes()]]
        part = self._parts[number]
        return part.node(position) if isinstance(part, Block) else part

    def measurement(self, measurement: Measurement) -> tuple[np.ndarray, np.ndarray]:
        """The observed numbers and the graphs of a measurement's cells."""
        name = measurement.name
        pinned = self._pinned_by_place(measurement)
        obs = pinned.copy()
        roots = np.empty(measurement.cells, dtype=object)
        roots[:] = _ZERO
        for place in np.flatnonzero(pinned):
            roots[place] = Constant(int(pinned[place]))
        start = self._starts.get(name)
        for place, cells in self._plan.cells[name].items():
            root, derived = self._sum(cells)
            known = int(pinned[place])
            roots[place] = operate("add", root, known) if known else root
            obs[place] = (derived + known if start is None else self._values[start + place])
        return obs, roots

    def _sum(self, cells: np.ndarray) -> tuple[Node, int]:
        """The graph for the sum of some free cells, and what it is according to
        the finest measurement, or exactly if that is known."""
        tie = self._plan.tie_of.get(cells.tobytes())
        if tie is not None:
            return Constant(int(self._totals[tie])), int(self._totals[tie])
        obs = int(self._values[cells].sum(dtype=np.int64))
        if cells.tobytes() in self._plan.unknown_of:
            return self._unknown(cells), obs
        root: Node = self._unknown(cells[:1])
        for cell in cells[1:, None]:
            root = operate("add", root, self._unknown(cell))
        return root, obs


# Most cells of most areas are pinned to this
_ZERO = Constant(0)
