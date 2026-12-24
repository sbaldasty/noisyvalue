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
"""

import numpy as np

from ..factors import Likelihood, Linear
from ..graph import Unknown, operate
from ..groups import Group
from .evidence import BoundedHistogram, ExactHistogram, ZeroRegion
from .solve import Resolution, _apply_bounds, _apply_zeros

MAX_CELLS = 100_000


class Reconciler:
    """Prepared for some measurements of one universe, to `solve` areas."""

    def __init__(self, measurements, family):
        self.measurements = list(measurements)
        self.family = family
        self.finest = max(self.measurements, key=lambda m: m.cells)
        if self.finest.cells > MAX_CELLS:
            raise ValueError(
                f"{self.finest.name!r} has {self.finest.cells:,} cells per area, too many "
                f"to reconcile (at most {MAX_CELLS:,}); name coarser measurements")
        # For each measurement, where each of the finest cells belongs, or -1
        self._places = {m.name: self._place(m) for m in self.measurements}

    def _place(self, measurement):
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

    def solve(self, rows, evidence=()):
        """One area: `(obs, roots)` for each measurement by name, and notes on
        unused evidence.  `rows` are the `MeasurementRow`s by name; one for the
        finest measurement is needed, and others may be missing."""
        resolution, ties = self._pin(evidence)
        exact = resolution.exact.reshape(-1)
        area = _Area(self.family)

        free = np.flatnonzero(np.isnan(exact))
        for cells, total in ties:
            area.know(cells, total)
        for name, row in self._ordered(rows):
            values = np.asarray(row.values)
            places = self._places[name]
            if len(values) != self._size(name):
                raise ValueError(f"measurement {name!r}: {len(values)} cells do not match its shape")
            for place, cells, pinned in self._members(name, places, free, exact):
                if len(cells):
                    area.measure(cells, int(values[place]) - pinned, row.variance)
        area.attach()

        results = {}
        for m in self.measurements:
            row = rows.get(m.name)
            obs = np.zeros(m.cells, dtype="int64")
            roots = np.empty(m.cells, dtype=object)
            for place, cells, pinned in self._members(m.name, self._places[m.name], free, exact):
                root = area.sum(cells)
                roots[place] = operate("add", root, pinned) if pinned or not len(cells) else root
                obs[place] = pinned if row is None or not len(cells) else row.values[place]
            results[m.name] = obs, roots
        return results, resolution.notes

    def _size(self, name):
        return next(m.cells for m in self.measurements if m.name == name)

    def _ordered(self, rows):
        """The finest measurement first, as every cell needs one."""
        yield self.finest.name, rows[self.finest.name]
        for name, row in rows.items():
            if name != self.finest.name:
                yield name, row

    def _members(self, name, places, free, exact):
        """For each place in a measurement, its unknown cells and the sum of
        its known ones."""
        size = self._size(name)
        known = ~np.isnan(exact) & (places >= 0)
        pinned = np.bincount(places[known], weights=exact[known], minlength=size)
        inside = free[places[free] >= 0]
        inside = inside[np.argsort(places[inside], kind="stable")]
        ends = np.searchsorted(places[inside], np.arange(size + 1))
        for place in range(size):
            yield place, inside[ends[place]:ends[place + 1]], int(pinned[place])

    def _pin(self, evidence):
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
        ties = []
        for item in evidence:
            if not isinstance(item, ExactHistogram):
                continue
            for block in item.blocks(binnings, shape):
                cells = block.cells[np.isnan(exact[block.cells])]
                if not len(cells):
                    continue
                if not block.exact:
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


class _Area:
    """The unknowns of one area: its finest cells, and measured sums of them.
    Each is known by the set of cells it adds up."""

    def __init__(self, family):
        self._family = family
        self._unknowns = {}     # cells as bytes -> Unknown
        self._totals = {}       # cells as bytes -> a sum known exactly
        self._factors = []
        self._tied = []         # (cells, unknown or None) for each sum

    def know(self, cells, total):
        if cells.tobytes() not in self._totals:
            self._totals[cells.tobytes()] = total
            self._tied.append((cells, None, total))

    def measure(self, cells, obs, variance):
        key = cells.tobytes()
        if key in self._totals:
            return      # a noisy measurement of a known number
        node = self._unknowns.get(key)
        if node is None:
            node = self._unknowns[key] = Unknown(None)
            if len(cells) > 1:
                self._tied.append((cells, node, 0))
        law = self._family.law_cls
        scale = self._family.scale_from_variance(float(variance))
        self._factors.append(
            Likelihood(node.name, obs, law, law.Params(loc=0, scale=scale)))

    def sum(self, cells):
        """The node for a sum of cells."""
        key = cells.tobytes()
        if key in self._unknowns:
            return self._unknowns[key]
        if key in self._totals or not len(cells):
            return operate("add", self._totals.get(key, 0), 0)
        node = self._cell(cells[0])
        for cell in cells[1:]:
            node = operate("add", node, self._cell(cell))
        return node

    def _cell(self, cell):
        return self._unknowns[np.asarray([cell]).tobytes()]

    def attach(self):
        """Tell the unknowns what is known, in one `Group` for those that are
        tied together."""
        parent = {node.name: node.name for node in self._unknowns.values()}

        def leader(name):
            while parent[name] != name:
                parent[name] = name = parent[parent[name]]
            return name

        for cells, node, total in self._tied:
            terms = {self._cell(cell).name: 1 for cell in cells}
            if node is not None:
                terms[node.name] = -1
            first, *others = map(leader, terms)
            for other in others:
                parent[leader(other)] = leader(first)
            self._factors.append(Linear(terms, float(total), float(total)))

        nodes, factors = {}, {}
        for node in self._unknowns.values():
            nodes.setdefault(leader(node.name), []).append(node)
        for factor in self._factors:
            factors.setdefault(leader(next(iter(factor.names))), []).append(factor)
        for key, members in nodes.items():
            Group(members, factors.get(key, ())).attach()
