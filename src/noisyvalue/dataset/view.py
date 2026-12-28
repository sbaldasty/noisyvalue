"""A view: a set of areas whose latent cells are resolved once and shared.

The contract, which is the whole point of the type:

**Two measurements read from the same view are jointly consistent wherever
they name the same latent cells; two views are independent.**

That is honest about both halves.  A view is stateful and holds memory -- it
memoizes a node per cell it has resolved -- and in exchange, asking for the
same measurement twice returns the *same node objects*, so sampling the two
together cannot disagree.  Without a view, `Name.fresh()` hands out a new
name every time and two reads of one physical unknown are two independent
posteriors.

What a view does *not* do unless asked is to reconcile overlapping measurements
of the same cells.  `sex*hispanic` and `detailed` measure the same latent
histogram, but each cell is resolved from the declared exact evidence plus one
chosen measurement -- the first that names it -- and everything that implies
was discarded is reported by `unused_evidence()` rather than dropped quietly.

To use more of the release, or assume more, give a view `evidence` and `assume`, two
lists of components (`components.py`):

    view = product.view("block", evidence=[Reconcile(), CombineLevels()], assume=[])

`Reconcile` takes overlapping measurements together, and `CombineLevels` adds those of
every larger area.  `view.assumptions` lists all that is assumed, with what was learned.

A release may leave out an area that is the only one within a larger area, as the
two are the same.  Its measurements are then those of the larger area, which the
view finds by itself.  `stand_ins` tells which.  Those numbers are the *same*
measurement as in a view of the larger areas, so do not combine the two as if they
were separate ones.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..graph import operate
from ..nested import Unit, as_nested
from ..pandas import NoisyIntArray
from ..sample import sample_noisy_values
from .catalog import MeasurementRow
from .components import AtLeastZero, CombineLevels, Reconcile, TiedAreas, compose, find
from .draws import Draws
from .reconcile import Reconciler
from .solve import DiscreteGaussianFamily, LatticeFamily, build_values, solve

if TYPE_CHECKING:
    from ..graph import Node
    from ..util import Seed
    from .catalog import Geo, Measurement, Product, Universe
    from .components import Assumption, DataUse
    from .evidence import Evidence
    from .reconcile import Area
    from .solve import BlockStrategy, NoiseFamily

MATERIALIZE_WARN_CELLS = 2_000_000


class View:
    def __init__(self, product: Product, geography: str, *, evidence: Iterable[DataUse] | None = (),
                 assume: Iterable[Assumption] | None = None, apply_constraints: bool = True,
                 family: NoiseFamily | None = None, strategy: BlockStrategy | None = None,
                 **selection: Any) -> None:
        self.product = product
        self.plan = product.plan(geography)
        self.selection = dict(selection)
        self.evidence, self.assumptions = compose(evidence, assume)
        self.nonnegative = find(self.assumptions, AtLeastZero) is not None
        self.apply_constraints = apply_constraints
        self.family = family or DiscreteGaussianFamily()
        self.strategy = strategy
        self._reconciler: Reconciler | None = None
        self._link: Measurement | None = None
        reconcile = find(self.evidence, Reconcile)
        if reconcile is not None:
            if not isinstance(self.family, LatticeFamily):
                raise TypeError(f"`Reconcile` needs a `LatticeFamily` of noise, which "
                                f"{type(self.family).__name__} is not")
            self._reconciler = Reconciler(reconcile.measurements(product), self.family)
        self._reconciled: dict[Geo, Area] = {}
        self._left_out: list[Geo] = []      # areas without any measurement
        levels = find(self.evidence, CombineLevels)
        if levels is not None:
            assert self._reconciler is not None     # `compose` checked that
            # The measurement that ties levels together
            self._link = levels.link(product, self._reconciler)

        product.source.check_selection(self.plan.read_level, self.selection)

        self._keys = _CellKeys(product.universe)
        # geo key -> {cell key: (obs, root)}
        self._cells: dict[Geo, dict[int, tuple[int, Node]]] = {}
        # By measurement name
        self._rows: dict[str, list[MeasurementRow]] = {}
        self._frames: dict[str, pd.DataFrame] = {}
        self._evidence: Mapping[Geo, Sequence[Evidence]] | None = None
        self._notes: list[dict[str, Any]] = []
        # Areas measured only as a larger area that is the same one:
        # geo key -> (level, geo key) of that
        self.stand_ins: dict[Geo, tuple[str, Geo]] = {}
        self._overlaps = 0

    def __repr__(self) -> str:
        return (f"<View of {self.product.name} at {self.plan.level.name!r}: "
                f"{len(self._frames)} measurements, {self.cells:,} cells held>")

    @property
    def cells(self) -> int:
        """Latent cells this view currently holds a node for."""
        return (sum(len(cells) for cells in self._cells.values())
                + sum(area.nodes for area in self._reconciled.values()))

    # ── reading ─────────────────────────────────────────────────────────────

    def query(self, name: str) -> pd.DataFrame:
        """Resolve one measurement over the view's areas as a tidy frame."""
        return self.queries([name])

    def queries(self, names: str | Iterable[str]) -> pd.DataFrame:
        """Resolve several measurements in one pass over the source."""
        if isinstance(names, str):
            names = [names]
        measurements = [self.product.measurement(n) for n in names]

        missing = [m for m in measurements if m.name not in self._frames]
        if missing and self._reconciler is not None:
            together = self._reconciler.measurements
            others = {m.name for m in missing} - {m.name for m in together}
            if others:
                raise ValueError(
                    f"This view reconciles {[m.name for m in together]} only; add "
                    f"{sorted(others)} to `Reconcile`, or open another view")
            self._fetch(together)
            if not self._reconciled:
                self._reconcile(self._reconciler)
        elif missing:
            self._fetch(missing)
        if missing:
            for m in missing:
                self._frames[m.name] = self._resolve(m)

        frames = [self._frames[m.name] for m in measurements]
        out = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        return out.copy()

    def _fetch(self, measurements: Sequence[Measurement]) -> None:
        wanted = [m for m in measurements
                  if m.native is not None and m.name not in self._rows]
        if wanted:
            fetched: dict[str, list[MeasurementRow]] = {m.name: [] for m in wanted}
            for row in self.product.source.read_measurements(
                    self.plan.read_level, self.selection, wanted):
                fetched[row.measurement].append(row)
            self._rows.update(fetched)
        for m in measurements:
            self._rows.setdefault(m.name, [])
        if self.apply_constraints and self._evidence is None:
            self._evidence = self.product.source.read_evidence(
                self.plan.read_level, self.selection)
        elif self._evidence is None:
            self._evidence = {}
        self._find_stand_ins(wanted)

    def _evidence_of(self, geo: Geo) -> Sequence[Evidence]:
        return (self._evidence or {}).get(geo, ()) if self.apply_constraints else ()

    def _find_stand_ins(self, measurements: Sequence[Measurement]) -> None:
        """Measurements for the areas that have none of their own, from the
        smallest measured area that contains them and no other area."""
        source, level = self.product.source, self.plan.read_level
        known = list(source.areas(level, self.selection))
        # (geo key, measurement name) of what is missing
        missing: set[tuple[Geo, str]] = set()
        for m in measurements:
            measured = {row.geo for row in self._rows[m.name]}
            missing.update((geo, m.name) for geo in known if geo not in measured)
        if not missing:
            return

        around = {geo: list(source.containing(level, geo)) for geo in known}
        inside = Counter(area for areas in around.values() for area in areas)
        # The larger areas to try, by level, with the area each may stand in for
        candidates: dict[str, dict[Geo, Geo]] = {}
        for geo in sorted({geo for geo, _ in missing}):
            for larger, key in around[geo]:
                if inside[larger, key] > 1:
                    break
                candidates.setdefault(larger, {})[key] = geo
        for larger in sorted(candidates, key=source.levels().index, reverse=True):
            wanted = {geo for geo, _ in missing} & set(candidates[larger].values())
            if not wanted:
                continue
            for row in source.read_measurements(larger, self.selection, measurements):
                geo = candidates[larger].get(row.geo)
                if (geo, row.measurement) in missing:
                    missing.remove((geo, row.measurement))
                    self.stand_ins[geo] = larger, row.geo
                    self._rows[row.measurement].append(MeasurementRow(
                        geo, row.measurement, row.values, row.variance))
        for m in measurements:
            self._rows[m.name].sort(key=lambda row: row.geo)

        left = self._left_out = sorted({geo for geo, name in missing if self._rows[name]})
        if left:
            warnings.warn(
                f"{len(left):,} areas at {level!r}, such as {left[0]!r}, are known to the "
                "release but have no measurement, so they are left out, and sums over "
                "areas miss them.", stacklevel=5)

    # ── resolution ──────────────────────────────────────────────────────────

    def _reconcile(self, reconciler: Reconciler) -> None:
        """Resolve every area for all reconciled measurements together."""
        by_geo = _by_geo(row for m in reconciler.measurements for row in self._rows[m.name])
        finest = reconciler.finest
        absent = [geo for geo, rows in by_geo.items() if finest.name not in rows]
        if absent:
            raise ValueError(
                f"{finest.name!r} was not released for {len(absent)} of the areas, such "
                f"as {absent[0]!r}, and the other measurements cannot do without it")
        for geo, rows in by_geo.items():
            area = self._reconciled[geo] = reconciler.solve(rows, self._evidence_of(geo))
            for note in area.notes:
                self._notes.append({"geo": geo, "measurement": finest.name, **note})
        # The areas have what is needed of these
        self._rows.clear()
        if self._link is not None:
            self._combine_levels(reconciler, self._link)

    def _combine_levels(self, reconciler: Reconciler, link: Measurement) -> None:
        """Tie the areas to all larger ones, through the numbers of `link`."""
        if self._left_out:
            raise ValueError(
                f"Areas such as {self._left_out[0]!r} have no measurement, so the others do not "
                "add up to the larger areas, and levels cannot be combined")
        source, selection = self.product.source, self.selection
        # A stand-in is one area with two names
        areas = {self.stand_ins.get(geo, (self.plan.read_level, geo)): area
                 for geo, area in self._reconciled.items()}
        for level in source.whole_levels(self.plan.read_level, selection):
            evidence = source.read_evidence(level, selection) if self.apply_constraints else {}
            rows = _by_geo(source.read_measurements(
                level, selection, reconciler.measurements))
            for geo, own in rows.items():
                if (level, geo) not in areas:
                    areas[level, geo] = reconciler.solve(own, evidence.get(geo, ()))

        units = {place: area.unit(link) for place, area in areas.items()}
        number = {place: i for i, place in enumerate(
            place for place, unit in units.items() if isinstance(unit, Unit))}
        extra = np.zeros((len(number), link.cells))
        parents = np.full(len(number), -1)
        for place, unit in units.items():
            around = next((p for p in source.containing(*place) if p in number), None)
            if place in number:
                parents[number[place]] = -1 if around is None else number[around]
            elif around is not None:
                extra[number[around]] += unit
        groups = as_nested(
            [unit for unit in units.values() if isinstance(unit, Unit)], parents, extra)
        tied = TiedAreas(groups, link, [
            geo for (_, geo), i in number.items() if parents[i] < 0 and i not in parents],
            self._notes)
        self.assumptions = tuple(one.apply(tied) for one in self.assumptions)

    @staticmethod
    def _warn_size(total_cells: int) -> None:
        if total_cells > MATERIALIZE_WARN_CELLS:
            warnings.warn(
                f"materializing {total_cells:,} noisy values; consider "
                "narrowing the geography, selection, or measurement list.",
                stacklevel=5)

    def _resolve(self, measurement: Measurement) -> pd.DataFrame:
        if self._reconciler is not None:
            self._warn_size(len(self._reconciled) * measurement.cells)
            blocks = [area.measurement(measurement) for area in self._reconciled.values()]
            variances = [area.variances.get(measurement.name, 0.0)
                         for area in self._reconciled.values()]
            return self._frame(measurement, list(self._reconciled), variances,
                               [obs for obs, _ in blocks], [roots for _, roots in blocks])
        rows: Sequence[MeasurementRow | None] = self._rows[measurement.name]
        geos = [row.geo for row in self._rows[measurement.name]]
        if not rows:
            # No released query here.  Either the product never had one (the
            # housing-unit total is invariant, so it was never noised) or the
            # level does not carry it (the person total is a DP query
            # everywhere but nationally, where it is an invariant instead).
            # Both are the same thing to the solver: resolve from evidence
            # alone, and complain if that leaves a cell free.
            geos = sorted(self._evidence or ())
            rows = [None] * len(geos)
            if not geos:
                warnings.warn(
                    f"{measurement.name!r} has no released query at "
                    f"{self.plan.read_level!r} and no evidence to serve it "
                    "from; returning no rows."
                    + ("" if self.apply_constraints else
                       " Evidence is off (apply_constraints=False)."),
                    stacklevel=4)

        self._warn_size(len(geos) * measurement.cells)

        keys = self._keys.for_measurement(measurement)
        obs_blocks, root_blocks = [], []
        for geo, row in zip(geos, rows):
            obs, roots = self._resolve_area(measurement, geo, row, keys)
            obs_blocks.append(obs)
            root_blocks.append(roots)

        return self._frame(measurement, geos, [0.0 if r is None else r.variance for r in rows],
                           obs_blocks, root_blocks)

    def _resolve_area(self, measurement: Measurement, geo: Geo, row: MeasurementRow | None,
                      keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        owned = self._cells.setdefault(geo, {})
        held = [owned[int(k)] for k in keys if int(k) in owned]
        if len(held) == len(keys):
            # every cell of this measurement is already resolved in this view
            return (np.array([c[0] for c in held], dtype="int64"),
                    np.array([c[1] for c in held], dtype=object))

        values = None if row is None else row.values
        variance = 0.0 if row is None else row.variance

        resolution = solve(
            measurement, values, variance, self._evidence_of(geo),
            nonnegative=self.nonnegative, family=self.family,
            strategy=self.strategy)
        obs, roots = build_values(resolution, values, variance, self.family)

        for note in resolution.notes:
            self._notes.append({"geo": geo, "measurement": measurement.name, **note})
        for position, key in enumerate(keys):
            key = int(key)
            if key in owned:
                self._overlaps += 1
            else:
                owned[key] = (obs[position], roots[position])
        return obs, roots

    # ── frame assembly ──────────────────────────────────────────────────────

    def _frame(self, measurement: Measurement, geos: Sequence[Geo], variances: Sequence[float],
               obs_blocks: Sequence[np.ndarray], root_blocks: Sequence[np.ndarray]) -> pd.DataFrame:
        axes = self.product.universe.axis_names
        n_cells = measurement.cells
        labels = _label_columns(measurement)

        obs = (np.concatenate(obs_blocks) if obs_blocks
               else np.empty(0, dtype="int64"))
        roots = (np.concatenate(root_blocks) if root_blocks
                 else np.empty(0, dtype=object))

        geo_column = np.repeat(np.asarray(geos, dtype=object), n_cells)
        frame = pd.DataFrame({
            **self.product.source.geo_columns(
                self.plan.read_level, self.selection, geo_column),
            "measurement": measurement.name,
            **{axis: np.tile(labels[a], len(geos)) for a, axis in enumerate(axes)},
            "value": NoisyIntArray(obs, roots),
            "variance": np.repeat(np.array(variances, dtype="float64"), n_cells),
        })
        if self.plan.aggregate:
            frame = self._aggregate(frame, axes, geo_column, n_cells)
        return frame

    def _aggregate(self, frame: pd.DataFrame, axes: Sequence[str], geo_column: np.ndarray,
                   n_cells: int) -> pd.DataFrame:
        """Sum finer-level rows up to the requested partition.

        This is the meet of two incomparable geographic partitions, computed
        the only way it can be: descend to the atoms the source does measure
        and re-aggregate.

        The summed rows no longer correspond to one source area, so `geoid`
        becomes the aggregate key, `geocode` is dropped, and any flag that
        disagrees among the contributors (a block group straddling the AIAN
        branch, say) is left missing rather than picked arbitrarily.
        """
        frame = frame.copy()
        key = self.plan.key
        assert key is not None      # `GeoLevel` checked that
        frame["geoid"] = [key(g) for g in geo_column]
        flags = [c for c in ("aian",) if c in frame.columns]
        group_cols = ["geoid", "measurement", *axes]

        out, groups = _summed(frame, group_cols)
        variances: Any = frame["variance"].array
        out["variance"] = [float(variances[rows].sum()) for rows in groups]
        for column in flags:
            found = [pd.unique(frame[column].array[rows].dropna()) for rows in groups]
            out[column] = [f[0] if len(f) == 1 else pd.NA for f in found]
        out["geoid"] = out["geoid"].astype("string")
        for column in flags:
            out[column] = pd.array(out[column], dtype="boolean")  # type: ignore
        out["geocode"] = pd.array([pd.NA] * len(out), dtype="string")
        return out[["geoid", "geocode", *flags, "measurement", *axes,  # type: ignore
                    "value", "variance"]]

    # ── derived values ──────────────────────────────────────────────────────

    def rollup(self, name: str, **binnings: str) -> pd.DataFrame:
        """Coarsen a resolved measurement by summing the cells it already holds.

        Unlike two separately measured queries, this *is* jointly consistent
        with its source: the coarse cells are derived nodes over the very
        nodes the fine measurement resolved.  Each target binning must be a
        coarsening of the one the measurement uses -- core checks that against
        the refinement lattice rather than trusting the caller.
        """
        measurement = self.product.measurement(name)
        universe = self.product.universe
        targets = []
        for axis, spec in zip(universe.axes, measurement.specs):
            target = binnings.get(axis.name, spec)
            if not axis.refines(spec, target):
                raise ValueError(
                    f"axis {axis.name!r}: {spec!r} does not refine {target!r}, "
                    "so the measurement cannot be summed up to it")
            targets.append(axis.binning(target))

        coarse = self.query(measurement.name)
        for a, (spec, target) in enumerate(zip(measurement.specs, targets)):
            axis = universe.axes[a]
            source = axis.binning(spec)
            relabel = {
                source.labels[position]: target.labels[target.partition.block_of(group[0])]
                for position, group in enumerate(source.partition.groups)}
            coarse[axis.name] = coarse[axis.name].map(relabel)  # type: ignore

        group_cols = [c for c in coarse.columns
                      if c not in ("value", "variance", "measurement")]
        out, groups = _summed(coarse, group_cols)
        out["measurement"] = f"{measurement.name} rolled up"
        variances: Any = coarse["variance"].array
        out["variance"] = [float(variances[rows].sum()) for rows in groups]
        return out[[*group_cols, "measurement", "value", "variance"]]  # type: ignore

    def aggregate(self, name: str, assignment: Mapping[Any, Any] | pd.Series,
                  into: str | None = None) -> pd.DataFrame:
        """Sum a measurement over areas put together in any way, such as blocks
        into legislative districts.

        `assignment` maps the `geoid` of each area to the label of what it belongs
        to: a dict, or a Series with the geoids as its index.  An area with a missing
        label is left out; one that is not in `assignment` at all is an error.  It may
        have more geoids than the view, since a release has no rows for areas it says
        are empty, but a label that gets no area does not appear in the result.

        Returns a frame with a row for each label and cell, sorted by label.  The
        labels are in the column `into`, by default the name of the Series, or else
        "area".  All sums use the unknowns of this view, so sums from several calls,
        as for several plans, can be sampled together.  For precise sums over many
        areas, open the view with `CombineLevels`.
        """
        assignment = pd.Series(assignment)
        if not assignment.index.is_unique:
            twice = assignment.index[assignment.index.duplicated()][0]  # type: ignore
            raise ValueError(f"The assignment has more than one label for {twice!r}")
        column: Any = into or assignment.name or "area"
        frame = self.query(name)
        if column in frame.columns:
            raise ValueError(f"The result has a column {column!r} already; choose another `into`")
        geoids: Any = frame["geoid"]
        if geoids.isna().any():
            raise ValueError(
                f"Areas at {self.plan.level.name!r} have no standard geoid to assign them by; "
                "open a view of smaller areas")
        position = assignment.index.get_indexer(geoids.astype(object))
        if np.any(position < 0):
            lost = geoids[position < 0].unique()
            raise ValueError(
                f"The assignment lacks {len(lost):,} of the view's areas, such as "
                f"{lost[0]!r}; give them a missing label to leave them out")
        frame[column] = assignment.array[position]
        frame = frame[frame[column].notna()].sort_values(  # type: ignore
            column, kind="stable")
        columns = [column, "measurement", *self.product.universe.axis_names]
        return _summed(frame, columns)[0]

    def draw(self, name: str, n: int = 1000, rng: Seed = None,
             units: Mapping[Any, Any] | pd.Series | None = None, approximate: bool = False) -> Draws:
        """Draw the areas together, to judge many plans by (see `draws.Draws`).

        `name` is a measurement of a single number, such as the total.  `units` puts
        areas together that no plan divides, such as blocks into precincts, as an
        `assignment` for `aggregate`.  It saves much time and memory.  Without it,
        plans are made of the view's own areas, by `geoid`.  The other arguments are
        those of `noisyvalue.sample_noisy_values`.
        """
        if self.product.measurement(name).cells != 1:
            raise ValueError(f"{name!r} has several numbers for each area; draw one that has one")
        if units is None:
            geoids = self.query(name)["geoid"]
            units = dict(zip(geoids, geoids))
        frame = self.aggregate(name, units, into="unit")
        batches = sample_noisy_values(*frame["value"], n=n, rng=rng, approximate=approximate)
        return Draws(frame["unit"], np.array([batch.draws for batch in batches]))

    # ── reporting ───────────────────────────────────────────────────────────

    def unused_evidence(self) -> pd.DataFrame:
        """Everything the view knew but could not impose at full strength.

        One row per (measurement, evidence source, kind), with the number of
        cells affected.  An empty frame means every constraint that bears on
        what you asked for was used exactly.
        """
        rows = list(self._notes)
        if self._overlaps:
            rows.append({
                "geo": None, "measurement": None,
                "kind": "overlapping measurements not reconciled",
                "source": "", "cells": self._overlaps,
                "detail": "cells named by more than one measurement; each "
                          "measurement kept its own posterior",
            })
        if not rows:
            return pd.DataFrame(
                columns=["measurement", "kind", "source", "areas", "cells", "detail"])
        frame = pd.DataFrame(rows)
        grouped = frame.groupby(
            ["measurement", "kind", "source", "detail"], dropna=False, sort=False)
        out = grouped.agg(areas=("geo", "nunique"), cells=("cells", "sum"))
        out = out.reset_index()
        return out[["measurement", "kind", "source", "areas", "cells", "detail"]]  # type: ignore


def _by_geo(rows: Iterable[MeasurementRow]) -> dict[Geo, dict[str, MeasurementRow]]:
    found: dict[Geo, dict[str, MeasurementRow]] = {}
    for row in rows:
        found.setdefault(row.geo, {})[row.measurement] = row
    return found


def _summed(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """The noisy values of a frame summed over the rows that agree in `columns`.

    Returns a frame of those columns and `value`, in order of first appearance,
    and the row numbers that went into each sum.  Not a pandas reduction, since
    groupby would collapse the values to plain numbers.
    """
    number = frame.groupby(columns, sort=False, dropna=False).ngroup().to_numpy()
    order = np.argsort(number, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(number[order])) + 1) if len(order) else []
    values: Any = frame["value"].array
    obs = np.array([values._obs[rows].sum() for rows in groups], dtype="int64")
    roots = np.empty(len(groups), dtype=object)
    for i, rows in enumerate(groups):
        # One operation, however many terms
        roots[i] = (values._roots[rows[0]] if len(rows) == 1
                    else operate("add", *values._roots[rows]))
    out = frame.iloc[[rows[0] for rows in groups]][columns].reset_index(drop=True)
    out["value"] = NoisyIntArray(obs, roots)
    return out, groups


def _label_columns(measurement: Measurement) -> list[np.ndarray]:
    """Per-axis label arrays laid out in the measurement's cell order."""
    shape = measurement.shape
    columns: list[np.ndarray] = []
    for a, labels in enumerate(measurement.labels):
        reps = math.prod(shape[a + 1:])
        tiles = math.prod(shape[:a])
        columns.append(np.tile(np.repeat(np.asarray(labels, dtype=object), reps), tiles))
    return columns


class _CellKeys:
    """Compact, stable identity for a latent cell of a universe.

    A cell is the set of base cells a measurement position covers, so its
    identity is the tuple of per-axis index groups.  Those groups are interned
    per axis once from the catalog -- there are only ever a few hundred across
    every binning an axis declares -- and packed into one integer, which keeps
    the memo a dict of ints rather than a dict of nested frozensets.

    This is also the seam for the vectorized node type the design calls for:
    keys are computed for a whole measurement at once, so a block of cells can
    become one array-backed node without changing anything above.
    """

    def __init__(self, universe: Universe) -> None:
        self._ids: list[dict[tuple[int, ...], int]] = []
        self._strides: list[int] = []
        stride = 1
        for axis in universe.axes:
            table: dict[tuple[int, ...], int] = {}
            for name in axis.binnings:
                for group in axis.binning(name).partition.groups:
                    table.setdefault(group, len(table))
            self._ids.append(table)
            self._strides.append(stride)
            stride *= max(len(table), 1)
        self._size = stride

    def for_measurement(self, measurement: Measurement) -> np.ndarray:
        """Cell keys for every position of a measurement, in cell order."""
        shape = measurement.shape
        key = np.zeros(shape, dtype=np.int64)
        for a, binning in enumerate(measurement.binnings):
            ids = np.array([self._ids[a][g] for g in binning.partition.groups],
                           dtype=np.int64) * self._strides[a]
            key += ids.reshape((-1,) + (1,) * (len(shape) - a - 1))
        return key.reshape(-1)
