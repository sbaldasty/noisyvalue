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

With `reconcile`, a list of measurement names or "all", those measurements are
taken together (`reconcile.py`): each informs the others, and they add up in
every draw.  Such values can only be sampled with `approximate=True` if their
sums overlap, and they have no limits, not even at 0.

A release may leave out an area that is the only one within a larger area, as the
two are the same.  Its measurements are then those of the larger area, which the
view finds by itself.  `stand_ins` tells which.  Those numbers are the *same*
measurement as in a view of the larger areas, so do not combine the two as if they
were separate ones.

`combine_levels` adds the measurements of every larger area within the selection:
the blocks of a tract add up to it, and so on.  Larger areas are measured about as
precisely as single blocks or more so, which makes sums of many blocks far more
precise.  `combine_levels=True` ties areas together by their totals only, and other
numbers just gain from knowing the total better.  The name of a measurement, such as
"hispanic * cenrace", ties areas by each of its numbers, which makes sums of any of
them precise.  It must be one of the reconciled measurements.  The more numbers it has,
the longer this takes: work grows with their cube, and memory with their square.

`area_prior` adds what the smallest areas have in common: that the numbers which tie levels are
counts, and are probably about as large as elsewhere in the area around, more or less.
How much more or less is "learned" from everything that the view reads, or given, as the
`area_prior` of another view.  It makes small areas far more precise, but it is an
assumption, and it takes long: each area is solved for again and again.
"""

import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from ..graph import operate
from ..learning import AreaPrior, learn_area_prior
from ..nested import Unit, as_nested
from ..pandas import NoisyIntArray
from ..sample import sample_noisy_values
from .catalog import MeasurementRow
from .draws import Draws
from .reconcile import Reconciler
from .solve import DiscreteGaussianFamily, build_values, solve

MATERIALIZE_WARN_CELLS = 2_000_000


class View:
    def __init__(self, product, geography, *, nonnegative=None,
                 apply_constraints=True, family=None, strategy=None,
                 reconcile=None, combine_levels=False, area_prior=None,
                 **selection):
        self.product = product
        self.plan = product.plan(geography)
        self.selection = dict(selection)
        if reconcile is not None and nonnegative:
            raise ValueError(
                "Reconciled measurements cannot be held to be nonnegative; "
                "leave out `nonnegative` or `reconcile`")
        self.nonnegative = reconcile is None if nonnegative is None else nonnegative
        self.apply_constraints = apply_constraints
        self.family = family or DiscreteGaussianFamily()
        self.strategy = strategy
        self._reconciler = None
        if reconcile is not None:
            names = (list(product.measurements()["measurement"])
                     if isinstance(reconcile, str) and reconcile == "all"
                     else [reconcile] if isinstance(reconcile, str) else reconcile)
            self._reconciler = Reconciler(
                [product.measurement(name) for name in names], self.family)
        self._reconciled = {}     # geo key -> reconcile.Area
        self._left_out = []       # areas without any measurement
        self._link = None         # the measurement that ties levels together
        if combine_levels:
            self._link = self._linking(combine_levels)
        if area_prior is not None:
            if not (isinstance(area_prior, AreaPrior) or
                    isinstance(area_prior, str) and area_prior == "learned"):
                raise ValueError('`area_prior` is "learned", or the `area_prior` of another view')
            if self._link is None:
                raise ValueError(
                    "`area_prior` compares areas with the larger ones around them, so it needs "
                    "`combine_levels`")
        # An `AreaPrior`, once it is known
        self.area_prior = area_prior

        product.source.check_selection(self.plan.read_level, self.selection)

        self._keys = _CellKeys(product.universe)
        self._cells = {}          # geo key -> {cell key: (obs, root)}
        self._rows = {}           # measurement name -> list of MeasurementRow
        self._frames = {}         # measurement name -> built DataFrame
        self._evidence = None
        self._notes = []
        # Areas measured only as a larger area that is the same one:
        # geo key -> (level, geo key) of that
        self.stand_ins = {}
        self._overlaps = 0

    def _linking(self, combine_levels):
        """The measurement whose numbers are to add up across levels."""
        # Those that count everyone, so that the total adds up too
        whole = [m for m in getattr(self._reconciler, "measurements", ())
                 if np.all(self._reconciler.places[m.name] >= 0)]
        if isinstance(combine_levels, str):
            link = self.product.measurement(combine_levels)
            if any(m.name == link.name for m in whole):
                return link
            raise ValueError(
                f"Levels can only be combined through a measurement that `reconcile` includes "
                f"and that leaves nobody out, and {link.name!r} is not one. Possible are: "
                f"{', '.join(repr(m.name) for m in whole) or 'none'}")
        for m in whole:
            if m.cells == 1:
                return m
        raise ValueError(
            "`combine_levels=True` ties areas by the total of each area, so it needs a "
            "`reconcile` that includes the measurement of it. To tie them by the numbers of "
            "another measurement, give its name")

    def __repr__(self):
        return (f"<View of {self.product.name} at {self.plan.level.name!r}: "
                f"{len(self._frames)} measurements, {self.cells:,} cells held>")

    @property
    def cells(self):
        """Latent cells this view currently holds a node for."""
        return (sum(len(cells) for cells in self._cells.values())
                + sum(area.nodes for area in self._reconciled.values()))

    # ── reading ─────────────────────────────────────────────────────────────

    def query(self, name):
        """Resolve one measurement over the view's areas as a tidy frame."""
        return self.queries([name])

    def queries(self, names):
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
                    f"{sorted(others)} to `reconcile`, or open another view")
            self._fetch(together)
            if not self._reconciled:
                self._reconcile()
        elif missing:
            self._fetch(missing)
        if missing:
            for m in missing:
                self._frames[m.name] = self._resolve(m)

        frames = [self._frames[m.name] for m in measurements]
        out = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        return out.copy()

    def _fetch(self, measurements):
        wanted = [m for m in measurements
                  if m.native is not None and m.name not in self._rows]
        if wanted:
            fetched = {m.name: [] for m in wanted}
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

    def _find_stand_ins(self, measurements):
        """Measurements for the areas that have none of their own, from the
        smallest measured area that contains them and no other area."""
        source, level = self.product.source, self.plan.read_level
        known = list(source.areas(level, self.selection))
        # (geo key, measurement name) of what is missing
        missing = set()
        for m in measurements:
            measured = {row.geo for row in self._rows[m.name]}
            missing.update((geo, m.name) for geo in known if geo not in measured)
        if not missing:
            return

        around = {geo: list(source.containing(level, geo)) for geo in known}
        inside = Counter(area for areas in around.values() for area in areas)
        # The larger areas to try, by level, with the area each may stand in for
        candidates = {}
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

    def _reconcile(self):
        """Resolve every area for all reconciled measurements together."""
        reconciler = self._reconciler
        by_geo = _by_geo(row for m in reconciler.measurements for row in self._rows[m.name])
        finest = reconciler.finest
        absent = [geo for geo, rows in by_geo.items() if finest.name not in rows]
        if absent:
            raise ValueError(
                f"{finest.name!r} was not released for {len(absent)} of the areas, such "
                f"as {absent[0]!r}, and the other measurements cannot do without it")
        for geo, rows in by_geo.items():
            evidence = self._evidence.get(geo, ()) if self.apply_constraints else ()
            area = self._reconciled[geo] = reconciler.solve(rows, evidence)
            for note in area.notes:
                self._notes.append({"geo": geo, "measurement": finest.name, **note})
        # The areas have what is needed of these
        self._rows.clear()
        if self._link is not None:
            self._combine_levels()

    def _combine_levels(self):
        """Tie the areas to all larger ones, through the numbers of `_link`."""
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
                level, selection, self._reconciler.measurements))
            for geo, own in rows.items():
                if (level, geo) not in areas:
                    areas[level, geo] = self._reconciler.solve(own, evidence.get(geo, ()))

        units = {place: area.unit(self._link) for place, area in areas.items()}
        number = {place: i for i, place in enumerate(
            place for place, unit in units.items() if isinstance(unit, Unit))}
        extra = np.zeros((len(number), self._link.cells))
        parents = np.full(len(number), -1)
        for place, unit in units.items():
            around = next((p for p in source.containing(*place) if p in number), None)
            if place in number:
                parents[number[place]] = -1 if around is None else number[around]
            elif around is not None:
                extra[number[around]] += unit
        groups = as_nested([units[place] for place in number], parents, extra)
        if self.area_prior is None:
            return
        alone = [place for place, i in number.items() if parents[i] < 0 and i not in parents]
        for _, geo in alone:
            self._notes.append({
                "geo": geo, "measurement": self._link.name, "kind": "no area prior", "source": "",
                "cells": self._link.cells, "detail": "there is no larger area to compare it with"})
        if groups:
            given = self.area_prior if isinstance(self.area_prior, AreaPrior) else None
            self.area_prior = learn_area_prior(groups, given)

    @staticmethod
    def _warn_size(total_cells):
        if total_cells > MATERIALIZE_WARN_CELLS:
            warnings.warn(
                f"materializing {total_cells:,} noisy values; consider "
                "narrowing the geography, selection, or measurement list.",
                stacklevel=5)

    def _resolve(self, measurement):
        if self._reconciler is not None:
            self._warn_size(len(self._reconciled) * measurement.cells)
            blocks = [area.measurement(measurement) for area in self._reconciled.values()]
            variances = [area.variances.get(measurement.name, 0.0)
                         for area in self._reconciled.values()]
            return self._frame(measurement, list(self._reconciled), variances,
                               [obs for obs, _ in blocks], [roots for _, roots in blocks])
        rows = self._rows[measurement.name]
        geos = [row.geo for row in rows]
        if not rows:
            # No released query here.  Either the product never had one (the
            # housing-unit total is invariant, so it was never noised) or the
            # level does not carry it (the person total is a DP query
            # everywhere but nationally, where it is an invariant instead).
            # Both are the same thing to the solver: resolve from evidence
            # alone, and complain if that leaves a cell free.
            geos = sorted(self._evidence)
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

    def _resolve_area(self, measurement, geo, row, keys):
        owned = self._cells.setdefault(geo, {})
        held = [owned.get(int(k)) for k in keys]
        if all(cell is not None for cell in held):
            # every cell of this measurement is already resolved in this view
            return (np.array([c[0] for c in held], dtype="int64"),
                    np.array([c[1] for c in held], dtype=object))

        values = None if row is None else row.values
        variance = 0.0 if row is None else row.variance
        evidence = self._evidence.get(geo, ()) if self.apply_constraints else ()

        resolution = solve(
            measurement, values, variance, evidence,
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

    def _frame(self, measurement, geos, variances, obs_blocks, root_blocks):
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

    def _aggregate(self, frame, axes, geo_column, n_cells):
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
        frame["geoid"] = [self.plan.key(g) for g in geo_column]
        flags = [c for c in ("aian",) if c in frame.columns]
        group_cols = ["geoid", "measurement", *axes]

        out, groups = _summed(frame, group_cols)
        out["variance"] = [float(frame["variance"].array[rows].sum()) for rows in groups]
        for column in flags:
            found = [pd.unique(frame[column].array[rows].dropna()) for rows in groups]
            out[column] = [f[0] if len(f) == 1 else pd.NA for f in found]
        out["geoid"] = out["geoid"].astype("string")
        for column in flags:
            out[column] = pd.array(out[column], dtype="boolean")
        out["geocode"] = pd.array([pd.NA] * len(out), dtype="string")
        return out[["geoid", "geocode", *flags, "measurement", *axes,
                    "value", "variance"]]

    # ── derived values ──────────────────────────────────────────────────────

    def rollup(self, name, **binnings):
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
            coarse[axis.name] = coarse[axis.name].map(relabel)

        group_cols = [c for c in coarse.columns
                      if c not in ("value", "variance", "measurement")]
        out, groups = _summed(coarse, group_cols)
        out["measurement"] = f"{measurement.name} rolled up"
        out["variance"] = [float(coarse["variance"].array[rows].sum()) for rows in groups]
        return out[[*group_cols, "measurement", "value", "variance"]]

    def aggregate(self, name, assignment, into=None):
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
        areas, open the view with `combine_levels`.
        """
        assignment = pd.Series(assignment)
        if not assignment.index.is_unique:
            twice = assignment.index[assignment.index.duplicated()][0]
            raise ValueError(f"The assignment has more than one label for {twice!r}")
        into = into or assignment.name or "area"
        frame = self.query(name)
        if into in frame.columns:
            raise ValueError(f"The result has a column {into!r} already; choose another `into`")
        if frame["geoid"].isna().any():
            raise ValueError(
                f"Areas at {self.plan.level.name!r} have no standard geoid to assign them by; "
                "open a view of smaller areas")
        position = assignment.index.get_indexer(frame["geoid"].astype(object))
        if np.any(position < 0):
            lost = frame["geoid"][position < 0].unique()
            raise ValueError(
                f"The assignment lacks {len(lost):,} of the view's areas, such as "
                f"{lost[0]!r}; give them a missing label to leave them out")
        frame[into] = assignment.array[position]
        frame = frame[frame[into].notna()].sort_values(into, kind="stable")
        columns = [into, "measurement", *self.product.universe.axis_names]
        return _summed(frame, columns)[0]

    def draw(self, name, n=1000, rng=None, units=None, approximate=False):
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

    def unused_evidence(self):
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
        return out[["measurement", "kind", "source", "areas", "cells", "detail"]]


def _by_geo(rows):
    found = {}
    for row in rows:
        found.setdefault(row.geo, {})[row.measurement] = row
    return found


def _summed(frame, columns):
    """The noisy values of a frame summed over the rows that agree in `columns`.

    Returns a frame of those columns and `value`, in order of first appearance,
    and the row numbers that went into each sum.  Not a pandas reduction, since
    groupby would collapse the values to plain numbers.
    """
    number = frame.groupby(columns, sort=False, dropna=False).ngroup().to_numpy()
    order = np.argsort(number, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(number[order])) + 1) if len(order) else []
    values = frame["value"].array
    obs = np.array([values._obs[rows].sum() for rows in groups], dtype="int64")
    roots = np.empty(len(groups), dtype=object)
    for i, rows in enumerate(groups):
        # One operation, however many terms
        roots[i] = (values._roots[rows[0]] if len(rows) == 1
                    else operate("add", *values._roots[rows]))
    out = frame.iloc[[rows[0] for rows in groups]][columns].reset_index(drop=True)
    out["value"] = NoisyIntArray(obs, roots)
    return out, groups


def _label_columns(measurement):
    """Per-axis label arrays laid out in the measurement's cell order."""
    shape = measurement.shape
    columns = []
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

    def __init__(self, universe):
        self._ids = []
        self._strides = []
        stride = 1
        for axis in universe.axes:
            table = {}
            for name in axis.binnings:
                for group in axis.binning(name).partition.groups:
                    table.setdefault(group, len(table))
            self._ids.append(table)
            self._strides.append(stride)
            stride *= max(len(table), 1)
        self._size = stride

    def for_measurement(self, measurement):
        """Cell keys for every position of a measurement, in cell order."""
        shape = measurement.shape
        key = np.zeros(shape, dtype=np.int64)
        for a, binning in enumerate(measurement.binnings):
            ids = np.array([self._ids[a][g] for g in binning.partition.groups],
                           dtype=np.int64) * self._strides[a]
            key += ids.reshape((-1,) + (1,) * (len(shape) - a - 1))
        return key.reshape(-1)
