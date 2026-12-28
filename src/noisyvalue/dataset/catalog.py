"""Catalog types: metadata with no data attached.

A catalog answers "what variables exist, what values can they take, what was
measured, and over which geographies" without touching a byte of the release.
It is declarative -- a dataset extension writes `Axis`/`Binning`/`Measurement`
literals, and this module validates them (groups disjoint, labels parallel to
groups, every measurement naming binnings that exist).

`Product` ties a catalog to a `Source` (the extension's physical access) and
an `EvidenceReader` (the extension's translation of native constraint rows
into the vocabulary of `evidence.py`).  `Product.view(...)` is the entry point
callers actually use.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from .partition import Partition

if TYPE_CHECKING:
    import numpy as np

    from .evidence import Evidence
    from .view import View

    # What a source calls an area.  Any hashable type will do, if its values can be sorted
    type Geo = Any
    # Which areas to read, by keywords that the source defines
    type Selection = Mapping[str, Any]
    # The numbers of one measurement in one area
    type Values = Sequence[float] | np.ndarray


class Binning:
    """A named partition of an axis's base levels, plus a label per group."""

    def __init__(self, name: str, partition: Partition, labels: Iterable[Hashable]) -> None:
        labels = tuple(labels)
        if len(labels) != len(partition):
            raise ValueError(
                f"binning {name!r}: {len(labels)} labels for "
                f"{len(partition)} groups")
        self.name = name
        self.partition = partition
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __repr__(self) -> str:
        kind = "" if self.partition.is_cover else " (partial cover)"
        return f"<Binning {self.name!r}: {len(self.labels)} levels{kind}>"

    @property
    def is_cover(self) -> bool:
        return self.partition.is_cover


class Axis:
    """A histogram axis: base levels plus every binning declared over them."""

    def __init__(self, name: str, levels: Iterable[Hashable],
                 binnings: Iterable[Binning] = ()) -> None:
        self.name = name
        self.levels = tuple(levels)
        self._binnings: dict[str, Binning] = {}

        size = len(self.levels)
        self.add(Binning("*", Partition.trivial(size, f"{name}:*"), ("total",)))
        self.add(Binning(
            "detailed", Partition.discrete(size, f"{name}:detailed"), self.levels))
        for binning in binnings:
            self.add(binning)

    def __repr__(self) -> str:
        return f"<Axis {self.name!r}: {len(self.levels)} levels, {len(self._binnings)} binnings>"

    @property
    def size(self) -> int:
        return len(self.levels)

    @property
    def binnings(self) -> tuple[str, ...]:
        return tuple(self._binnings)

    def add(self, binning: Binning) -> Binning:
        if binning.partition.size != self.size:
            raise ValueError(
                f"axis {self.name!r}: binning {binning.name!r} is over "
                f"{binning.partition.size} atoms, not {self.size}")
        self._binnings[binning.name] = binning
        return binning

    def declare(self, name: str, groups: Iterable[Iterable[int]],
                labels: Iterable[Hashable]) -> Binning:
        """Declare a binning from raw index groups."""
        partition = Partition(groups, self.size, f"{self.name}:{name}")
        return self.add(Binning(name, partition, labels))

    def alias(self, name: str, existing: str) -> Binning:
        """Declare `name` as another spelling of an existing binning."""
        source = self.binning(existing)
        return self.add(Binning(name, source.partition, source.labels))

    def binning(self, name: str) -> Binning:
        if name not in self._binnings:
            raise KeyError(
                f"axis {self.name!r} has no binning {name!r}; "
                f"expected one of {sorted(self._binnings)}")
        return self._binnings[name]

    def has(self, name: str) -> bool:
        return name in self._binnings

    def refines(self, finer: str, coarser: str) -> bool:
        return self.binning(finer).partition.refines(self.binning(coarser).partition)


class Universe:
    """The latent histogram a product measures: a named product of axes."""

    def __init__(self, name: str, axes: Iterable[Axis]) -> None:
        self.name = name
        self.axes = tuple(axes)
        self._by_name = {axis.name: axis for axis in self.axes}
        if len(self._by_name) != len(self.axes):
            raise ValueError(f"universe {name!r}: duplicate axis names")

    def __repr__(self) -> str:
        return f"<Universe {self.name!r}: {' x '.join(self.axis_names)} = {self.cells:,} cells>"

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(axis.name for axis in self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(axis.size for axis in self.axes)

    @property
    def cells(self) -> int:
        return math.prod(self.shape)

    def axis(self, name: str) -> Axis:
        if name not in self._by_name:
            raise KeyError(
                f"universe {self.name!r} has no axis {name!r}; "
                f"expected one of {self.axis_names}")
        return self._by_name[name]

    def index(self, name: str) -> int:
        return self.axis_names.index(name)

    def binnings(self, specs: Iterable[str]) -> tuple[Binning, ...]:
        """The `Binning` each axis uses, given one spec string per axis."""
        return tuple(axis.binning(spec) for axis, spec in zip(self.axes, specs))


class Measurement:
    """A released query: which binning each axis uses, and its native name."""

    def __init__(self, name: str, universe: Universe, specs: Iterable[str],
                 native: str | None = None, note: str = "") -> None:
        self.name = name
        self.universe = universe
        self.specs = tuple(specs)
        self.native = native
        self.note = note
        if len(self.specs) != len(universe.axes):
            raise ValueError(
                f"measurement {name!r}: {len(self.specs)} specs for "
                f"{len(universe.axes)} axes")
        for axis, spec in zip(universe.axes, self.specs):
            axis.binning(spec)          # validates

    def __repr__(self) -> str:
        return f"<Measurement {self.name!r}: {self.cells:,} cells>"

    @classmethod
    def parse(cls, name: str, universe: Universe, native: str | None = None,
              note: str = "") -> Measurement:
        """Derive per-axis specs from a canonical name like `sex*age_38_groups`.

        A canonical name lists the binning each resolved axis uses, joined by
        "*", in universe axis order; every axis it does not name is
        marginalized.  `detailed` resolves every axis.
        """
        if name == "detailed":
            specs = tuple("detailed" for _ in universe.axes)
        else:
            parts = name.split("*")
            specs = tuple(
                next((p for p in parts if axis.has(p) and p != "*"), "*")
                for axis in universe.axes)
            unused = [p for p in parts if not any(
                p == s for s in specs) and p != "*"]
            if unused:
                raise ValueError(
                    f"measurement {name!r}: no axis has binning(s) {unused}")
        return cls(name, universe, specs, native, note)

    @property
    def binnings(self) -> tuple[Binning, ...]:
        return self.universe.binnings(self.specs)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(b) for b in self.binnings)

    @property
    def cells(self) -> int:
        return math.prod(self.shape)

    @property
    def labels(self) -> tuple[tuple[Hashable, ...], ...]:
        return tuple(b.labels for b in self.binnings)


class GeoLevel:
    """One geographic partition of a product's areas.

    `native` names the level the source reads directly.  When a level is
    incomparable with the spine -- tabulation block groups against the DAS
    "optimized" ones, say -- it has no native level, and `derive_from` plus
    `key` say how to reach it instead: read the finer level and re-aggregate
    by an extension-supplied atom map.  That map is irreducibly
    dataset-specific, which is why it is a hook and not an inference.
    """

    def __init__(self, name: str, native: str | None = None, derive_from: str | None = None,
                 key: Callable[[Geo], str | None] | None = None, requires: Iterable[str] = (),
                 aliases: Iterable[str] = (), note: str = "") -> None:
        if native is None and derive_from is None:
            raise ValueError(f"geography {name!r}: needs a native level or a source to derive from")
        if derive_from is not None and key is None:
            raise ValueError(f"geography {name!r}: deriving needs a key function")
        self.name = name
        self.native = native
        self.derive_from = derive_from
        self.key = key
        self.requires = tuple(requires)
        self.aliases = tuple(aliases)
        self.note = note

    def __repr__(self) -> str:
        return f"<GeoLevel {self.name!r}>"


class GeoPlan:
    """How a requested geography will actually be read."""

    def __init__(self, level: GeoLevel, read_level: str, aggregate: bool = False,
                 key: Callable[[Geo], str | None] | None = None) -> None:
        self.level = level
        self.read_level = read_level
        self.aggregate = aggregate
        self.key = key

    def __repr__(self) -> str:
        how = f"aggregated from {self.read_level}" if self.aggregate else "direct"
        return f"<GeoPlan {self.level.name!r}: {how}>"


class GeographyUnavailable(LookupError):
    """A geography is well defined but this product cannot answer it.

    The meet of two incomparable partitions always exists mathematically; it
    is usable only when measurements exist at the atoms.  DHC stops at county,
    so no re-aggregation recovers a tract.
    """


class Source:
    """Physical access for a product.  Implemented by the dataset extension.

    Core supplies the refinement tests that decide what may be pruned; the
    extension supplies the mapping from a selection to files, and normalizes
    whatever it finds into measurement rows.
    """

    def levels(self) -> Sequence[str]:
        """Names of the native levels this source can read."""
        raise NotImplementedError

    def read_measurements(self, level: str, selection: Selection,
                          measurements: Sequence[Measurement]) -> Iterable[MeasurementRow]:
        """Yield `MeasurementRow`s for the requested measurements."""
        raise NotImplementedError

    def read_evidence(self, level: str, selection: Selection) -> Mapping[Geo, Sequence[Evidence]]:
        """Return {geo key: tuple of Evidence} for the selected areas."""
        raise NotImplementedError

    def areas(self, level: str, selection: Selection) -> Iterable[Geo]:
        """Geo keys of all the selected areas that the release knows of, also
        those without measurements."""
        return ()

    def containing(self, level: str, geo: Geo) -> Iterable[tuple[str, Geo]]:
        """The areas that contain one, as pairs of a level and a geo key, from
        the smallest up.

        A release may skip measuring an area that is the only one in the area
        around it, as they are the same.  A view uses this to find such areas'
        measurements (`View.stand_ins`).
        """
        return ()

    def whole_levels(self, level: str, selection: Selection) -> Iterable[str]:
        """The levels above `level`, from the smallest areas up, of which every area
        lies wholly within the selection, so that all parts of it are read."""
        return ()

    def geo_columns(self, level: str, selection: Selection,
                    geo_keys: Sequence[Geo] | np.ndarray) -> Mapping[str, Any]:
        """Display columns (geoid, ...) for a list of geo keys, in order."""
        return {}

    def check_selection(self, level: str, selection: Selection) -> None:
        """Raise if a selection makes no sense for a level."""


class MeasurementRow:
    """One released query for one area, normalized."""

    def __init__(self, geo: Geo, measurement: str, values: Values, variance: float) -> None:
        self.geo = geo
        self.measurement = measurement
        self.values = values
        self.variance = float(variance)

    def __repr__(self) -> str:
        return f"<MeasurementRow {self.measurement!r} at {self.geo!r}>"


class Product:
    """A dataset: a universe, what was measured over it, and how to read it."""

    def __init__(self, name: str, universe: Universe, measurements: Iterable[Measurement],
                 geographies: Iterable[GeoLevel], source: Source, note: str = "") -> None:
        self.name = name
        self.universe = universe
        self.source = source
        self.note = note
        self._measurements = {m.name: m for m in measurements}
        self._geographies: dict[str, GeoLevel] = {}
        self._canonical_geographies: list[GeoLevel] = []
        for level in geographies:
            self._canonical_geographies.append(level)
            for key in (level.name, *level.aliases):
                self._geographies[key] = level

    def __repr__(self) -> str:
        return f"<Product {self.name!r}: {len(self._measurements)} measurements>"

    # ── catalog surface ─────────────────────────────────────────────────────

    @property
    def axes(self) -> list[str]:
        return list(self.universe.axis_names)

    def axis(self, name: str) -> Axis:
        return self.universe.axis(name)

    @property
    def geographies(self) -> list[str]:
        return [level.name for level in self._canonical_geographies]

    def geography_table(self) -> pd.DataFrame:
        """Tabulate every declared geography and whether it can be answered."""
        rows = []
        for level in self._canonical_geographies:
            try:
                plan = self.plan(level.name)
                how = ("aggregated from " + plan.read_level if plan.aggregate
                       else "direct")
            except GeographyUnavailable:
                how = "unavailable"
            rows.append({"geography": level.name, "how": how,
                         "requires": ", ".join(level.requires),
                         "note": level.note})
        return pd.DataFrame(rows)

    def measurement(self, name: str) -> Measurement:
        canonical = self._match(name)
        return self._measurements[canonical]

    def measurements(self, geography: str | None = None) -> pd.DataFrame:
        """Tabulate the measurements available, optionally for one geography.

        Returns a plain DataFrame: name, native query name, cells per area,
        the binning each axis uses, and any note.
        """
        if geography is not None:
            self.plan(geography)
        rows = []
        for m in self._measurements.values():
            rows.append({
                "measurement": m.name,
                "native": m.native,
                "cells": m.cells,
                **{axis: spec for axis, spec in zip(self.universe.axis_names, m.specs)},
                "note": m.note,
            })
        return pd.DataFrame(rows)

    def _match(self, name: str) -> str:
        """Resolve a user-typed measurement name, case- and space-insensitively."""
        by_key = {k.lower().replace(" ", ""): k for k in self._measurements}
        key = str(name).strip().lower().replace(" ", "")
        if key.endswith("_dpq"):
            key = key[:-4]
        if key not in by_key:
            raise KeyError(
                f"{self.name}: unknown measurement {name!r}; expected one of "
                f"{sorted(self._measurements)}")
        return by_key[key]

    # ── geography resolution ────────────────────────────────────────────────

    def plan(self, geography: str) -> GeoPlan:
        """Decide how a requested geography will be read, or say why it cannot.

        Direct if the spine measures it.  Otherwise re-aggregate from a finer
        level -- the meet, computed by descending to atoms -- but only if that
        finer level is itself available.  Anything else is reported rather
        than silently answered with something coarser.
        """
        key = str(geography).strip().lower()
        if key not in self._geographies:
            raise KeyError(
                f"{self.name}: unknown geography {geography!r}; expected one "
                f"of {sorted(self._geographies)}")
        level = self._geographies[key]
        available = set(self.source.levels())

        if level.native is not None and level.native in available:
            return GeoPlan(level, level.native)
        if level.derive_from is not None:
            source_level = self._geographies[level.derive_from]
            if source_level.native in available:
                return GeoPlan(level, source_level.native, aggregate=True,
                               key=level.key)
        raise GeographyUnavailable(
            f"{self.name} cannot answer geography {level.name!r}: "
            + (f"the spine level {level.native!r} is not in this release"
               if level.native is not None else
               f"it would have to be re-aggregated from {level.derive_from!r}, "
               "which this release does not carry"))

    # ── the entry point ─────────────────────────────────────────────────────

    def view(self, geography: str, **selection: Any) -> View:
        """Open a view: a set of areas whose cells are resolved consistently.

        Two measurements read from one view share latent cells wherever they
        name the same ones; two views are independent.  See `View`.
        """
        from .view import View
        return View(self, geography, **selection)
