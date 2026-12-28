"""What a view is made of: which measurements it uses, and what it assumes.

Two lists say so, and what is in neither is not done:

- `evidence` is about using more of the release: `Reconcile`, `CombineLevels`.  These
  are facts, if the release is what its documentation says.  Leaving one out makes
  results less precise, not wrong.  They cost time, and need approximate solving.
- `assume` is about what is believed besides: `AtLeastZero`, `SimilarAreas`.  These can be
  wrong, and suit some data and not others.  `View.assumptions` lists them.

How to compute is neither.  That is said where something is computed (`approximate=True`).

To assume something else about areas, make a subclass of `Assumption`.  Its `apply` gets the
areas as `TiedAreas` and adds factors to them.  Views need no change for it, but not
everything that can be written down can be solved, and the solvers refuse the rest.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import numpy as np

from ..learning import AreaPrior, learn_area_prior

if TYPE_CHECKING:
    from ..nested import Nested
    from .catalog import Geo, Measurement, Product
    from .reconcile import Reconciler

    _C = TypeVar("_C", bound="Component")


class Component:
    """`needs` and `excludes` are the types of components that it cannot be without and
    not be with, each with the reason."""

    needs: ClassVar[Mapping[type[Component], str]] = {}
    excludes: ClassVar[Mapping[type[Component], str]] = {}

    def __repr__(self) -> str:
        shown = ", ".join(repr(v) if k is None else f"{k}={v!r}" for k, v in self._shown())
        return f"{type(self).__name__}({shown})"

    def _shown(self) -> Iterable[tuple[str | None, Any]]:
        return ()


class DataUse(Component):
    """Uses more of what was released.  Goes in `evidence`."""


class Assumption(Component):
    """Something believed about the areas that no measurement says.  Goes in `assume`."""

    def apply(self, areas: TiedAreas) -> Assumption:
        """Add it to some `TiedAreas`, of which no values have been made yet.  Returns the
        assumption as it was applied, with whatever was learned."""
        return self


class TiedAreas:
    """Areas within larger ones, for an `Assumption` to be applied to.

    `groups` are `nested.Nested` groups, `link` is the `Measurement` whose numbers add up
    from smaller to larger areas, and `alone` has the areas with none around or inside.
    """

    def __init__(self, groups: Sequence[Nested], link: Measurement, alone: Sequence[Geo],
                 notes: list[dict[str, Any]]) -> None:
        self.groups, self.link, self.alone, self._notes = groups, link, alone, notes

    def note(self, geo: Geo, kind: str, detail: str) -> None:
        """Report something that could not be done for an area, in `View.unused_evidence`."""
        self._notes.append({"geo": geo, "measurement": self.link.name, "kind": kind,
                            "source": "", "cells": self.link.cells, "detail": detail})


# ── evidence ─────────────────────────────────────────────────────────────────

class Reconcile(DataUse):
    """Take overlapping measurements of an area together: all, or those named.

    Each then informs the others, and they add up in every draw (`reconcile.py`).  If their
    sums overlap, values can only be sampled with `approximate=True`.  Of the exact facts in
    the release it uses totals and zeros, but no limits.
    """

    def __init__(self, *names: str) -> None:
        if not all(isinstance(name, str) for name in names):
            raise TypeError('Give the names of measurements, as in Reconcile("a", "b"), or '
                            "none for all")
        self.names = names

    def _shown(self) -> Iterable[tuple[str | None, Any]]:
        return [(None, name) for name in self.names]

    def measurements(self, product: Product) -> list[Measurement]:
        names = self.names or product.measurements()["measurement"]
        return [product.measurement(name) for name in names]


class CombineLevels(DataUse):
    """Add the measurements of every larger area within the selection.

    The blocks of a tract add up to it, and so on.  Larger areas are measured about as
    precisely as single blocks or more so, which makes sums of many blocks far more precise.
    Areas are tied by their totals, and other numbers just gain from knowing the total better.
    With `by`, the name of a measurement such as "hispanic * cenrace", they are tied by each of
    its numbers, which makes sums of any of them precise.  It must be one of the reconciled
    measurements.  The more numbers it has, the longer this takes: work grows with their
    cube, and memory with their square.
    """

    needs = {Reconcile: "levels are tied through a measurement that is reconciled"}

    def __init__(self, by: str | None = None) -> None:
        self.by = by

    def _shown(self) -> Iterable[tuple[str | None, Any]]:
        return [] if self.by is None else [("by", self.by)]

    def link(self, product: Product, reconciler: Reconciler) -> Measurement:
        """The measurement whose numbers are to add up across levels."""
        # Those that count everyone, so that the total adds up too
        whole = [m for m in reconciler.measurements if np.all(reconciler.places[m.name] >= 0)]
        if self.by is None:
            for m in whole:
                if m.cells == 1:
                    return m
            raise ValueError(
                "CombineLevels() ties areas by the total of each area, so `Reconcile` has to "
                "include the measurement of it. To tie them by the numbers of another "
                "measurement, use CombineLevels(by=...)")
        link = product.measurement(self.by)
        if any(m.name == link.name for m in whole):
            return link
        raise ValueError(
            f"Levels can only be combined through a measurement that `Reconcile` includes "
            f"and that leaves nobody out, and {link.name!r} is not one. Possible are: "
            f"{', '.join(repr(m.name) for m in whole) or 'none'}")


# ── assumptions ──────────────────────────────────────────────────────────────

class AtLeastZero(Assumption):
    """No count is negative, and any other is as probable as the next before measuring it.

    The first half is a fact about counts, but the second, a flat prior, is not, and
    it makes sums of many small counts too high.  Views assume this unless told otherwise
    or asked to reconcile.
    """

    excludes = {Reconcile: "the solver for overlapping sums cannot hold values to limits"}


class SimilarAreas(Assumption):
    """The smallest areas resemble those around them, more or less.

    The numbers that tie levels are taken to be counts, each probably about as large as
    elsewhere in the area around, times the size of its own area (`learning.py`).  How much
    more or less is learned from everything that the view reads, or given as `prior`.  It makes
    small areas far more precise, but takes long: each area is solved for again and again.

    Once the view has values, `view.assumptions` has the prior that was learned.  Give those
    to another view, `assume=view.assumptions`, to use it there.
    """

    needs = {CombineLevels: "it compares areas with the larger ones around them"}

    def __init__(self, prior: AreaPrior | None = None) -> None:
        if not (prior is None or isinstance(prior, AreaPrior)):
            raise TypeError("`prior` is an `AreaPrior`, or None to learn one")
        self.prior = prior

    def _shown(self) -> Iterable[tuple[str | None, Any]]:
        return [] if self.prior is None else [("prior", self.prior)]

    def apply(self, areas: TiedAreas) -> Assumption:
        for geo in areas.alone:
            areas.note(geo, "no area prior", "there is no larger area to compare it with")
        if not areas.groups:
            return self
        return SimilarAreas(learn_area_prior(areas.groups, self.prior))


# ── checking ─────────────────────────────────────────────────────────────────

def compose(evidence: Iterable[DataUse] | None = (), assume: Iterable[Assumption] | None = None
            ) -> tuple[tuple[DataUse, ...], tuple[Assumption, ...]]:
    """Both lists as tuples, after checking that they can go together.  Without `assume`,
    counts are assumed to be at least 0 where that is possible."""
    lists: list[tuple[Any, ...]] = []
    for name, given, kind in (("evidence", evidence, DataUse), ("assume", assume, Assumption)):
        if given is None:
            given = ()
        elif isinstance(given, (str, type, Component)):
            raise TypeError(f"`{name}` is a list, such as [{_example(given)}]")
        given = tuple(given)
        for one in given:
            if isinstance(one, type) and issubclass(one, Component):
                raise TypeError(f"`{name}` has the type {one.__name__}; write {one.__name__}()")
            if not isinstance(one, Component):
                raise TypeError(f"`{name}` cannot have {one!r}, which is no component of a view")
            if not isinstance(one, kind):
                other = "assume" if kind is DataUse else "evidence"
                raise TypeError(f"{one!r} belongs in `{other}`, not in `{name}`")
        lists.append(given)
    evidence, assumed = lists
    if assume is None and not any(find(evidence, kind) for kind in AtLeastZero.excludes):
        assumed = (AtLeastZero(),)

    if not find(evidence, CombineLevels):
        for one in assumed:
            if type(one).apply is not Assumption.apply and CombineLevels not in one.needs:
                raise ValueError(f"{one!r} is about areas within larger ones, so it needs "
                                 "CombineLevels()")
    together = evidence + assumed
    for i, one in enumerate(together):
        if any(type(one) is type(other) for other in together[:i]):
            raise ValueError(f"{type(one).__name__} is given twice")
        for kind, reason in one.needs.items():
            if not find(together, kind):
                raise ValueError(f"{one!r} needs {kind.__name__}(), since {reason}")
        for kind, reason in one.excludes.items():
            if find(together, kind):
                raise ValueError(f"{one!r} cannot go with {kind.__name__}, since {reason}")
    return evidence, assumed


def find(components: Iterable[Component], kind: type[_C]) -> _C | None:
    """The component of a kind, or None."""
    return next((one for one in components if isinstance(one, kind)), None)


def _example(given: object) -> str:
    if isinstance(given, type):
        return f"{given.__name__}()"
    return repr(given) if isinstance(given, Component) else "Reconcile()"
