"""Draws of many areas at once, for judging many plans by the same ones.

A plan puts areas together into districts.  Each draw is one possible version of the
true counts, and it must be the same version for every plan: what fraction of
100,000 plans is out of balance has a value in each draw, and only that shows how
uncertain the fraction is.  So the areas are drawn once, as an array, and a plan is
only a way to add up its rows.  Unlike with `View.aggregate`, no `NoisyValue`s are
made for the districts.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.sparse

if TYPE_CHECKING:
    import numpy.typing as npt

# About how many numbers to work out at a time, in each thread
_AT_ONCE = 5_000_000
# More would mostly wait for memory
_THREADS = min(8, os.cpu_count() or 1)


class Draws:
    """The array `values`, with a row for each of `areas` and a column per draw.

    Usually from `View.draw`.  Known counts can be put in too, as a single column,
    to judge plans by those in the same way:
    `Draws(published.index, published.to_numpy()[:, None])`.

    Plans are given as a `DataFrame` with the areas as its index and a column of
    district labels for each plan, or a `Series` for a single plan.  Labels only
    matter within a plan.  An area with a missing label is in no district.  Every one
    of `areas` must be in the index; others are taken to be empty.
    """

    def __init__(self, areas: Iterable[Any], values: npt.ArrayLike) -> None:
        self.areas = pd.Index(areas)
        self.values = np.asarray(values, dtype=float)
        if self.values.ndim != 2 or len(self.values) != len(self.areas):
            raise ValueError("Draws need a row for each area and a column for each draw")
        if not self.areas.is_unique:
            raise ValueError("Each area can have only one row of draws")

    def __repr__(self) -> str:
        return f"<Draws of {len(self.areas):,} areas, {self.values.shape[1]:,} each>"

    def totals(self, plan: pd.DataFrame | pd.Series) -> pd.DataFrame:
        """The draws of each district of one plan: a frame with a row for each."""
        plan, position = self._checked(plan)
        if plan.shape[1] != 1:
            raise ValueError("`totals` takes one plan at a time")
        codes, labels = pd.factorize(plan.iloc[:, 0], sort=True)
        sums = self._sums(codes[:, None], position, len(labels))[0]
        return pd.DataFrame(sums, index=pd.Index(labels, name=plan.columns[0]))

    def max_deviation(self, plans: pd.DataFrame | pd.Series) -> np.ndarray:
        """How far the worst district of each plan is from the ideal population, as a
        fraction of it: an array with a row for each plan and a column for each draw.

        The ideal is an equal share of all people in the plan's districts, in the
        same draw.
        """
        plans, position = self._checked(plans)
        n = self.values.shape[1]
        result = np.empty((plans.shape[1], n), dtype=np.float32)
        if not plans.shape[1]:
            return result
        step = max(1, _AT_ONCE // max(1, n * plans.iloc[:, 0].nunique()))

        def judge(start: int) -> None:
            some = plans.iloc[:, start:start + step]
            codes = np.column_stack([pd.factorize(some.iloc[:, i])[0]
                                     for i in range(some.shape[1])])
            districts = codes.max(axis=0) + 1
            if not districts.all():
                raise ValueError("A plan has no districts")
            sums = self._sums(codes, position, districts.max())
            ideal = sums.sum(axis=1) / districts[:, None]
            sums /= ideal[:, None, :]
            sums -= 1
            np.abs(sums, out=sums)
            # Plans may have fewer districts than others
            sums[np.arange(districts.max()) >= districts[:, None]] = 0
            result[start:start + step] = sums.max(axis=1)

        with ThreadPoolExecutor(_THREADS) as pool:
            for _ in pool.map(judge, range(0, plans.shape[1], step)):
                pass    # raises what `judge` raised
        return result

    def _checked(self, plans: pd.DataFrame | pd.Series) -> tuple[pd.DataFrame, np.ndarray]:
        """The plans as a frame, and the row in it of each area."""
        plans = plans.to_frame() if isinstance(plans, pd.Series) else plans
        if not isinstance(plans, pd.DataFrame):
            raise TypeError("Plans must be a DataFrame or a Series, with areas as its index")
        if not plans.index.is_unique:
            twice = plans.index[plans.index.duplicated()][0]
            raise ValueError(f"The plans have more than one row for {twice!r}")
        position = plans.index.get_indexer(self.areas)
        if np.any(position < 0):
            lost = self.areas[position < 0]
            raise ValueError(
                f"The plans lack {len(lost):,} of the areas, such as {lost[0]!r}; give them "
                "a missing label to leave them out")
        return plans, position

    def _sums(self, codes: np.ndarray, position: np.ndarray, districts: int) -> np.ndarray:
        """The sums of the areas by district, of shape (plans, `districts`, draws).
        `codes` has the number of the district, or -1, for each row and plan."""
        codes = codes[position].T
        plan, area = np.nonzero(codes >= 0)
        adds = scipy.sparse.csr_array(
            (np.ones(len(plan)), (plan * districts + codes[plan, area], area)),
            shape=(len(codes) * districts, len(self.areas)))
        return (adds @ self.values).reshape(len(codes), districts, -1)
