import numpy as np
import pytest

from noisyvalue import explain, sample_noisy_values
from noisyvalue.core import NoisyInt
from noisyvalue.dataset import AtLeastZero, Reconcile
from noisyvalue.dataset import (
    Axis, BoundedHistogram, DiscreteGaussianFamily, ExactHistogram, Measurement, MeasurementRow,
    Region, Universe, ZeroRegion, marginal_coarsening)
from noisyvalue.dataset.reconcile import Reconciler
from noisyvalue.nested import Nested, Unit
from test_census import pl94_root  # noqa: F401 -- a fixture


def _universe():
    a, b = Axis("a", ("a0", "a1", "a2")), Axis("b", ("b0", "b1"))
    for axis in (a, b):
        axis.alias(axis.name, "detailed")
    a.declare("first", ((0,),), ("a0",))
    return Universe("small", (a, b))


U = _universe()
M = {name: Measurement(name, U, specs) for name, specs in {
    "detailed": ("detailed", "detailed"), "a": ("a", "*"), "b": ("*", "b"),
    "total": ("*", "*"), "first": ("first", "*")}.items()}
VALUES = {"detailed": [5, 9, 14, 3, 8, 21], "a": [17, 14, 33], "b": [30, 28], "total": [66],
          "first": [12]}
VARIANCE = {"detailed": 16.0, "a": 9.0, "b": 25.0, "total": 4.0, "first": 6.0}
# Which of the detailed cells each number adds up
SUMS = {"detailed": np.eye(6), "a": np.kron(np.eye(3), [1, 1]), "b": np.kron([1, 1, 1], np.eye(2)),
        "total": np.ones((1, 6)), "first": np.array([[1, 1, 0, 0, 0, 0]])}
FAMILY = DiscreteGaussianFamily()


def _solve(names, evidence=(), rows=None):
    rows = {n: MeasurementRow("x", n, VALUES[n], VARIANCE[n]) for n in rows or names}
    area = Reconciler([M[n] for n in names], FAMILY).solve(rows, evidence)
    return {n: [NoisyInt(int(o), r) for o, r in zip(*area.measurement(M[n]))]
            for n in names}, area.notes


def _draws(values, n=100_000):
    return np.array([b.draws for b in sample_noisy_values(*values, n=n, rng=0, approximate=True)])


def _least_squares(names, keep=slice(None), exact=None):
    """Mean and variance of the detailed cells, computed directly."""
    rows = np.concatenate([SUMS[n] for n in names])[:, keep]
    weights = np.concatenate([np.full(len(SUMS[n]), 1 / VARIANCE[n]) for n in names])
    obs = np.concatenate([VALUES[n] for n in names])
    if exact is not None:
        rows, weights, obs = np.vstack([rows, exact[0]]), np.r_[weights, 1e8], np.r_[obs, exact[1]]
    covariance = np.linalg.inv(rows.T * weights @ rows)
    return covariance @ (rows.T * weights @ obs), covariance


def test_reconciling_is_weighted_least_squares():
    names = list(M)
    values, notes = _solve(names)
    mean, covariance = _least_squares(names)
    for name in names:
        draws, sums = _draws(values[name]), SUMS[name]
        np.testing.assert_allclose(draws.mean(axis=1), sums @ mean, atol=0.05)
        np.testing.assert_allclose(
            draws.std(axis=1), np.sqrt(np.diag(sums @ covariance @ sums.T)), rtol=0.02)
    assert not notes


def test_everything_adds_up_in_every_draw():
    values, _ = _solve(list(M))
    flat = [v for name in M for v in values[name]]
    draws = _draws(flat, n=50)
    np.testing.assert_allclose(np.concatenate([SUMS[n] for n in M]) @ draws[:6], draws, atol=1e-6)


def test_sums_that_nest_stay_exact():
    values, _ = _solve(["detailed", "total"])
    draws = [b.draws for b in sample_noisy_values(*values["total"], *values["detailed"], n=50, rng=0)]
    assert draws[0].dtype.kind == "i"
    assert np.array_equal(draws[0], sum(draws[1:]))
    assert "exact" in repr(explain(*values["total"]))


def test_a_measurement_that_was_not_released_is_derived():
    values, _ = _solve(["detailed", "a", "b"], rows=["detailed", "a"])
    mean, _ = _least_squares(["detailed", "a"])
    np.testing.assert_allclose(_draws(values["b"]).mean(axis=1), SUMS["b"] @ mean, atol=0.05)


def test_evidence_pins_cells_and_totals():
    zero = ZeroRegion(Region(({1}, {0})), source="zero")
    bound = BoundedHistogram(
        marginal_coarsening(U, {"a": U.axis("a").binning("a").partition}), lo=np.array([[0], [0], [2]]),
        hi=np.array([[0], [50], [50]]), source="bounds")
    total = ExactHistogram(marginal_coarsening(U, {}), np.array([[45]]), source="total")
    names = ["detailed", "a", "b", "total"]
    values, notes = _solve(names, [bound, zero, total])
    draws = {n: _draws(values[n]) for n in names}
    assert (draws["detailed"][:3] == 0).all() and (draws["a"][0] == 0).all()
    np.testing.assert_allclose(draws["total"], 45)
    np.testing.assert_allclose(draws["detailed"].sum(axis=0), 45)
    mean, _ = _least_squares(["detailed", "a", "b"], keep=[3, 4, 5], exact=([1, 1, 1], 45))
    np.testing.assert_allclose(draws["detailed"][3:].mean(axis=1), mean, atol=0.05)
    assert "limits not imposed" in {note["kind"] for note in notes}


def test_the_finest_measurement_must_cover_the_others():
    with pytest.raises(ValueError, match="at least as fine as all the others"):
        Reconciler([M["a"], M["b"]], FAMILY)


@pytest.mark.parametrize("link", ["a", "detailed", "total"])
def test_areas_linked_through_a_measurement_are_least_squares_together(link):
    names = ["detailed", "a", "total"]
    # Two areas and the one that they make up
    rows = [{n: MeasurementRow("x", n, [factor * v + i for i, v in enumerate(VALUES[n])],
                               VARIANCE[n]) for n in names} for factor in (3, 1, 2)]
    reconciler = Reconciler([M[n] for n in names], FAMILY)
    areas = [reconciler.solve(r) for r in rows]
    Nested([area.unit(M[link]) for area in areas], [-1, 0, 0])
    values = [NoisyInt(int(o), r) for area in areas for o, r in zip(
        *area.measurement(M["detailed"]))]

    design = np.concatenate([SUMS[n] for n in names])
    weights = np.concatenate([np.full(len(SUMS[n]), 1 / VARIANCE[n]) for n in names])
    precision = np.kron(np.eye(3), design.T * weights @ design)
    seen = np.concatenate([design.T @ (weights * np.concatenate([r[n].values for n in names]))
                           for r in rows])
    covariance = np.linalg.inv(precision)
    ties = np.kron([-1, 1, 1], SUMS[link])
    gain = covariance @ ties.T @ np.linalg.inv(ties @ covariance @ ties.T)
    mean = covariance @ seen
    mean -= gain @ (ties @ mean)
    covariance -= gain @ ties @ covariance
    draws = _draws(values)
    np.testing.assert_allclose(draws.mean(axis=1), mean, atol=0.06)
    np.testing.assert_allclose(np.cov(draws), covariance, atol=0.15)


def test_areas_cannot_be_linked_through_numbers_that_are_not_tied():
    rows = {n: MeasurementRow("x", n, VALUES[n], VARIANCE[n]) for n in ("detailed", "a", "total")}
    area = Reconciler([M["detailed"]], FAMILY).solve({"detailed": rows["detailed"]})
    with pytest.raises(NotImplementedError, match="not tied to each other"):
        area.unit(M["detailed"])
    area = Reconciler([M["detailed"], M["a"], M["total"]], FAMILY).solve(
        {n: rows[n] for n in ("detailed", "total")})
    with pytest.raises(NotImplementedError, match="measured in each"):
        area.unit(M["a"])


def test_what_is_known_exactly_links_as_plain_numbers():
    total = ExactHistogram(marginal_coarsening(U, {}), np.array([[45]]), source="total")
    bound = BoundedHistogram(
        marginal_coarsening(U, {"a": U.axis("a").binning("a").partition}),
        lo=np.zeros((3, 1), int), hi=np.array([[0], [50], [50]]), source="bounds")
    names = ["detailed", "a", "total"]
    area = Reconciler([M[n] for n in names], FAMILY).solve(
        {n: MeasurementRow("x", n, VALUES[n], VARIANCE[n]) for n in names}, [bound, total])
    assert area.unit(M["total"]).tolist() == [45]
    unit = area.unit(M["a"])
    assert isinstance(unit, Unit)
    assert unit.positions[0] == -1 and unit.offsets == (0, 0, 0) and min(unit.positions[1:]) >= 0


# ── through a view ────────────────────────────────────────────────────────────

def test_a_view_can_reconcile_its_measurements(pl94_root):
    from noisyvalue import census
    names = ["total", "hhgq", "detailed"]
    view = census.pl94_2020.view("county", state="VT", county=1, root=pl94_root, evidence=[Reconcile(*names)])
    total, hhgq = (view.query(n)["value"].array for n in names[:2])
    assert [int(v) for v in hhgq][:2] == [4000, 3]
    draws = _draws([total[0], *hhgq], n=50)
    np.testing.assert_allclose(draws[0], draws[1:].sum(axis=0), atol=1e-5)
    assert "limits not imposed" in set(view.unused_evidence()["kind"])
    with pytest.raises(ValueError, match="reconciles .* only"):
        view.query("hispanic")
    frame = census.get_pl94("county", "total", "VT", 1, root=pl94_root, evidence=[Reconcile(*names)])
    assert len(frame) == 1
    assert census.pl94_2020.view("county", state="VT", county=3, root=pl94_root).query(
        "hhgq").empty


def test_reconciling_and_limits_exclude_each_other(pl94_root):
    from noisyvalue import census
    with pytest.raises(ValueError, match="cannot go with Reconcile"):
        census.pl94_2020.view("county", state="VT", evidence=[Reconcile()],
                              assume=[AtLeastZero()])
