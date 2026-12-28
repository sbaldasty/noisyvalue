import numpy as np
import pandas as pd
import pytest

from noisyvalue import census, sample_noisy_values
from noisyvalue.dataset import CombineLevels, Draws, Reconcile, draws as module
from test_census import _view, spine_root  # noqa: F401 -- a fixture

AREAS = [f"p{i}" for i in range(12)]


def _draws(n=7):
    return Draws(AREAS, np.random.default_rng(0).integers(1, 100, (12, n)))


def _slowly(draws, plan):
    """The largest deviation, one draw and district at a time."""
    result = []
    for values in draws.values.T:
        people = dict(zip(draws.areas, values))
        sums = {d: 0 for d in plan.dropna()}
        for area, district in plan.dropna().items():
            sums[district] += people.get(area, 0)
        ideal = sum(sums.values()) / len(sums)
        result.append(max(abs(x / ideal - 1) for x in sums.values()))
    return result


@pytest.mark.parametrize("at_once", [1, 100, 10**7])
def test_deviations_of_many_plans(at_once, monkeypatch):
    monkeypatch.setattr(module, "_AT_ONCE", at_once)
    draws, rng = _draws(), np.random.default_rng(1)
    # Plans of 2 to 5 districts, in another order, with areas left out and an empty one
    plans = pd.DataFrame({
        k: rng.permutation(np.arange(13) % (2 + k % 4)).astype(float) for k in range(20)},
        index=rng.permutation(AREAS + ["empty"]))
    plans.iloc[3, 5] = np.nan
    found = draws.max_deviation(plans)
    assert found.shape == (20, 7)
    np.testing.assert_allclose(found, [_slowly(draws, plans[k]) for k in plans], rtol=1e-5)


def test_labels_only_matter_within_a_plan():
    draws = _draws()
    plan = pd.Series(np.arange(12) % 3, index=AREAS)
    plans = pd.DataFrame({"a": plan, "b": plan.map({0: "x", 1: "y", 2: "z"})})
    a, b = draws.max_deviation(plans)
    np.testing.assert_array_equal(a, b)


def test_a_district_of_empty_areas_counts():
    known = Draws(["a", "b"], [[10], [10]])
    plan = pd.Series({"a": 1, "b": 2, "nobody": 3}, name="plan")
    assert known.max_deviation(plan)[0, 0] == pytest.approx(1)
    assert known.totals(plan)[0].to_dict() == {1: 10, 2: 10, 3: 0}


def test_plans_must_cover_the_areas_once():
    draws = _draws()
    plan = pd.Series(1, index=AREAS)
    with pytest.raises(ValueError, match="lack 2 of the areas, such as 'p0'"):
        draws.max_deviation(plan.iloc[2:])
    with pytest.raises(ValueError, match="more than one row for 'p0'"):
        draws.max_deviation(pd.concat([plan, plan.iloc[:1]]))
    with pytest.raises(TypeError):
        draws.max_deviation(np.ones((12, 2)))
    with pytest.raises(ValueError, match="no districts"):
        draws.max_deviation(plan.where(plan > 1))


def test_a_view_draws_units_jointly(spine_root):  # noqa: F811
    root, blocks, _, _ = spine_root
    view = _view(census.pl94_2020, root, "block", evidence=[Reconcile("total"), CombineLevels()])
    frame = view.query("total").set_index("geocode")
    geoid = {name: frame["geoid"][code] for name, code in blocks.items()}
    units = {geoid["A01x"]: "u", geoid["A01y"]: "u", geoid["A02x"]: "v", geoid["B01x"]: "w"}
    options = dict(n=300, rng=4, approximate=True)
    draws = view.draw("total", units=units, **options)
    assert list(draws.areas) == ["u", "v", "w"]
    # The same as with noisy values
    plan = pd.Series({"u": 1, "v": 2, "w": 1})
    expected = [b.draws for b in sample_noisy_values(
        *view.aggregate("total", units)["value"], **options)]
    np.testing.assert_allclose(draws.values, expected)
    np.testing.assert_allclose(draws.totals(plan).loc[1], expected[0] + expected[2])
    assert sorted(view.draw("total", **options).areas) == sorted(geoid.values())
    with pytest.raises(NotImplementedError, match="approximate"):
        view.draw("total")
