"""The 2020 Census NMF products, and the `get_pl94`/`get_dhc` convenience
wrappers built on top of them.

The dataset framework itself is tested in test_dataset.py; what is checked
here is that the Census schema is declared correctly, that the constraint
rows are translated into the right evidence, that a view keeps its promise,
and that the wrappers preserve the tidy-frame shape the library originally
shipped.
"""

import math
import os

import numpy as np
import pandas as pd
import polars as pl
import pytest

from noisyvalue import assume_flat, census
from noisyvalue.core import NoisyInt
from noisyvalue.sample import sample_noisy_values
from noisyvalue.blocks import SharedSize
from noisyvalue.dataset import Assumption, BoundOnly, CombineLevels, GeographyUnavailable
from noisyvalue.dataset import Reconcile, SimilarAreas
from conftest import random_nodes
from noisyvalue.laws import DiscreteGaussian


def _only_noise(value):
    """The single noise node behind a cell's posterior."""
    (node,) = random_nodes(value)
    return node


def _write(path, frame):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.write_parquet(path)


# ── catalog ──────────────────────────────────────────────────────────────────

def test_universes_have_the_shapes_the_release_documents():
    assert census.PL94_PERSON.shape == (8, 2, 2, 63)
    assert census.PL94_UNIT.shape == (2,)
    assert census.DHC_PERSON.shape == (42, 2, 116, 2, 63)
    assert census.DHC_PERSON.cells == 1_227_744


def test_cenrace_codebook_has_63_distinct_levels_in_combination_order():
    assert len(census.CENRACE_LEVELS) == 63
    assert len(set(census.CENRACE_LEVELS)) == 63
    assert census.CENRACE_LEVELS[0] == "white"
    assert census.CENRACE_LEVELS[-1] == "white-black-aian-asian-nhopi-sor"


def test_dhc_relgq_codebook_is_18_household_levels_plus_24_gq_types():
    assert len(census.RELSHIP_LEVELS) == 18
    assert len(census.GQ_TYPE_LEVELS) == 24
    assert census.RELGQ_LEVELS == census.RELSHIP_LEVELS + census.GQ_TYPE_LEVELS


def test_every_relgq_binning_partitions_the_42_levels():
    relgq = census.DHC_PERSON.axis("relgq")
    for name in relgq.binnings:
        partition = relgq.binning(name).partition
        assert partition.is_cover, name
        assert len(partition) == len(relgq.binning(name).labels), name


def test_age_binnings_partition_single_years_zero_to_115():
    age = census.DHC_PERSON.axis("age")
    for name in ("age_18_64_116", "age_10_groups", "age_38_groups",
                 "age_40_groups"):
        assert age.binning(name).partition.is_cover, name
    assert age.refines("detailed", "age_38_groups")
    assert age.refines("age_40_groups", "age_18_64_116")
    assert not age.refines("age_18_64_116", "age_40_groups")


def test_the_hhgq_sub_selections_are_declared_as_partial_covers():
    hhgq = census.PL94_PERSON.axis("hhgq")
    assert hhgq.binning("hhinstlevels").is_cover
    assert not hhgq.binning("gqNursingTotal").is_cover
    assert not census.PL94_PERSON.axis("votingage").binning("nonvoting").is_cover


def test_measurement_cell_counts_match_the_release():
    cells = dict(zip(*[census.dhc_2020.measurements()[c]
                       for c in ("measurement", "cells")]))
    assert cells["sex*hispanic"] == 4
    assert cells["sex*age_38_groups"] == 76
    assert cells["gq_constr_groups*age_10_groups"] == 60
    assert cells["relgq*sex*age_40_groups*hispanic*cenrace"] == 423_360
    assert cells["detailed"] == 1_227_744

    person = dict(zip(*[census.pl94_2020.measurements()[c]
                        for c in ("measurement", "cells")]))
    assert person["total"] == 1 and person["detailed"] == 2016


def test_measurement_names_are_matched_loosely():
    m = census.dhc_2020.measurement("SEX * Hispanic_dpq")
    assert m.name == "sex*hispanic"
    with pytest.raises(KeyError, match="unknown measurement"):
        census.dhc_2020.measurement("income")


def test_dhc_has_no_geography_below_county_and_says_so():
    assert census.dhc_2020.plan("county").read_level == "County"
    with pytest.raises(GeographyUnavailable, match="not in this release"):
        census.dhc_2020.plan("tract")


def test_spine_and_tabulation_block_groups_are_different_geographies():
    spine = census.pl94_2020.plan("block group")
    assert spine.read_level == "Block_Group" and not spine.aggregate
    tabulation = census.pl94_2020.plan("tabulation block group")
    assert tabulation.read_level == "Block" and tabulation.aggregate


# ── synthetic PL94 fixture ───────────────────────────────────────────────────

VT_COUNTY = "050100011"  # spine code for county FIPS 50001


@pytest.fixture
def pl94_root(tmp_path):
    root = str(tmp_path / "nmf")

    detailed = list(range(1, 2017))
    dpq = pl.DataFrame({
        "geocode": [VT_COUNTY] * 3,
        "query_name": ["total_dpq", "hhgq_dpq", "detailed_dpq"],
        "hhgq": ["*", "hhgq", "detailed"],
        "votingage": ["*", "*", "detailed"],
        "hispanic": ["*", "*", "detailed"],
        "cenrace": ["*", "*", "detailed"],
        "query_shape": [[1, 1, 1, 1], [8, 1, 1, 1], [8, 2, 2, 63]],
        "value": [[5000], [4000, 3, 0, 40, 0, 200, -4, 30], detailed],
        "variance": pl.Series([100.0, 100.0, 4.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/County.parquet/DPQuery/State=50/part-0.parquet", dpq)

    con = pl.DataFrame({
        "geocode": [VT_COUNTY] * 3,
        "query_name": ["hhgq_total_lb_con", "hhgq_total_ub_con", "nurse_nva_0_con"],
        "sign": [">=", "<=", "="],
        "hhgq": ["hhgq", "hhgq", "gqNursingTotal"],
        "votingage": ["*", "*", "nonvoting"],
        "hispanic": ["*", "*", "*"],
        "cenrace": ["*", "*", "*"],
        "query_shape": [[8, 1, 1, 1], [8, 1, 1, 1], [1, 1, 1, 1]],
        "value": [[0, 5, 0, 20, 0, 0, 0, 0], [6000] * 8, [0]],
        "variance": pl.Series([0.0, 0.0, 0.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/County.parquet/Constraint/State=50/part-0.parquet", con)

    unit_dpq = pl.DataFrame({
        "geocode": [VT_COUNTY],
        "query_name": ["detailed_dpq"],
        "h1": ["detailed"],
        "query_shape": [[2]],
        "value": [[30, 80]],
        "variance": pl.Series([25.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Unit_PL_PROD/County.parquet/DPQuery/State=50/part-0.parquet", unit_dpq)

    unit_con = pl.DataFrame({
        "geocode": [VT_COUNTY],
        "query_name": ["total_con"],
        "sign": ["="],
        "h1": ["*"],
        "query_shape": [[1]],
        "value": [[100]],
        "variance": pl.Series([0.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Unit_PL_PROD/County.parquet/Constraint/State=50/part-0.parquet", unit_con)
    return root


def _view(product, root, geography="county", **kwargs):
    return product.view(geography, state="VT", root=root, **kwargs)


def test_pl94_person_frame_is_tidy_and_carries_geoids(pl94_root):
    df = _view(census.pl94_2020, pl94_root).queries(["total", "hhgq"])
    assert list(df.columns) == [
        "geoid", "geocode", "aian", "measurement",
        "hhgq", "votingage", "hispanic", "cenrace", "value", "variance"]
    assert len(df) == 9
    assert set(df["geoid"]) == {"50001"}
    assert not df["aian"].any()
    hhgq = df[df["measurement"] == "hhgq"]
    assert list(hhgq["hhgq"]) == list(census.PL94_PERSON.axis("hhgq").levels)
    assert [int(v) for v in hhgq["value"]] == [4000, 3, 0, 40, 0, 200, -4, 30]


def test_hhgq_lower_bounds_apply_only_to_whole_category_totals(pl94_root):
    df = _view(census.pl94_2020, pl94_root).query("hhgq")
    correctional = df[df["hhgq"] == "correctional"]["value"].array[0]
    # obs 3 with an exact lower bound of 5: the posterior lives in [5, 6000]
    assert sample_noisy_values(correctional, n=2000, rng=3)[0].draws.min() >= 5
    military = df[df["hhgq"] == "military"]["value"].array[0]
    assert sample_noisy_values(military, n=2000, rng=3)[0].draws.min() >= 0   # obs -4, nonnegative


def test_hhgq_lower_bounds_do_not_reach_a_sliced_category(pl94_root):
    # nonnegativity off, so the only floor that could appear is the constraint's
    view = _view(census.pl94_2020, pl94_root, assume=[])

    whole = view.query("hhgq")
    node = _only_noise(whole[whole["hhgq"] == "correctional"]["value"].array[0])
    # the cell *is* the category total, so its lower bound of 5 binds
    assert node.group.range(node.name) == (5, np.inf)

    # the detailed query slices the category by age, ethnicity and race, and a
    # slice is not bounded below by what the whole category must hold
    detailed = view.query("detailed")
    sliced_node = _only_noise(detailed[detailed["hhgq"] == "correctional"]["value"].array[0])
    assert not sliced_node.group.ranges


def test_nonnegativity_can_be_declined(pl94_root):
    df = _view(census.pl94_2020, pl94_root, assume=[],
               apply_constraints=False).query("hhgq")
    military = df[df["hhgq"] == "military"]["value"].array[0]
    assert sample_noisy_values(military, n=2000, rng=3)[0].draws.min() < 0


def test_the_nursing_structural_zero_pins_under_18_residents(pl94_root):
    df = _view(census.pl94_2020, pl94_root).query("detailed")
    assert len(df) == 2016
    slab = df[(df["hhgq"] == "nursing") & (df["votingage"] == "under_18")]
    assert len(slab) == 126
    for value in slab["value"]:
        assert np.all(sample_noisy_values(value, n=20, rng=5)[0].draws == 0)
    other = df[(df["hhgq"] == "nursing") & (df["votingage"] == "voting_age")]
    assert any(sample_noisy_values(v, n=20, rng=5)[0].draws.std() > 0 for v in other["value"])


def test_the_unit_total_is_served_from_evidence_and_conditions_the_pair(pl94_root):
    view = _view(census.pl94_2020_units, pl94_root)
    df = view.queries(["h1", "total"])
    total = df[df["measurement"] == "total"]["value"].array[0]
    assert int(total) == 100
    assert np.all(sample_noisy_values(total, n=20, rng=1)[0].draws == 100)

    vac = df[df["h1"] == "vacant"]["value"].array[0]
    occ = df[df["h1"] == "occupied"]["value"].array[0]
    batch_vac, batch_occ = sample_noisy_values(vac, occ, n=500, rng=9)
    assert np.all(batch_vac.draws + batch_occ.draws == 100)
    # posterior centre is (obs_vac - obs_occ + total) / 2 = 25
    assert abs(batch_vac.mean() - 25) < 0.5


def test_without_evidence_the_unit_pair_is_independent_and_the_total_is_gone(pl94_root):
    view = _view(census.pl94_2020_units, pl94_root, apply_constraints=False)
    df = view.query("h1")
    vac, occ = (df[df["h1"] == side]["value"].array[0]
                for side in ("vacant", "occupied"))
    batch_vac, batch_occ = sample_noisy_values(vac, occ, n=500, rng=9)
    assert len(np.unique(batch_vac.draws + batch_occ.draws)) > 1
    # the unit total was never a released query, so with the invariants off
    # there is nothing left to answer it with, and that is said out loud
    with pytest.warns(UserWarning, match="no released query"):
        assert len(view.query("total")) == 0


# ── the view contract ────────────────────────────────────────────────────────

def test_the_same_measurement_twice_returns_the_very_same_nodes(pl94_root):
    view = _view(census.pl94_2020, pl94_root)
    first, second = view.query("hhgq"), view.query("hhgq")
    assert all(a._root is b._root
               for a, b in zip(first["value"], second["value"]))


def test_separate_views_are_independent(pl94_root):
    a = _view(census.pl94_2020, pl94_root).query("hhgq")["value"].array[0]
    b = _view(census.pl94_2020, pl94_root).query("hhgq")["value"].array[0]
    assert a._root is not b._root
    draws_a, draws_b = sample_noisy_values(a, b, n=400, rng=2)
    assert not np.array_equal(draws_a.draws, draws_b.draws)


def test_a_rollup_stays_consistent_with_the_cells_it_came_from(pl94_root):
    view = _view(census.pl94_2020, pl94_root)
    coarse = view.rollup("detailed", hhgq="hhinstlevels", votingage="*",
                         hispanic="*", cenrace="*")
    household = coarse[coarse["hhgq"] == "household"]["value"].array[0]
    # detailed cell values run 1..2016 in cell order, so hhgq=household is 1..252
    assert int(household) == 252 * 253 // 2

    detailed = view.query("detailed")
    parts = list(detailed[detailed["hhgq"] == "household"]["value"])
    with pytest.raises(ValueError, match="no prior"):
        sample_noisy_values(household)
    assume_flat(household)
    batches = sample_noisy_values(household, *parts, n=50, rng=6)
    assert np.array_equal(batches[0].draws,
                          sum(b.draws for b in batches[1:]))


def test_a_rollup_must_actually_be_a_coarsening(pl94_root):
    view = _view(census.pl94_2020, pl94_root)
    with pytest.raises(ValueError, match="does not refine"):
        view.rollup("hhgq", hhgq="detailed", votingage="detailed")


def test_evidence_used_in_full_leaves_nothing_to_report(pl94_root):
    # PL94 person carries only bounds and a structural zero at county level,
    # and both are imposed exactly, so the report is empty
    view = _view(census.pl94_2020, pl94_root)
    view.queries(["hhgq", "detailed"])
    assert view.unused_evidence().empty


# ── geography ────────────────────────────────────────────────────────────────

@pytest.fixture
def block_root(tmp_path):
    root = str(tmp_path / "nmf")

    def block_geocode(bg, block):
        # "0" (non-AIAN branch) + state(2) + county(3) + tract(6) + bg(1) +
        # block(4); bg duplicates the block's own leading digit, as in the
        # real encoding
        return f"0{50:02d}001000100{bg}{block}"

    geocodes = [block_geocode(1, "1001"), block_geocode(1, "1002"),
                block_geocode(2, "2001")]
    dpq = pl.DataFrame({
        "geocode": geocodes,
        "query_name": ["total_dpq"] * 3,
        "hhgq": ["*"] * 3, "votingage": ["*"] * 3,
        "hispanic": ["*"] * 3, "cenrace": ["*"] * 3,
        "query_shape": [[1, 1, 1, 1]] * 3,
        "value": [[10], [20], [5]],
        "variance": pl.Series([100.0] * 3, dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/Block.parquet/DPQuery/State=50/part-0.parquet", dpq)

    # one constraint row purely so the "sign" column exists in the schema
    con = pl.DataFrame({
        "geocode": [geocodes[0]],
        "query_name": ["nurse_nva_0_con"],
        "sign": ["="],
        "hhgq": ["gqNursingTotal"], "votingage": ["nonvoting"],
        "hispanic": ["*"], "cenrace": ["*"],
        "query_shape": [[1, 1, 1, 1]],
        "value": [[0]],
        "variance": pl.Series([0.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/Block.parquet/Constraint/State=50/part-0.parquet", con)
    return root


def test_tabulation_block_groups_are_recovered_by_descending_to_blocks(block_root):
    df = _view(census.pl94_2020, block_root, "tabulation block group").query("total")
    assert set(df["geoid"]) == {"500010001001", "500010001002"}
    assert df["geocode"].isna().all()

    combined = df[df["geoid"] == "500010001001"]["value"].array[0]
    assert int(combined) == 30
    assert bool(df[df["geoid"] == "500010001001"]["aian"].iloc[0]) is False
    # noise from both summed blocks survives; it is not collapsed to a constant
    assume_flat(combined)
    assert sample_noisy_values(combined, n=3000, rng=1)[0].draws.std() > 5

    solo = df[df["geoid"] == "500010001002"]["value"].array[0]
    assert int(solo) == 5


# ── areas measured as a larger one ───────────────────────────────────────────

@pytest.fixture
def spine_root(tmp_path):
    """A county with the tracts A (block groups 01 and 02) and B (only 01).

    A01 has two blocks.  A02 has one, so that is measured only as A02.  B has one
    block group with one block, so both are measured only as B.
    """
    root = str(tmp_path / "nmf")
    county, block = "050100011", "500019999001{}".format
    tract = {"A": county + "0001", "B": county + "0002"}
    group = {"A01": tract["A"] + "01", "A02": tract["A"] + "02", "B01": tract["B"] + "01"}
    blocks = {name: group[name[:3]] + block(1000 + i)
              for i, name in enumerate(["A01x", "A01y", "A02x", "B01x"])}
    measured = {
        "Block": {blocks["A01x"]: 10, blocks["A01y"]: 20},
        "Block_Group": {group["A01"]: 31, group["A02"]: 40},
        "Tract": {tract["A"]: 72, tract["B"]: 50}, "County": {county: 120},
        "State": {county[:3]: 123}}
    known = {"Block": blocks.values(), "Block_Group": group.values(),
             "Tract": tract.values(), "County": [county], "State": [county[:3]]}
    for level, values in measured.items():
        axes = {axis: "*" for axis in ("hhgq", "votingage", "hispanic", "cenrace")}
        for folder, frame in {
                "DPQuery": pl.DataFrame({
                    "geocode": list(values), "query_name": "total_dpq", **axes,
                    "value": [[v] for v in values.values()],
                    "variance": pl.Series([100.0] * len(values), dtype=pl.Float32)}),
                "Constraint": pl.DataFrame({
                    "geocode": list(known[level]), "query_name": "nurse_nva_0_con", "sign": "=",
                    **axes, "value": [[0]] * len(known[level]),
                    "variance": pl.Series([None] * len(known[level]), dtype=pl.Float32)})
                }.items():
            _write(f"{root}/US_Person_PL_PROD/{level}.parquet/{folder}/State=50/p.parquet", frame)
    return root, blocks, group, tract


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("options", [
    {}, {"assume": [], "apply_constraints": False}, {"evidence": [Reconcile("total")]}])
def test_only_children_are_measured_as_their_parent(spine_root, options):
    root, blocks, group, tract = spine_root
    view = _view(census.pl94_2020, root, "block", **options)
    values = view.query("total").set_index("geocode")["value"]
    assert {name: int(values[code]) for name, code in blocks.items()} == {
        "A01x": 10, "A01y": 20, "A02x": 40, "B01x": 50}
    assert list(values.index) == sorted(values.index)
    assert view.stand_ins == {blocks["A02x"]: ("Block_Group", group["A02"]),
                              blocks["B01x"]: ("Tract", tract["B"])}
    draws = sample_noisy_values(values[blocks["B01x"]], n=2000, rng=0)[0].draws
    assert draws.mean() == pytest.approx(50, abs=1) and draws.std() == pytest.approx(10, rel=0.1)


def test_levels_combined_use_each_measurement_once(spine_root):
    root, blocks, _, _ = spine_root
    view = _view(census.pl94_2020, root, "block", evidence=[Reconcile("total"), CombineLevels()])
    values = view.query("total").set_index("geocode")["value"]
    names = ["A01x", "A01y", "A02x", "B01x"]
    # A01x, A01y, A01, A02, A, B, the county and the state, all with variance 100
    rows = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0],
                     [0, 0, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
    covariance = np.linalg.inv(rows.T @ rows) * 100
    mean = covariance @ rows.T @ [10, 20, 31, 40, 72, 50, 120, 123] / 100
    draws = np.array([b.draws for b in sample_noisy_values(
        *(values[blocks[name]] for name in names), n=50_000, rng=0, approximate=True)])
    np.testing.assert_allclose(draws.mean(1), mean, atol=0.2)
    np.testing.assert_allclose(np.cov(draws), covariance, atol=1.5)


def _add_voting_age(root):
    """Also measure both ages in every area: a third of the total, and the rest."""
    for level in ("Block", "Block_Group", "Tract", "County", "State"):
        path = f"{root}/US_Person_PL_PROD/{level}.parquet/DPQuery/State=50/p.parquet"
        total = pl.read_parquet(path)
        ages = total.with_columns(
            query_name=pl.lit("votingage_dpq"), votingage=pl.lit("votingage"),
            value=pl.Series([[v[0] // 3, v[0] - v[0] // 3 + 2] for v in total["value"]]),
            variance=pl.lit(50.0, dtype=pl.Float32))
        pl.concat([total, ages]).write_parquet(path)


def test_levels_combined_by_each_number_of_a_measurement(spine_root):
    root, blocks, _, _ = spine_root
    _add_voting_age(root)
    view = _view(census.pl94_2020, root, "block", evidence=[
        Reconcile("votingage", "total"), CombineLevels(by="votingage")])
    values = view.query("votingage").set_index("geocode")["value"]
    nodes = [v for name in ("A01x", "A01y", "A02x", "B01x") for v in values[blocks[name]]]
    # As above, for both ages, and each area's total too
    areas = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0],
                      [0, 0, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
    totals = np.array([10, 20, 31, 40, 72, 50, 120, 123])
    ages = np.stack([totals // 3, totals - totals // 3 + 2], axis=1).ravel()
    rows = np.vstack([np.kron(areas, np.eye(2)), np.kron(areas, [1, 1])])
    weights = np.r_[np.full(16, 1 / 50), np.full(8, 1 / 100)]
    covariance = np.linalg.inv(rows.T * weights @ rows)
    mean = covariance @ (rows.T * weights @ np.r_[ages, totals])
    draws = np.array([b.draws for b in sample_noisy_values(
        *nodes, n=50_000, rng=0, approximate=True)])
    np.testing.assert_allclose(draws.mean(1), mean, atol=0.15)
    np.testing.assert_allclose(np.cov(draws), covariance, atol=1)


def test_a_view_can_learn_a_prior_of_its_areas(spine_root):
    root, blocks, _, _ = spine_root
    _add_voting_age(root)
    evidence = [Reconcile("votingage", "total"), CombineLevels(by="votingage")]
    plain = _view(census.pl94_2020, root, "block", evidence=evidence)
    assert plain.assumptions == ()
    view = _view(census.pl94_2020, root, "block", evidence=evidence, assume=[SimilarAreas()])
    small = [v.query("total").set_index("geocode")["value"][blocks["A01x"]] for v in (plain, view)]
    before, after = (b.draws for v in small for b in sample_noisy_values(
        v, n=20_000, rng=0, approximate=True))
    assert after.std() < before.std()
    [learned] = view.assumptions
    assert learned.prior.weights.sum() == pytest.approx(1)
    again = _view(census.pl94_2020, root, "block", evidence=evidence, assume=view.assumptions)
    value = again.query("total").set_index("geocode")["value"][blocks["A01x"]]
    draws = sample_noisy_values(value, n=20_000, rng=0, approximate=True)[0].draws
    assert draws.mean() == pytest.approx(after.mean(), abs=0.5)
    assert again.assumptions[0].prior is learned.prior


def test_other_assumptions_about_areas_can_be_made(spine_root):
    root, blocks, _, _ = spine_root
    _add_voting_age(root)

    class FewPeople(Assumption):
        """The more people of one age, the less probable, by a third for each 2."""
        needs = {CombineLevels: "it is about numbers that tie levels"}

        def apply(self, areas):
            table = np.exp(-np.arange(300) / 5)
            shared = SharedSize([1], 0, (table / table.sum())[None, :, None])
            for group in areas.groups:
                for unit in group.smallest:
                    kinds = np.full(unit.group.layout.size, -1)
                    kinds[list(unit.positions)] = 0
                    unit.group.give_prior(shared, kinds)
            return self

    evidence = [Reconcile("votingage", "total"), CombineLevels(by="votingage")]
    without, few = (np.mean([b.draws for b in sample_noisy_values(
        *_view(census.pl94_2020, root, "block", evidence=evidence, assume=assume)
        .query("votingage")["value"], n=2000, rng=0, approximate=True)])
        for assume in ([], [FewPeople()]))
    assert 0 < few < without - 0.2     # not by much, as larger areas are measured well


def test_levels_are_combined_by_a_reconciled_measurement_of_everyone(spine_root):
    root, _, _, _ = spine_root
    with pytest.raises(ValueError, match="Possible are: 'total'"):
        _view(census.pl94_2020, root, "block", evidence=[
            Reconcile("total"), CombineLevels(by="votingage")])
    with pytest.raises(ValueError, match="total of each area"):
        _view(census.pl94_2020, root, "block", evidence=[
            Reconcile("votingage"), CombineLevels()])


def test_blocks_add_up_to_any_areas(spine_root):
    root, blocks, _, _ = spine_root
    view = _view(census.pl94_2020, root, "block", evidence=[Reconcile("total"), CombineLevels()])
    frame = view.query("total").set_index("geocode")
    geoid = {name: frame["geoid"][code] for name, code in blocks.items()}
    plan = pd.Series({geoid["A01y"]: "2", geoid["B01x"]: "1", geoid["A01x"]: "1",
                      geoid["A02x"]: None, "an empty block": "3"}, name="district")
    result = view.aggregate("total", plan)
    assert list(result["district"]) == ["1", "2"]
    assert [int(v) for v in result["value"]] == [60, 20]
    other = view.aggregate("total", dict.fromkeys(geoid.values(), "all"))
    assert list(other.columns)[0] == "area"
    # Sums from separate calls are about the same unknowns
    one, two, whole, left_out = [b.draws for b in sample_noisy_values(
        *result["value"], other["value"][0], frame["value"][blocks["A02x"]],
        n=500, rng=0, approximate=True)]
    np.testing.assert_allclose(one + two + left_out, whole)


def test_an_assignment_must_cover_the_view_once(spine_root):
    root, _, _, _ = spine_root
    view = _view(census.pl94_2020, root, "block")
    geoids = list(view.query("total")["geoid"])
    with pytest.raises(ValueError, match="lacks 1 of the view's areas"):
        view.aggregate("total", dict.fromkeys(geoids[1:], "a"))
    with pytest.raises(ValueError, match="more than one label"):
        view.aggregate("total", pd.Series("a", index=geoids + geoids[:1]))
    with pytest.raises(ValueError, match="already"):
        view.aggregate("total", dict.fromkeys(geoids, "a"), into="hhgq")
    groups = _view(census.pl94_2020, root, "block group")
    with pytest.raises(ValueError, match="no standard geoid"):
        groups.aggregate("total", {})


def test_aggregating_keeps_the_cells_apart(pl94_root):
    view = _view(census.pl94_2020, pl94_root, "county")
    frame = view.query("hhgq")
    result = view.aggregate("hhgq", dict.fromkeys(frame["geoid"], "all"))
    expected = {}
    for label, value in zip(frame["hhgq"], frame["value"]):
        expected[label] = expected.get(label, 0) + int(value)
    assert {k: int(v) for k, v in zip(result["hhgq"], result["value"])} == expected


def test_combining_levels_needs_all_blocks_and_the_total(spine_root):
    root, blocks, _, _ = spine_root
    path = f"{root}/US_Person_PL_PROD/Block.parquet/DPQuery/State=50/p.parquet"
    pl.read_parquet(path).filter(pl.col("geocode") != blocks["A01y"]).write_parquet(path)
    view = _view(census.pl94_2020, root, "block", evidence=[Reconcile("total"), CombineLevels()])
    with pytest.warns(UserWarning, match="left out"), pytest.raises(
            ValueError, match="cannot be combined"):
        view.query("total")


def test_a_block_group_can_be_measured_as_its_tract(spine_root):
    root, _, group, tract = spine_root
    view = _view(census.pl94_2020, root, "tract")
    view.query("total")
    assert view.stand_ins == {}
    with pytest.warns(UserWarning, match="optimized block groups"):
        frame = census.get_pl94("block group", "total", "VT", root=root)
    assert sorted(int(v) for v in frame["value"]) == [31, 40, 50]


def test_unmeasured_areas_with_siblings_are_left_out_with_a_warning(spine_root):
    root, blocks, _, _ = spine_root
    path = f"{root}/US_Person_PL_PROD/Block.parquet/DPQuery/State=50/p.parquet"
    pl.read_parquet(path).filter(pl.col("geocode") != blocks["A01y"]).write_parquet(path)
    view = _view(census.pl94_2020, root, "block")
    with pytest.warns(UserWarning, match="1 areas at 'Block'.*left out"):
        frame = view.query("total")
    assert blocks["A01y"] not in set(frame["geocode"]) and len(frame) == 3


def test_selection_errors_are_caught_before_any_io():
    with pytest.raises(ValueError, match="requires a state"):
        census.pl94_2020.view("tract")
    with pytest.raises(ValueError, match="does not take a state"):
        census.pl94_2020.view("us", state="VT")
    with pytest.raises(ValueError, match="county only applies"):
        census.dhc_2020.view("state", state="VT", county=[1])
    with pytest.raises(TypeError, match="unexpected selection"):
        census.pl94_2020.view("state", stat="VT")
    with pytest.raises(ValueError, match="unknown state"):
        census.pl94_2020.view("state", state="Atlantis")


# ── synthetic DHC fixture ────────────────────────────────────────────────────

DHC_COUNTY = "05010009"


@pytest.fixture
def dhc_root(tmp_path):
    """One county whose DHC measurements come with their constraint rows.

    The PL94 invariant is deliberately lopsided -- nobody in group quarters
    at all except 40 people in college housing, all of them hispanic -- so
    blocks of every size show up in one small fixture.
    """
    root = str(tmp_path / "dhc")

    pl94 = np.zeros((8, 2, 2, 63), dtype=np.int64)
    pl94[0, 0, 0, 0] = 200          # household, under 18, not hispanic
    pl94[0, 1, 0, 0] = 700          # household, voting age, not hispanic
    pl94[0, 1, 1, 0] = 60           # household, voting age, hispanic
    pl94[5, 1, 1, 0] = 40           # college housing, voting age, hispanic

    dpq = pl.DataFrame({
        "geocode": [DHC_COUNTY] * 3,
        "query_name": ["hispanic * sex_dpq", "age_18_64_116 * sex_dpq",
                       "sex * relgq_4_groups_dpq"],
        "relgq": ["*", "*", "relgq_4_groups"],
        "sex": ["sex", "sex", "sex"],
        "age": ["*", "age_18_64_116", "*"],
        "hispanic": ["hispanic", "*", "*"],
        "cenrace": ["*", "*", "*"],
        "query_shape": [[1, 2, 1, 2, 1], [1, 2, 3, 1, 1], [4, 2, 1, 1, 1]],
        "value": [[460, 44, 450, 62],
                  [95, 300, 210, 110, 290, 195],
                  [260, 240, 250, 230, 3, -2, 18, 25]],
        "variance": pl.Series([16.0] * 3, dtype=pl.Float32),
    })
    _write(f"{root}/US_DHCP_PROD/County.parquet/DPQuery/"
           f"State=050/County={DHC_COUNTY}/part-0.parquet", dpq)

    con = pl.DataFrame({
        "geocode": [DHC_COUNTY] * 4,
        "query_name": ["pl94_con", "hhgq_total_lb_con", "hhgq_total_ub_con",
                       "relgq0_lt15_con"],
        "sign": ["=", ">=", "<=", "="],
        "relgq": ["hhgq8lev", "gqlevels", "gqlevels", "relgq0"],
        "sex": ["*", "*", "*", "*"],
        "age": ["votingage", "*", "*", "age_lessthan15"],
        "hispanic": ["hispanic", "*", "*", "*"],
        "cenrace": ["cenrace", "*", "*", "*"],
        "query_shape": [[8, 1, 2, 2, 63], [25, 1, 1, 1, 1],
                        [25, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
        "value": [list(pl94.ravel()), [0] * 25,
                  [999999] + [0] * 15 + [99999] + [0] * 8, [0]],
        "variance": pl.Series([0.0] * 4, dtype=pl.Float32),
    })
    _write(f"{root}/US_DHCP_PROD/County.parquet/Constraint/"
           f"State=050/County={DHC_COUNTY}/part-0.parquet", con)
    return root


def test_pl94_invariant_ties_male_and_female_within_each_hispanic_level(dhc_root):
    df = _view(census.dhc_2020, dhc_root).query("sex*hispanic")
    by_ethnicity = {h: list(g["value"]) for h, g in df.groupby("hispanic")}

    male, female = by_ethnicity["not_hispanic"]
    a, b = sample_noisy_values(male, female, n=300, rng=5)
    assert np.all(a.draws + b.draws == 900)   # 200 + 700, and PL94 has no sex
    assert len(np.unique(a.draws)) > 1

    male, female = by_ethnicity["hispanic"]
    a, b = sample_noisy_values(male, female, n=300, rng=5)
    assert np.all(a.draws + b.draws == 100)   # 60 in households + 40 in college


def test_a_zero_pl94_block_empties_every_cell_it_covers(dhc_root):
    df = _view(census.dhc_2020, dhc_root).query("relgq_4_groups*sex")
    # the invariant puts nobody in institutional group quarters at all
    slab = df[df["relgq"] == "institutional_gq"]["value"]
    assert len(slab) == 2
    for value in slab:
        assert np.all(sample_noisy_values(value, n=20, rng=5)[0].draws == 0)
    # but noninstitutional GQ holds 40, so those cells stay free
    other = df[df["relgq"] == "noninstitutional_gq"]["value"]
    assert any(sample_noisy_values(v, n=50, rng=5)[0].draws.std() > 0 for v in other)


def test_blocks_of_three_or_more_add_up_to_the_pl94_total(dhc_root):
    view = _view(census.dhc_2020, dhc_root)
    df = view.query("sex*age_18_64_116")
    # six cells (2 sexes x 3 age groups) against a PL94 invariant that only
    # resolves under-18 vs voting-age: four free cells share the 800 adults
    draws = np.array([s.draws for s in sample_noisy_values(*df["value"], n=400, rng=4)])
    assert np.all(draws.std(axis=1) > 0)
    assert np.all(draws.sum(axis=0) == 1000)
    assert view.unused_evidence().empty


def test_the_pl94_total_can_be_kept_only_as_a_bound(dhc_root):
    view = _view(census.dhc_2020, dhc_root, strategy=BoundOnly())
    df = view.query("sex*age_18_64_116")
    draws = np.array([s.draws for s in sample_noisy_values(*df["value"], n=400, rng=4)])
    assert draws.max() <= 800 and np.ptp(draws.sum(axis=0)) > 0

    report = view.unused_evidence()
    weakened = report[report["kind"].str.startswith("exact total")]
    assert not weakened.empty
    assert weakened["source"].iloc[0] == "pl94_con"
    assert "bound only" in weakened["detail"].iloc[0]


def test_without_the_invariants_nothing_is_tied_together(dhc_root):
    df = _view(census.dhc_2020, dhc_root, apply_constraints=False).query("sex*hispanic")
    values = list(df[df["hispanic"] == "not_hispanic"]["value"])
    a, b = sample_noisy_values(*values, n=300, rng=5)
    assert len(np.unique(a.draws + b.draws)) > 1


def test_the_county_filter_prunes_partitions(dhc_root):
    matched = _view(census.dhc_2020, dhc_root, county=[9]).query("sex*hispanic")
    assert len(matched) == 4
    with pytest.warns(UserWarning, match="no released query"):
        missed = _view(census.dhc_2020, dhc_root, county=[7]).query("sex*hispanic")
    assert len(missed) == 0


def test_the_catalog_is_checked_against_the_file(dhc_root, tmp_path):
    """A codebook that drifts from a reissued release must not pass silently."""
    bad = pl.DataFrame({
        "geocode": [DHC_COUNTY],
        "query_name": ["hispanic * sex_dpq"],
        "relgq": ["*"], "sex": ["sex"], "age": ["*"],
        "hispanic": ["*"],                      # the file now says otherwise
        "cenrace": ["*"],
        "query_shape": [[1, 2, 1, 1, 1]],
        "value": [[900, 950]],
        "variance": pl.Series([16.0], dtype=pl.Float32),
    })
    root = str(tmp_path / "drift")
    _write(f"{root}/US_DHCP_PROD/County.parquet/DPQuery/"
           f"State=050/County={DHC_COUNTY}/part-0.parquet", bad)
    with pytest.raises(ValueError, match="which is not the catalog's"):
        _view(census.dhc_2020, root).query("sex*hispanic")


# ── graph primitives ─────────────────────────────────────────────────────────
# Not census-specific, but exercised here because the census evidence ladder
# is what builds truncated discrete Gaussians in practice.

def _draws(rng, n, low, high, **params):
    return DiscreteGaussian.sample(
        DiscreteGaussian.Params(**params), rng, size=n, low=low, high=high)


def test_truncated_discrete_gaussian_respects_bounds():
    rng = np.random.default_rng(7)
    draws = _draws(rng, 4000, loc=0, scale=5, low=-3, high=2)
    assert draws.min() >= -3
    assert draws.max() <= 2


def test_truncated_discrete_gaussian_point_mass():
    rng = np.random.default_rng(7)
    draws = _draws(rng, 100, loc=0, scale=5, low=4, high=4)
    assert np.all(draws == 4)


def test_truncated_discrete_gaussian_window_far_from_loc():
    rng = np.random.default_rng(7)
    draws = _draws(rng, 200, loc=0, scale=2, low=1000, high=1010)
    assert draws.min() >= 1000
    assert draws.max() <= 1010
    # mass should pile up at the boundary nearest loc
    assert np.median(draws) == 1000


def test_observe_posterior_centers_on_observation():
    value = NoisyInt.observe(100, DiscreteGaussian, scale=3)
    batch = sample_noisy_values(value, n=4000, rng=11)[0]
    assert int(value) == 100
    assert abs(batch.mean() - 100) < 0.5
    assert np.all(batch.draws == batch.draws.astype(int))


# ── compatibility wrappers: get_pl94 / get_dhc ──────────────────────────────
# `get_pl94`/`get_dhc` are thin wrappers over a throwaway view.  What is
# checked here is specific to the wrapper: the tidy "query" column name (the
# view itself calls it "measurement"), `table=`/`real_block_groups=`, and
# that bad input is rejected before any I/O.

def test_get_pl94_tidy_shape_and_geoids(pl94_root):
    df = census.get_pl94("county", ["total", "hhgq"], state="VT", root=pl94_root)
    assert list(df.columns) == [
        "geoid", "geocode", "aian", "query",
        "hhgq", "votingage", "hispanic", "cenrace", "value", "variance"]
    assert len(df) == 9
    assert set(df["geoid"]) == {"50001"}
    hhgq_rows = df[df["query"] == "hhgq"]
    assert list(hhgq_rows["hhgq"]) == list(census.HHGQ_LEVELS)
    assert [int(v) for v in hhgq_rows["value"]] == [4000, 3, 0, 40, 0, 200, -4, 30]


def test_get_pl94_unit_table_uses_the_unit_product(pl94_root):
    df = census.get_pl94("county", ["h1", "total"], state="VT", table="unit",
                         root=pl94_root)
    vac = df[df["h1"] == "vacant"]["value"].array[0]
    occ = df[df["h1"] == "occupied"]["value"].array[0]
    total = df[df["query"] == "total"]["value"].array[0]
    assert int(total) == 100
    batch_vac, batch_occ = sample_noisy_values(vac, occ, n=500, rng=9)
    assert np.all(batch_vac.draws + batch_occ.draws == 100)


@pytest.fixture
def block_group_root(tmp_path):
    root = str(tmp_path / "nmf")

    def block_geocode(bg, block):
        # bg digit always duplicates the block's own leading digit
        return f"0{50:02d}001000100{bg}{block}"

    geocodes = [block_geocode(1, "1001"), block_geocode(1, "1002"),
                block_geocode(2, "2001")]
    dpq = pl.DataFrame({
        "geocode": geocodes,
        "query_name": ["total_dpq"] * 3,
        "hhgq": ["*"] * 3, "votingage": ["*"] * 3,
        "hispanic": ["*"] * 3, "cenrace": ["*"] * 3,
        "query_shape": [[1, 1, 1, 1]] * 3,
        "value": [[10], [20], [5]],
        "variance": pl.Series([100.0] * 3, dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/Block.parquet/DPQuery/State=50/part-0.parquet", dpq)
    con = pl.DataFrame({
        "geocode": [geocodes[0]],
        "query_name": ["nurse_nva_0_con"],
        "sign": ["="],
        "hhgq": ["gqNursingTotal"], "votingage": ["nonvoting"],
        "hispanic": ["*"], "cenrace": ["*"],
        "query_shape": [[1, 1, 1, 1]],
        "value": [[0]],
        "variance": pl.Series([0.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/Block.parquet/Constraint/State=50/part-0.parquet", con)
    return root


def test_get_pl94_real_block_groups_sums_blocks(block_group_root):
    df = census.get_pl94("block group", "total", state="VT", root=block_group_root,
                         real_block_groups=True)
    assert set(df["geoid"]) == {"500010001001", "500010001002"}
    assert df["geocode"].isna().all()

    combined = df[df["geoid"] == "500010001001"]["value"].array[0]
    assert int(combined) == 30
    solo = df[df["geoid"] == "500010001002"]["value"].array[0]
    assert int(solo) == 5


def test_get_pl94_real_block_groups_requires_block_group_geography(pl94_root):
    with pytest.raises(ValueError, match="real_block_groups"):
        census.get_pl94("county", "total", state="VT", root=pl94_root,
                        real_block_groups=True)


def test_get_pl94_plain_block_group_geography_warns(tmp_path):
    root = str(tmp_path / "nmf")
    dpq = pl.DataFrame({
        "geocode": ["050010001001"],
        "query_name": ["total_dpq"],
        "hhgq": ["*"], "votingage": ["*"], "hispanic": ["*"], "cenrace": ["*"],
        "query_shape": [[1, 1, 1, 1]],
        "value": [[10]],
        "variance": pl.Series([100.0], dtype=pl.Float32),
    })
    _write(f"{root}/US_Person_PL_PROD/Block_Group.parquet/DPQuery/State=50/part-0.parquet", dpq)
    with pytest.warns(UserWarning, match="optimized block groups"):
        census.get_pl94("block group", "total", state="VT", root=root)


def test_get_pl94_rejects_bad_inputs(pl94_root):
    with pytest.raises(KeyError, match="unknown measurement"):
        census.get_pl94("county", "age_by_income", state="VT", root=pl94_root)
    with pytest.raises(ValueError, match="requires a state"):
        census.get_pl94("tract", "total")
    with pytest.raises(ValueError, match="unknown state"):
        census.get_pl94("county", "total", state="Narnia", root=pl94_root)
    with pytest.raises(ValueError, match="does not take a state"):
        census.get_pl94("us", "total", state="VT", root=pl94_root)


def test_get_dhc_tidy_shape_and_labels(dhc_root):
    df = census.get_dhc("county", "sex*hispanic", state="VT", root=dhc_root)
    assert list(df.columns) == [
        "geoid", "geocode", "aian", "query",
        "relgq", "sex", "age", "hispanic", "cenrace", "value", "variance"]
    # axes the query marginalizes out are labelled "total"
    assert set(df["relgq"]) == {"total"}
    assert set(df["age"]) == {"total"}


def test_get_dhc_county_filter_prunes_partitions(dhc_root):
    df = census.get_dhc("county", "sex*hispanic", state="VT", county="009",
                        root=dhc_root)
    assert set(df["geoid"]) == {"50009"}


def test_get_dhc_rejects_bad_inputs(dhc_root):
    with pytest.raises(GeographyUnavailable, match="not in this release"):
        census.get_dhc("tract", "sex*hispanic", state="VT", root=dhc_root)
    with pytest.raises(KeyError, match="unknown measurement"):
        census.get_dhc("county", "hhgq", state="VT", root=dhc_root)
    with pytest.raises(ValueError, match="requires a state"):
        census.get_dhc("county", "sex*hispanic", root=dhc_root)
    with pytest.raises(ValueError, match="does not take a state"):
        census.get_dhc("us", "sex*hispanic", state="VT", root=dhc_root)
    with pytest.raises(ValueError, match="county only applies"):
        census.get_dhc("state", "sex*hispanic", state="VT", county=9, root=dhc_root)


# ── compatibility wrappers: pl94_queries / dhc_queries ──────────────────────

def test_pl94_queries_cell_counts():
    df = census.pl94_queries()
    assert list(df.columns) == ["query", "nmf_query_name", "cells", "notes"]
    row = df[df["query"] == "hhgq"].iloc[0]
    assert row["nmf_query_name"] == "hhgq_dpq"
    assert row["cells"] == 8

    units = census.pl94_queries(table="unit")
    total_row = units[units["query"] == "total"].iloc[0]
    assert pd.isna(total_row["nmf_query_name"])


def test_dhc_queries_cell_counts_and_sex_coverage():
    df = census.dhc_queries()
    assert list(df.columns) == ["query", "nmf_query_name", "cells", "has_sex"]
    row = df[df["query"] == "sex*hispanic"].iloc[0]
    assert row["cells"] == 4
    assert bool(row["has_sex"])
    no_sex = df[df["query"] == "popSehsdTargetsRelship"].iloc[0]
    assert not bool(no_sex["has_sex"])


# ── dhc_table_variables / unsupported_dhc_table_variables ──────────────────

def test_dhc_table_variables_p12_has_43_of_49_codes():
    variables = census.dhc_table_variables("P12")
    unsupported = {"P12_008N", "P12_009N", "P12_010N",
                   "P12_032N", "P12_033N", "P12_034N"}
    assert set(variables) == {f"P12_{i:03d}N" for i in range(1, 50)} - unsupported


def test_dhc_table_variables_p12_totals_use_sex_hispanic():
    variables = census.dhc_table_variables("P12")
    assert variables["P12_001N"] == {"query": "sex*hispanic", "label": "Total"}
    assert variables["P12_002N"]["query"] == "sex*hispanic"
    assert variables["P12_002N"]["sex"] == ("male",)
    assert variables["P12_026N"]["query"] == "sex*hispanic"
    assert variables["P12_026N"]["sex"] == ("female",)


def test_dhc_table_variables_p12_only_uses_age_38_groups():
    variables = census.dhc_table_variables("P12")
    for code, spec in variables.items():
        if "age" in spec:
            assert spec["query"] == "sex*age_38_groups", code


def test_unsupported_dhc_table_variables_p12_names_the_six_dropped_codes():
    unsupported = census.unsupported_dhc_table_variables("P12")
    assert set(unsupported) == {"P12_008N", "P12_009N", "P12_010N",
                                "P12_032N", "P12_033N", "P12_034N"}
    variables = census.dhc_table_variables("P12")
    assert not set(unsupported) & set(variables)


def test_dhc_table_variables_p12_age_buckets_partition_zero_to_115_minus_20_21_22to24():
    variables = census.dhc_table_variables("P12")
    label_to_ages = {}
    for lo, hi in census.AGE_38_RANGES:
        label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        label_to_ages[label] = list(range(lo, hi + 1))

    for sex, first_code in (("male", 2), ("female", 26)):
        covered = []
        for i in range(23):
            code = f"P12_{first_code + 1 + i:03d}N"
            if code not in variables:
                continue
            for level in variables[code]["age"]:
                covered.extend(label_to_ages[level])
        expected = sorted(set(range(116)) - set(range(20, 25)))
        assert sorted(covered) == expected


def test_unknown_table_raises():
    with pytest.raises(ValueError, match="only supports table"):
        census.dhc_table_variables("P1")
    with pytest.raises(ValueError, match="only supports table"):
        census.unsupported_dhc_table_variables("P1")


# ── integration against the real NMF download ────────────────────────────────

requires_pl94 = pytest.mark.skipif(
    not os.path.isdir(census.DEFAULT_PL94_ROOT),
    reason="census NMF download not present")


def _dhc_partition(*parts):
    return os.path.join(census.DEFAULT_DHC_ROOT, "US_DHCP_PROD", *parts)


requires_dhc_us = pytest.mark.skipif(
    not os.path.isdir(_dhc_partition("US.parquet", "DPQuery")),
    reason='DHC national partition not present; run fetch_dhc("us")')

requires_dhc_vt = pytest.mark.skipif(
    not os.path.isdir(_dhc_partition("County.parquet", "DPQuery", "State=050")),
    reason='DHC Vermont counties not present; run fetch_dhc("county", state="VT")')

PUBLISHED_RACE_ALONE = {
    "white": 204277273, "black": 41104200, "aian": 3727135,
    "asian": 19886049, "nhopi": 689966, "sor": 27915715,
}


@requires_pl94
def test_real_cenrace_ordering_matches_published_counts():
    df = census.pl94_2020.view("us").query("cenrace")
    by_race = {race: int(v) for race, v in zip(df["cenrace"], df["value"])}
    sd = float(np.sqrt(df["variance"].iloc[0]))
    for race, published in PUBLISHED_RACE_ALONE.items():
        assert abs(by_race[race] - published) < 5 * sd, race


@requires_pl94
def test_real_national_person_total_comes_from_the_invariant():
    # there is no total_dpq nationally; the exact total is a constraint row,
    # and the framework serves the measurement from evidence alone
    df = census.pl94_2020.view("us").query("total")
    total = df["value"].array[0]
    assert int(total) == 331449281
    assert np.all(sample_noisy_values(total, n=50, rng=1)[0].draws == 331449281)


@requires_pl94
def test_real_unit_conditioning_reproduces_the_invariant():
    df = census.pl94_2020_units.view("us").queries(["h1", "total"])
    vac, occ = (df[df["h1"] == side]["value"].array[0]
                for side in ("vacant", "occupied"))
    total = df[df["measurement"] == "total"]["value"].array[0]
    assert int(total) == 140498736
    a, b = sample_noisy_values(vac, occ, n=200, rng=4)
    assert np.all(a.draws + b.draws == 140498736)


@requires_pl94
def test_real_vermont_county_geoids():
    df = census.pl94_2020.view("county", state="Vermont").query("total")
    geoids = sorted(set(df["geoid"]))
    assert geoids[0] == "50001" and len(geoids) == 14


@requires_pl94
def test_real_tract_geoids_resolve_via_the_block_crosswalk():
    df = census.pl94_2020.view("tract", state="VT").query("total")
    assert df["geoid"].notna().all()
    assert all(g.startswith("50") and len(g) == 11 for g in df["geoid"])


@requires_pl94
def test_real_get_pl94_matches_the_national_invariant():
    df = census.get_pl94("us", "total")
    total = df["value"].array[0]
    assert int(total) == 331449281


PUBLISHED_SEX = {"male": 162_685_811, "female": 168_763_470}


def _total_and_sd(frame):
    return (sum(int(v) for v in frame["value"]),
            math.sqrt(float(frame["variance"].sum())))


@requires_dhc_us
def test_real_dhc_sex_matches_published_national_counts():
    df = census.dhc_2020.view("us").query("sex*hispanic")
    for sex, published in PUBLISHED_SEX.items():
        total, sd = _total_and_sd(df[df["sex"] == sex])
        assert abs(total - published) < 5 * sd, sex


@requires_dhc_us
def test_real_get_dhc_matches_published_sex_counts():
    df = census.get_dhc("us", "sex*hispanic")
    assert "query" in df.columns
    for sex, published in PUBLISHED_SEX.items():
        total, sd = _total_and_sd(df[df["sex"] == sex])
        assert abs(total - published) < 5 * sd, sex


@requires_dhc_vt
def test_real_dhc_one_view_answers_two_queries_consistently():
    view = census.dhc_2020.view("county", state="VT", county=[1])
    first = view.query("sex*hispanic")
    second = view.query("sex*hispanic")
    assert all(a._root is b._root
               for a, b in zip(first["value"], second["value"]))

    # the invariant makes male + female exact within each hispanic level
    for _, group in first.groupby("hispanic"):
        a, b = sample_noisy_values(*list(group["value"]), n=100, rng=8)
        assert len(np.unique(a.draws + b.draws)) == 1


@requires_dhc_vt
def test_real_dhc_relgq_age_rules_empty_impossible_cells():
    view = census.dhc_2020.view("county", state="VT", county=[1])
    df = view.query("relgq*sex*age_40_groups*hispanic*cenrace")
    # relgq0 (householder living alone) cannot be under 15
    young = df[(df["relgq"] == "householder_alone") &
               (df["age"].isin([str(a) for a in range(15)]))]
    assert len(young) > 0
    assert all(int(v) == 0 for v in young["value"])
