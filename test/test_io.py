import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

import conftest as noise
import noisyvalue as nv
from noisyvalue.contingency import NoisyContingencyTable
from noisyvalue.core import NoisyBool, NoisyFloat, NoisyInt
from noisyvalue.graph import NoiseNode, operate
from noisyvalue.operations import OPERATIONS
from noisyvalue.laws import DiscreteGaussian, Law, Params
from noisyvalue.sample import noisy_value_sampler, sample_noisy_values
from noisyvalue.io import LawSerializer, load, save
from noisyvalue.pandas import NoisyBoolArray, NoisyFloatArray, NoisyIntArray


def _roundtrip(tmp_path, container):
    p = tmp_path / "data.json"
    save(p, container)
    return load(p)


# ── single NoisyFloat ──────────────────────────────────────────────────────────

def test_single_noisy_float_obs_survives_roundtrip(tmp_path):
    v = NoisyFloat.draw(10.0, noise.gaussian(0, 1), rng=0)
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyFloat)
    assert rt._obs == pytest.approx(v._obs)


def test_single_noisy_float_posterior_survives_roundtrip(tmp_path):
    v = NoisyFloat.draw(10.0, noise.gaussian(0, 1), rng=0)
    rt = _roundtrip(tmp_path, v)
    orig_ci = sample_noisy_values(v, rng=0)[0].credible_interval()
    rt_ci = sample_noisy_values(rt, rng=0)[0].credible_interval()
    assert orig_ci == pytest.approx(rt_ci, abs=0.2)


# ── single NoisyInt / NoisyBool ───────────────────────────────────────────────

def test_single_noisy_int_obs_survives_roundtrip(tmp_path):
    v = NoisyInt.lift(7)
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyInt)
    assert int(rt) == 7


def test_single_noisy_bool_obs_survives_roundtrip(tmp_path):
    v = NoisyBool.lift(True)
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyBool)
    assert bool(rt) is True


@pytest.mark.parametrize("compare", [lambda v: v == 1, lambda v: v != 1])
def test_equality_event_survives_roundtrip(tmp_path, compare):
    v = compare(NoisyInt.binomial(2, 0.5, obs=1))
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyBool)
    assert bool(rt) is bool(v)
    assert sample_noisy_values(rt, n=20_000, rng=0)[0].draws.mean() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("compare", [lambda p, q: p == q, lambda p, q: p != q])
def test_bool_agreement_event_survives_roundtrip(tmp_path, compare):
    x = NoisyFloat.gaussian(0, 1, obs=1.0)
    y = NoisyFloat.gaussian(0, 1, obs=1.0)
    v = compare(x > 0, x + y > 0)
    rt = _roundtrip(tmp_path, v)
    assert bool(rt) is bool(v)
    draws, rt_draws = (sample_noisy_values(e, n=20_000, rng=0)[0].draws for e in (v, rt))
    assert rt_draws.mean() == pytest.approx(draws.mean(), abs=0.02)


# ── binomial noise source ─────────────────────────────────────────────────────

def test_binomial_noise_source_survives_roundtrip(tmp_path):
    v = NoisyInt.binomial(100, 0.3, obs=100)
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyInt)
    orig_ci = sample_noisy_values(v, rng=0)[0].credible_interval()
    rt_ci = sample_noisy_values(rt, rng=0)[0].credible_interval()
    assert orig_ci == pytest.approx(rt_ci, abs=2.0)


# ── discrete gaussian noise source ────────────────────────────────────────────

def test_discrete_gaussian_noise_source_survives_roundtrip(tmp_path):
    v = NoisyInt.discrete_gaussian(10, rng=42)
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyInt)
    assert int(rt) == int(v)
    orig_ci = sample_noisy_values(v, rng=0)[0].credible_interval()
    rt_ci = sample_noisy_values(rt, rng=0)[0].credible_interval()
    assert orig_ci == pytest.approx(rt_ci, abs=2.0)


# ── shared latent variable: joint structure survives ─────────────────────────

def test_shared_latent_dependency_survives_roundtrip(tmp_path):
    a = NoisyFloat.draw(5.0, noise.gaussian(0, 1), rng=1)
    b = a * 2.0
    rt_a, rt_b = _roundtrip(tmp_path, (a, b))
    draws_a, draws_b = sample_noisy_values(rt_a, rt_b, n=500, rng=2)
    assert np.allclose(draws_b.draws, 2.0 * draws_a.draws)


# ── no name collision after loading ───────────────────────────────────────────

def test_loaded_values_can_be_jointly_sampled_with_new_values(tmp_path):
    v = NoisyFloat.draw(3.0, noise.gaussian(0, 0.5), rng=0)
    rt = _roundtrip(tmp_path, v)
    fresh = NoisyFloat.draw(7.0, noise.gaussian(0, 0.5), rng=1)
    # This would raise if names collided.
    batch_rt, batch_fresh = sample_noisy_values(rt, fresh, n=200, rng=3)
    assert batch_rt.draws.shape == (200,)
    assert batch_fresh.draws.shape == (200,)


# ── ndarray container ─────────────────────────────────────────────────────────

def test_1d_array_shape_and_obs_survive_roundtrip(tmp_path):
    arr = np.array([NoisyFloat.draw(float(i), noise.gaussian(0, 1), rng=i) for i in range(4)])
    rt = _roundtrip(tmp_path, arr)
    assert rt.shape == (4,)
    assert all(isinstance(rt[i], NoisyFloat) for i in range(4))
    assert [rt[i]._obs for i in range(4)] == pytest.approx([v._obs for v in arr])


def test_2d_array_shape_survives_roundtrip(tmp_path):
    arr = np.empty((2, 3), dtype=object)
    for idx in np.ndindex(2, 3):
        arr[idx] = NoisyFloat.draw(float(sum(idx)), noise.gaussian(0, 1), rng=sum(idx))
    rt = _roundtrip(tmp_path, arr)
    assert rt.shape == (2, 3)
    for idx in np.ndindex(2, 3):
        assert isinstance(rt[idx], NoisyFloat)
        assert rt[idx]._obs == pytest.approx(arr[idx]._obs)


# ── list / tuple container ────────────────────────────────────────────────────

def test_list_of_mixed_items_survives_roundtrip(tmp_path):
    v = NoisyFloat.draw(1.0, noise.gaussian(0, 1), rng=0)
    arr = np.array([NoisyInt.lift(i) for i in range(3)])
    rt = _roundtrip(tmp_path, (v, arr))
    assert isinstance(rt, tuple)
    assert len(rt) == 2
    rt_v, rt_arr = rt
    assert isinstance(rt_v, NoisyFloat)
    assert rt_v._obs == pytest.approx(v._obs)
    assert rt_arr.shape == (3,)
    assert [int(rt_arr[i]) for i in range(3)] == [0, 1, 2]


def test_tuple_container_roundtrips_as_tuple(tmp_path):
    a = NoisyFloat.draw(2.0, noise.gaussian(0, 1), rng=0)
    b = NoisyFloat.draw(4.0, noise.gaussian(0, 1), rng=1)
    rt = _roundtrip(tmp_path, (a, b))
    assert isinstance(rt, tuple)
    assert len(rt) == 2


# ── file format spot-check ────────────────────────────────────────────────────

def test_saved_file_is_valid_json_with_expected_keys(tmp_path):
    v = NoisyFloat.draw(1.0, noise.gaussian(0, 1), rng=0)
    p = tmp_path / "data.json"
    save(p, v)
    doc = json.loads(p.read_text())
    assert doc["version"] == 13
    assert "nodes" in doc
    assert "container" in doc
    assert doc["container"]["tag"] == "noisy_float"
    noise_nodes = [d for d in doc["nodes"].values() if d["tag"] == "noise"]
    assert len(noise_nodes) == 1
    assert noise_nodes[0]["law"] == "gaussian"
    assert list(noise_nodes[0]["params"]) == ["loc", "scale"]


def _assumed_values():
    a, b, total = (NoisyInt.observe(o, DiscreteGaussian, scale=s)
                   for o, s in ((3, 50), (4, 50), (7, 1)))
    nv.assume_prior(a, (np.arange(1, 7), np.full(6, 1 / 6)))
    nv.assume_between(b, 2, 5)
    nv.assume_sum(total, [a, b])
    return a, b, total


def test_groups_are_saved_as_members_and_tagged_factors(tmp_path):
    p = tmp_path / "data.json"
    save(p, _assumed_values())
    (group,) = json.loads(p.read_text())["groups"]
    assert set(group) == {"members", "factors"}
    assert len(group["members"]) == 3
    assert sorted(f["tag"] for f in group["factors"]) == ["linear", "prior", "range"]


def test_a_prior_shared_by_many_values_is_saved_once(tmp_path):
    rng = np.random.default_rng(0)
    values = [NoisyInt.observe(int(o), DiscreteGaussian, scale=30)
              for o in rng.integers(0, 500, size=50)]
    nv.assume_alike(values)
    p = tmp_path / "data.json"
    save(p, np.array(values, dtype=object))
    doc = json.loads(p.read_text())
    assert len(doc["tables"]) == 1
    loaded = load(p)
    priors = {id(f.weights_table)
              for v in loaded for n in v._root.closure() if isinstance(n, NoiseNode)
              for f in n.group.factors}
    assert len(priors) == 1
    before, after = (sample_noisy_values(*vs[:5], n=4000, rng=0) for vs in (values, loaded))
    for b, a in zip(before, after):
        assert a.draws.mean() == pytest.approx(b.draws.mean(), abs=3)


def test_load_rejects_an_unknown_factor(tmp_path):
    p = tmp_path / "data.json"
    save(p, _assumed_values())
    doc = json.loads(p.read_text())
    doc["groups"][0]["factors"][0]["tag"] = "mystery"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="mystery"):
        load(p)


def test_truncated_noise_with_a_noisy_parent_survives_roundtrip(tmp_path):
    parent = NoisyFloat.gaussian(0, 1, obs=0.0)
    child = NoisyFloat.gaussian(parent, 1, low=0, obs=1.0)
    orig = [s.draws for s in sample_noisy_values(parent, child, n=500, rng=0)]
    loaded = [s.draws for s in sample_noisy_values(*_roundtrip(tmp_path, (parent, child)),
                                                   n=500, rng=0)]
    np.testing.assert_array_equal(orig, loaded)
    assert loaded[1].min() >= 0


# ── files of earlier versions ─────────────────────────────────────────────────

@pytest.mark.parametrize("version", [9, 10, 12])
def test_files_from_before_version_13_still_load(version):
    # Written by the library as it was then, except that version 9 and 10
    # files were made from version 12 ones; see `saved_files/README.md`
    data = pathlib.Path(__file__).parent / "saved_files"
    a, b, total, x, child, guarded, flag, root = load(data / f"version_{version}.json")
    draws = [s.draws for s in sample_noisy_values(
        a, b, total, x, child, guarded, flag, root, n=4000, rng=0)]
    a, b, total, x, child, guarded, flag, root = draws
    assert (a + b == total).all()
    assert a.min() >= 0 and total.mean() == pytest.approx(36, abs=3)
    assert x.min() >= 0
    np.testing.assert_allclose(guarded, np.where(x > 1, 2 * x + 0.5, -1))
    np.testing.assert_array_equal(flag, (x <= 1) | ~(a == b))
    np.testing.assert_allclose(root, np.sqrt(np.abs(child)) * np.exp(-x) / 3)
    assert np.corrcoef(x, child)[0, 1] > 0.3


def test_files_with_latents_are_refused(tmp_path):
    p = tmp_path / "v.json"
    definition = {"tag": "Rational", "p": 1, "q": 1}
    latent = {"theta": {"tag": "latent", "deps": []}}
    pinned = {"d": {"tag": "derived", "deps": [], "definition": definition,
                    "constraints": [definition]}}
    for nodes in (latent, pinned):
        p.write_text(json.dumps({"version": 11, "nodes": nodes, "container": {}}))
        with pytest.raises(ValueError, match="latent variables"):
            load(p)


@pytest.mark.parametrize("change, match", [
    (("tag", "mystery"), "Unknown kind of node.*mystery"),
    (("name", "mystery"), "Unknown operation.*mystery"),
])
def test_load_rejects_unknown_nodes_and_operations(tmp_path, change, match):
    p = tmp_path / "v.json"
    save(p, NoisyFloat.gaussian(0, 1, obs=2.0).exp())
    doc = json.loads(p.read_text())
    (node,) = [d for d in doc["nodes"].values() if d["tag"] == "operation"]
    node.update([change])
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=match):
        load(p)


@pytest.mark.parametrize("name", sorted(OPERATIONS))
def test_every_operation_survives_a_roundtrip(tmp_path, name):
    # `noisy_max` and `noisy_min` could not be saved once
    x, y = NoisyFloat.gaussian(2, 1, obs=2.0), NoisyFloat.gaussian(3, 1, obs=3.0)
    truth = (x > 2)._root, (y > 3)._root
    args = {"where": (truth[0], x._root, y._root), "and": truth, "or": truth, "not": truth[:1],
            **dict.fromkeys(("absolute", "exp", "log", "sqrt", "floor"), (x._root,))
            }.get(name, (x._root, y._root))
    value = NoisyFloat(0.0, operate(name, *args))
    before, after = (sample_noisy_values(v, n=200, rng=0)[0].draws
                     for v in (value, _roundtrip(tmp_path, value)))
    np.testing.assert_array_equal(before, after)


def test_infinite_and_nan_constants_are_saved_as_strict_json(tmp_path):
    x = NoisyFloat.gaussian(0, 1, obs=2.0)
    value = x.guarded(x > 0) + NoisyFloat.lift(0.0)
    p = tmp_path / "v.json"
    save(p, value)
    json.loads(p.read_text(), parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))
    draws = sample_noisy_values(load(p), n=100, rng=0)[0].draws
    assert 0 < np.isnan(draws).sum() < 100


def test_load_rejects_unknown_version(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"version": 99, "nodes": {}, "container": {}}))
    with pytest.raises(ValueError, match="version"):
        load(p)


# ── DataFrame container: plain + noisy columns ────────────────────────────────

def test_table_roundtrips_plain_and_noisy_columns(tmp_path):
    floats = [NoisyFloat.draw(float(i), noise.gaussian(0, 1), rng=i) for i in range(3)]
    df = pd.DataFrame({
        "label": ["a", "b", "c"],
        "value": pd.Series(NoisyFloatArray._from_sequence(floats)),
    })
    rt = _roundtrip(tmp_path, df)

    assert isinstance(rt, pd.DataFrame)
    assert rt["label"].tolist() == ["a", "b", "c"]
    assert rt["value"].dtype.name == "noisyfloat"
    assert [rt["value"].array[i]._obs for i in range(3)] == pytest.approx(
        [v._obs for v in floats]
    )


def test_table_missing_values_survive_roundtrip(tmp_path):
    a = NoisyFloat.draw(5.0, noise.gaussian(0, 1), rng=1)
    df = pd.DataFrame({"value": pd.Series(NoisyFloatArray._from_sequence([a, None]))})
    rt = _roundtrip(tmp_path, df)
    assert rt["value"].isna().tolist() == [False, True]
    assert rt["value"].iloc[1] is pd.NA
    assert rt["value"].array[0]._obs == pytest.approx(a._obs)


def test_table_with_int_and_bool_columns_and_plain_columns(tmp_path):
    n = NoisyInt.binomial(100, 0.3, obs=40)
    flag = NoisyBool.lift(True)
    df = pd.DataFrame({
        "n": pd.Series(NoisyIntArray._from_sequence([n, None])),
        "flag": pd.Series(NoisyBoolArray._from_sequence([flag, None])),
        "plain_int": [1, 2],
        "plain_float": [1.5, float("nan")],
    })
    rt = _roundtrip(tmp_path, df)

    assert rt["n"].dtype.name == "noisyint"
    assert rt["flag"].dtype.name == "noisybool"
    assert rt["n"].isna().tolist() == [False, True]
    assert rt["flag"].isna().tolist() == [False, True]
    assert rt["n"].array[0]._obs == n._obs
    assert bool(rt["flag"].array[0]._obs) is True
    assert rt["plain_int"].tolist() == [1, 2]
    assert rt["plain_float"].iloc[0] == pytest.approx(1.5)
    assert np.isnan(rt["plain_float"].iloc[1])


def test_table_column_shares_latent_with_top_level_value(tmp_path):
    a = NoisyFloat.draw(5.0, noise.gaussian(0, 1), rng=1)
    b = a * 2.0  # shares a's latent/noise node
    df = pd.DataFrame({"value": pd.Series(NoisyFloatArray._from_sequence([b]))})

    rt_a, rt_df = _roundtrip(tmp_path, (a, df))
    rt_b = rt_df["value"].array[0]

    draws_b, draws_a = sample_noisy_values(rt_b, rt_a, n=500, rng=2)
    assert np.allclose(draws_b.draws, 2.0 * draws_a.draws)


def test_table_nested_in_tuple_alongside_other_containers(tmp_path):
    v = NoisyFloat.draw(1.0, noise.gaussian(0, 1), rng=0)
    df = pd.DataFrame({"value": pd.Series(NoisyFloatArray._from_sequence([NoisyFloat.lift(9.0)]))})
    rt = _roundtrip(tmp_path, (v, df))
    assert isinstance(rt, tuple)
    rt_v, rt_df = rt
    assert isinstance(rt_v, NoisyFloat)
    assert isinstance(rt_df, pd.DataFrame)
    assert rt_df["value"].array[0]._obs == pytest.approx(9.0)


# ── NoisyContingencyTable container ───────────────────────────────────────────

def test_contingency_table_shape_and_obs_survive_roundtrip(tmp_path):
    tbl = NoisyContingencyTable([[10, 20], [30, 40]])
    rt = _roundtrip(tmp_path, tbl)
    assert isinstance(rt, NoisyContingencyTable)
    assert rt.tbl.shape == (2, 2)
    assert [[float(v) for v in row] for row in rt.tbl] == [[10.0, 20.0], [30.0, 40.0]]


def test_contingency_table_stratified_posterior_survives_roundtrip(tmp_path):
    tbl = NoisyContingencyTable.stratified([[10, 20], [30, 40]])
    rt = _roundtrip(tmp_path, tbl)
    orig_ci = sample_noisy_values(tbl.chi_squared(), rng=0)[0].credible_interval()
    rt_ci = sample_noisy_values(rt.chi_squared(), rng=0)[0].credible_interval()
    assert orig_ci == pytest.approx(rt_ci, abs=2.0)


def test_contingency_table_nested_in_tuple_alongside_other_containers(tmp_path):
    v = NoisyFloat.draw(1.0, noise.gaussian(0, 1), rng=0)
    tbl = NoisyContingencyTable([[1, 2], [3, 4]])
    rt = _roundtrip(tmp_path, (v, tbl))
    assert isinstance(rt, tuple)
    rt_v, rt_tbl = rt
    assert isinstance(rt_v, NoisyFloat)
    assert isinstance(rt_tbl, NoisyContingencyTable)
    assert float(rt_tbl.tbl[0, 0]) == pytest.approx(1.0)


def test_contingency_table_kind_spot_check(tmp_path):
    tbl = NoisyContingencyTable([[1, 2], [3, 4]])
    p = tmp_path / "table.json"
    save(p, tbl)
    doc = json.loads(p.read_text())
    assert doc["container"]["tag"] == "contingency_table"
    assert doc["container"]["array"]["tag"] == "array"


def test_table_kind_spot_check(tmp_path):
    df = pd.DataFrame({
        "label": ["x"],
        "value": pd.Series(NoisyFloatArray._from_sequence([NoisyFloat.lift(1.0)])),
    })
    p = tmp_path / "table.json"
    save(p, df)
    doc = json.loads(p.read_text())
    assert doc["container"]["tag"] == "dataframe"
    assert doc["container"]["columns"]["label"]["tag"] == "plain_series"
    assert doc["container"]["columns"]["value"]["tag"] == "float_series"


# ── censored (suppressed) cells ───────────────────────────────────────────────

def test_censored_cell_survives_roundtrip(tmp_path):
    from noisyvalue.dataset import DiscreteLaplaceFamily

    family = DiscreteLaplaceFamily()
    v = family.suppressed(450, family.variance_from_scale(30.0))
    rt = _roundtrip(tmp_path, v)
    assert isinstance(rt, NoisyInt)
    assert int(rt) == int(v)
    orig_ci = sample_noisy_values(v, rng=0)[0].credible_interval()
    rt_ci = sample_noisy_values(rt, rng=0)[0].credible_interval()
    assert orig_ci == pytest.approx(rt_ci, abs=2.0)


# ── laws defined outside the library ──────────────────────────────────────────

@dataclass(frozen=True, eq=False)
class Rate(Params):
    rate: Any


class Exponential(Law):
    Params = Rate

    @classmethod
    def _sample(cls, params, low, high, rng):
        return np.asarray(rng.exponential(1.0 / np.asarray(params.rate, dtype=float)))


class UnsavableExponential(Exponential):
    pass


class ExponentialSerializer(LawSerializer):
    tag = "test_exponential"
    law = Exponential


def test_custom_law_with_a_serializer_survives_roundtrip(tmp_path):
    rate = NoisyFloat.gaussian(5, 0.1, obs=5.0)
    v = NoisyFloat(0.2, NoiseNode(Exponential, rate=rate._root))
    rt_v, rt_rate = _roundtrip(tmp_path, (v, rate))
    node, = [x for x in rt_v._root.closure()
             if isinstance(x, NoiseNode) and x.law is Exponential]
    # the parameter still refers to the loaded rate, not a copy of it
    assert node.params.rate is rt_rate._root
    orig, loaded = (sample_noisy_values(x, n=200, rng=0)[0].draws for x in (v, rt_v))
    assert np.array_equal(orig, loaded)


def test_law_without_its_own_serializer_cannot_be_saved(tmp_path):
    # a registered parent law must not stand in for the subclass
    v = NoisyFloat(0.2, NoiseNode(UnsavableExponential, rate=5))
    with pytest.raises(TypeError, match="UnsavableExponential"):
        save(tmp_path / "data.json", v)


def test_load_rejects_unknown_law(tmp_path):
    p = tmp_path / "data.json"
    save(p, NoisyFloat.gaussian(0, 1, obs=0.0))
    p.write_text(p.read_text().replace('"law": "gaussian"', '"law": "mystery"'))
    with pytest.raises(ValueError, match="Unknown law.*mystery"):
        load(p)
