import numpy as np
import pytest
import conftest as noise

from conftest import value_of
from noisyvalue.core import NoisyInt
from noisyvalue.sample import noisy_value_sampler
from noisyvalue.sample import sample_noisy_values
from noisyvalue.graph import Constant
from noisyvalue.graph import NoiseNode
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.laws import Gaussian


def test_joint_sampling_preserves_shared_dependency():
    theta = 1.0 - value_of(noise.gaussian(0, 1))
    noisy_a = theta
    noisy_b = 2.0 * theta

    batch_a, batch_b = sample_noisy_values(noisy_a, noisy_b, n=2000, rng=123)
    draws_a = batch_a.draws
    draws_b = batch_b.draws

    assert draws_a.shape == (2000,)
    assert draws_b.shape == (2000,)
    assert np.allclose(draws_b, 2.0 * draws_a)


def test_integer_noisy_values_sample_as_integers():
    count = NoisyInt.lift(3)
    draws = sample_noisy_values(count, n=5, rng=123)[0].draws

    assert isinstance(draws, np.ndarray)
    assert draws.dtype == int
    assert np.all(draws == 3)


def test_prepared_sampler_preserves_shared_dependency():
    theta = 1.0 - value_of(noise.gaussian(0, 1))
    noisy_a = theta
    noisy_b = 2.0 * theta

    prepared = noisy_value_sampler(noisy_a, noisy_b)
    batch_a, batch_b = prepared.sample(n=2000, rng=123)
    draws_a = batch_a.draws
    draws_b = batch_b.draws

    assert draws_a.shape == (2000,)
    assert draws_b.shape == (2000,)
    assert np.allclose(draws_b, 2.0 * draws_a)


def test_prepared_sampler_matches_direct_sampling_for_same_seed():
    theta = 1.0 - value_of(noise.gaussian(0, 1))
    noisy_a = theta
    noisy_b = theta + 3.0

    direct_a, direct_b = sample_noisy_values(noisy_a, noisy_b, n=250, rng=777)
    prepared = noisy_value_sampler(noisy_a, noisy_b)
    prepared_a, prepared_b = prepared.sample(n=250, rng=777)

    assert np.allclose(prepared_a.draws, direct_a.draws)
    assert np.allclose(prepared_b.draws, direct_b.draws)


def test_sampler_repeats_a_constant():
    value = value_of(Constant(3.5))
    draws = sample_noisy_values(value, n=6, rng=123)[0].draws

    assert draws.shape == (6,)
    assert np.all(draws == 3.5)


def test_sampler_resolves_multilayer_law_dependencies():
    z1 = noise.gaussian(0, 1)
    z2 = NoiseNode(Gaussian, loc=z1, scale=1)
    value = value_of(z2)
    draws = sample_noisy_values(value, n=4000, rng=123)[0].draws

    assert draws.shape == (4000,)
    assert np.all(np.isfinite(draws))
    assert np.var(draws) == pytest.approx(2.0, rel=0.25)


def test_sampler_uses_root_output_definition():
    z = value_of(noise.gaussian(0, 1))
    base, shifted = sample_noisy_values(z, z + 9.0, n=8, rng=123)

    assert shifted.draws.shape == (8,)
    assert np.allclose(shifted.draws, base.draws + 9.0)


def test_draws_follow_the_arithmetic_and_keep_their_type():
    x, y = (NoisyInt.observe(o, DiscreteGaussian, scale=3) for o in (5, 9))
    values = [x, y, 2 * x - y + 1, x / 4, x - x, NoisyInt.lift(7)]
    a, b, c, d, e, f = (s.draws for s in sample_noisy_values(*values, n=500, rng=0))
    np.testing.assert_array_equal(c, 2 * a - b + 1)
    np.testing.assert_allclose(d, a / 4)
    assert np.all(e == 0) and np.all(f == 7)
    assert [v.dtype.kind for v in (a, d, e, f)] == ["i", "f", "i", "i"]

    product = sample_noisy_values(x, x * y, y, n=500, rng=0)
    np.testing.assert_array_equal(product[1].draws, product[0].draws * product[2].draws)


def test_sources_drawn_alone_and_in_groups_share_one_interface():
    import noisyvalue as nv
    from noisyvalue.groups import SolvedAlone, SolvedGroup, solve_sources

    plain = NoisyInt.observe(5, DiscreteGaussian, scale=2)
    ranged = NoisyInt.observe(5, DiscreteGaussian, scale=2)
    nv.assume_between(ranged, 4, 6)
    a, b, total = (NoisyInt.observe(o, DiscreteGaussian, scale=2) for o in (3, 4, 7))
    nv.assume_sum(total, [a, b])
    nodes = [_noise_of(v) for v in (plain, ranged, a, b, total)]
    sources = solve_sources(nodes)
    assert [type(s) for s in sources] == [SolvedGroup, SolvedAlone, SolvedAlone]
    rng = np.random.default_rng(0)
    for source in sources:
        draws = source.draw(rng, 100)
        values = source.transform(rng.random((source.dims, 100)))
        assert draws.keys() == values.keys()
    alone = sources[2].transform(np.array([[0.0, 0.5, 1.0]]))[_noise_of(ranged).name]
    # noise of 5 - true, for a true value in [4, 6]
    assert list(alone) == [-1, 0, 1]


def _noise_of(value):
    from noisyvalue.graph import NoiseNode
    (node,) = [n for n in value._root.closure() if isinstance(n, NoiseNode)]
    return node


def test_very_long_chains_of_operations_are_sampled_and_saved(tmp_path):
    import noisyvalue as nv

    x = NoisyInt.observe(5, DiscreteGaussian, scale=2)
    total = x
    for _ in range(20_000):
        total = total + 1
    path = tmp_path / "chain.json"
    nv.save(path, (nv.copy(total), total, x))
    for values in ((total, x), nv.load(path)[1:]):
        a, b = sample_noisy_values(*values, n=50, rng=0)
        np.testing.assert_array_equal(a.draws, b.draws + 20_000)
    nv.assume_between(total, 20_006)
    assert sample_noisy_values(x, n=500, rng=0)[0].draws.min() == 6


_SEEDED = """
from noisyvalue import *
import noisyvalue as nv
parts = [NoisyFloat.gaussian(i, 1 + i, obs=0.0) for i in range(6)]
shared = parts[0] * parts[1]
child = NoisyFloat.gaussian(parts[2], abs(parts[3]) + 1, obs=0.0)
values = sum(parts), shared, child, noisy_max(parts), parts[4] + parts[5]
print([float(s.draws.sum()) for s in nv.sample_noisy_values(*values, n=50, rng=1)])
"""


def test_a_seed_gives_the_same_draws_in_every_process():
    import os
    import subprocess
    import sys

    # Something else allocated first moves every object to another address
    outputs = {
        subprocess.run(
            [sys.executable, "-c", f"junk = [object() for _ in range({n})]\n" + _SEEDED],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True, text=True, check=True).stdout
        for n in (0, 1001, 50_003)}
    assert len(outputs) == 1
