import numpy as np
import pytest
import conftest as noise
import sympy as sp

from conftest import rooted_float
from conftest import from_node
from noisyvalue.core import NoisyInt
from noisyvalue.sample import noisy_value_sampler
from noisyvalue.sample import sample_noisy_values
from noisyvalue.graph import DerivedNode
from noisyvalue.graph import NoiseNode
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.laws import Gaussian


def test_joint_sampling_preserves_shared_dependency():
    eps_node = noise.gaussian(0, 1)
    theta = 1.0 - eps_node.expr

    noisy_a = rooted_float(obs=0.0, expr=theta, deps=(eps_node,))
    noisy_b = rooted_float(obs=0.0, expr=2.0 * theta, deps=(eps_node,))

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
    eps_node = noise.gaussian(0, 1)
    theta = 1.0 - eps_node.expr

    noisy_a = rooted_float(obs=0.0, expr=theta, deps=(eps_node,))
    noisy_b = rooted_float(obs=0.0, expr=2.0 * theta, deps=(eps_node,))

    prepared = noisy_value_sampler(noisy_a, noisy_b)
    batch_a, batch_b = prepared.sample(n=2000, rng=123)
    draws_a = batch_a.draws
    draws_b = batch_b.draws

    assert draws_a.shape == (2000,)
    assert draws_b.shape == (2000,)
    assert np.allclose(draws_b, 2.0 * draws_a)


def test_prepared_sampler_matches_direct_sampling_for_same_seed():
    eps_node = noise.gaussian(0, 1)
    theta = 1.0 - eps_node.expr

    noisy_a = rooted_float(obs=0.0, expr=theta, deps=(eps_node,))
    noisy_b = rooted_float(obs=0.0, expr=theta + 3.0, deps=(eps_node,))

    direct_a, direct_b = sample_noisy_values(noisy_a, noisy_b, n=250, rng=777)
    prepared = noisy_value_sampler(noisy_a, noisy_b)
    prepared_a, prepared_b = prepared.sample(n=250, rng=777)

    assert np.allclose(prepared_a.draws, direct_a.draws)
    assert np.allclose(prepared_b.draws, direct_b.draws)


def test_sampler_repeats_a_constant():
    value = from_node(obs=3.5, root=DerivedNode(3.5))
    draws = sample_noisy_values(value, n=6, rng=123)[0].draws

    assert draws.shape == (6,)
    assert np.all(draws == 3.5)


def test_sampler_resolves_multilayer_law_dependencies():
    z1 = noise.gaussian(0, 1)
    z2 = NoiseNode(Gaussian, loc=z1, scale=1)
    root = DerivedNode(
        expr=z2.expr,
        deps=(z2,),
    )

    value = from_node(obs=0.0, root=root, expr=z2.expr)
    draws = sample_noisy_values(value, n=4000, rng=123)[0].draws

    assert draws.shape == (4000,)
    assert np.all(np.isfinite(draws))
    assert np.var(draws) == pytest.approx(2.0, rel=0.25)


def test_sampler_uses_root_output_definition():
    z = noise.gaussian(0, 1)
    root = DerivedNode(z.expr, deps=(z,))

    value = from_node(obs=4.0, root=root, expr=z.expr + 9.0)
    assert value._root.expr == z.expr + 9.0
    base, shifted = sample_noisy_values(from_node(obs=4.0, root=root), value, n=8, rng=123)

    assert shifted.draws.shape == (8,)
    assert np.allclose(shifted.draws, base.draws + 9.0)


def test_linear_values_are_sampled_without_compiling(monkeypatch):
    # Compiling takes about a millisecond per value, and used to take much
    # longer for each value the more of them were sampled together
    import sympy
    from noisyvalue import DiscreteGaussian

    def refuse(*args, **kwargs):
        raise AssertionError("lambdify was called")

    x, y = (NoisyInt.observe(o, DiscreteGaussian, scale=3) for o in (5, 9))
    values = [x, y, 2 * x - y + 1, x / 4, x - x, NoisyInt.lift(7)]
    with monkeypatch.context() as patch:
        patch.setattr(sympy, "lambdify", refuse)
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
    alone = sources[2].transform(np.array([[0.0, 0.5, 1.0]]))[_noise_of(ranged).expr]
    # noise of 5 - true, for a true value in [4, 6]
    assert list(alone) == [-1, 0, 1]


def _noise_of(value):
    from noisyvalue.graph import NoiseNode
    (node,) = [n for n in value._root.closure() if isinstance(n, NoiseNode)]
    return node
