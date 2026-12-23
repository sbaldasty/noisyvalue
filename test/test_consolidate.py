import numpy as np
from conftest import random_nodes

from noisyvalue.consolidate import consolidate
from noisyvalue.core import NoisyFloat
from noisyvalue.core import NoisyInt
from noisyvalue.laws import Gaussian
from noisyvalue.sample import sample_noisy_values


# --- consolidate() -----------------------------------------------------------


def _draw(true_val, scale=1):
    return NoisyFloat.draw(true_val, Gaussian, scale=scale)


def _noise_node_count(value):
    return len(random_nodes(value))


def test_consolidate_combines_two_normals_into_one_node():
    x = _draw(1.0)
    y = _draw(2.0)
    (z_cons,) = consolidate(x + y)
    assert _noise_node_count(z_cons) == 1


def test_consolidate_combines_three_normals_into_one_node():
    (z_cons,) = consolidate(_draw(1.0) + _draw(2.0) + _draw(3.0))
    assert _noise_node_count(z_cons) == 1


def test_consolidate_preserves_observation():
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    (z_cons,) = consolidate(z)
    assert float(z_cons) == float(z)


def test_consolidate_returns_same_type():
    x = _draw(1.0)
    y = _draw(2.0)
    (z_cons,) = consolidate(x + y)
    assert type(z_cons) is NoisyFloat


def test_consolidate_shared_noise_not_combined():
    # eps_x appears in both x and z=x+y, so it must remain in both outputs.
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    x_cons, z_cons = consolidate(x, z)
    assert _noise_node_count(x_cons) == 1
    assert _noise_node_count(z_cons) == 2


def test_consolidate_non_normal_noise_not_combined():
    # The binomial source has no combination rule, so nothing is merged.
    x = _draw(1.0)
    count = NoisyInt.binomial(10, 0.3, obs=3)
    z = x + count
    (z_cons,) = consolidate(z)
    assert _noise_node_count(z_cons) == _noise_node_count(z)


def test_consolidate_single_value_nothing_to_combine():
    x = _draw(1.0)
    (x_cons,) = consolidate(x)
    assert _noise_node_count(x_cons) == 1


def test_consolidate_samples_have_correct_mean():
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    (z_cons,) = consolidate(z)
    samples = sample_noisy_values(z_cons, n=5000, rng=42)[0]
    assert abs(samples.mean() - float(z)) < 0.1


def test_consolidate_samples_match_original_std():
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    (z_cons,) = consolidate(z)
    orig_std = np.std(sample_noisy_values(z, n=5000, rng=42)[0].draws)
    cons_std = np.std(sample_noisy_values(z_cons, n=5000, rng=42)[0].draws)
    assert abs(orig_std - cons_std) < 0.05


def test_consolidate_combined_sigma_scales_with_coefficients():
    # 2*x + 3*y: combined sigma = sqrt(4*s^2 + 9*s^2) = sqrt(13)*s
    x = _draw(0.0, scale=1.0)
    y = _draw(0.0, scale=1.0)
    z = 2.0 * x + 3.0 * y
    (z_cons,) = consolidate(z)
    assert _noise_node_count(z_cons) == 1
    expected_std = float(np.sqrt(13))
    actual_std = np.std(sample_noisy_values(z_cons, n=10000, rng=42)[0].draws)
    assert abs(actual_std - expected_std) < 0.1


def test_consolidate_does_not_combine_bounded_gaussian_nodes():
    # Merging two truncated normals into one Gaussian would silently
    # discard both bounds and give the wrong posterior, so the rule must
    # leave them alone.
    x = NoisyFloat.gaussian(1.0, 1.0, low=0.0, high=5.0)
    y = NoisyFloat.gaussian(2.0, 1.0, low=0.0, high=5.0)
    z = x + y
    (z_cons,) = consolidate(z)
    assert _noise_node_count(z_cons) == 2


def test_consolidate_leaves_alone_what_a_draw_depends_on():
    x, y = _draw(1.0), _draw(2.0)
    child = NoisyFloat.gaussian(x + y, 1, obs=3.0)
    (out,) = consolidate(child)
    assert out._root is child._root


def test_consolidate_leaves_assumed_values_alone():
    import noisyvalue as nv
    x, y = _draw(1.0), _draw(2.0)
    nv.assume_between(x, 0)
    (out,) = consolidate(x + y)
    assert _noise_node_count(out) == 2
