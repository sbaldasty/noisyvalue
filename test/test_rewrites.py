import numpy as np
from conftest import random_nodes

from noisyvalue.core import NoisyFloat
from noisyvalue.core import NoisyInt
from noisyvalue.laws import Gaussian
from noisyvalue.rewrites import merge_gaussians
from noisyvalue.sample import sample_noisy_values


def merged(*values):
    """The values as a plan would compute them."""
    roots = merge_gaussians([v._root for v in values])
    return tuple(type(v)(v._obs, root) for v, root in zip(values, roots))


def _draw(true_val, scale=1):
    return NoisyFloat.draw(true_val, Gaussian, scale=scale)


def _noise_node_count(value):
    return len(random_nodes(value))


def test_merging_combines_two_normals_into_one_node():
    x = _draw(1.0)
    y = _draw(2.0)
    (z_cons,) = merged(x + y)
    assert _noise_node_count(z_cons) == 1


def test_merging_combines_three_normals_into_one_node():
    (z_cons,) = merged(_draw(1.0) + _draw(2.0) + _draw(3.0))
    assert _noise_node_count(z_cons) == 1


def test_merging_shared_noise_not_combined():
    # eps_x appears in both x and z=x+y, so it must remain in both outputs.
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    x_cons, z_cons = merged(x, z)
    assert _noise_node_count(x_cons) == 1
    assert _noise_node_count(z_cons) == 2


def test_merging_non_normal_noise_not_combined():
    # The binomial source has no combination rule, so nothing is merged.
    x = _draw(1.0)
    count = NoisyInt.binomial(10, 0.3, obs=3)
    z = x + count
    (z_cons,) = merged(z)
    assert _noise_node_count(z_cons) == _noise_node_count(z)


def test_merging_single_value_nothing_to_combine():
    x = _draw(1.0)
    (x_cons,) = merged(x)
    assert _noise_node_count(x_cons) == 1


def test_merging_samples_have_correct_mean():
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    (z_cons,) = merged(z)
    samples = sample_noisy_values(z_cons, n=5000, rng=42)[0]
    assert abs(samples.mean() - float(z)) < 0.1


def test_merging_samples_match_original_std():
    x = _draw(1.0)
    y = _draw(2.0)
    z = x + y
    (z_cons,) = merged(z)
    orig_std = np.std(sample_noisy_values(z, n=5000, rng=42)[0].draws)
    cons_std = np.std(sample_noisy_values(z_cons, n=5000, rng=42)[0].draws)
    assert abs(orig_std - cons_std) < 0.05


def test_merging_combined_sigma_scales_with_coefficients():
    # 2*x + 3*y: combined sigma = sqrt(4*s^2 + 9*s^2) = sqrt(13)*s
    x = _draw(0.0, scale=1.0)
    y = _draw(0.0, scale=1.0)
    z = 2.0 * x + 3.0 * y
    (z_cons,) = merged(z)
    assert _noise_node_count(z_cons) == 1
    expected_std = float(np.sqrt(13))
    actual_std = np.std(sample_noisy_values(z_cons, n=10000, rng=42)[0].draws)
    assert abs(actual_std - expected_std) < 0.1


def test_merging_does_not_combine_bounded_gaussian_nodes():
    # Merging two truncated normals into one Gaussian would silently
    # discard both bounds and give the wrong posterior, so the rule must
    # leave them alone.
    x = NoisyFloat.gaussian(1.0, 1.0, low=0.0, high=5.0)
    y = NoisyFloat.gaussian(2.0, 1.0, low=0.0, high=5.0)
    z = x + y
    (z_cons,) = merged(z)
    assert _noise_node_count(z_cons) == 2


def test_merging_leaves_alone_what_a_draw_depends_on():
    x, y = _draw(1.0), _draw(2.0)
    child = NoisyFloat.gaussian(x + y, 1, obs=3.0)
    (out,) = merged(child)
    assert out._root is child._root


def test_merging_leaves_assumed_values_alone():
    import noisyvalue as nv
    x, y = _draw(1.0), _draw(2.0)
    nv.assume_between(x, 0)
    (out,) = merged(x + y)
    assert _noise_node_count(out) == 2


def test_a_merged_plan_leaves_the_values_as_they_were():
    import noisyvalue as nv
    x, y = _draw(1.0), _draw(2.0)
    z = x + y
    before = sample_noisy_values(z, n=20_000, rng=0)[0].draws
    # x still is what z is made of
    nv.assume_between(x, 5)
    after = sample_noisy_values(z, n=20_000, rng=0)[0].draws
    assert after.mean() > before.mean() + 2
