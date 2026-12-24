import numpy as np
import pytest

import noisyvalue as nv
import noisyvalue.release
from conftest import random_nodes
from noisyvalue import (
    DiscreteGaussian, DiscreteLaplace, NoisyFloat, NoisyInt, assume_alike, assume_between,
    assume_equal, assume_flat, assume_prior, assume_sum, sample_noisy_values)
from noisyvalue.factors import Flat, Prior


def _counts(*obs, scale=3, low=0):
    values = [NoisyInt.observe(o, DiscreteGaussian, scale=scale) for o in obs]
    for value in values:
        assume_between(value, low)
    return values


def _mean(value, **options):
    return sample_noisy_values(value, n=50_000, rng=0, **options)[0].draws.mean()


def _refused(*values):
    with pytest.raises(ValueError, match="limits but no prior") as error:
        sample_noisy_values(*values)
    return str(error.value)


@pytest.mark.parametrize("combine", [
    lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a > b,
    lambda a, b: nv.noisy_max(a, b), lambda a, b: a * 2 / (b + 1),
    lambda a, b: NoisyInt.binomial(a, 0.5, obs=1) + b,
    lambda a, b: NoisyFloat.gaussian(a * 1.0, 1, obs=0.0) + b])
def test_combining_limited_values_takes_a_prior(combine):
    a, b = _counts(2, 4)
    text = _refused(combine(a, b))
    assert "measured as 2 and limited to [0, inf], and one measured as 4" in text
    with pytest.raises(ValueError, match="no prior"):
        nv.explain(combine(a, b))
    assume_flat(a, b)
    sample_noisy_values(combine(a, b), n=10, rng=0)


def test_values_side_by_side_or_from_one_unknown_need_none():
    a, b = _counts(2, 4)
    sample_noisy_values(a, b, 2 * a + a, a > 3, n=10, rng=0)


def test_limits_that_make_no_difference_need_none():
    a, b = _counts(100, 15)
    sample_noisy_values(a + b, n=10, rng=0)
    _refused(sum(_counts(100, 14, 14)))
    _refused(sum(_counts(2, 4, low=2)))


def test_tied_values_need_one_only_if_more_than_one_can_vary():
    a, b, total = _counts(2, 4, 9)
    assume_sum(total, [a, b])
    _refused(a)
    assume_flat(a)      # leaves b and total
    _refused(a)
    assume_flat(b)
    sample_noisy_values(a, b, total, n=10, rng=0)

    a, b = _counts(2, 4)
    assume_equal(a, b)
    sample_noisy_values(a + b, n=10, rng=0)
    a, b = _counts(2, 4)
    assume_sum(6, [a, b])
    sample_noisy_values(a - b, n=10, rng=0)


def test_a_flat_prior_changes_no_distribution():
    a, b = _counts(2, 4)
    apart = _mean(a) + _mean(b)
    assume_flat(a + b)
    assert _mean(a + b) == pytest.approx(apart, abs=0.05)


def test_flat_is_the_same_as_none_to_other_priors():
    k = np.arange(10)
    values = _counts(2, 4)
    assume_flat(*values)
    assume_prior(values[0], (k, np.ones(10)))       # not a second prior
    assume_flat(*values)                            # nor does this undo it
    nodes = [node for value in values for node in random_nodes(value)]
    assert [type(node.group.priors[node.name]) for node in nodes] == [Prior, Flat]
    values = _counts(*[1] * 30)
    _refused(sum(values))
    assume_alike(values)
    assert _mean(sum(values)) < 60


def test_flat_priors_are_kept_by_copies_and_files(tmp_path):
    a, b = _counts(2, 4)
    assume_flat(a, b)
    nv.save(tmp_path / "x.json", (a, b))
    for x, y in (nv.copy(a, b), nv.load(tmp_path / "x.json")):
        sample_noisy_values(x + y, n=10, rng=0)


def test_registry_posteriors_of_joint_totals_ask_too():
    registry = nv.release.SharedLatentRegistry()
    for key, obs in (("a", 2), ("b", 4), ("total", 9)):
        registry.observe(key, obs, mechanism="gaussian", scale=3, low=0)
    registry.assume_sums({"total": ["a", "b"]})
    with pytest.raises(ValueError, match="no prior"):
        registry.posterior("total")


def test_laplace_limits_and_withheld_values_count():
    a, b = (NoisyInt.observe(4, DiscreteLaplace, scale=2) for _ in range(2))
    assume_between(a, 0)
    sample_noisy_values(a + b, n=10, rng=0)
    assume_between(b, 0)
    _refused(a + b)
