"""Priors of areas, learned from the areas themselves."""
import numpy as np
import pytest

from noisyvalue.blocks import Block, Layout
from noisyvalue.groups import observed
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.learning import AreaPrior, Learner, learn_area_prior
from noisyvalue.nested import Nested, Unit
from noisyvalue.solvers import NestedPropagationSolver, PropagationSolver, solve

# Three cells and their total
TABLE = Layout(4, DiscreteGaussian, [0, 1, 2, 3], [8, 8, 8, 7], [[1, 1, 1, -1]])
AVERAGE = np.array([12, 4, 0.2])


def _areas(groups=10, each=12, seed=0, links=(0, 1, 2)):
    """Small areas in `groups` larger ones, within one.  Returns them and the truth."""
    rng = np.random.default_rng(seed)
    parents = np.r_[-1, np.zeros(groups, int), np.repeat(np.arange(groups) + 1, each)]
    sizes = rng.choice([0.25, 1, 2], p=[0.3, 0.4, 0.3], size=groups * each)
    truth = np.zeros((len(parents), 3))
    truth[groups + 1:] = rng.poisson(AVERAGE * sizes[:, None])
    for child in range(len(parents) - 1, 0, -1):
        truth[parents[child]] += truth[child]
    x = np.column_stack([truth, truth.sum(1)])
    obs = np.rint(x + TABLE.scales * rng.standard_normal(x.shape)).astype(int)
    units = [Unit(Block(TABLE, o, np.zeros(1)), links, (0,) * len(links)) for o in obs]
    return Nested(units, parents), x


def _small(group):
    inner = set(group.tree.inner)
    return [i for i in range(len(group.units)) if i not in inner]


def _totals(group, units):
    names = [group.units[i].group.node(3).name for i in units]
    mean, covariance = solve(group, names, approximate=True)._joint()
    return mean, np.sqrt(np.diag(covariance))


def test_learning_makes_small_areas_more_precise_and_stays_honest():
    group, truth = _areas()
    small = _small(group)
    flat, flat_sd = _totals(_areas()[0], small)
    prior = learn_area_prior([group])
    mean, sd = _totals(group, small)
    error = mean - truth[small, 3]
    # Knowing the sizes and averages, but only an area's own measurements, one is off by 4.8
    assert np.sqrt(np.mean(error ** 2)) < 5 < np.sqrt(np.mean((flat - truth[small, 3]) ** 2))
    assert np.all(sd < flat_sd)
    assert 0.8 < np.sqrt(np.mean((error / sd) ** 2)) < 1.2
    # Three sizes were common, and the largest eight times the smallest
    assert prior.weights[[3, 4, 5, 6]].sum() > 0.8
    # Counts of which 8 are expected are about 8
    row = prior.counts[prior.rates == 8][0]
    middles = (prior.edges[:-1] + prior.edges[1:] - 1) / 2
    assert row @ middles == pytest.approx(8, rel=0.25)


def test_what_was_learned_is_what_solving_again_gives():
    group, _ = _areas()
    prior = learn_area_prior([group])
    before = _totals(group, _small(group))
    group.fit = None
    after = _totals(group, _small(group))
    np.testing.assert_allclose(after[0] / before[1], before[0] / before[1], atol=0.1)
    np.testing.assert_allclose(after[1], before[1], rtol=0.05)
    # And with it given, only what is expected of each count has to be found
    other, _ = _areas()
    weights = prior.weights.copy()
    assert learn_area_prior([other], prior) is prior
    np.testing.assert_array_equal(prior.weights, weights)
    found = _totals(other, _small(other))
    np.testing.assert_allclose(found[0] / before[1], before[0] / before[1], atol=0.15)


def test_learning_from_several_groups_at_once():
    groups = [_areas(6, seed=seed)[0] for seed in (1, 2)]
    learn_area_prior(groups)
    one, two = (g.units[-1].group.prior_of_all for g in groups)
    assert one is two


def test_priors_through_the_total_only():
    group, truth = _areas(links=(3,))
    learn_area_prior([group])
    small = _small(group)
    mean, sd = _totals(group, small)
    assert 0.8 < np.sqrt(np.mean(((mean - truth[small, 3]) / sd) ** 2)) < 1.2
    assert (group.units[-1].group.kinds >= 0).tolist() == [False, False, False, True]


def test_priors_of_sums_of_finer_cells():
    # Two links, 4 and 5, are each the sum of two cells that have no prior
    layout = Layout(6, DiscreteGaussian, range(6), [5, 5, 5, 5, 4, 4],
                    [[1, 1, 0, 0, -1, 0], [0, 0, 1, 1, 0, -1]])
    rng = np.random.default_rng(0)
    parents = [-1, 0, 0, 0, 0, 0, 0]
    prior = AreaPrior.guess(200)
    units = []
    for i in range(7):
        x = rng.poisson([8, 2, 3, 1]) * (6 if i == 0 else 1)
        x = np.r_[x, x[0] + x[1], x[2] + x[3]]
        obs = np.rint(x + layout.scales * rng.standard_normal(6)).astype(int)
        given = dict(prior=prior.shared_size(), kinds=[-1] * 4 + [19, 17]) if i else {}
        units.append(Unit(Block(layout, obs, np.zeros(2), **given), (4, 5), (0, 0)))
    group = Nested(units, parents)
    names = [unit.group.node(i).name for unit in group.units for i in range(6)]
    found = NestedPropagationSolver.solve(group, names)
    mean, covariance = found._joint()
    other = PropagationSolver.solve(group.expanded(), names)
    draws = other.draw(np.random.default_rng(0), 100_000)
    x = np.array([draws[name] for name in names])
    np.testing.assert_allclose((mean - x.mean(1)) / x.std(1), 0, atol=0.06)
    np.testing.assert_allclose(np.sqrt(np.diag(covariance)) / x.std(1), 1, atol=0.06)
    x = np.array(list(found.draw(np.random.default_rng(0), 100).values())).reshape(7, 6, -1)
    np.testing.assert_allclose(x[:, 0] + x[:, 1], x[:, 4], atol=1e-5)
    np.testing.assert_allclose(x[1:, 4].sum(0), x[0, 4], atol=1e-5)


def test_tables_and_kinds():
    prior = AreaPrior.guess(100)
    np.testing.assert_allclose(prior.counts.sum(1), 1)
    shared = prior.shared_size()
    kinds = prior.kinds(np.array([4.0, 5.0, 1e-9, 1e9]))
    np.testing.assert_allclose(shared.tables[kinds].sum(1), 1)
    # A count of which 4 are expected at size 1, at sizes 1 and 2
    for size, rate in (5, 4), (6, 8):
        assert shared.tables[kinds[0], 0, size] == prior.counts[prior.rates == rate][0, 0]
    assert kinds[1] == kinds[0] and prior.kinds(np.array([6.0])) == kinds[0] + 1
    assert prior.kinds(np.array([6.0]), kinds[:1]) == kinds[0]      # stays, as it is close


def test_an_update_without_data_keeps_the_guess():
    prior = AreaPrior.guess(100)
    before = prior.counts.copy()
    Learner(prior).update()
    np.testing.assert_allclose(prior.counts, before)


def test_refusals():
    group, _ = _areas(2, 3)
    group.units[-1].group.node(0)
    with pytest.raises(ValueError, match="not in use"):
        learn_area_prior([group])
    with pytest.raises(ValueError, match="no areas"):
        learn_area_prior([])
    single = [Unit(observed((5, DiscreteGaussian, dict(loc=0, scale=3))).group, (0,), (0,))
              for _ in range(3)]
    with pytest.raises(NotImplementedError, match="at least two measurements"):
        learn_area_prior([Nested(single, [-1, 0, 0])])


def test_a_prior_is_not_used_for_larger_counts_than_it_covers():
    group, _ = _areas()
    with pytest.raises(ValueError, match="counts below 30"):
        learn_area_prior([group], AreaPrior([1 / 11] * 11, [0, 1, 30], np.full((12, 2), 0.5)))
    assert not group.dependent
