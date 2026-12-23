from noisyvalue.core import NoisyFloat, NoisyValue
from noisyvalue.graph import Draw, Unknown
from noisyvalue.groups import random_source
from noisyvalue.laws import Binomial, DiscreteGaussian, Gaussian


def value_of(node, obs=0.0):
    """A `NoisyFloat` backed by `node`."""
    return NoisyFloat(obs, node)


def _param(value):
    return value._root if isinstance(value, NoisyValue) else value


def gaussian(loc, scale):
    return random_source(Gaussian, dict(loc=_param(loc), scale=_param(scale)))


def binomial(n, p):
    return random_source(Binomial, dict(trials=_param(n), prob=_param(p)))


def discrete_gaussian(scale):
    return random_source(DiscreteGaussian, dict(loc=0, scale=_param(scale)))


def random_nodes(value):
    """The unknowns and draws under a value."""
    return [n for n in value._root.closure() if isinstance(n, (Unknown, Draw))]
