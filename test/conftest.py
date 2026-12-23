from noisyvalue.core import NoisyFloat, NoisyValue
from noisyvalue.graph import NoiseNode
from noisyvalue.laws import Binomial, DiscreteGaussian, Gaussian


def value_of(node, obs=0.0):
    """A `NoisyFloat` backed by `node`."""
    return NoisyFloat(obs, node)


def _param(value):
    return value._root if isinstance(value, NoisyValue) else value


def gaussian(loc, scale):
    return NoiseNode(Gaussian, loc=_param(loc), scale=_param(scale))


def binomial(n, p):
    return NoiseNode(Binomial, trials=_param(n), prob=_param(p))


def discrete_gaussian(scale):
    return NoiseNode(DiscreteGaussian, loc=0, scale=_param(scale))
