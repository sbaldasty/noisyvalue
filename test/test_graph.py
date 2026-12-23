import numpy as np
import pytest

import conftest as noise
from noisyvalue.expressions import describe, linear_form
from noisyvalue.graph import (
    Constant, Draw, Node, Operation, Unknown, operate, same_function, walk)
from noisyvalue.laws import Gaussian


def test_node_constructors_reject_unknown_kwargs():
    with pytest.raises(TypeError):
        Node(name="z")


def test_a_draw_depends_on_the_nodes_among_its_parameters():
    mean = noise.gaussian(0, 1)
    z = Draw(Gaussian, loc=mean, scale=1)
    assert z.deps == (mean,)
    assert z.params.loc is mean
    assert z.params.scale == 1


def test_a_constant_parameter_is_no_dependency():
    mean = noise.gaussian(0, 1)
    z = Draw(Gaussian, loc=mean, scale=Constant(np.float64(2.5)))
    assert z.deps == (mean,)
    assert z.params.scale == 2.5
    assert type(z.params.scale) is float


@pytest.mark.parametrize("bad", ["3", None, 1j, noise.value_of(Constant(1.0))])
def test_parameters_must_be_numbers_or_nodes(bad):
    # A noisy value among them would lose its uncertainty if converted
    with pytest.raises(TypeError, match="real number"):
        Draw(Gaussian, loc=bad, scale=noise.gaussian(5, 1))


def test_a_draw_needs_something_to_depend_on():
    with pytest.raises(ValueError, match="node"):
        Draw(Gaussian, loc=0, scale=Constant(1))


def test_a_draw_refuses_parameters_of_another_law():
    with pytest.raises(TypeError, match="trials"):
        Draw(Gaussian, trials=10, prob=0.5)


def test_unknowns_get_fresh_names():
    assert noise.gaussian(0, 1).name != noise.gaussian(0, 1).name


def test_operations_on_constants_are_computed_right_away():
    node = operate("add", 2, Constant(3))
    assert isinstance(node, Constant)
    assert type(node.value) is int and node.value == 5
    assert operate("divide", 1, 4).value == 0.25
    assert operate("less", 1, 4).value is True


def test_unknown_operations_are_refused():
    with pytest.raises(ValueError, match="mystery"):
        Operation("mystery", [Constant(1)])


def test_walk_gives_each_node_once_after_those_it_depends_on():
    x, y = noise.gaussian(0, 1), noise.gaussian(0, 1)
    total = operate("add", x, y)
    child = Draw(Gaussian, loc=total, scale=1)
    root = operate("multiply", child, total)
    assert walk(root, total, x) == (x, y, total, child, root)


def test_same_function_compares_structure_and_sources():
    x, y = noise.gaussian(0, 1), noise.gaussian(0, 1)
    build = lambda a, b: operate("add", operate("multiply", a, 2), b)
    assert same_function(build(x, y), build(x, y))
    assert not same_function(build(x, y), build(y, x))
    assert not same_function(build(x, y), operate("add", x, y))
    assert same_function(3, 3.0) and not same_function(3, x)


def test_linear_form_collects_slopes_exactly():
    x, y = noise.gaussian(0, 1), noise.gaussian(0, 1)
    third = operate("divide", operate("subtract", x, y), 3)
    root = operate("add", operate("multiply", 3, third), y, 5)      # x + 5
    assert linear_form(root) == (5, {x.name: 1, y.name: 0})


@pytest.mark.parametrize("name, args", [
    ("multiply", "xx"), ("exp", "x"), ("divide", "1x"), ("divide", "x0"), ("maximum", "x1")])
def test_nonlinear_functions_have_no_linear_form(name, args):
    x = noise.gaussian(0, 1)
    assert linear_form(operate(name, *(x if a == "x" else int(a) for a in args))) is None


def test_describe_writes_short_text():
    x = Unknown("x")
    y = operate("multiply", operate("subtract", 72, x), 2)
    assert describe(y) == "(72 - x) * 2"
    assert describe(operate("maximum", y, 0)) == "maximum(((72 - x) * 2), 0)"
    assert describe(operate("add", *[x] * 50)) == "x + x + x + x + x + x + ..."
    for _ in range(5000):
        y = operate("add", y, 1)
    assert describe(y) == "((... + 1) + 1) + 1) + 1".replace("((...", "(((...")
