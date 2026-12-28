import pytest

from noisyvalue.dataset import Assumption, AtLeastZero, CombineLevels, Reconcile
from noisyvalue.dataset import SimilarAreas
from noisyvalue.dataset.components import compose


def test_what_is_assumed_by_default():
    evidence, assumed = compose()
    assert evidence == () and [type(a) for a in assumed] == [AtLeastZero]
    assert compose([Reconcile()])[1] == ()
    assert compose(assume=[])[1] == ()


def test_the_order_does_not_matter():
    parts = [CombineLevels(), Reconcile("total")]
    assert compose(parts, [SimilarAreas()])[0] == tuple(parts)


@pytest.mark.parametrize("evidence, assume, message", [
    ([CombineLevels()], None, r"CombineLevels\(\) needs Reconcile\(\)"),
    ([Reconcile()], [SimilarAreas()], r"SimilarAreas\(\) needs CombineLevels\(\)"),
    ([Reconcile()], [AtLeastZero()], "cannot go with Reconcile"),
    ([Reconcile(), Reconcile("total")], None, "twice"),
])
def test_components_that_do_not_go_together(evidence, assume, message):
    with pytest.raises(ValueError, match=message):
        compose(evidence, assume)


@pytest.mark.parametrize("evidence, assume, message", [
    ([AtLeastZero()], None, "belongs in `assume`"),
    ((), [Reconcile()], "belongs in `evidence`"),
    ([Reconcile], None, r"write Reconcile\(\)"),
    (Reconcile("a"), None, r"is a list, such as \[Reconcile\('a'\)\]"),
    ("all", None, "is a list"),
    (["all"], None, "no component"),
])
def test_what_is_no_list_of_components(evidence, assume, message):
    with pytest.raises(TypeError, match=message):
        compose(evidence, assume)


def test_what_components_are_given():
    with pytest.raises(TypeError, match="names of measurements"):
        Reconcile(["a", "b"])
    with pytest.raises(TypeError, match="AreaPrior"):
        SimilarAreas("learned")
    assert repr(CombineLevels(by="race")) == "CombineLevels(by='race')"


def test_an_assumption_is_never_skipped_silently():
    class Mine(Assumption):
        def apply(self, areas):
            return self

    with pytest.raises(ValueError, match=r"needs CombineLevels\(\)"):
        compose([Reconcile()], [Mine()])
    compose([Reconcile(), CombineLevels()], [Mine()])
