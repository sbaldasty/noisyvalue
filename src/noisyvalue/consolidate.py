"""Merging sums of independent Gaussian unknowns into fewer."""

import math
from collections import Counter

from . import util
from .core import NoisyValue
from .expressions import linear_args
from .graph import Draw, Operation, Unknown, operate, walk
from .groups import random_source
from .laws import Gaussian


def consolidate(*values):
    """Return copies of values backed by a simplified noise graph.

    Independent Gaussian unknowns that only ever appear together, in one
    linear combination, are merged into a single one. The returned values
    have the same observations and the same joint distribution, but one that
    changed no longer shares the merged unknowns with the original.
    """
    values = util.as_nonempty_tuple(values, NoisyValue)
    roots = [v._root for v in values]
    nodes = walk(*roots)

    uses = Counter(id(dep) for node in nodes for dep in node.deps)
    uses.update(map(id, roots))
    named = Counter(node.name for node in nodes if isinstance(node, Unknown))
    # What the draws depend on stays as it is, since they do
    fixed = {id(node) for node in walk(
        *(dep for node in nodes if isinstance(node, Draw) for dep in node.deps))}

    def gaussian(node):
        """The factor of an unknown that can be merged, or None."""
        if (isinstance(node, Unknown) and uses[id(node)] == 1 and named[node.name] == 1
                and id(node) not in fixed and not node.group.ranges):
            factor = node.group.only_law
            if factor is not None and factor.law is Gaussian:
                return factor
        return None

    # Linear operations that are only part of one larger linear operation
    inner = {
        id(arg) for node in nodes for arg, _ in linear_args(node) or ()
        if uses[id(arg)] == 1 and linear_args(arg) is not None}

    rewritten = {}
    for node in nodes:
        new = node
        if isinstance(node, Operation) and id(node) not in fixed:
            terms = []
            if id(node) not in inner and linear_args(node) is not None:
                terms = _terms(node, inner)
            gaussians = [(float(c), gaussian(term)) for c, term in terms if c != 0]
            gaussians = [(c, factor) for c, factor in gaussians if factor is not None]
            if len(gaussians) > 1:
                merged = random_source(Gaussian, dict(
                    loc=sum(c * factor.center for c, factor in gaussians),
                    scale=math.sqrt(sum(
                        (c * factor.params.scale) ** 2 for c, factor in gaussians))))
                taken = {id(term) for c, term in terms if c != 0 and gaussian(term) is not None}
                new = operate("add", merged, *(
                    rewritten[id(term)] if c == 1
                    else operate("multiply", c, rewritten[id(term)])
                    for c, term in terms if id(term) not in taken))
            else:
                args = [rewritten[id(arg)] for arg in node.args]
                if any(a is not b for a, b in zip(args, node.args)):
                    new = operate(node.name, *args)
        rewritten[id(node)] = new
    return tuple(type(v)(v._obs, rewritten[id(v._root)]) for v in values)


def _terms(root, inner):
    """`root` as pairs of a coefficient and a node, looking into the linear
    operations whose ids are in `inner`."""
    terms = []
    stack = [(1, root)]
    while stack:
        weight, node = stack.pop()
        if node is root or id(node) in inner:
            stack.extend((weight * c, arg) for arg, c in reversed(linear_args(node)))
        else:
            terms.append((weight, node))
    return terms
