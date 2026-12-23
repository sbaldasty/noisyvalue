"""Merging sums of Gaussian noise into fewer random sources."""

import math
from collections import Counter

from . import util
from .core import NoisyValue
from .expressions import linear_args
from .graph import NoiseNode, Operation, operate, walk
from .laws import Gaussian


def consolidate(*values):
    """Return copies of values backed by a simplified noise graph.

    Independent Gaussian sources that only ever appear together, in one
    linear combination, are merged into a single one. The returned values
    have the same observations and the same joint distribution, but one that
    changed no longer shares the merged sources with the original.
    """
    values = util.as_nonempty_tuple(values, NoisyValue)
    roots = [v._root for v in values]
    nodes = walk(*roots)

    uses = Counter(id(dep) for node in nodes for dep in node.deps)
    uses.update(map(id, roots))
    noise = [node for node in nodes if isinstance(node, NoiseNode)]
    named = Counter(node.name for node in noise)
    # What parameters refer to stays as it is, since noise nodes do
    fixed = {id(node) for node in walk(*(dep for node in noise for dep in node.deps))}

    def mergeable(node):
        return (isinstance(node, NoiseNode) and node.law is Gaussian and not node.deps
                and node.group is None and uses[id(node)] == 1 and named[node.name] == 1
                and id(node) not in fixed)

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
            gaussians = [(c, term) for c, term in terms if mergeable(term) and c != 0]
            if len(gaussians) > 1:
                merged = NoiseNode(
                    Gaussian,
                    loc=sum(float(c) * term.params.loc for c, term in gaussians),
                    scale=math.sqrt(sum(
                        (float(c) * term.params.scale) ** 2 for c, term in gaussians)))
                taken = {id(term) for _, term in gaussians}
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
