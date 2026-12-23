"""Rewriting graphs into ones that take less work.

There are two kinds of rewrite, which are allowed in different places:

- One that keeps the *function*, such as `x - x` to 0, gives the same result in
  every single draw.  It looks at one expression only, and may be made at any
  time.  `graph.operate` makes one: it computes operations on constants.
- One that keeps only the *distribution* of the results replaces the unknowns
  themselves, such as two independent Gaussians by their sum.  It is right only
  if nothing else uses them, so all results that are wanted together must be
  known, and it cannot be kept: afterwards something may be assumed about one of
  the unknowns, or it may be used in another value.  So `plan.py` makes these,
  for one plan, and never changes a noisy value.
"""

import math
from collections import Counter

from .expressions import linear_args
from .graph import Draw, Operation, Unknown, operate, walk
from .groups import random_source
from .laws import Gaussian


def merge_gaussians(roots):
    """Roots with the same joint distribution, from fewer unknowns.

    Independent Gaussian unknowns that only ever appear together, in one
    linear combination, become a single one.
    """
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
    return tuple(rewritten[id(root)] for root in roots)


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
