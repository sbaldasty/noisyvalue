"""Planning how to compute noisy values, and saying so.

A plan has three stages, each using the results of the one before:

1. The unknowns are solved for, one group of tied unknowns at a time
   (`solvers.py`).  Groups are independent, so each may use another solver.
2. The `Draw` nodes are drawn given the unknowns, and given each other.
3. The operations are computed.

The last two go through the graph in one pass (`expressions.Evaluation`).  They
never lead back to the first, as nothing is observed about a draw.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import util
from .core import NoisyValue
from .expressions import Evaluation
from .groups import groups_of
from .rewrites import merge_gaussians
from .priors import require_priors
from .solvers import draw, solve
from .sources import sources_of

# About how many numbers to hold at once for the unknowns while drawing
_AT_ONCE = 50_000_000


class Plan:
    """How to compute some noisy values together.  Print one to see it.

    `solutions` are the solved groups.  It is a snapshot: assumptions made
    later do not affect it.  With `merge`, Gaussian unknowns are merged where
    possible (`rewrites.merge_gaussians`).  `approximate` permits approximate
    solvers for groups that no exact one accepts.

    Raises `ValueError` if the values need a prior first (`priors.py`).
    """

    def __init__(self, values: Sequence[NoisyValue], merge: bool = True,
                 approximate: bool = False) -> None:
        roots = [v._root for v in values]
        original = sources_of(roots)
        require_priors(roots, groups_of(original.unknowns.values()))
        if merge:
            roots = merge_gaussians(roots)
        sources = sources_of(roots) if merge else original
        self.unknowns, self.draws = tuple(sources.unknowns), tuple(sources.draws)
        self._removed = len(original.unknowns) - len(self.unknowns)
        self._groups = groups_of(sources.unknowns.values())
        self.solutions = tuple(
            solve(group, [name for name in group.nodes if name in sources.unknowns],
                  approximate)
            for group in self._groups)
        self._evaluation = Evaluation(roots)

    @property
    def dims(self) -> int:
        """How many uniforms `at` takes."""
        return sum(solution.dims for solution in self.solutions)

    def sample(self, rng: np.random.Generator, n: int) -> tuple[Any, ...]:
        """`n` joint draws of each value, as arrays or single numbers."""
        step = max(1, _AT_ONCE // max(1, len(self.unknowns)))
        if n <= step:
            return self._evaluation.run(draw(self.solutions, rng, n), rng, n)
        parts = []
        for start in range(0, n, step):
            some = min(step, n - start)
            results = self._evaluation.run(draw(self.solutions, rng, some), rng, some)
            parts.append([np.broadcast_to(x, (some,)) for x in results])
        return tuple(np.concatenate(x) for x in zip(*parts))

    def at(self, u: np.ndarray) -> tuple[Any, ...]:
        """The values at uniforms `u` of shape `(dims, n)`.  It cannot be used
        if there are `draws`."""
        given = {}
        first = 0
        for solution in self.solutions:
            given.update(solution.transform(u[first:first + solution.dims]))
            first += solution.dims
        return self._evaluation.run(given)

    def __repr__(self) -> str:
        groups, members = Counter(), Counter()
        for solution, group in zip(self.solutions, self._groups):
            groups[solution.solver] += 1
            members[solution.solver] += group.members
        quality = {solution.solver: "approximate, as it " + solution.approximation
                   if solution.approximation else "exact" for solution in self.solutions}
        lines = [f"{solver} solver, {quality[solver]}: {_count(members[solver], 'unknown')} in "
                 f"{_count(groups[solver], 'independent group')}" for solver in groups]
        if self._removed:
            lines.insert(0, f"merging Gaussians: {_count(self._removed, 'unknown')} fewer")
        if self.draws:
            lines.append(f"then, given the unknowns: {_count(len(self.draws), 'draw')}")
        return "\n".join(lines) or "nothing is uncertain"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def explain(*values: NoisyValue, approximate: bool = False) -> Plan:
    """How noisy values would be computed together: a `Plan`, to be printed.

    It names the solver for each group of tied unknowns, and what comes after.
    Unknowns count even if they only matter to the values through others that
    they are tied to.  `approximate` is as in `noisyvalue.sample_noisy_values`.

    Examples
    --------
    >>> import noisyvalue as nv
    >>> a, b, c = (nv.NoisyInt.observe(n, nv.DiscreteGaussian, scale=3) for n in (4, 5, 6))
    >>> nv.assume_sum(12, [a, b])
    >>> nv.explain(a, c, nv.NoisyInt.binomial(abs(c), 0.5, obs=3))
    tree solver, exact: 2 unknowns in 1 independent group
    direct solver, exact: 1 unknown in 1 independent group
    then, given the unknowns: 1 draw
    """
    return Plan(util.as_nonempty_tuple(values, NoisyValue), approximate=approximate)
