"""Unknowns and all that is known about them.

A `Group` holds `Unknown` nodes and factors over them (see `factors.py`), and
the joint posterior of the unknowns is the product of the factors: those of one
member (`Prior`, `Likelihood`, `Suppressed`, `Range`), and `Linear`s that bound
a signed sum of members and so make them dependent.  So do `Conditional`s, the
priors of members that depend on another member.  Different groups are
independent.  Nothing derived is stored, so the order in which factors became
known cannot matter.

`observed`, `suppressed` and `random_source` make new unknowns.  This module
only records what is known: `solvers.py` works out what follows from it, and
`assume.py` adds to it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

from .factors import Conditional, Flat, Likelihood, Linear, Prior, Range, Suppressed
from .graph import Draw, Unknown, nodes_among, plain_params

if TYPE_CHECKING:
    from .factors import Factor
    from .graph import Node
    from .laws import Law
    from .operations import Real


class Group:
    """Unknowns that are tied together, and the factors over them.

    Factors are kept combined: per member one `Range`, at most one `Prior` or `Conditional` and
    as few `measurements` as possible (`Likelihood` and `Suppressed`), and one
    `Linear` per set of signed terms, so `linears` maps those terms to it.  A
    group is built up with `add` and `absorb`, and never modified once
    attached: a new factor makes a new group and points the members' `group`
    at it.
    """

    # An `Unknown` that stands for those without a node, in the kinds of group that
    # create nodes only when asked
    placeholder: Unknown | None = None

    nodes: dict[str, Unknown]
    ranges: dict[str, Range]
    priors: dict[str, Prior | Flat]
    conditionals: dict[str, Conditional]

    def __init__(self, nodes: Iterable[Unknown], factors: Iterable[Factor] = ()) -> None:
        self.nodes = {node.name: node for node in nodes}
        self._linears: dict[frozenset[tuple[str, int]], Linear] = {}
        self.ranges = {}        # name -> Range
        self.priors = {}        # name -> Prior or Flat
        self.conditionals = {}  # name -> Conditional
        self._measurements: dict[str, tuple[Likelihood | Suppressed, ...]] = {}
        for factor in factors:
            self.add(factor)

    # Not to be changed by others, as kinds of group that store them differently
    # (`blocks.Block`, `nested.Nested`) only make them when asked

    @property
    def linears(self) -> Mapping[frozenset[tuple[str, int]], Linear]:
        """The `Linear`s, by the set of their terms."""
        return self._linears

    @property
    def measurements(self) -> Mapping[str, tuple[Likelihood | Suppressed, ...]]:
        """The measurements of each member that has any, by name."""
        return self._measurements

    @property
    def factors(self) -> tuple[Factor, ...]:
        return (*self.linears.values(), *self.ranges.values(), *self.priors.values(),
                *self.conditionals.values(), *(m for ms in self.measurements.values() for m in ms))

    @property
    def members(self) -> int:
        """How many unknowns there are."""
        return len(self.nodes)

    def expanded(self) -> Group:
        """This group with every member and factor as an object."""
        return self

    def editable(self) -> Group:
        """A new group, not attached, that says the same."""
        return Group(self.nodes.values(), self.factors)

    def copied(self, nodes: Mapping[str, Unknown]) -> Group:
        """A new group, not attached, that says the same about other nodes,
        given as a dict by the name of the old ones."""
        names = {name: node.name for name, node in nodes.items()}
        return Group([nodes[name] for name in self.nodes],
                     [factor.renamed(names) for factor in self.factors])

    @property
    def size(self) -> int:
        return len(self.nodes) + len(self.linears)

    def add(self, factor: Factor) -> None:
        """Add a factor about members, combined with what is known: ranges
        of one member, and sums over the same terms, narrow each other, and
        measurements merge if they can.  Raises `ValueError` for a second
        prior on a member."""
        if isinstance(factor, Linear):
            terms = frozenset(factor.terms.items())
            known = self.linears.get(terms)
            if known is not None:
                factor = Linear(
                    factor.terms, max(known.low, factor.low), min(known.high, factor.high))
            self._linears[terms] = factor
        elif isinstance(factor, Range):
            known = self.ranges.get(factor.name)
            if known is not None:
                factor = Range(factor.name, max(known.low, factor.low),
                               min(known.high, factor.high))
            self.ranges[factor.name] = factor
        elif isinstance(factor, Prior):
            self._require_no_prior(factor.name)
            self.priors[factor.name] = factor
        elif isinstance(factor, Conditional):
            self._require_no_prior(factor.name)
            self.priors.pop(factor.name, None)
            self.conditionals[factor.name] = factor
        elif isinstance(factor, Flat):
            # Being constant, it changes no other prior
            if factor.name not in self.conditionals:
                self.priors.setdefault(factor.name, factor)
        elif isinstance(factor, (Likelihood, Suppressed)):
            others: list[Likelihood | Suppressed] = []
            for known in self.measurements.get(factor.name, ()):
                both = known.combined(factor) if isinstance(known, Likelihood) else None
                if both is None:
                    others.append(known)
                else:
                    factor = both
            self._measurements[factor.name] = (*others, factor)
        else:
            raise TypeError(f"Not a factor: {factor!r}")

    def _require_no_prior(self, name: str) -> None:
        if self.has_prior(name):
            raise ValueError(f"{name} already has a prior")

    def absorb(self, other: Group) -> None:
        """Add the members and factors of `other`, which shares none."""
        self.nodes.update(other.nodes)
        self._linears.update(other.linears)
        self.ranges.update(other.ranges)
        self.priors.update(other.priors)
        self.conditionals.update(other.conditionals)
        self._measurements.update(other.measurements)

    def range(self, name: str) -> tuple[float, float]:
        """The ends of a member's range, as plain numbers."""
        r = self.ranges.get(name)
        return (-math.inf, math.inf) if r is None else (r.low, r.high)

    def prior(self, name: str) -> Prior | None:
        """The `Prior` of a member, or None if that is flat."""
        prior = self.priors.get(name)
        return None if isinstance(prior, Flat) else prior

    @property
    def dependent(self) -> bool:
        """Whether any member has a prior that depends on another."""
        return bool(self.conditionals)

    def has_prior(self, name: str) -> bool:
        """Whether a member has a prior, of its own or given another member."""
        return self.prior(name) is not None or name in self.conditionals

    def laws(self, name: str) -> tuple[Prior | Likelihood | Suppressed, ...]:
        """The `LawFactor`s of a member.  A `Conditional` is not one."""
        prior = self.prior(name)
        return (*(() if prior is None else (prior,)), *self.measurements.get(name, ()))

    def integer_valued(self, name: str) -> bool:
        return any(factor.law.integer_valued for factor in self.laws(name))

    @property
    def askable(self) -> list[str]:
        """The members that a value can be about: all but those that only serve
        as what the priors of others depend on."""
        given = {factor.given for factor in self.conditionals.values()}
        return [name for name in self.nodes if name not in given]

    @property
    def lone(self) -> bool:
        """Whether this is one member, tied to nothing."""
        return len(self.nodes) == 1 and not self.linears

    @property
    def only_law(self) -> Prior | Likelihood | None:
        """The `Prior` or `Likelihood` that a lone member can be drawn from
        directly, as it has no other factor but a range; or None."""
        if self.lone:
            (name,) = self.nodes
            laws = self.laws(name)
            if len(laws) == 1 and not isinstance(laws[0], Suppressed):
                return laws[0]
        return None

    def attach(self) -> None:
        for node in self.nodes.values():
            node.group = self


# ── new unknowns ─────────────────────────────────────────────────────────────

def _new_unknown(name: str | None, make_factors: Callable[[str], Iterable[Factor]], low: Real,
                 high: Real) -> Unknown:
    """An unknown with the factors that `make_factors` gives for its name, and
    a range if either end is finite."""
    node = Unknown(name)
    group = Group([node], make_factors(node.name))
    if low != -math.inf or high != math.inf:
        group.add(Range(node.name, low, high))
    group.attach()
    return node


def observed(*measurements: tuple[Real, type[Law], Mapping[str, Node | Real]],
             low: Real = -math.inf, high: Real = math.inf, name: str | None = None) -> Unknown:
    """An unknown that was measured, once or more, with a flat prior on
    `[low, high]`.  Each measurement is a tuple of the noisy number, the law of
    its noise, and the parameters of that by name."""
    return _new_unknown(name, lambda name: [
        Likelihood(name, obs, law, plain_params(law, params))
        for obs, law, params in measurements], low, high)


def suppressed(cutoff: Real, law: type[Law], params: Mapping[str, Node | Real], low: Real,
               high: Real = math.inf, name: str | None = None) -> Unknown:
    """An unknown whose measurement was withheld for being at most `cutoff`,
    with a flat prior on `[low, high]`."""
    return _new_unknown(name, lambda name: [
        Suppressed(name, cutoff, law, plain_params(law, params))], low, high)


def random_source(law: type[Law], params: Mapping[str, Node | Real], low: Real = -math.inf,
                  high: Real = math.inf) -> Unknown | Draw:
    """A node distributed as `law` restricted to `[low, high]`: an unknown with
    that prior, or if any of the parameters varies, a `Draw`."""
    record = plain_params(law, params)
    if nodes_among(record):
        return Draw(law, low=low, high=high, **record.as_dict())
    return _new_unknown(None, lambda name: [Prior(name, law, record)], low, high)


def same_unknown(a: Unknown, b: Unknown) -> bool:
    """Whether two unknowns with one name are known alike: they share a group,
    or neither is tied to anything and they have the same factors.  Two reads
    of one Wikimedia cell are the latter."""
    if a.group is b.group:
        return True
    return (a.group.lone and b.group.lone
            and len(a.group.factors) == len(b.group.factors)
            and all(x.same(y) for x, y in zip(a.group.factors, b.group.factors)))


def groups_of(nodes: Iterable[Node]) -> tuple[Group, ...]:
    """The distinct groups that any of `nodes` belong to."""
    return tuple({id(node.group): node.group for node in nodes
                  if isinstance(node, Unknown)}.values())
