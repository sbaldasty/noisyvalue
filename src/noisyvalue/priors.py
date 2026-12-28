"""When a prior has to be chosen.

Without a prior every true value counts as equally likely beforehand.  Within
limits that is an opinion: a count that is at least 0 and small compared to its
noise is taken to be higher than measured.  For one value the lean is small
next to the uncertainty.  But the leans of many values add up while their noise
partly cancels, and intervals for their sum can miss the truth nearly always.

So a computation that combines several values that have limits and no prior is
refused until one is chosen for them: learned (`assume_alike`), given
(`assume_prior`), or flat after all (`assume_flat`).  Limits so far from the
measurement that they make no difference do not count.  Nor does one unknown
in several guises, such as two values known to be equal.
"""

import math

from .graph import Draw, Operation, Unknown, walk

# Limits further than this many noise scales from the measurement are ignored
_FAR = 5


def require_priors(roots, groups):
    """Raise `ValueError` if computing `roots` combines undecided unknowns.
    `groups` are those of all unknowns that `roots` depend on."""
    undecided_in = {}       # member of a group -> an undecided member of it
    for group in groups:
        undecided = [name for name in group.ranges if _undecided(group, name)]
        if not undecided:
            continue
        exact = sum(linear.low == linear.high for linear in group.linears.values())
        if len(undecided) > 1 and len(group.nodes) - exact > 1:
            _refuse(_about(group, name) for name in undecided[:2])
        undecided_in.update(dict.fromkeys(group.nodes, (group, undecided[0])))
    if not undecided_in:
        return

    found = {}      # id of a node -> its group and name, for an undecided unknown it needs
    for node in walk(*roots):
        if isinstance(node, Unknown):
            found[id(node)] = undecided_in.get(node.name)
        elif isinstance(node, (Operation, Draw)):
            below = {name: group for group, name in filter(None, (found[id(d)] for d in node.deps))}
            if len(below) > 1:
                _refuse(_about(group, name) for name, group in list(below.items())[:2])
            found[id(node)] = next(((g, name) for name, g in below.items()), None)
        else:
            found[id(node)] = None


def _undecided(group, name):
    """Whether a member has no prior, and limits that make a difference."""
    if name in group.priors or name in group.conditionals:
        return False
    low, high = group.range(name)
    for factor in group.measurements.get(name, ()):
        center = getattr(factor, "center", None)
        if center is not None and min(center - low, high - center) >= (
                _FAR * factor.params.scale):
            return False
    return math.isfinite(low) or math.isfinite(high)


def _about(group, name):
    low, high = group.range(name)
    measured = [f"measured as {m.obs}" for m in group.measurements.get(name, ())
                if hasattr(m, "obs")]
    return f"one {(measured or ['withheld'])[0]} and limited to [{low}, {high}]"


def _refuse(examples):
    raise ValueError(
        "This combines several values that have limits but no prior, such as "
        f"{', and '.join(examples)}. Flat priors would make each lean away from its "
        "limit, and the leans add up. Choose a prior for these values first:\n"
        "- assume_alike(values) learns one from all of them, for many values of one kind\n"
        "- assume_prior(value, prior) sets one\n"
        "- assume_shared_size(values, ...) sets one for counts that grow together\n"
        "- assume_flat(*values) keeps flat priors, on purpose\n"
        "Or leave the limits out, for example with assume=[] in a view.")
