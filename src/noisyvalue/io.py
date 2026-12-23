"""File I/O for NoisyValue containers."""

import dataclasses
import json
import numpy as np
import pandas as pd
import sympy as sp

from sympy import Abs, Add, And, Eq, Float, Mul, Ne, Not, Or, Pow, Piecewise, Rational, Symbol, exp, log, floor
from sympy.core.numbers import Infinity, NaN, NegativeInfinity
from sympy.core.relational import GreaterThan, LessThan, StrictGreaterThan, StrictLessThan
from sympy.functions.elementary.piecewise import ExprCondPair
from sympy.logic.boolalg import BooleanAtom

from . import util
from .contingency import NoisyContingencyTable
from .consolidate import consolidate
from .core import NoisyFloat, NoisyInt, NoisyBool
from .graph import DerivedNode, NoiseNode
from .factors import Linear, Prior, Range
from .groups import Group, bounded, groups_of
from .laws import Binomial, DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace
from .laws import GaussianCensored, LaplaceCensored
from .pandas import NoisyBoolArray, NoisyFloatArray, NoisyIntArray


VERSION = 12

# Version 9 added groups; a version 8 file is one without any.  Version 10
# lists a group's members and all its factors, each with a tag, and keeps the
# weights of priors in "tables", each distinct one once; a version 9 group has
# only sums, under "facts", and a range was written into the noise node's
# parameters instead.  Version 11 saves no bounds among the parameters of
# laws that have none any more (the location-scale laws): before it, they
# held truncation, which becomes a range on loading.  Version 12 has no latent
# nodes, and no constraints on derived ones that pin them; the library had long
# stopped making any, so an older file with some is refused.
READABLE_VERSIONS = (8, 9, 10, 11, 12)


class Serializer:
    subclasses = {}
    tag = None

    @classmethod
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "tag" in cls.__dict__:
            Serializer.subclasses[cls.tag] = cls

    @classmethod
    def matches(cls, obj):
        return isinstance(obj, cls.matches_type)

    @classmethod
    def to_dict(cls, obj):
        raise NotImplementedError


# ----------------------------------------------------------------------------
# SymPy serializers
# ----------------------------------------------------------------------------


class SympySerializer(Serializer):
    @classmethod
    def from_dict(cls, d, name_map):
        raise NotImplementedError


class SympySymbolSerializer(SympySerializer):
    tag = "Symbol"
    matches_type = Symbol

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "name": obj.name}

    @classmethod
    def from_dict(cls, d, name_map):
        if d["name"] not in name_map:
            raise ValueError(f"Unresolved symbol in serialized expression: {d['name']!r}")
        return name_map[d["name"]]


class SympyNaNSerializer(SympySerializer):
    tag = "NaN"
    matches_type = NaN

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag}

    @classmethod
    def from_dict(cls, d, name_map):
        return sp.nan


class SympyInfinitySerializer(SympySerializer):
    tag = "Infinity"
    matches_type = Infinity

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag}

    @classmethod
    def from_dict(cls, d, name_map):
        return sp.oo


class SympyNegativeInfinitySerializer(SympySerializer):
    tag = "NegativeInfinity"
    matches_type = NegativeInfinity

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag}

    @classmethod
    def from_dict(cls, d, name_map):
        return -sp.oo


class SympyBooleanSerializer(SympySerializer):
    tag = "Boolean"
    matches_type = BooleanAtom

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "value": bool(obj)}

    @classmethod
    def from_dict(cls, d, name_map):
        return sp.true if d["value"] else sp.false


class SympyFloatSerializer(SympySerializer):
    tag = "Float"
    matches_type = Float

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "value": repr(float(obj)), "precision": obj._prec}

    @classmethod
    def from_dict(cls, d, name_map):
        return Float(d["value"], precision=d["precision"])


class SympyRationalSerializer(SympySerializer):
    tag = "Rational"
    matches_type = Rational

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "p": int(obj.p), "q": int(obj.q)}

    @classmethod
    def from_dict(cls, d, name_map):
        return Rational(d["p"], d["q"])


class SympyExprSerializer(SympySerializer):
    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "args": [expr_to_dict(a) for a in obj.args]}

    @classmethod
    def from_dict(cls, d, name_map):
        args = [expr_from_dict(a, name_map) for a in d["args"]]
        return cls.matches_type(*args)


class SympyAbsSerializer(SympyExprSerializer):
    matches_type = Abs
    tag = "Abs"


class SympyAddSerializer(SympyExprSerializer):
    matches_type = Add
    tag = "Add"


class SympyMulSerializer(SympyExprSerializer):
    matches_type = Mul
    tag = "Mul"


class SympyPowSerializer(SympyExprSerializer):
    matches_type = Pow
    tag = "Pow"


class SympyExpSerializer(SympyExprSerializer):
    matches_type = exp
    tag = "exp"


class SympyLogSerializer(SympyExprSerializer):
    matches_type = log
    tag = "log"


class SympyFloorSerializer(SympyExprSerializer):
    matches_type = floor
    tag = "floor"


class SympyPiecewiseSerializer(SympyExprSerializer):
    matches_type = Piecewise
    tag = "Piecewise"


class SympyExprCondPairSerializer(SympyExprSerializer):
    matches_type = ExprCondPair
    tag = "ExprCondPair"


class SympyAndSerializer(SympyExprSerializer):
    matches_type = And
    tag = "And"


class SympyOrSerializer(SympyExprSerializer):
    matches_type = Or
    tag = "Or"


class SympyNotSerializer(SympyExprSerializer):
    matches_type = Not
    tag = "Not"


class SympyEqSerializer(SympyExprSerializer):
    matches_type = Eq
    tag = "Eq"


class SympyNeSerializer(SympyExprSerializer):
    matches_type = Ne
    tag = "Ne"


class SympyStrictLessThanSerializer(SympyExprSerializer):
    matches_type = StrictLessThan
    tag = "StrictLessThan"


class SympyLessThanSerializer(SympyExprSerializer):
    matches_type = LessThan
    tag = "LessThan"


class SympyStrictGreaterThanSerializer(SympyExprSerializer):
    matches_type = StrictGreaterThan
    tag = "StrictGreaterThan"


class SympyGreaterThanSerializer(SympyExprSerializer):
    matches_type = GreaterThan
    tag = "GreaterThan"


# ----------------------------------------------------------------------------
# Node serializers
# ----------------------------------------------------------------------------


class NodeSerializer(Serializer):
    @classmethod
    def to_dict(cls, node):
        return {"tag": cls.tag, "deps": [_node_name(dep) for dep in node.deps]}

    @classmethod
    def from_dict(cls, d, deps, name_map):
        raise NotImplementedError


_NO_LATENTS = (
    "This file has latent variables pinned by equations, which are no longer "
    "supported; `NoisyFloat.observe` expresses the same thing")


class DerivedNodeSerializer(NodeSerializer):
    tag = "derived"
    matches_type = DerivedNode

    @classmethod
    def to_dict(cls, node):
        d = super().to_dict(node)
        d["definition"] = expr_to_dict(node.expr)
        return d

    @classmethod
    def from_dict(cls, d, deps, name_map):
        if d.get("constraints"):
            raise ValueError(_NO_LATENTS)
        return DerivedNode(expr_from_dict(d["definition"], name_map), deps=deps)


class NoiseNodeSerializer(NodeSerializer):
    tag = "noise"
    matches_type = NoiseNode

    @classmethod
    def to_dict(cls, node):
        law_serializer = serializer_for_obj(node.law, accept=LawSerializer)
        d = super().to_dict(node)
        d["law"] = law_serializer.tag
        d["params"] = law_serializer.to_dict(node.params)
        return d

    @classmethod
    def from_dict(cls, d, deps, name_map):
        if d["law"] not in Serializer.subclasses:
            raise ValueError(f"Unknown law in file: {d['law']!r}")
        law_serializer = serializer_for_tag(LawSerializer, d["law"])
        params = law_serializer.from_dict(d["params"], name_map)
        # Before version 11, truncation was among the parameters
        names = {f.name for f in dataclasses.fields(law_serializer.law.Params)}
        ends = [params.pop(end, default) if end not in names else default
                for end, default in (("low", -sp.oo), ("high", sp.oo))]
        return bounded(NoiseNode(law_serializer.law, deps=deps, **params), *ends)


# ----------------------------------------------------------------------------
# Law serializers
# ----------------------------------------------------------------------------


class LawSerializer(Serializer):
    """Saves the parameters of noise nodes with a given `law`.

    Defining a subclass with a `tag` and a `law` registers it, which is all
    another project needs to save and load values using its own law; the
    module defining it must be imported before loading.  Laws are matched
    exactly, so a subclass of a law needs a serializer of its own.
    """

    law = None

    @classmethod
    def matches(cls, obj):
        return obj is cls.law

    @classmethod
    def to_dict(cls, params):
        return {name: expr_to_dict(v) for name, v in params.as_dict().items()}

    @classmethod
    def from_dict(cls, d, name_map):
        """The parameters by name, as `NoiseNode` accepts them."""
        return {name: expr_from_dict(v, name_map) for name, v in d.items()}


class GaussianSerializer(LawSerializer):
    tag = "gaussian"
    law = Gaussian


class LaplaceSerializer(LawSerializer):
    tag = "laplace"
    law = Laplace


class BinomialSerializer(LawSerializer):
    tag = "binomial"
    law = Binomial


class DiscreteGaussianSerializer(LawSerializer):
    tag = "discrete_gaussian"
    law = DiscreteGaussian


class DiscreteLaplaceSerializer(LawSerializer):
    tag = "discrete_laplace"
    law = DiscreteLaplace


class GaussianCensoredSerializer(LawSerializer):
    tag = "gaussian_censored"
    law = GaussianCensored


class LaplaceCensoredSerializer(LawSerializer):
    tag = "laplace_censored"
    law = LaplaceCensored


# ----------------------------------------------------------------------------
# Factor serializers
# ----------------------------------------------------------------------------


class Tables:
    """Arrays of numbers that factors refer to by position, each distinct one
    saved once: one prior learned for thousands of values is one table."""

    def __init__(self, saved=()):
        self.arrays = [np.asarray(t, dtype=float) for t in saved]
        self._positions = {}

    def add(self, array):
        """The position of `array`, which is added if it is new."""
        array = np.asarray(array, dtype=float)
        key = (array.shape, array.tobytes())
        if key not in self._positions:
            self._positions[key] = len(self.arrays)
            self.arrays.append(array)
        return self._positions[key]

    def __getitem__(self, position):
        return self.arrays[position]

    def to_list(self):
        return [array.tolist() for array in self.arrays]


class FactorSerializer(Serializer):
    """Saves the factors of a group (see `factors.py`) of one `factor_type`.

    Defining a subclass with a `tag`, a `factor_type`, `to_dict` and
    `from_dict` registers it.  `to_dict` leaves out the tag, which is added
    for it.  Both get the file's `Tables`, for large arrays that many factors
    may share.  Types are matched exactly.
    """

    factor_type = None

    @classmethod
    def matches(cls, obj):
        return type(obj) is cls.factor_type

    @classmethod
    def to_dict(cls, factor, tables):
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d, name_map, tables):
        raise NotImplementedError


class LinearSerializer(FactorSerializer):
    tag = "linear"
    factor_type = Linear

    @classmethod
    def to_dict(cls, factor, tables):
        return {
            "terms": {str(symbol): sign for symbol, sign in factor.terms.items()},
            "low": expr_to_dict(factor.low),
            "high": expr_to_dict(factor.high),
        }

    @classmethod
    def from_dict(cls, d, name_map, tables):
        return Linear({name_map[name]: sign for name, sign in d["terms"].items()},
                      float(expr_from_dict(d["low"], name_map)),
                      float(expr_from_dict(d["high"], name_map)))


class RangeSerializer(FactorSerializer):
    tag = "range"
    factor_type = Range

    @classmethod
    def to_dict(cls, factor, tables):
        return {"symbol": str(factor.symbol),
                "low": expr_to_dict(factor.low), "high": expr_to_dict(factor.high)}

    @classmethod
    def from_dict(cls, d, name_map, tables):
        return Range(name_map[d["symbol"]], expr_from_dict(d["low"], name_map),
                     expr_from_dict(d["high"], name_map))


class PriorSerializer(FactorSerializer):
    tag = "prior"
    factor_type = Prior

    @classmethod
    def to_dict(cls, factor, tables):
        return {"symbol": str(factor.symbol), "start": factor.start,
                "table": tables.add(factor.weights_table)}

    @classmethod
    def from_dict(cls, d, name_map, tables):
        return Prior(name_map[d["symbol"]], d["start"], tables[d["table"]])


# ----------------------------------------------------------------------------
# Container serializers
# ----------------------------------------------------------------------------


class ContainerSerializer(Serializer):
    @classmethod
    def children(cls, obj):
        """NoisyValue leaves contained in obj, in the order rebuild()/to_dict() expect."""
        raise NotImplementedError

    @classmethod
    def rebuild(cls, obj, it):
        """An equivalent container with each leaf NoisyValue replaced by next(it)."""
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d, built):
        raise NotImplementedError


class SeriesSerializer(ContainerSerializer):
    array_classes = []


class PlainSeriesSerializer(SeriesSerializer):
    tag = "plain_series"

    @classmethod
    def matches(cls, obj):
        return isinstance(obj, pd.Series) and type(obj.array) not in SeriesSerializer.array_classes

    @classmethod
    def children(cls, obj):
        return []

    @classmethod
    def rebuild(cls, obj, it):
        return obj

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "dtype": str(obj.dtype), "values": obj.tolist()}

    @classmethod
    def from_dict(cls, d, built):
        return pd.Series(d["values"], dtype=d["dtype"])


class NoisySeriesSerializer(SeriesSerializer):
    array_cls = None

    @classmethod
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.array_classes.append(cls.array_cls)

    @classmethod
    def matches(cls, obj):
        return isinstance(obj, pd.Series) and type(obj.array) is cls.array_cls

    @classmethod
    def children(cls, obj):
        arr = obj.array
        return [arr[i] for i in range(len(arr)) if not arr._mask[i]]

    @classmethod
    def rebuild(cls, obj, it):
        arr = obj.array
        values = [pd.NA if arr._mask[i] else next(it) for i in range(len(arr))]
        return pd.Series(cls.array_cls._from_sequence(values), index=obj.index)

    @classmethod
    def to_dict(cls, obj):
        arr = obj.array
        elements = [
            None if arr._mask[i]
            else {"obs": arr[i]._obs, "root": _node_name(arr[i]._root)}
            for i in range(len(arr))
        ]
        return {"tag": cls.tag, "elements": elements}

    @classmethod
    def from_dict(cls, d, built):
        scalar_cls = cls.array_cls._scalar_cls
        values = [
            pd.NA if e is None else scalar_cls(e["obs"], built[e["root"]])
            for e in d["elements"]
        ]
        return pd.Series(cls.array_cls._from_sequence(values))


class FloatSeriesSerializer(NoisySeriesSerializer):
    array_cls = NoisyFloatArray
    tag = "float_series"


class IntSeriesSerializer(NoisySeriesSerializer):
    array_cls = NoisyIntArray
    tag = "int_series"


class BoolSeriesSerializer(NoisySeriesSerializer):
    array_cls = NoisyBoolArray
    tag = "bool_series"


class NoisyValueSerializer(ContainerSerializer):
    @classmethod
    def children(cls, obj):
        return [obj]

    @classmethod
    def rebuild(cls, obj, it):
        return next(it)

    @classmethod
    def to_dict(cls, obj):
        return {
            "tag": cls.tag,
            "obs": obj._obs,
            "root": _node_name(obj._root),
        }

    @classmethod
    def from_dict(cls, d, built):
        return cls.matches_type(d["obs"], built[d["root"]])


class NoisyFloatSerializer(NoisyValueSerializer):
    tag = "noisy_float"
    matches_type = NoisyFloat


class NoisyIntSerializer(NoisyValueSerializer):
    tag = "noisy_int"
    matches_type = NoisyInt


class NoisyBoolSerializer(NoisyValueSerializer):
    tag = "noisy_bool"
    matches_type = NoisyBool


class ArraySerializer(ContainerSerializer):
    tag = "array"
    matches_type = np.ndarray

    @classmethod
    def children(cls, obj):
        return list(obj.flat)

    @classmethod
    def rebuild(cls, obj, it):
        arr = np.empty(obj.shape, dtype=object)
        for i in range(arr.size):
            arr.flat[i] = next(it)
        return arr

    @classmethod
    def to_dict(cls, obj):
        return {
            "tag": cls.tag,
            "shape": list(obj.shape),
            "elements": [serializer_for_obj(v, accept=NoisyValueSerializer).to_dict(v) for v in obj.flat]
        }

    @classmethod
    def from_dict(cls, d, built):
        arr = np.empty(tuple(d["shape"]), dtype=object)
        for i, edict in enumerate(d["elements"]):
            arr.flat[i] = container_from_dict(NoisyValueSerializer, edict, built)
        return arr


class DataFrameSerializer(ContainerSerializer):
    tag = "dataframe"
    matches_type = pd.DataFrame

    @classmethod
    def children(cls, obj):
        flat = []
        for col in obj.columns:
            flat.extend(serializer_for_obj(obj[col], accept=SeriesSerializer).children(obj[col]))
        return flat

    @classmethod
    def rebuild(cls, obj, it):
        columns = {
            col: serializer_for_obj(obj[col], accept=SeriesSerializer).rebuild(obj[col], it) for col in obj.columns
        }
        return pd.DataFrame(columns, index=obj.index)

    @classmethod
    def to_dict(cls, obj):
        return {
            "tag": cls.tag,
            "columns": {
                col: serializer_for_obj(obj[col], accept=SeriesSerializer).to_dict(obj[col]) for col in obj.columns
            },
        }

    @classmethod
    def from_dict(cls, d, built):
        columns = {
            name: container_from_dict(SeriesSerializer, col, built)
            for name, col in d["columns"].items()
        }
        return pd.DataFrame(columns)


class ContingencyTableSerializer(ContainerSerializer):
    tag = "contingency_table"
    matches_type = NoisyContingencyTable

    @classmethod
    def children(cls, obj):
        return ArraySerializer.children(obj.tbl)

    @classmethod
    def rebuild(cls, obj, it):
        return NoisyContingencyTable(ArraySerializer.rebuild(obj.tbl, it))

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "array": ArraySerializer.to_dict(obj.tbl)}

    @classmethod
    def from_dict(cls, d, built):
        return NoisyContingencyTable(ArraySerializer.from_dict(d["array"], built))


class TupleSerializer(ContainerSerializer):
    tag = "tuple"
    matches_type = tuple

    @classmethod
    def _item_serializer(cls, item):
        item_serializer = serializer_for_obj(item, accept=ContainerSerializer)
        util.require_subclass(ContainerSerializer, item_serializer)
        return item_serializer

    @classmethod
    def children(cls, obj):
        flat = []
        for item in obj:
            flat.extend(cls._item_serializer(item).children(item))
        return flat

    @classmethod
    def rebuild(cls, obj, it):
        return tuple(cls._item_serializer(item).rebuild(item, it) for item in obj)

    @classmethod
    def to_dict(cls, obj):
        return {"tag": cls.tag, "items": [cls._item_serializer(item).to_dict(item) for item in obj]}

    @classmethod
    def from_dict(cls, d, built):
        return tuple(
            container_from_dict(ContainerSerializer, item, built) for item in d["items"]
        )


def container_from_dict(accept, d, built):
    cls = serializer_for_tag(accept, d["tag"])
    return cls.from_dict(d, built)

def node_from_dict(d, deps, name_map):
    if d["tag"] == "latent":
        raise ValueError(_NO_LATENTS)
    cls = serializer_for_tag(NodeSerializer, d["tag"])
    return cls.from_dict(d, deps, name_map)

def node_to_dict(node):
    cls = serializer_for_obj(node, NodeSerializer)
    return cls.to_dict(node)

def _node_name(node):
    """Return a serialization name for a node that is stable within a save() call."""
    if isinstance(node, DerivedNode):
        return f"derived_{id(node)}"
    return str(node.expr)

def serializer_for_obj(obj, accept=Serializer):
    for serializer in Serializer.subclasses.values():
        if serializer.matches(obj):
            return util.require_subclass(accept, serializer)
    name = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    raise TypeError(f"Cannot find serializer for type {name!r}")

def serializer_for_tag(accept, tag):
    result = Serializer.subclasses[tag]
    return util.require_subclass(accept, result)

def expr_to_dict(expr):
    """Serialize a SymPy expression to a JSON-safe structural tree."""
    expr = sp.sympify(expr)
    cls = serializer_for_obj(expr, accept=SympySerializer)
    return cls.to_dict(expr)

def expr_from_dict(d, name_map):
    tag = d["tag"]
    if tag not in Serializer.subclasses:
        raise ValueError(f"Unknown or disallowed expression type in file: {tag!r}")
    cls = serializer_for_tag(SympySerializer, tag)
    return cls.from_dict(d, name_map)

def group_to_dict(group, tables):
    return {
        "members": [str(symbol) for symbol in group.nodes],
        "factors": [factor_to_dict(factor, tables) for factor in group.factors],
    }

def group_from_dict(d, built, name_map, tables):
    if "factors" in d:
        factors = [factor_from_dict(f, name_map, tables) for f in d["factors"]]
    else:
        # Version 9: sums only, without a tag
        factors = [LinearSerializer.from_dict(f, name_map, tables) for f in d["facts"]]
    members = [built[name] for name in
               d.get("members") or {name for f in d["facts"] for name in f["terms"]}]
    # Ranges that a file before version 11 had among a member's parameters
    factors += [f for node in members if node.group is not None for f in node.group.factors]
    return Group(members, factors)

def factor_to_dict(factor, tables):
    cls = serializer_for_obj(factor, FactorSerializer)
    return {"tag": cls.tag, **cls.to_dict(factor, tables)}

def factor_from_dict(d, name_map, tables):
    tag = d["tag"]
    if tag not in Serializer.subclasses:
        raise ValueError(f"Unknown kind of factor in file: {tag!r}")
    return serializer_for_tag(FactorSerializer, tag).from_dict(d, name_map, tables)

def save(path, container):
    """Save a NoisyValue, ndarray of NoisyValues, or list/tuple of either to a JSON file."""
    serializer = serializer_for_obj(container, accept=ContainerSerializer)
    flat = serializer.children(container)
    consolidated = consolidate(*flat)
    container = serializer.rebuild(container, iter(consolidated))

    nodes = {}
    for v in serializer.children(container):
        for node in v._root.closure():
            name = _node_name(node)
            if name not in nodes:
                nodes[name] = node
    groups = groups_of(nodes.values())
    for group in groups:
        for node in group.nodes.values():
            nodes.setdefault(_node_name(node), node)

    tables = Tables()
    doc = {
        "version": VERSION,
        "nodes": {name: node_to_dict(node) for name, node in nodes.items()},
        "groups": [group_to_dict(group, tables) for group in groups],
        "tables": tables.to_list(),
        "container": serializer.to_dict(container),
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)


def load(path):
    """Load a container saved by save()."""
    with open(path) as f:
        doc = json.load(f)
    if doc.get("version") not in READABLE_VERSIONS:
        raise ValueError(f"Unsupported file version: {doc.get('version')!r}")

    nodes_dict = doc["nodes"]
    visited = set()
    order = []

    def visit(name):
        if name in visited:
            return
        visited.add(name)
        for dep in nodes_dict[name].get("deps", []):
            visit(dep)
        order.append(name)

    for name in nodes_dict:
        visit(name)

    name_map = {}  # old symbol name str -> new Symbol
    built = {}  # old symbol name str -> Node

    for old_name in order:
        nd = nodes_dict[old_name]
        deps = [built[dep_name] for dep_name in nd.get("deps", [])]

        node = node_from_dict(nd, deps, name_map)
        name_map[old_name] = node.expr
        built[old_name] = node

    tables = Tables(doc.get("tables", []))
    for group in doc.get("groups", []):
        group_from_dict(group, built, name_map, tables).attach()

    return container_from_dict(ContainerSerializer, doc["container"], built)
