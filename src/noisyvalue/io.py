"""File I/O for NoisyValue containers."""

import dataclasses
import json
import math

import numpy as np
import pandas as pd

from . import util
from .contingency import NoisyContingencyTable
from .consolidate import consolidate
from .core import NoisyFloat, NoisyInt, NoisyBool
from .factors import Linear, Prior, Range
from .graph import Constant, Node, NoiseNode, Operation, operate, walk
from .groups import Group, bounded, groups_of
from .laws import Binomial, DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace
from .laws import GaussianCensored, LaplaceCensored
from .pandas import NoisyBoolArray, NoisyFloatArray, NoisyIntArray


VERSION = 13

# Version 9 added groups; a version 8 file is one without any.  Version 10
# lists a group's members and all its factors, each with a tag, and keeps the
# weights of priors in "tables", each distinct one once; a version 9 group has
# only sums, under "facts", and a range was written into the noise node's
# parameters instead.  Version 11 saves no bounds among the parameters of
# laws that have none any more (the location-scale laws): before it, they
# held truncation, which becomes a range on loading.  Version 12 has no latent
# nodes, and no constraints on derived ones that pin them; the library had long
# stopped making any, so an older file with some is refused.  Version 13 saves
# the graph as it is, constants and operations included; before it, a derived
# node had a whole expression, as a tree of tagged SymPy classes, and so did
# parameters and the ends of ranges (see `_old_expression`).
READABLE_VERSIONS = (8, 9, 10, 11, 12, 13)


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
# Numbers and nodes
# ----------------------------------------------------------------------------


def number_to_json(x):
    """A plain number as JSON has it, or as text if infinite or NaN."""
    return repr(x) if isinstance(x, float) and not math.isfinite(x) else x


def number_from_json(x):
    if isinstance(x, dict):
        return _old_expression(x, {}).value
    return float(x) if isinstance(x, str) else x


class NodeSerializer(Serializer):
    """Saves one kind of node.  Other nodes are referred to by their keys in
    the file (`_node_key`), and are in `built` by the time of loading."""

    @classmethod
    def from_dict(cls, d, built):
        raise NotImplementedError


class ConstantSerializer(NodeSerializer):
    tag = "constant"
    matches_type = Constant

    @classmethod
    def to_dict(cls, node):
        return {"tag": cls.tag, "value": number_to_json(node.value)}

    @classmethod
    def from_dict(cls, d, built):
        return Constant(number_from_json(d["value"]))


class OperationSerializer(NodeSerializer):
    tag = "operation"
    matches_type = Operation

    @classmethod
    def to_dict(cls, node):
        return {"tag": cls.tag, "name": node.name, "args": [_node_key(a) for a in node.args]}

    @classmethod
    def from_dict(cls, d, built):
        return Operation(d["name"], [built[key] for key in d["args"]])


class NoiseNodeSerializer(NodeSerializer):
    tag = "noise"
    matches_type = NoiseNode

    @classmethod
    def to_dict(cls, node):
        law_serializer = serializer_for_obj(node.law, accept=LawSerializer)
        return {"tag": cls.tag, "law": law_serializer.tag,
                "params": law_serializer.to_dict(node.params)}

    @classmethod
    def from_dict(cls, d, built):
        if d["law"] not in Serializer.subclasses:
            raise ValueError(f"Unknown law in file: {d['law']!r}")
        law_serializer = serializer_for_tag(LawSerializer, d["law"])
        params = law_serializer.from_dict(d["params"], built)
        # Before version 11, truncation was among the parameters
        names = {f.name for f in dataclasses.fields(law_serializer.law.Params)}
        ends = [params.pop(end, default) if end not in names else default
                for end, default in (("low", -math.inf), ("high", math.inf))]
        ends = [end.value if isinstance(end, Constant) else end for end in ends]
        return bounded(NoiseNode(law_serializer.law, **params), *ends)


# ----------------------------------------------------------------------------
# Files before version 13
# ----------------------------------------------------------------------------


_NO_LATENTS = (
    "This file has latent variables pinned by equations, which are no longer "
    "supported; `NoisyFloat.observe` expresses the same thing")

_OLD_CONSTANTS = {
    "NaN": lambda d: math.nan,
    "Infinity": lambda d: math.inf,
    "NegativeInfinity": lambda d: -math.inf,
    "Boolean": lambda d: d["value"],
    "Float": lambda d: float(d["value"]),
    "Rational": lambda d: d["p"] if d["q"] == 1 else d["p"] / d["q"],
}

_OLD_OPERATIONS = {
    "Abs": "absolute", "Add": "add", "Pow": "power", "exp": "exp", "log": "log",
    "floor": "floor", "And": "and", "Or": "or", "Not": "not", "Eq": "equal",
    "Ne": "not_equal", "StrictLessThan": "less", "LessThan": "less_equal",
    "StrictGreaterThan": "greater", "GreaterThan": "greater_equal",
}


def _old_expression(d, built):
    """The node for an expression in a file before version 13."""
    tag = d["tag"]
    if tag == "Symbol":
        if d["name"] not in built:
            raise ValueError(f"Unresolved symbol in serialized expression: {d['name']!r}")
        return built[d["name"]]
    if tag in _OLD_CONSTANTS:
        return Constant(_OLD_CONSTANTS[tag](d))
    if tag == "Piecewise":
        # Pairs of a value and its condition, of which the first to hold counts
        node = Constant(math.nan)
        for pair in reversed(d["args"]):
            value, condition = (_old_expression(a, built) for a in pair["args"])
            node = operate("where", condition, value, node)
        return node
    if tag != "Mul" and tag not in _OLD_OPERATIONS:
        raise ValueError(f"Unknown or disallowed expression type in file: {tag!r}")
    args = [_old_expression(a, built) for a in d["args"]]
    if tag == "Mul":
        product = args[0]
        for arg in args[1:]:
            product = operate("multiply", product, arg)
        return product
    return operate(_OLD_OPERATIONS[tag], *args)


def _old_node(d, built):
    """A node other than noise in a file before version 13."""
    if d["tag"] == "latent" or d.get("constraints"):
        raise ValueError(_NO_LATENTS)
    return _old_expression(d["definition"], built)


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
        return {name: {"node": _node_key(v)} if isinstance(v, Node) else number_to_json(v)
                for name, v in params.as_dict().items()}

    @classmethod
    def from_dict(cls, d, built):
        """The parameters by name, as `NoiseNode` accepts them."""
        def param(v):
            if not isinstance(v, dict):
                return number_from_json(v)
            return built[v["node"]] if "node" in v else _old_expression(v, built)

        return {name: param(v) for name, v in d.items()}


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
    def from_dict(cls, d, built, tables):
        raise NotImplementedError


def _source_name(d, built):
    """The name of the noise node that a one-source factor is about."""
    return built[d["source"] if "source" in d else d["symbol"]].name


class LinearSerializer(FactorSerializer):
    tag = "linear"
    factor_type = Linear

    @classmethod
    def to_dict(cls, factor, tables):
        return {
            "terms": dict(factor.terms),
            "low": number_to_json(factor.low),
            "high": number_to_json(factor.high),
        }

    @classmethod
    def from_dict(cls, d, built, tables):
        return Linear({built[name].name: sign for name, sign in d["terms"].items()},
                      float(number_from_json(d["low"])),
                      float(number_from_json(d["high"])))


class RangeSerializer(FactorSerializer):
    tag = "range"
    factor_type = Range

    @classmethod
    def to_dict(cls, factor, tables):
        return {"source": factor.name,
                "low": number_to_json(factor.low), "high": number_to_json(factor.high)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Range(_source_name(d, built), number_from_json(d["low"]),
                     number_from_json(d["high"]))


class PriorSerializer(FactorSerializer):
    tag = "prior"
    factor_type = Prior

    @classmethod
    def to_dict(cls, factor, tables):
        return {"source": factor.name, "start": factor.start,
                "table": tables.add(factor.weights_table)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Prior(_source_name(d, built), d["start"], tables[d["table"]])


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
            else {"obs": arr[i]._obs, "root": _node_key(arr[i]._root)}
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
            "root": _node_key(obj._root),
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

def node_from_dict(d, built):
    if d["tag"] in ("latent", "derived"):
        return _old_node(d, built)
    if d["tag"] not in Serializer.subclasses:
        raise ValueError(f"Unknown kind of node in file: {d['tag']!r}")
    return serializer_for_tag(NodeSerializer, d["tag"]).from_dict(d, built)

def node_to_dict(node):
    cls = serializer_for_obj(node, NodeSerializer)
    return cls.to_dict(node)

def _node_key(node):
    """What a node is called in the file, stable within a save() call."""
    return node.name if isinstance(node, NoiseNode) else f"node_{id(node)}"

def serializer_for_obj(obj, accept=Serializer):
    for serializer in Serializer.subclasses.values():
        if serializer.matches(obj):
            return util.require_subclass(accept, serializer)
    name = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    raise TypeError(f"Cannot find serializer for type {name!r}")

def serializer_for_tag(accept, tag):
    result = Serializer.subclasses[tag]
    return util.require_subclass(accept, result)

def group_to_dict(group, tables):
    return {
        "members": list(group.nodes),
        "factors": [factor_to_dict(factor, tables) for factor in group.factors],
    }

def group_from_dict(d, built, tables):
    if "factors" in d:
        factors = [factor_from_dict(f, built, tables) for f in d["factors"]]
    else:
        # Version 9: sums only, without a tag
        factors = [LinearSerializer.from_dict(f, built, tables) for f in d["facts"]]
    members = [built[name] for name in
               d.get("members") or {name for f in d["facts"] for name in f["terms"]}]
    # Ranges that a file before version 11 had among a member's parameters
    factors += [f for node in members if node.group is not None for f in node.group.factors]
    return Group(members, factors)

def factor_to_dict(factor, tables):
    cls = serializer_for_obj(factor, FactorSerializer)
    return {"tag": cls.tag, **cls.to_dict(factor, tables)}

def factor_from_dict(d, built, tables):
    tag = d["tag"]
    if tag not in Serializer.subclasses:
        raise ValueError(f"Unknown kind of factor in file: {tag!r}")
    return serializer_for_tag(FactorSerializer, tag).from_dict(d, built, tables)

def save(path, container):
    """Save a NoisyValue, ndarray of NoisyValues, or list/tuple of either to a JSON file."""
    serializer = serializer_for_obj(container, accept=ContainerSerializer)
    flat = serializer.children(container)
    consolidated = consolidate(*flat)
    container = serializer.rebuild(container, iter(consolidated))

    nodes = walk(*(v._root for v in serializer.children(container)))
    groups = groups_of(nodes)
    # Two reads of one source are two nodes with one key, of which one is saved
    members = (node for group in groups for node in group.nodes.values())
    nodes = {_node_key(node): node for node in (*members, *nodes)}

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

    built = {}  # key in the file -> Node
    for key in _in_order(doc["nodes"]):
        built[key] = node_from_dict(doc["nodes"][key], built)

    tables = Tables(doc.get("tables", []))
    for group in doc.get("groups", []):
        group_from_dict(group, built, tables).attach()

    return container_from_dict(ContainerSerializer, doc["container"], built)


def _in_order(nodes):
    """The keys of saved nodes, each after those it refers to."""
    def referred(d):
        return (*d.get("deps", ()), *d.get("args", ()), *(
            p["node"] for p in d.get("params", {}).values()
            if isinstance(p, dict) and "node" in p))

    ordered, seen = [], set()
    stack = [(key, False) for key in reversed(nodes)]
    while stack:
        key, finished = stack.pop()
        if finished:
            ordered.append(key)
        elif key not in seen:
            seen.add(key)
            stack.append((key, True))
            stack.extend((dep, False) for dep in referred(nodes[key]))
    return ordered
