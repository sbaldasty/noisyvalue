"""File I/O for NoisyValue containers."""

import json
import math

import numpy as np
import pandas as pd
import scipy.sparse

from . import util
from .contingency import NoisyContingencyTable
from .core import NoisyFloat, NoisyInt, NoisyBool
from .factors import Conditional, Flat, Likelihood, Linear, Prior, Range, Suppressed
from .graph import Constant, Draw, Node, Operation, Unknown, walk
from .blocks import Block, Layout, SharedSize
from .groups import Group, groups_of
from .nested import Nested, Unit
from .laws import Binomial, DiscreteGaussian, DiscreteLaplace, Gaussian, Laplace
from .laws import Tabulated
from .pandas import NoisyBoolArray, NoisyFloatArray, NoisyIntArray


# Files of other versions are refused.  A file has the graph node by node, the
# groups of unknowns with their factors, the large arrays that those refer to,
# the layouts of groups that are blocks, and the container.
VERSION = 20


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


class UnknownSerializer(NodeSerializer):
    """What is known about it is in its group."""

    tag = "unknown"
    matches_type = Unknown

    @classmethod
    def to_dict(cls, node):
        return {"tag": cls.tag}

    @classmethod
    def from_dict(cls, d, built):
        return Unknown()


class DrawSerializer(NodeSerializer):
    tag = "draw"
    matches_type = Draw

    @classmethod
    def to_dict(cls, node):
        law_serializer = serializer_for_obj(node.law, accept=LawSerializer)
        return {"tag": cls.tag, "law": law_serializer.tag,
                "params": {
                    name: {"node": _node_key(v)} if isinstance(v, Node) else number_to_json(v)
                    for name, v in node.params.as_dict().items()},
                "low": number_to_json(node.low), "high": number_to_json(node.high)}

    @classmethod
    def from_dict(cls, d, built):
        params = {name: built[v["node"]] if isinstance(v, dict) else number_from_json(v)
                  for name, v in d["params"].items()}
        return Draw(law_for_tag(d["law"]), low=number_from_json(d["low"]),
                    high=number_from_json(d["high"]), **params)


# ----------------------------------------------------------------------------
# Law serializers
# ----------------------------------------------------------------------------


class LawSerializer(Serializer):
    """Names a law in files; its parameters are saved by name.

    Defining a subclass with a `tag` and a `law` registers it, which is all
    another project needs to save and load values using its own law; the
    module defining it must be imported before loading.  Laws are matched
    exactly, so a subclass of a law needs a serializer of its own.
    """

    law = None

    @classmethod
    def matches(cls, obj):
        return obj is cls.law


def law_for_tag(tag):
    if tag not in Serializer.subclasses:
        raise ValueError(f"Unknown law in file: {tag!r}")
    return serializer_for_tag(LawSerializer, tag).law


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


class TabulatedSerializer(LawSerializer):
    tag = "tabulated"
    law = Tabulated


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


def _law_to_dict(factor, tables):
    """The law of a factor, whose parameters are numbers or arrays."""
    return {"law": serializer_for_obj(factor.law, accept=LawSerializer).tag,
            "params": {
                name: {"table": tables.add(v)} if isinstance(v, np.ndarray) else number_to_json(v)
                for name, v in factor.params.as_dict().items()}}


def _law_from_dict(d, tables):
    law = law_for_tag(d["law"])
    return law, law.Params(**{
        name: tables[v["table"]] if isinstance(v, dict) else number_from_json(v)
        for name, v in d["params"].items()})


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
        return {"unknown": factor.name,
                "low": number_to_json(factor.low), "high": number_to_json(factor.high)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Range(built[d["unknown"]].name, number_from_json(d["low"]),
                     number_from_json(d["high"]))


class PriorSerializer(FactorSerializer):
    tag = "prior"
    factor_type = Prior

    @classmethod
    def to_dict(cls, factor, tables):
        return {"unknown": factor.name, **_law_to_dict(factor, tables)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Prior(built[d["unknown"]].name, *_law_from_dict(d, tables))


class ConditionalSerializer(FactorSerializer):
    tag = "conditional"
    factor_type = Conditional

    @classmethod
    def to_dict(cls, factor, tables):
        return {"unknown": factor.name, "given": factor.given, "first": factor.first,
                "table": tables.add(factor.table)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Conditional(built[d["unknown"]].name, built[d["given"]].name, d["first"],
                           tables[d["table"]])


class FlatSerializer(FactorSerializer):
    tag = "flat"
    factor_type = Flat

    @classmethod
    def to_dict(cls, factor, tables):
        return {"unknown": factor.name}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Flat(built[d["unknown"]].name)


class LikelihoodSerializer(FactorSerializer):
    tag = "likelihood"
    factor_type = Likelihood

    @classmethod
    def to_dict(cls, factor, tables):
        return {"unknown": factor.name, "obs": number_to_json(factor.obs),
                **_law_to_dict(factor, tables)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Likelihood(built[d["unknown"]].name, number_from_json(d["obs"]),
                          *_law_from_dict(d, tables))


class SuppressedSerializer(FactorSerializer):
    tag = "suppressed"
    factor_type = Suppressed

    @classmethod
    def to_dict(cls, factor, tables):
        return {"unknown": factor.name, "cutoff": number_to_json(factor.cutoff),
                **_law_to_dict(factor, tables)}

    @classmethod
    def from_dict(cls, d, built, tables):
        return Suppressed(built[d["unknown"]].name, number_from_json(d["cutoff"]),
                          *_law_from_dict(d, tables))


# ----------------------------------------------------------------------------
# Container serializers
# ----------------------------------------------------------------------------


class ContainerSerializer(Serializer):
    @classmethod
    def children(cls, obj):
        """NoisyValue leaves contained in obj, in the order of to_dict()."""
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
    if d["tag"] not in Serializer.subclasses:
        raise ValueError(f"Unknown kind of node in file: {d['tag']!r}")
    return serializer_for_tag(NodeSerializer, d["tag"]).from_dict(d, built)

def node_to_dict(node):
    cls = serializer_for_obj(node, NodeSerializer)
    return cls.to_dict(node)

def _node_key(node):
    """What a node is called in the file, stable within a save() call."""
    return node.name if isinstance(node, (Unknown, Draw)) else f"node_{id(node)}"

def serializer_for_obj(obj, accept=Serializer):
    for serializer in Serializer.subclasses.values():
        if serializer.matches(obj):
            return util.require_subclass(accept, serializer)
    name = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    raise TypeError(f"Cannot find serializer for type {name!r}")

def serializer_for_tag(accept, tag):
    result = Serializer.subclasses[tag]
    return util.require_subclass(accept, result)

def group_to_dict(group, tables, layouts):
    if isinstance(group, Nested):
        return {
            "units": [{**group_to_dict(unit.group, tables, layouts),
                       "positions": list(unit.positions),
                       "offsets": [number_to_json(o) for o in unit.offsets]}
                      for unit in group.units],
            "parents": group.parents.tolist(),
            "extra": group.extra.tolist(),
            "base": group.placeholder.name,
        }
    if group.layout is not None:
        return {
            "layout": layouts.setdefault(group.layout, len(layouts)),
            "base": group.base,
            "members": {name: group.position(name) for name in group.nodes},
            "obs": np.asarray(group.obs).tolist(),
            "totals": np.asarray(group.totals).tolist(),
            **({} if group.prior_of_all is None else {"prior": {
                "weights": tables.add(group.prior_of_all.weights),
                "first": group.prior_of_all.first,
                "tables": tables.add(group.prior_of_all.tables),
                "kinds": group.kinds.tolist()}}),
        }
    return {
        "members": list(group.nodes),
        "factors": [factor_to_dict(factor, tables) for factor in group.factors],
    }

def group_from_dict(d, built, tables, layouts):
    if "units" in d:
        return Nested(
            [Unit(group_from_dict(unit, built, tables, layouts),
                  tuple(unit["positions"]), tuple(unit["offsets"]))
             for unit in d["units"]], d["parents"], d["extra"], d["base"])
    if "layout" in d:
        prior = d.get("prior")
        block = Block(layouts[d["layout"]], np.array(d["obs"]), np.array(d["totals"], dtype=float),
                      base=d["base"], **({} if prior is None else dict(
                          prior=SharedSize(tables[prior["weights"]], prior["first"],
                                           tables[prior["tables"]]),
                          kinds=prior["kinds"])))
        for name, position in d["members"].items():
            block.place(built[name], position)
        return block
    return Group([built[name] for name in d["members"]],
                 [factor_from_dict(f, built, tables) for f in d["factors"]])

def layout_to_dict(layout):
    sums = layout.sums
    return {
        "size": layout.size,
        "law": serializer_for_obj(layout.law, accept=LawSerializer).tag,
        "measured": layout.measured.tolist(),
        "scales": layout.scales.tolist(),
        "sums": {"signs": sums.data.tolist(), "members": sums.indices.tolist(),
                 "ends": sums.indptr.tolist()},
    }

def layout_from_dict(d):
    sums = d["sums"]
    return Layout(d["size"], law_for_tag(d["law"]), d["measured"], d["scales"], scipy.sparse.csr_array(
        (sums["signs"], sums["members"], sums["ends"]),
        shape=(len(sums["ends"]) - 1, d["size"])))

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
    nodes = walk(*(v._root for v in serializer.children(container)))
    groups = groups_of(nodes)
    # Two reads of one cell are two nodes with one key, of which one is saved
    members = (node for group in groups for node in group.nodes.values())
    nodes = {_node_key(node): node for node in (*members, *nodes)}

    tables = Tables()
    layouts = {}        # Layout -> its position in the file
    doc = {
        "version": VERSION,
        "nodes": {name: node_to_dict(node) for name, node in nodes.items()},
        "groups": [group_to_dict(group, tables, layouts) for group in groups],
        "layouts": [layout_to_dict(layout) for layout in layouts],
        "tables": tables.to_list(),
        "container": serializer.to_dict(container),
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)


def load(path):
    """Load a container saved by save()."""
    with open(path) as f:
        doc = json.load(f)
    if doc.get("version") != VERSION:
        raise ValueError(f"Unsupported file version: {doc.get('version')!r}")

    built = {}  # key in the file -> Node
    for key in _in_order(doc["nodes"]):
        built[key] = node_from_dict(doc["nodes"][key], built)

    tables = Tables(doc["tables"])
    layouts = [layout_from_dict(d) for d in doc["layouts"]]
    for group in doc["groups"]:
        group_from_dict(group, built, tables, layouts).attach()

    return container_from_dict(ContainerSerializer, doc["container"], built)


def _in_order(nodes):
    """The keys of saved nodes, each after those it refers to."""
    def referred(d):
        return (*d.get("args", ()), *(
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
