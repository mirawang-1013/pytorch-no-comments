



import dataclasses

import functools

import importlib

import importlib.metadata

import json

import sys

import threading

import types

import warnings

from collections import defaultdict, deque, namedtuple, OrderedDict

from collections.abc import Hashable, Iterable, Mapping, Sequence

from enum import Enum

from typing import (

    Any,

    Callable,

    cast,

    ClassVar,

    Final,

    Generic,

    NoReturn,

    Optional,

    overload,

    Protocol,

    TypeVar,

    Union,

)

from typing_extensions import deprecated, NamedTuple, Self



from torch.torch_version import TorchVersion as _TorchVersion





__all__ = [

    "PyTree",

    "Context",

    "FlattenFunc",

    "UnflattenFunc",

    "DumpableContext",

    "ToDumpableContextFn",

    "FromDumpableContextFn",

    "TreeSpec",

    "LeafSpec",

    "keystr",

    "key_get",

    "register_pytree_node",

    "tree_is_leaf",

    "tree_flatten",

    "tree_flatten_with_path",

    "tree_unflatten",

    "tree_iter",

    "tree_leaves",

    "tree_leaves_with_path",

    "tree_structure",

    "tree_map",

    "tree_map_with_path",

    "tree_map_",

    "tree_map_only",

    "tree_map_only_",

    "tree_all",

    "tree_any",

    "tree_all_only",

    "tree_any_only",

    "treespec_dumps",

    "treespec_loads",

    "treespec_pprint",

    "is_namedtuple",

    "is_namedtuple_class",

    "is_namedtuple_instance",

    "is_structseq",

    "is_structseq_class",

    "is_structseq_instance",

]





T = TypeVar("T")

S = TypeVar("S")

U = TypeVar("U")

R = TypeVar("R")





DEFAULT_TREESPEC_SERIALIZATION_PROTOCOL = 1

NO_SERIALIZED_TYPE_NAME_FOUND = "NO_SERIALIZED_TYPE_NAME_FOUND"





class KeyEntry(Protocol):

    def __hash__(self) -> int: ...



    def __eq__(self, other: object) -> bool: ...



    def __str__(self) -> str: ...



    def get(self, parent: Any) -> Any: ...





class EnumEncoder(json.JSONEncoder):

    def default(self, obj: object) -> Union[str, dict[str, Any]]:

        if isinstance(obj, Enum):

            return {

                "__enum__": True,

                "fqn": f"{obj.__class__.__module__}:{obj.__class__.__qualname__}",

                "name": obj.name,

            }

        return cast(str, super().default(obj))





Context = Any

PyTree = Any

FlattenFunc = Callable[[PyTree], tuple[list[Any], Context]]

UnflattenFunc = Callable[[Iterable[Any], Context], PyTree]

DumpableContext = Any                          

ToDumpableContextFn = Callable[[Context], DumpableContext]

FromDumpableContextFn = Callable[[DumpableContext], Context]

ToStrFunc = Callable[["TreeSpec", list[str]], str]

MaybeFromStrFunc = Callable[[str], Optional[tuple[Any, Context, str]]]

KeyPath = tuple[KeyEntry, ...]

FlattenWithKeysFunc = Callable[[PyTree], tuple[list[tuple[KeyEntry, Any]], Any]]





                                

                                                                           

                                                                      

               

                                                                   

                                                                         

                                     

                                                          

                                                                      

class NodeDef(NamedTuple):

    type: type[Any]

    flatten_fn: FlattenFunc

    unflatten_fn: UnflattenFunc

    flatten_with_keys_fn: Optional[FlattenWithKeysFunc]





_NODE_REGISTRY_LOCK = threading.RLock()

SUPPORTED_NODES: dict[type[Any], NodeDef] = {}





                                        

                                                         

                                                                                              

                                                                                       

                                   

                                                                                  

                                                 

class _SerializeNodeDef(NamedTuple):

    typ: type[Any]

    serialized_type_name: str

    to_dumpable_context: Optional[ToDumpableContextFn]

    from_dumpable_context: Optional[FromDumpableContextFn]





SUPPORTED_SERIALIZED_TYPES: dict[type[Any], _SerializeNodeDef] = {}

SERIALIZED_TYPE_TO_PYTHON_TYPE: dict[str, type[Any]] = {}



                                                                            

                                                                                

                                                                               

_optree_minimum_version = _TorchVersion("0.13.0")

try:

    _optree_version = importlib.metadata.version("optree")

except importlib.metadata.PackageNotFoundError:

                             

    _cxx_pytree_dynamo_traceable = _cxx_pytree_exists = False

    _optree_version = _TorchVersion("0.0.0a0")

else:

    _optree_version = _TorchVersion(_optree_version)

    if _optree_version < _optree_minimum_version:

                                                                

                                                   

                                                                     

                                                                             

        _cxx_pytree_dynamo_traceable = _cxx_pytree_exists = False

    else:

        _cxx_pytree_dynamo_traceable = _cxx_pytree_exists = True



_cxx_pytree_imported = False

_cxx_pytree_pending_imports: list[Any] = []





def register_pytree_node(

    cls: type[Any],

    flatten_fn: FlattenFunc,

    unflatten_fn: UnflattenFunc,

    *,

    serialized_type_name: Optional[str] = None,

    to_dumpable_context: Optional[ToDumpableContextFn] = None,

    from_dumpable_context: Optional[FromDumpableContextFn] = None,

    flatten_with_keys_fn: Optional[FlattenWithKeysFunc] = None,

) -> None:

    

    with _NODE_REGISTRY_LOCK:

        if cls in SUPPORTED_NODES:

            raise ValueError(f"{cls} is already registered as pytree node.")



    _private_register_pytree_node(

        cls,

        flatten_fn,

        unflatten_fn,

        serialized_type_name=serialized_type_name,

        to_dumpable_context=to_dumpable_context,

        from_dumpable_context=from_dumpable_context,

        flatten_with_keys_fn=flatten_with_keys_fn,

    )



    if not _cxx_pytree_exists:

        return



    if _cxx_pytree_imported:

        from . import _cxx_pytree as cxx



        cxx._private_register_pytree_node(

            cls,

            flatten_fn,

            unflatten_fn,

            serialized_type_name=serialized_type_name,

            to_dumpable_context=to_dumpable_context,

            from_dumpable_context=from_dumpable_context,

        )

    else:

        args = (cls, flatten_fn, unflatten_fn)

        kwargs = {

            "serialized_type_name": serialized_type_name,

            "to_dumpable_context": to_dumpable_context,

            "from_dumpable_context": from_dumpable_context,

        }

        _cxx_pytree_pending_imports.append((args, kwargs))





def register_dataclass(

    cls: type[Any],

    *,

    field_names: Optional[list[str]] = None,

    drop_field_names: Optional[list[str]] = None,

    serialized_type_name: Optional[str] = None,

) -> None:

    

    drop_field_names = drop_field_names or []



    if not dataclasses.is_dataclass(cls):

        if field_names is None:

            raise ValueError(

                "field_names must be specified with a list of all fields used to "

                f"initialize {cls}, as it is not a dataclass."

            )

    elif field_names is None:

        field_names = [f.name for f in dataclasses.fields(cls) if f.init]

    else:

        dataclass_init_fields = {f.name for f in dataclasses.fields(cls) if f.init}

        dataclass_init_fields.difference_update(drop_field_names)



        if dataclass_init_fields != set(field_names):

            error_msg = "field_names does not include all dataclass fields.\n"



            if missing := dataclass_init_fields - set(field_names):

                error_msg += (

                    f"Missing fields in `field_names`: {missing}. If you want "

                    "to include these fields in the pytree, please add them "

                    "to `field_names`, otherwise please add them to "

                    "`drop_field_names`.\n"

                )



            if unexpected := set(field_names) - dataclass_init_fields:

                error_msg += (

                    f"Unexpected fields in `field_names`: {unexpected}. "

                    "Please remove these fields, or add them to `drop_field_names`.\n"

                )



            raise ValueError(error_msg)



    def _flatten_fn(obj: Any) -> tuple[list[Any], Context]:

        flattened = []

        flat_names = []

        none_names = []

        for name in field_names:

            val = getattr(obj, name)

            if val is not None:

                flattened.append(val)

                flat_names.append(name)

            else:

                none_names.append(name)

        return flattened, [flat_names, none_names]



    def _unflatten_fn(values: Iterable[Any], context: Context) -> Any:

        flat_names, none_names = context

        return cls(**dict(zip(flat_names, values)), **dict.fromkeys(none_names))



    def _flatten_fn_with_keys(obj: Any) -> tuple[list[Any], Context]:

        flattened, (flat_names, _none_names) = _flatten_fn(obj)                      

        return [(GetAttrKey(k), v) for k, v in zip(flat_names, flattened)], flat_names



    _private_register_pytree_node(

        cls,

        _flatten_fn,

        _unflatten_fn,

        serialized_type_name=serialized_type_name,

        flatten_with_keys_fn=_flatten_fn_with_keys,

    )





CONSTANT_NODES: set[type] = set()





def register_constant(cls: type[Any]) -> None:

    

    if cls.__eq__ is object.__eq__:                                    

        raise TypeError(

            "register_constant(cls) expects `cls` to have a non-default `__eq__` implementation."

        )



                                                                               

                                                                      

    if cls.__hash__ is None:                                    

        raise TypeError(

            "register_constant(cls) expects `cls` to have a non-default `__hash__` implementation."

        )



    def _flatten(x):                                

        return [], ConstantNode(x)



    def _unflatten(_, context):                                

        return context.value



    def _flatten_with_keys(x):                                

        return [], ConstantNode(x)



    with _NODE_REGISTRY_LOCK:

        _private_register_pytree_node(

            cls,

            _flatten,

            _unflatten,

            flatten_with_keys_fn=_flatten_with_keys,

        )

        CONSTANT_NODES.add(cls)





def is_constant_class(cls: type[Any]) -> bool:

    return isinstance(cls, type) and cls in CONSTANT_NODES





@dataclasses.dataclass(frozen=True)

class ConstantNode:

    value: Any





def _is_constant_holder(spec: "TreeSpec") -> bool:

    

    return isinstance(spec.context, ConstantNode)





def _retrieve_constant(spec: "TreeSpec") -> Any:

    

    assert _is_constant_holder(spec)

    return tree_unflatten([], spec)





def _register_namedtuple(

    cls: type[Any],

    *,

    serialized_type_name: str,

) -> None:

    

    _private_register_pytree_node(

        cls,

        _namedtuple_flatten,

        _namedtuple_unflatten,

        serialized_type_name=serialized_type_name,

        to_dumpable_context=_namedtuple_serialize,

        from_dumpable_context=_namedtuple_deserialize,

        flatten_with_keys_fn=_namedtuple_flatten_with_keys,

    )





@deprecated(

    "`torch.utils._pytree._register_pytree_node` is deprecated. "

    "Please use `torch.utils._pytree.register_pytree_node` instead.",

    category=FutureWarning,

)

def _register_pytree_node(

    cls: type[Any],

    flatten_fn: FlattenFunc,

    unflatten_fn: UnflattenFunc,

    to_str_fn: Optional[ToStrFunc] = None,              

    maybe_from_str_fn: Optional[MaybeFromStrFunc] = None,              

    *,

    serialized_type_name: Optional[str] = None,

    to_dumpable_context: Optional[ToDumpableContextFn] = None,

    from_dumpable_context: Optional[FromDumpableContextFn] = None,

    flatten_with_keys_fn: Optional[FlattenWithKeysFunc] = None,

) -> None:

    

    if to_str_fn is not None or maybe_from_str_fn is not None:

        warnings.warn(

            "`to_str_fn` and `maybe_from_str_fn` is deprecated. "

            "Please use `to_dumpable_context` and `from_dumpable_context` instead.",

            FutureWarning,

            stacklevel=2,

        )



    _private_register_pytree_node(

        cls,

        flatten_fn,

        unflatten_fn,

        serialized_type_name=serialized_type_name,

        to_dumpable_context=to_dumpable_context,

        from_dumpable_context=from_dumpable_context,

        flatten_with_keys_fn=flatten_with_keys_fn,

    )





def _deregister_pytree_node(

    cls: type[Any],

) -> None:

    

    with _NODE_REGISTRY_LOCK:

        del SUPPORTED_NODES[cls]

        node_def = SUPPORTED_SERIALIZED_TYPES[cls]

        del SERIALIZED_TYPE_TO_PYTHON_TYPE[node_def.serialized_type_name]

        del SUPPORTED_SERIALIZED_TYPES[cls]

        CONSTANT_NODES.discard(cls)





def _private_register_pytree_node(

    cls: type[Any],

    flatten_fn: FlattenFunc,

    unflatten_fn: UnflattenFunc,

    *,

    serialized_type_name: Optional[str] = None,

    to_dumpable_context: Optional[ToDumpableContextFn] = None,

    from_dumpable_context: Optional[FromDumpableContextFn] = None,

    flatten_with_keys_fn: Optional[FlattenWithKeysFunc] = None,

) -> None:

    

    with _NODE_REGISTRY_LOCK:

        if cls in SUPPORTED_NODES:

                                                                                

            warnings.warn(

                f"{cls} is already registered as pytree node. "

                "Overwriting the previous registration.",

            )



        node_def = NodeDef(cls, flatten_fn, unflatten_fn, flatten_with_keys_fn)

        SUPPORTED_NODES[cls] = node_def



        if (to_dumpable_context is None) ^ (from_dumpable_context is None):

            raise ValueError(

                f"Both to_dumpable_context and from_dumpable_context for {cls} must "

                "be None or registered."

            )



        if serialized_type_name is None:

            serialized_type_name = NO_SERIALIZED_TYPE_NAME_FOUND



        serialize_node_def = _SerializeNodeDef(

            cls,

            serialized_type_name,

            to_dumpable_context,

            from_dumpable_context,

        )

        SUPPORTED_SERIALIZED_TYPES[cls] = serialize_node_def

        SERIALIZED_TYPE_TO_PYTHON_TYPE[serialized_type_name] = cls





@dataclasses.dataclass(frozen=True)

class SequenceKey(Generic[T]):

    idx: int



    def __str__(self) -> str:

        return f"[{self.idx!r}]"



    def get(self, sequence: Sequence[T]) -> T:

        return sequence[self.idx]





K = TypeVar("K", bound=Hashable)





@dataclasses.dataclass(frozen=True)

class MappingKey(Generic[K, T]):

    key: K



    def __str__(self) -> str:

        return f"[{self.key!r}]"



    def get(self, mapping: Mapping[K, T]) -> T:

        return mapping[self.key]





@dataclasses.dataclass(frozen=True)

class GetAttrKey:

    name: str



    def __str__(self) -> str:

        return f".{self.name}"



    def get(self, obj: Any) -> Any:

        return getattr(obj, self.name)





                                                                         

def is_namedtuple(obj: Union[object, type]) -> bool:

    

    cls = obj if isinstance(obj, type) else type(obj)

    return is_namedtuple_class(cls)





                                                                         

def is_namedtuple_class(cls: type) -> bool:

    

    return (

        isinstance(cls, type)

        and issubclass(cls, tuple)

        and isinstance(getattr(cls, "_fields", None), tuple)

        and all(type(field) is str for field in cls._fields)                              

        and callable(getattr(cls, "_make", None))

        and callable(getattr(cls, "_asdict", None))

    )





                                                                         

def is_namedtuple_instance(obj: object) -> bool:

    

    return is_namedtuple_class(type(obj))





_T_co = TypeVar("_T_co", covariant=True)





                                                                         

class structseq(tuple[_T_co, ...]):

    



    __slots__: ClassVar[tuple[()]] = ()



    n_fields: Final[int]                      

    n_sequence_fields: Final[int]                      

    n_unnamed_fields: Final[int]                      



    def __init_subclass__(cls) -> NoReturn:

        

        raise TypeError("type 'structseq' is not an acceptable base type")



    def __new__(

        cls: type[Self],

        sequence: Iterable[_T_co],

        dict: dict[str, Any] = ...,

    ) -> Self:

        raise NotImplementedError





                                                                         

def is_structseq(obj: Union[object, type]) -> bool:

    

    cls = obj if isinstance(obj, type) else type(obj)

    return is_structseq_class(cls)





                                                                     

Py_TPFLAGS_BASETYPE: int = 1 << 10





                                                                         

def is_structseq_class(cls: type) -> bool:

    

    return (

        isinstance(cls, type)

                                                                                    

        and cls.__bases__ == (tuple,)

                                        

        and isinstance(getattr(cls, "n_fields", None), int)

        and isinstance(getattr(cls, "n_sequence_fields", None), int)

        and isinstance(getattr(cls, "n_unnamed_fields", None), int)

                                                   

        and not bool(cls.__flags__ & Py_TPFLAGS_BASETYPE)                          

    )





                                                                         

def is_structseq_instance(obj: object) -> bool:

    

    return is_structseq_class(type(obj))





def _tuple_flatten(d: tuple[T, ...]) -> tuple[list[T], Context]:

    return list(d), None





def _tuple_flatten_with_keys(

    d: tuple[T, ...],

) -> tuple[list[tuple[KeyEntry, T]], Context]:

    values, context = _tuple_flatten(d)

    return [(SequenceKey(i), v) for i, v in enumerate(values)], context





def _tuple_unflatten(values: Iterable[T], context: Context) -> tuple[T, ...]:

    return tuple(values)





def _list_flatten(d: list[T]) -> tuple[list[T], Context]:

    return d, None





def _list_flatten_with_keys(d: list[T]) -> tuple[list[tuple[KeyEntry, T]], Context]:

    values, context = _list_flatten(d)

    return [(SequenceKey(i), v) for i, v in enumerate(values)], context





def _list_unflatten(values: Iterable[T], context: Context) -> list[T]:

    return list(values)





def _dict_flatten(d: dict[Any, T]) -> tuple[list[T], Context]:

    return list(d.values()), list(d.keys())





def _dict_flatten_with_keys(

    d: dict[Any, T],

) -> tuple[list[tuple[KeyEntry, T]], Context]:

    values, context = _dict_flatten(d)

    return [(MappingKey(k), v) for k, v in zip(context, values)], context





def _dict_unflatten(values: Iterable[T], context: Context) -> dict[Any, T]:

    return dict(zip(context, values))





def _namedtuple_flatten(d: NamedTuple) -> tuple[list[Any], Context]:

    return list(d), type(d)





def _namedtuple_flatten_with_keys(

    d: NamedTuple,

) -> tuple[list[tuple[KeyEntry, Any]], Context]:

    values, context = _namedtuple_flatten(d)

    return (

        [(GetAttrKey(field), v) for field, v in zip(context._fields, values)],

        context,

    )





def _namedtuple_unflatten(values: Iterable[T], context: Context) -> NamedTuple:

    return cast(NamedTuple, context(*values))





def _namedtuple_serialize(context: Context) -> DumpableContext:

    if context not in SUPPORTED_SERIALIZED_TYPES:

        raise NotImplementedError(

            f"Can't serialize TreeSpec of namedtuple class {context} because we "

            "didn't register a serializated_type_name. Please register using "

            "`_register_namedtuple`."

        )



    serialize_node_def = SUPPORTED_SERIALIZED_TYPES[context]

    serialized_type_name = serialize_node_def.serialized_type_name



    if serialized_type_name == NO_SERIALIZED_TYPE_NAME_FOUND:

        raise NotImplementedError(

            f"Can't serialize TreeSpec of namedtuple class {context} because we "

            "couldn't find a serializated_type_name. Please register using "

            "`_register_namedtuple`."

        )

    return serialized_type_name





def _namedtuple_deserialize(dumpable_context: DumpableContext) -> Context:

    if dumpable_context not in SERIALIZED_TYPE_TO_PYTHON_TYPE:

        raise NotImplementedError(

            f"Can't deserialize TreeSpec of namedtuple class {dumpable_context} "

            "because we couldn't find a serializated name."

        )



    typ = SERIALIZED_TYPE_TO_PYTHON_TYPE[dumpable_context]

    return typ





def _ordereddict_flatten(d: OrderedDict[Any, T]) -> tuple[list[T], Context]:

    return list(d.values()), list(d.keys())





def _ordereddict_flatten_with_keys(

    d: OrderedDict[Any, T],

) -> tuple[list[tuple[KeyEntry, T]], Context]:

    values, context = _ordereddict_flatten(d)

    return [(MappingKey(k), v) for k, v in zip(context, values)], context





def _ordereddict_unflatten(

    values: Iterable[T],

    context: Context,

) -> OrderedDict[Any, T]:

    return OrderedDict((key, value) for key, value in zip(context, values))





_odict_flatten = _ordereddict_flatten

_odict_unflatten = _ordereddict_unflatten





def _defaultdict_flatten(d: defaultdict[Any, T]) -> tuple[list[T], Context]:

    values, dict_context = _dict_flatten(d)

    return values, [d.default_factory, dict_context]





def _defaultdict_flatten_with_keys(

    d: defaultdict[Any, T],

) -> tuple[list[tuple[KeyEntry, T]], Context]:

    values, context = _defaultdict_flatten(d)

    _, dict_context = context

    return [(MappingKey(k), v) for k, v in zip(dict_context, values)], context





def _defaultdict_unflatten(

    values: Iterable[T],

    context: Context,

) -> defaultdict[Any, T]:

    default_factory, dict_context = context

    return defaultdict(default_factory, _dict_unflatten(values, dict_context))





def _defaultdict_serialize(context: Context) -> DumpableContext:

    default_factory, dict_context = context

    json_defaultdict = {

        "default_factory_module": default_factory.__module__,

        "default_factory_name": default_factory.__qualname__,

        "dict_context": dict_context,

    }

    return json_defaultdict





def _defaultdict_deserialize(dumpable_context: DumpableContext) -> Context:

    assert isinstance(dumpable_context, dict)

    assert set(dumpable_context) == {

        "default_factory_module",

        "default_factory_name",

        "dict_context",

    }



    default_factory_module = dumpable_context["default_factory_module"]

    default_factory_name = dumpable_context["default_factory_name"]

    assert isinstance(default_factory_module, str)

    assert isinstance(default_factory_name, str)

    module = importlib.import_module(default_factory_module)

    default_factory = getattr(module, default_factory_name)



    dict_context = dumpable_context["dict_context"]

    return [default_factory, dict_context]





def _deque_flatten(d: deque[T]) -> tuple[list[T], Context]:

    return list(d), d.maxlen





def _deque_flatten_with_keys(

    d: deque[T],

) -> tuple[list[tuple[KeyEntry, T]], Context]:

    values, context = _deque_flatten(d)

    return [(SequenceKey(i), v) for i, v in enumerate(values)], context





def _deque_unflatten(values: Iterable[T], context: Context) -> deque[T]:

    return deque(values, maxlen=context)





_private_register_pytree_node(

    tuple,

    _tuple_flatten,

    _tuple_unflatten,

    serialized_type_name="builtins.tuple",

    flatten_with_keys_fn=_tuple_flatten_with_keys,

)

_private_register_pytree_node(

    list,

    _list_flatten,

    _list_unflatten,

    serialized_type_name="builtins.list",

    flatten_with_keys_fn=_list_flatten_with_keys,

)

_private_register_pytree_node(

    dict,

    _dict_flatten,

    _dict_unflatten,

    serialized_type_name="builtins.dict",

    flatten_with_keys_fn=_dict_flatten_with_keys,

)

_private_register_pytree_node(

    namedtuple,                          

    _namedtuple_flatten,

    _namedtuple_unflatten,

    serialized_type_name="collections.namedtuple",

    to_dumpable_context=_namedtuple_serialize,

    from_dumpable_context=_namedtuple_deserialize,

    flatten_with_keys_fn=_namedtuple_flatten_with_keys,

)

_private_register_pytree_node(

    OrderedDict,

    _ordereddict_flatten,

    _ordereddict_unflatten,

    serialized_type_name="collections.OrderedDict",

    flatten_with_keys_fn=_ordereddict_flatten_with_keys,

)

_private_register_pytree_node(

    defaultdict,

    _defaultdict_flatten,

    _defaultdict_unflatten,

    serialized_type_name="collections.defaultdict",

    to_dumpable_context=_defaultdict_serialize,

    from_dumpable_context=_defaultdict_deserialize,

    flatten_with_keys_fn=_defaultdict_flatten_with_keys,

)

_private_register_pytree_node(

    deque,

    _deque_flatten,

    _deque_unflatten,

    serialized_type_name="collections.deque",

    flatten_with_keys_fn=_deque_flatten_with_keys,

)





STANDARD_DICT_TYPES: frozenset[type] = frozenset({dict, OrderedDict, defaultdict})

BUILTIN_TYPES: frozenset[type] = frozenset(

    {

        tuple,

        list,

        dict,

        namedtuple,                          

        OrderedDict,

        defaultdict,

        deque,

    },

)





@deprecated(

    "torch.utils._pytree._is_namedtuple_instance is private and will be removed in a future release. "

    "Please use torch.utils._pytree.is_namedtuple_instance instead.",

    category=FutureWarning,

)

def _is_namedtuple_instance(tree: Any) -> bool:

    return is_namedtuple_instance(tree)





def _get_node_type(tree: Any) -> Any:

    node_type = type(tree)

                                                                     

                                                                            

                                                                               

                                    

    if is_namedtuple_class(node_type):

        return namedtuple

    return node_type





                                                   

def tree_is_leaf(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool:

    

    if is_leaf is not None and is_leaf(tree):

        return True

    return _get_node_type(tree) not in SUPPORTED_NODES





@deprecated(

    "torch.utils._pytree._is_leaf is private and will be removed in a future release. "

    "Please use torch.utils._pytree.tree_is_leaf instead.",

    category=FutureWarning,

)

def _is_leaf(tree: PyTree, is_leaf: Optional[Callable[[PyTree], bool]] = None) -> bool:

    return tree_is_leaf(tree, is_leaf=is_leaf)





                                                            

                                             

                                                                 

                                                       

                                  

@dataclasses.dataclass(init=True, frozen=True, eq=True, repr=False)

class TreeSpec:

    type: Any

    context: Context

    children_specs: list["TreeSpec"]



    num_nodes: int = dataclasses.field(init=False)

    num_leaves: int = dataclasses.field(init=False)

    num_children: int = dataclasses.field(init=False)



    def __post_init__(self) -> None:

        num_nodes = sum((spec.num_nodes for spec in self.children_specs), start=1)

        num_leaves = sum(spec.num_leaves for spec in self.children_specs)

        num_children = len(self.children_specs)

        object.__setattr__(self, "num_nodes", num_nodes)

        object.__setattr__(self, "num_leaves", num_leaves)

        object.__setattr__(self, "num_children", num_children)



    def __repr__(self, indent: int = 0) -> str:

        repr_prefix: str = f"TreeSpec({self.type.__name__}, {self.context}, ["

        children_specs_str: str = ""

        if self.num_children > 0:

            indent += 2

            children_specs_str += self.children_specs[0].__repr__(indent)

            children_specs_str += "," if self.num_children > 1 else ""

            children_specs_str += ",".join(

                [

                    "\n" + " " * indent + child.__repr__(indent)

                    for child in self.children_specs[1:]

                ]

            )

        repr_suffix: str = f"{children_specs_str}])"

        return repr_prefix + repr_suffix



    def __eq__(self, other: PyTree) -> bool:

        if self is other:

            return True

        elif other.__class__ is self.__class__:

            if str(self.type) != str(other.type):

                return False

            if self.context != other.context:

                return False

            elif self.children_specs != other.children_specs:

                return False

            return True

        return NotImplemented



    def is_leaf(self) -> bool:

        return self.num_nodes == 1 and self.num_leaves == 1



    def flatten_up_to(self, tree: PyTree) -> list[PyTree]:

        def helper(treespec: TreeSpec, tree: PyTree, subtrees: list[PyTree]) -> None:

            if treespec.is_leaf():

                subtrees.append(tree)

                return



            node_type = _get_node_type(tree)

            if treespec.type not in BUILTIN_TYPES:

                                                                   

                if node_type != treespec.type:

                    raise ValueError(

                        f"Type mismatch; "

                        f"expected {treespec.type!r}, but got {node_type!r}.",

                    )

                flatten_fn = SUPPORTED_NODES[node_type].flatten_fn

                children, context = flatten_fn(tree)

                if len(children) != treespec.num_children:

                    raise ValueError(

                        f"Node arity mismatch; "

                        f"expected {treespec.num_children}, but got {len(children)}.",

                    )

                if context != treespec.context:

                    raise ValueError(

                        f"Node context mismatch for custom node type {treespec.type!r}.",

                    )

            else:

                                                                         

                                                     

                both_standard_dict = (

                    treespec.type in STANDARD_DICT_TYPES

                    and node_type in STANDARD_DICT_TYPES

                )

                if not both_standard_dict and node_type != treespec.type:

                    raise ValueError(

                        f"Node type mismatch; "

                        f"expected {treespec.type!r}, but got {node_type!r}.",

                    )

                if len(tree) != treespec.num_children:

                    raise ValueError(

                        f"Node arity mismatch; "

                        f"expected {treespec.num_children}, but got {len(tree)}.",

                    )



                if both_standard_dict:

                                                                     

                    dict_context = (

                        treespec.context

                        if treespec.type is not defaultdict

                                                                              

                        else treespec.context[1]

                    )

                    expected_keys = dict_context

                    got_key_set = set(tree)

                    expected_key_set = set(expected_keys)

                    if got_key_set != expected_key_set:

                        missing_keys = expected_key_set.difference(got_key_set)

                        extra_keys = got_key_set.difference(expected_key_set)

                        message = ""

                        if missing_keys:

                            message += f"; missing key(s): {missing_keys}"

                        if extra_keys:

                            message += f"; extra key(s): {extra_keys}"

                        raise ValueError(f"Node keys mismatch{message}.")

                    children = [tree[key] for key in expected_keys]

                else:

                                                

                    flatten_fn = SUPPORTED_NODES[node_type].flatten_fn

                    children, context = flatten_fn(tree)

                    if (

                        node_type is not deque                                         

                    ) and context != treespec.context:

                        raise ValueError(

                            f"Node context mismatch for node type {treespec.type!r}; "

                            f"expected {treespec.context!r}, but got {context!r}.",                            

                        )



            for subtree, subspec in zip(children, treespec.children_specs):

                helper(subspec, subtree, subtrees)



        subtrees: list[PyTree] = []

        helper(self, tree, subtrees)

        return subtrees



    def unflatten(self, leaves: Iterable[Any]) -> PyTree:

        if not isinstance(leaves, (list, tuple)):

            leaves = list(leaves)

        if len(leaves) != self.num_leaves:

            raise ValueError(

                f"treespec.unflatten(leaves): `leaves` has length {len(leaves)} "

                f"but the spec refers to a pytree that holds {self.num_leaves} "

                f"items ({self}).",

            )

        if self.is_leaf():

            return leaves[0]



        unflatten_fn = SUPPORTED_NODES[self.type].unflatten_fn



                                            

        start = 0

        end = 0

        child_pytrees = []

        for child_spec in self.children_specs:

            end += child_spec.num_leaves

            child_pytrees.append(child_spec.unflatten(leaves[start:end]))

            start = end



        return unflatten_fn(child_pytrees, self.context)



    def __hash__(self) -> int:

        node_type = self.type

        if node_type is defaultdict:

            default_factory, dict_context = self.context

            hashable_context = (default_factory, tuple(dict_context))

        elif node_type in (dict, OrderedDict):

            hashable_context = tuple(self.context)

        elif node_type is None or node_type in BUILTIN_TYPES:

            hashable_context = self.context

        elif isinstance(self.context, ConstantNode):

            hashable_context = self.context.value

        else:

                                                                            

                                    

                                                                              

                                                                            

                                    

            hashable_context = None

        return hash((node_type, hashable_context, tuple(self.children_specs)))





                                                                             

                                                                       

                                                                              

                                            

@dataclasses.dataclass(init=True, frozen=True, eq=False, repr=False)

class LeafSpec(TreeSpec):

    type: Any = dataclasses.field(default=None, init=False)

    context: Context = dataclasses.field(default=None, init=False)

    children_specs: list["TreeSpec"] = dataclasses.field(

        default_factory=list, init=False

    )



    def __post_init__(self) -> None:

                                                               

        object.__setattr__(self, "num_nodes", 1)

        object.__setattr__(self, "num_leaves", 1)

        object.__setattr__(self, "num_children", 0)



    def __repr__(self, indent: int = 0) -> str:

        return "*"





                                                                         

                          

_LEAF_SPEC = LeafSpec()





def tree_flatten(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> tuple[list[Any], TreeSpec]:

    



    def helper(node: PyTree, leaves: list[Any]) -> TreeSpec:

        if tree_is_leaf(node, is_leaf=is_leaf):

            leaves.append(node)

            return _LEAF_SPEC



        node_type = _get_node_type(node)

        flatten_fn = SUPPORTED_NODES[node_type].flatten_fn

        children, context = flatten_fn(node)



                                          

        subspecs = [helper(child, leaves) for child in children]

        return TreeSpec(node_type, context, subspecs)



    leaves: list[Any] = []

    treespec = helper(tree, leaves)

    return leaves, treespec





def tree_unflatten(leaves: Iterable[Any], treespec: TreeSpec) -> PyTree:

    

    if not isinstance(treespec, TreeSpec):

        raise TypeError(

            f"tree_unflatten(leaves, treespec): Expected `treespec` to be "

            f"instance of TreeSpec but got item of type {type(treespec)}.",

        )

    return treespec.unflatten(leaves)





def tree_iter(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> Iterable[Any]:

    

    if tree_is_leaf(tree, is_leaf=is_leaf):

        yield tree

    else:

        node_type = _get_node_type(tree)

        flatten_fn = SUPPORTED_NODES[node_type].flatten_fn

        child_pytrees, _ = flatten_fn(tree)



                                          

        for child in child_pytrees:

            yield from tree_iter(child, is_leaf=is_leaf)





def tree_leaves(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> list[Any]:

    

    return list(tree_iter(tree, is_leaf=is_leaf))





def tree_structure(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> TreeSpec:

    

    return tree_flatten(tree, is_leaf=is_leaf)[1]





def tree_map(

    func: Callable[..., Any],

    tree: PyTree,

    *rests: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    

    leaves, treespec = tree_flatten(tree, is_leaf=is_leaf)

    flat_args = [leaves] + [treespec.flatten_up_to(r) for r in rests]

    return treespec.unflatten(map(func, *flat_args))





def tree_map_(

    func: Callable[..., Any],

    tree: PyTree,

    *rests: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    

    leaves, treespec = tree_flatten(tree, is_leaf=is_leaf)

    flat_args = [leaves] + [treespec.flatten_up_to(r) for r in rests]

    deque(map(func, *flat_args), maxlen=0)                                    

    return tree





Type2 = tuple[type[T], type[S]]

Type3 = tuple[type[T], type[S], type[U]]

if sys.version_info >= (3, 10):

    TypeAny = Union[type[Any], tuple[type[Any], ...], types.UnionType]

else:

    TypeAny = Union[type[Any], tuple[type[Any], ...]]



Fn2 = Callable[[Union[T, S]], R]

Fn3 = Callable[[Union[T, S, U]], R]

Fn = Callable[[T], R]

FnAny = Callable[[Any], R]



MapOnlyFn = Callable[[T], Callable[[Any], Any]]





                                                                             

          

@overload

def map_only(type_or_types_or_pred: type[T], /) -> MapOnlyFn[Fn[T, Any]]: ...





@overload

def map_only(type_or_types_or_pred: Type2[T, S], /) -> MapOnlyFn[Fn2[T, S, Any]]: ...





@overload

def map_only(

    type_or_types_or_pred: Type3[T, S, U], /

) -> MapOnlyFn[Fn3[T, S, U, Any]]: ...





                                                                       

@overload

def map_only(type_or_types_or_pred: TypeAny, /) -> MapOnlyFn[FnAny[Any]]: ...





@overload

def map_only(

    type_or_types_or_pred: Callable[[Any], bool], /

) -> MapOnlyFn[FnAny[Any]]: ...





def map_only(

    type_or_types_or_pred: Union[TypeAny, Callable[[Any], bool]], /

) -> MapOnlyFn[FnAny[Any]]:

    

    if isinstance(type_or_types_or_pred, (type, tuple)) or (

        sys.version_info >= (3, 10)

        and isinstance(type_or_types_or_pred, types.UnionType)

    ):



        def pred(x: Any) -> bool:

            return isinstance(x, type_or_types_or_pred)                          



    elif callable(type_or_types_or_pred):

        pred = type_or_types_or_pred                            

    else:

        raise TypeError("Argument must be a type, a tuple of types, or a callable.")



    def wrapper(func: Callable[[T], Any]) -> Callable[[Any], Any]:

        @functools.wraps(func)

        def wrapped(x: T) -> Any:

            if pred(x):

                return func(x)

            return x



        return wrapped



    return wrapper





@overload

def tree_map_only(

    type_or_types_or_pred: type[T],

    /,

    func: Fn[T, Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only(

    type_or_types_or_pred: Type2[T, S],

    /,

    func: Fn2[T, S, Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only(

    type_or_types_or_pred: Type3[T, S, U],

    /,

    func: Fn3[T, S, U, Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only(

    type_or_types_or_pred: TypeAny,

    /,

    func: FnAny[Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only(

    type_or_types_or_pred: Callable[[Any], bool],

    /,

    func: FnAny[Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





def tree_map_only(

    type_or_types_or_pred: Union[TypeAny, Callable[[Any], bool]],

    /,

    func: FnAny[Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    return tree_map(map_only(type_or_types_or_pred)(func), tree, is_leaf=is_leaf)





@overload

def tree_map_only_(

    type_or_types_or_pred: type[T],

    /,

    func: Fn[T, Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only_(

    type_or_types_or_pred: Type2[T, S],

    /,

    func: Fn2[T, S, Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only_(

    type_or_types_or_pred: Type3[T, S, U],

    /,

    func: Fn3[T, S, U, Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only_(

    type_or_types_or_pred: TypeAny,

    /,

    func: FnAny[Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





@overload

def tree_map_only_(

    type_or_types_or_pred: Callable[[Any], bool],

    /,

    func: FnAny[Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree: ...





def tree_map_only_(

    type_or_types_or_pred: Union[TypeAny, Callable[[Any], bool]],

    /,

    func: FnAny[Any],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    return tree_map_(map_only(type_or_types_or_pred)(func), tree, is_leaf=is_leaf)





def tree_all(

    pred: Callable[[Any], bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool:

    flat_args = tree_iter(tree, is_leaf=is_leaf)

    return all(map(pred, flat_args))





def tree_any(

    pred: Callable[[Any], bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool:

    flat_args = tree_iter(tree, is_leaf=is_leaf)

    return any(map(pred, flat_args))





@overload

def tree_all_only(

    type_or_types: type[T],

    /,

    pred: Fn[T, bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool: ...





@overload

def tree_all_only(

    type_or_types: Type2[T, S],

    /,

    pred: Fn2[T, S, bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool: ...





@overload

def tree_all_only(

    type_or_types: Type3[T, S, U],

    /,

    pred: Fn3[T, S, U, bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool: ...





def tree_all_only(

    type_or_types: TypeAny,

    /,

    pred: FnAny[bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool:

    flat_args = tree_iter(tree, is_leaf=is_leaf)

    return all(pred(x) for x in flat_args if isinstance(x, type_or_types))





@overload

def tree_any_only(

    type_or_types: type[T],

    /,

    pred: Fn[T, bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool: ...





@overload

def tree_any_only(

    type_or_types: Type2[T, S],

    /,

    pred: Fn2[T, S, bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool: ...





@overload

def tree_any_only(

    type_or_types: Type3[T, S, U],

    /,

    pred: Fn3[T, S, U, bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool: ...





def tree_any_only(

    type_or_types: TypeAny,

    /,

    pred: FnAny[bool],

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool:

    flat_args = tree_iter(tree, is_leaf=is_leaf)

    return any(pred(x) for x in flat_args if isinstance(x, type_or_types))





                                                                        

                                                                   

 

                                                                                      

                                                                          

                                                                    

                                                            

                                          

def _broadcast_to_and_flatten(

    tree: PyTree,

    treespec: TreeSpec,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> Optional[list[Any]]:

    assert isinstance(treespec, TreeSpec)



    if tree_is_leaf(tree, is_leaf=is_leaf):

        return [tree] * treespec.num_leaves

    if treespec.is_leaf():

        return None

    node_type = _get_node_type(tree)

    if node_type != treespec.type:

        return None



    flatten_fn = SUPPORTED_NODES[node_type].flatten_fn

    child_pytrees, ctx = flatten_fn(tree)



                                                  

    if len(child_pytrees) != treespec.num_children or ctx != treespec.context:

        return None



                                      

    result: list[Any] = []

    for child, child_spec in zip(child_pytrees, treespec.children_specs):

        flat = _broadcast_to_and_flatten(child, child_spec, is_leaf=is_leaf)

        if flat is not None:

            result += flat

        else:

            return None



    return result





@dataclasses.dataclass

class _TreeSpecSchema:

    



    type: Optional[str]

    context: DumpableContext

    children_spec: list["_TreeSpecSchema"]





class _ProtocolFn(NamedTuple):

    treespec_to_json: Callable[[TreeSpec], DumpableContext]

    json_to_treespec: Callable[[DumpableContext], TreeSpec]





_SUPPORTED_PROTOCOLS: dict[int, _ProtocolFn] = {}





def _treespec_to_json(treespec: TreeSpec) -> _TreeSpecSchema:

    if treespec.is_leaf():

        return _TreeSpecSchema(None, None, [])



    if treespec.type not in SUPPORTED_SERIALIZED_TYPES:

        raise NotImplementedError(

            f"Serializing {treespec.type} in pytree is not registered.",

        )



    serialize_node_def = SUPPORTED_SERIALIZED_TYPES[treespec.type]



    serialized_type_name = serialize_node_def.serialized_type_name



    if serialized_type_name == NO_SERIALIZED_TYPE_NAME_FOUND:

        raise NotImplementedError(

            f"No registered serialization name for {treespec.type} found. "

            "Please update your _register_pytree_node call with a `serialized_type_name` kwarg."

        )



    if serialize_node_def.to_dumpable_context is None:

        try:

            serialized_context = json.dumps(treespec.context, cls=EnumEncoder)

        except TypeError as e:

            raise TypeError(

                "Unable to serialize context. "

                "Please make the context json dump-able, or register a "

                "custom serializer using _register_pytree_node."

            ) from e

    else:

        serialized_context = serialize_node_def.to_dumpable_context(treespec.context)



    child_schemas = [_treespec_to_json(child) for child in treespec.children_specs]



    return _TreeSpecSchema(serialized_type_name, serialized_context, child_schemas)





def enum_object_hook(obj: dict[str, Any]) -> Union[Enum, dict[str, Any]]:

    if "__enum__" in obj:

        modname, _, classname = obj["fqn"].partition(":")

        mod = importlib.import_module(modname)

        enum_cls = mod

        for attr in classname.split("."):

            enum_cls = getattr(enum_cls, attr)

        enum_cls = cast(type[Enum], enum_cls)

        return enum_cls[obj["name"]]

    return obj





def _json_to_treespec(json_schema: DumpableContext) -> TreeSpec:

    if (

        json_schema["type"] is None

        and json_schema["context"] is None

        and len(json_schema["children_spec"]) == 0

    ):

        return _LEAF_SPEC



    if json_schema["type"] not in SERIALIZED_TYPE_TO_PYTHON_TYPE:

        raise NotImplementedError(

            f"Deserializing {json_schema['type']} in pytree is not registered.",

        )



    typ = SERIALIZED_TYPE_TO_PYTHON_TYPE[json_schema["type"]]

    serialize_node_def = SUPPORTED_SERIALIZED_TYPES[typ]



    if serialize_node_def.from_dumpable_context is None:

        try:

            context = json.loads(json_schema["context"], object_hook=enum_object_hook)

        except TypeError as ex:

            raise TypeError(

                "Unable to deserialize context. "

                "Please make the context json load-able, or register a "

                "custom serializer using _register_pytree_node.",

            ) from ex

    else:

        context = serialize_node_def.from_dumpable_context(json_schema["context"])



    children_specs = [

        _json_to_treespec(child_string) for child_string in json_schema["children_spec"]

    ]



    return TreeSpec(typ, context, children_specs)





_SUPPORTED_PROTOCOLS[1] = _ProtocolFn(_treespec_to_json, _json_to_treespec)





def treespec_dumps(treespec: TreeSpec, protocol: Optional[int] = None) -> str:

    if not isinstance(treespec, TreeSpec):

        raise TypeError(

            f"treespec_dumps(treespec, protocol): Expected `treespec` to be instance of "

            f"TreeSpec but got item of type {type(treespec)}.",

        )



    if protocol is None:

        protocol = DEFAULT_TREESPEC_SERIALIZATION_PROTOCOL



    if protocol in _SUPPORTED_PROTOCOLS:

        json_spec = _SUPPORTED_PROTOCOLS[protocol].treespec_to_json(treespec)

    else:

        raise ValueError(

            f"Unknown protocol {protocol}. "

            f"Available protocols: {list(_SUPPORTED_PROTOCOLS.keys())}",

        )



    str_spec = json.dumps((protocol, dataclasses.asdict(json_spec)), cls=EnumEncoder)

    return str_spec





@functools.lru_cache

def treespec_loads(serialized: str) -> TreeSpec:

    protocol, json_schema = json.loads(serialized)



    if protocol in _SUPPORTED_PROTOCOLS:

        return _SUPPORTED_PROTOCOLS[protocol].json_to_treespec(json_schema)

    raise ValueError(

        f"Unknown protocol {protocol}. "

        f"Available protocols: {list(_SUPPORTED_PROTOCOLS.keys())}",

    )





class _DummyLeaf:

    def __repr__(self) -> str:

        return "*"





def treespec_pprint(treespec: TreeSpec) -> str:

    dummy_tree = tree_unflatten(

        [_DummyLeaf() for _ in range(treespec.num_leaves)],

        treespec,

    )

    return repr(dummy_tree)





                                                                   

@deprecated(

    "`pytree_to_str` is deprecated. Please use `treespec_dumps` instead.",

    category=FutureWarning,

)

def pytree_to_str(treespec: TreeSpec) -> str:

    return treespec_dumps(treespec)





                                                                   

@deprecated(

    "`str_to_pytree` is deprecated. Please use `treespec_loads` instead.",

    category=FutureWarning,

)

def str_to_pytree(json: str) -> TreeSpec:

    return treespec_loads(json)





def arg_tree_leaves(*args: PyTree, **kwargs: PyTree) -> list[Any]:

    

    leaves: list[Any] = []

    for a in args:

        leaves.extend(tree_iter(a))

    for a in kwargs.values():

        leaves.extend(tree_iter(a))

    return leaves





def tree_flatten_with_path(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> tuple[list[tuple[KeyPath, Any]], TreeSpec]:

    

    _, treespec = tree_flatten(tree, is_leaf)

    return list(_generate_key_paths((), tree, is_leaf)), treespec





def tree_leaves_with_path(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> list[tuple[KeyPath, Any]]:

    

    return list(_generate_key_paths((), tree, is_leaf))





def _generate_key_paths(

    key_path: KeyPath,

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> Iterable[tuple[KeyPath, Any]]:

    if is_leaf and is_leaf(tree):

        yield key_path, tree

        return



    node_type = _get_node_type(tree)

    handler = SUPPORTED_NODES.get(node_type)

    if not handler:

                        

        yield key_path, tree

        return



    flatten_with_keys = handler.flatten_with_keys_fn

    if flatten_with_keys:

        key_children, _ = flatten_with_keys(tree)

        for k, c in key_children:

            yield from _generate_key_paths((*key_path, k), c, is_leaf)

    else:

                                                                                    

        raise ValueError(

            f"Did not find a flatten_with_keys_fn for type: {node_type}. "

            "Please pass a flatten_with_keys_fn argument to register_pytree_node."

        )





def tree_map_with_path(

    func: Callable[..., Any],

    tree: PyTree,

    *rests: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    

    keypath_leaves, treespec = tree_flatten_with_path(tree, is_leaf)

    keypath_leaves = list(zip(*keypath_leaves))

    all_keypath_leaves = keypath_leaves + [treespec.flatten_up_to(r) for r in rests]

    return treespec.unflatten(func(*xs) for xs in zip(*all_keypath_leaves))





def keystr(kp: KeyPath) -> str:

    

    return "".join([str(k) for k in kp])





def key_get(obj: Any, kp: KeyPath) -> Any:

    

    for k in kp:

        obj = k.get(obj)

    return obj

