



import functools

import sys

import types

from collections.abc import Iterable

from typing import Any, Callable, Optional, overload, TypeVar, Union

from typing_extensions import deprecated, TypeIs



import torch.utils._pytree as python_pytree

from torch.torch_version import TorchVersion as _TorchVersion

from torch.utils._pytree import (

    is_namedtuple as is_namedtuple,

    is_namedtuple_class as is_namedtuple_class,

    is_namedtuple_instance as is_namedtuple_instance,

    is_structseq as is_structseq,

    is_structseq_class as is_structseq_class,

    is_structseq_instance as is_structseq_instance,

    KeyEntry as KeyEntry,

)





                                                                                  

if not python_pytree._cxx_pytree_dynamo_traceable:

    raise ImportError(

        f"{__name__} depends on `optree>={python_pytree._optree_minimum_version}`, "

        "which is an optional dependency of PyTorch. "

        "To use it, please upgrade your optree package via "

        "`python3 -m pip install --upgrade optree`"

    )





import optree

from optree import PyTreeSpec as TreeSpec                                      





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





                                                                                         

python_pytree._optree_version = _TorchVersion(optree.__version__)                              



__TORCH_DICT_SESSION = optree.dict_insertion_ordered(True, namespace="torch")

__TORCH_DICT_SESSION.__enter__()                                   





T = TypeVar("T")

S = TypeVar("S")

U = TypeVar("U")

R = TypeVar("R")





Context = Any

PyTree = Any

FlattenFunc = Callable[[PyTree], tuple[list[Any], Context]]

UnflattenFunc = Callable[[Iterable[Any], Context], PyTree]

OpTreeUnflattenFunc = Callable[[Context, Iterable[Any]], PyTree]

DumpableContext = Any                          

ToDumpableContextFn = Callable[[Context], DumpableContext]

FromDumpableContextFn = Callable[[DumpableContext], Context]

KeyPath = tuple[KeyEntry, ...]

FlattenWithKeysFunc = Callable[[PyTree], tuple[list[tuple[KeyEntry, Any]], Any]]





def _reverse_args(func: UnflattenFunc) -> OpTreeUnflattenFunc:

    @functools.wraps(func)

    def wrapped(*args: Any, **kwargs: Any) -> Any:

        return func(*reversed(args), **kwargs)



    return wrapped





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

    

    if flatten_with_keys_fn is not None:

        raise NotImplementedError("KeyPaths are not yet supported in cxx_pytree.")



    _private_register_pytree_node(

        cls,

        flatten_fn,

        unflatten_fn,

        serialized_type_name=serialized_type_name,

        to_dumpable_context=to_dumpable_context,

        from_dumpable_context=from_dumpable_context,

    )



    python_pytree._private_register_pytree_node(

        cls,

        flatten_fn,

        unflatten_fn,

        serialized_type_name=serialized_type_name,

        to_dumpable_context=to_dumpable_context,

        from_dumpable_context=from_dumpable_context,

    )





@deprecated(

    "`torch.utils._cxx_pytree._register_pytree_node` is deprecated. "

    "Please use `torch.utils._cxx_pytree.register_pytree_node` instead.",

    category=FutureWarning,

)

def _register_pytree_node(

    cls: type[Any],

    flatten_fn: FlattenFunc,

    unflatten_fn: UnflattenFunc,

    *,

    serialized_type_name: Optional[str] = None,

    to_dumpable_context: Optional[ToDumpableContextFn] = None,

    from_dumpable_context: Optional[FromDumpableContextFn] = None,

) -> None:

    



    _private_register_pytree_node(

        cls,

        flatten_fn,

        unflatten_fn,

        serialized_type_name=serialized_type_name,

        to_dumpable_context=to_dumpable_context,

        from_dumpable_context=from_dumpable_context,

    )





def _private_register_pytree_node(

    cls: type[Any],

    flatten_fn: FlattenFunc,

    unflatten_fn: UnflattenFunc,

    *,

    serialized_type_name: Optional[str] = None,

    to_dumpable_context: Optional[ToDumpableContextFn] = None,

    from_dumpable_context: Optional[FromDumpableContextFn] = None,

) -> None:

    

                                                                                          

                            

    if not optree.is_structseq_class(cls):

        optree.register_pytree_node(

            cls,

            flatten_fn,

            _reverse_args(unflatten_fn),

            namespace="torch",

        )





def _is_pytreespec_instance(obj: Any, /) -> TypeIs[TreeSpec]:

    return isinstance(obj, TreeSpec)





def tree_is_leaf(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> bool:

    

    return optree.tree_is_leaf(

        tree,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





def tree_flatten(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> tuple[list[Any], TreeSpec]:

    

    return optree.tree_flatten(                              

        tree,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





def tree_unflatten(leaves: Iterable[Any], treespec: TreeSpec) -> PyTree:

    

    if not _is_pytreespec_instance(treespec):

        raise TypeError(

            f"tree_unflatten(leaves, treespec): Expected `treespec` to be instance of "

            f"PyTreeSpec but got item of type {type(treespec)}."

        )

    return optree.tree_unflatten(treespec, leaves)                          





def tree_iter(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> Iterable[Any]:

    

    return optree.tree_iter(

        tree,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





def tree_leaves(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> list[Any]:

    

    return optree.tree_leaves(

        tree,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





def tree_structure(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> TreeSpec:

    

    return optree.tree_structure(                              

        tree,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





def tree_map(

    func: Callable[..., Any],

    tree: PyTree,

    *rests: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    

    return optree.tree_map(

        func,

        tree,

        *rests,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





def tree_map_(

    func: Callable[..., Any],

    tree: PyTree,

    *rests: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    

    return optree.tree_map_(

        func,

        tree,

        *rests,

        is_leaf=is_leaf,

        none_is_leaf=True,

        namespace="torch",

    )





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





def broadcast_prefix(

    prefix_tree: PyTree,

    full_tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> list[Any]:

    

    result: list[Any] = []



    def add_leaves(x: Any, subtree: PyTree) -> None:

        subtreespec = tree_structure(subtree, is_leaf=is_leaf)

        result.extend([x] * subtreespec.num_leaves)



    tree_map_(

        add_leaves,

        prefix_tree,

        full_tree,

        is_leaf=is_leaf,

    )

    return result





                                                                        

                                                                   

 

                                                                                      

                                                                          

                                                                    

                                                            

                                          

def _broadcast_to_and_flatten(

    tree: PyTree,

    treespec: TreeSpec,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> Optional[list[Any]]:

    assert _is_pytreespec_instance(treespec)

    full_tree = tree_unflatten([0] * treespec.num_leaves, treespec)

    try:

        return broadcast_prefix(tree, full_tree, is_leaf=is_leaf)

    except ValueError:

        return None





def treespec_dumps(treespec: TreeSpec, protocol: Optional[int] = None) -> str:

    

    if not _is_pytreespec_instance(treespec):

        raise TypeError(

            f"treespec_dumps(treespec): Expected `treespec` to be instance of "

            f"PyTreeSpec but got item of type {type(treespec)}."

        )



    dummy_tree = tree_unflatten([0] * treespec.num_leaves, treespec)

    orig_treespec = python_pytree.tree_structure(dummy_tree)

    return python_pytree.treespec_dumps(orig_treespec, protocol=protocol)





@functools.lru_cache

def treespec_loads(serialized: str) -> TreeSpec:

    

    orig_treespec = python_pytree.treespec_loads(serialized)

    dummy_tree = python_pytree.tree_unflatten(

        [0] * orig_treespec.num_leaves,

        orig_treespec,

    )

    treespec = tree_structure(dummy_tree)

    return treespec





class _DummyLeaf:

    def __repr__(self) -> str:

        return "*"





def treespec_pprint(treespec: TreeSpec) -> str:

    dummy_tree = tree_unflatten(

        [_DummyLeaf() for _ in range(treespec.num_leaves)],

        treespec,

    )

    return repr(dummy_tree)





class LeafSpecMeta(type(TreeSpec)):                      

    def __instancecheck__(self, instance: object) -> bool:

        return _is_pytreespec_instance(instance) and instance.is_leaf()





class LeafSpec(TreeSpec, metaclass=LeafSpecMeta):                            

    def __new__(cls) -> "LeafSpec":

        return optree.treespec_leaf(none_is_leaf=True)                              





def tree_flatten_with_path(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> tuple[list[tuple[KeyPath, Any]], TreeSpec]:

    

    raise NotImplementedError("KeyPaths are not yet supported in cxx_pytree.")





def tree_leaves_with_path(

    tree: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> list[tuple[KeyPath, Any]]:

    

    raise NotImplementedError("KeyPaths are not yet supported in cxx_pytree.")





def tree_map_with_path(

    func: Callable[..., Any],

    tree: PyTree,

    *rests: PyTree,

    is_leaf: Optional[Callable[[PyTree], bool]] = None,

) -> PyTree:

    

    raise NotImplementedError("KeyPaths are not yet supported in cxx_pytree.")





def keystr(kp: KeyPath) -> str:

    

    raise NotImplementedError("KeyPaths are not yet supported in cxx_pytree.")





def key_get(obj: Any, kp: KeyPath) -> Any:

    

    raise NotImplementedError("KeyPaths are not yet supported in cxx_pytree.")





with python_pytree._NODE_REGISTRY_LOCK:

    python_pytree._cxx_pytree_imported = True

    args, kwargs = (), {}                               

    for args, kwargs in python_pytree._cxx_pytree_pending_imports:

        _private_register_pytree_node(*args, **kwargs)

    python_pytree._cxx_pytree_pending_imports.clear()

    del args, kwargs

