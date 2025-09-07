                                                                    

import builtins

import inspect

import logging

import operator

import types

from collections.abc import Iterable, Mapping, Sequence

from typing import Any, Callable, Optional, TYPE_CHECKING, Union

from typing_extensions import ParamSpec, TypeAlias, TypeVar



import torch

from torch._C import _fx_map_aggregate, _fx_map_arg, _NodeBase

from torch.fx.operator_schemas import (

    ArgsKwargsPair,

    normalize_function,

    normalize_module,

)

from torch.utils._dtype_abbrs import dtype_abbrs



from .._ops import ops as _ops

from ._compatibility import compatibility





if TYPE_CHECKING:

    from .graph import Graph



__all__ = ["Node", "map_arg", "map_aggregate", "has_side_effect"]



log = logging.getLogger(__name__)



BaseArgumentTypes = Union[

    str,

    int,

    float,

    bool,

    complex,

    torch.dtype,

    torch.Tensor,

    torch.device,

    torch.memory_format,

    torch.layout,

    torch._ops.OpOverload,

    torch.SymInt,

    torch.SymBool,

    torch.SymFloat,

]

base_types = BaseArgumentTypes.__args__                              



Target: TypeAlias = Union[Callable[..., Any], str]



Argument = Optional[

    Union[

        tuple["Argument", ...],

        Sequence["Argument"],

        Mapping[str, "Argument"],

        slice,                                                                                    

        range,

        "Node",

        BaseArgumentTypes,

    ]

]

ArgumentT = TypeVar("ArgumentT", bound=Argument)

_P = ParamSpec("_P")

_R = TypeVar("_R")



_legal_ops = dict.fromkeys(

    [

        "placeholder",

        "call_method",

        "call_module",

        "call_function",

        "get_attr",

        "output",

        "root",

    ]

)



                                                              

                                                                          

                                                  

_side_effectful_need_to_be_preserved_pre_dispatch: list[Callable[..., Any]] = [

    torch._C._set_grad_enabled,

    torch.amp._enter_autocast,

    torch.amp._exit_autocast,

]



                                                                                                   

                                                                   

_side_effectful_functions: set[Callable[..., Any]] = {

    torch._assert,

    torch._assert_async,

    _ops.aten._assert_async.msg,

    _ops.aten._assert_scalar.default,

    _ops.aten._assert_tensor_metadata.default,

    _ops.aten.sym_constrain_range.default,

    _ops.aten.sym_constrain_range_for_size.default,

    _ops.profiler._record_function_enter,

    _ops.profiler._record_function_enter_new,

    _ops.profiler._record_function_exit,

    _ops.inductor.accumulate_grad_.default,

    operator.setitem,

    *_side_effectful_need_to_be_preserved_pre_dispatch,

}



if hasattr(_ops.inductor, "resize_storage_bytes_"):

    _side_effectful_functions.add(_ops.inductor.resize_storage_bytes_.default)





@compatibility(is_backward_compatible=False)

def has_side_effect(fn: Callable[_P, _R]) -> Callable[_P, _R]:

    _side_effectful_functions.add(fn)

    return fn





                                      

def _find_module_of_method(orig_method: Callable[..., Any]) -> str:

    name = orig_method.__name__

    module = orig_method.__module__

    if module is not None:

        return module

    for guess in [torch, torch.nn.functional]:

        if getattr(guess, name, None) is orig_method:

            return guess.__name__

    raise RuntimeError(f"cannot find module for {orig_method}")





                                     

                                                                                                    

def _type_repr(obj: object) -> str:

    

                                                                            

                    

    if isinstance(obj, type) and not isinstance(obj, types.GenericAlias):

        if obj.__module__ == "builtins":

            return obj.__qualname__

        return f"{obj.__module__}.{obj.__qualname__}"

    if obj is ...:

        return "..."

    if isinstance(obj, types.FunctionType):

        return obj.__name__

    return repr(obj)





def _get_qualified_name(func: Callable[..., Any]) -> str:

                                                 

    if getattr(builtins, func.__name__, None) is func:

        return func.__name__

                       

    if isinstance(

        func, (types.MethodDescriptorType, types.WrapperDescriptorType)

    ) and func is getattr(torch.Tensor, func.__name__, None):

        return f"torch.Tensor.{func.__name__}"

    name = func.__name__

    if name == "<lambda>":

                                                                   

        try:

            name = inspect.getsource(func).split("=")[0].strip()

        except Exception as e:

            raise RuntimeError("Unable to represent lambda") from e

    module = _find_module_of_method(func)

    module = module.replace(

        "torch._ops", "torch.ops"

    )                                               

                                   

    if module == "torch" and name == "segment_reduce":

        name = "_" + name

    return f"{module}.{name}"





def _format_arg(arg: object, max_list_len: float = float("inf")) -> str:

    if hasattr(arg, "_custom_fx_repr_fn"):

        return arg._custom_fx_repr_fn()

    elif isinstance(arg, list):

        items = ", ".join(

            _format_arg(a) for idx, a in enumerate(arg) if idx < max_list_len

        )

        maybe_len = (

            "" if len(arg) < max_list_len + 1 else f", ...[total_len={len(arg)}]"

        )

        return f"[{items}{maybe_len}]"

    elif isinstance(arg, tuple):

        items = ", ".join(

            _format_arg(a) for idx, a in enumerate(arg) if idx < max_list_len

        )

        maybe_len = (

            "" if len(arg) < max_list_len + 1 else f", ...[total_len={len(arg)}]"

        )

        maybe_comma = "," if len(arg) == 1 else ""

        return f"({items}{maybe_comma}{maybe_len})"

    elif isinstance(arg, dict):

        items_str = ", ".join(f"{k}: {_format_arg(v)}" for k, v in arg.items())

        return f"{ {items_str}} "



    if isinstance(arg, Node):

        return "%" + str(arg)

    else:

        return str(arg)





@compatibility(is_backward_compatible=True)

class Node(_NodeBase):

    



    _args: tuple["Argument", ...]

    _kwargs: dict[str, "Argument"]

    graph: "Graph"

                                        

    name: str

                                                                                        

    op: str

                                                                             

                                                  

    target: "Target"

                                                                     

                                                                          

                                      

    _input_nodes: dict["Node", None]

                                                               

                                                                               

                                                      

                                                                                 

    users: dict["Node", None]

                                                                 

                                                                          

                                                      

     

                                                                         

                                    

                                                                       

                                                                              

                                                                         

                                                           

    type: Optional[Any]

    _sort_key: Any

                                            

    _repr_fn: Optional[Callable[["Node"], str]]

                                                          

                                                                    

    meta: dict[str, Any]



    @compatibility(is_backward_compatible=True)

    def __init__(

        self,

        graph: "Graph",

        name: str,

        op: str,

        target: "Target",

        args: tuple["Argument", ...],

        kwargs: dict[str, "Argument"],

        return_type: Optional[Any] = None,

    ) -> None:

        

        if op == "call_function":

            if not callable(target):

                raise ValueError(

                    f"Node [graph = {graph}, name = '{name}'] target {target} has type {torch.typename(target)} "

                    "but a Callable is expected"

                )

        else:

            assert op in _legal_ops

            if not isinstance(target, str):

                raise ValueError(

                    f"Node [graph = {graph}, name = '{name}'] target {target} has type {torch.typename(target)} "

                    "but a str is expected"

                )

        super().__init__(graph, name, op, target, return_type)

        self._update_args_kwargs(args, kwargs)



    def __getstate__(self) -> dict[str, Any]:

        return {

            **self.__dict__,

            "graph": self.graph,

            "name": self.name,

            "op": self.op,

            "target": self.target,

            "type": self.target,

            "_sort_key": self._sort_key,

            "_args": self._args,

            "_kwargs": self._kwargs,

            "_erased": self._erased,

            "_prev": self._prev,

            "_next": self._next,

            "_input_nodes": self._input_nodes,

            "users": self.users,

            "_repr_fn": self._repr_fn,

            "meta": self.meta,

        }



    def __setstate__(self, state: dict[str, Any]) -> None:

        for k, v in state.items():

            setattr(self, k, v)



    @property

    def next(self) -> "Node":

        

        return self._next



    @property

    def prev(self) -> "Node":

        

        return self._prev



    @compatibility(is_backward_compatible=True)

    def prepend(self, x: "Node") -> None:

        

        assert self.graph == x.graph, "Attempting to move a Node into a different Graph"

        if self == x:

            log.debug(

                "Trying to prepend a node to itself. This behavior has no effect on the graph."

            )

            return

        x._remove_from_list()

        p = self._prev

        p._next, x._prev = x, p

        x._next, self._prev = self, x



                             

        psk = x._prev._sort_key

        nsk = x._next._sort_key

        if len(psk) > len(nsk):

            idx: int

            *prefix, idx = psk[: len(nsk) + 1]

            x._sort_key = (*prefix, idx + 1)

        elif len(psk) < len(nsk):

            *prefix, idx = nsk[: len(psk) + 1]

            x._sort_key = (*prefix, idx - 1)

        else:                                     

            x._sort_key = (*psk, 0)



    def __gt__(self, other: "Node") -> bool:

        return self._sort_key > other._sort_key



    def __lt__(self, other: "Node") -> bool:

        return self._sort_key < other._sort_key



    def __ge__(self, other: "Node") -> bool:

        return self > other or self == other



    def __le__(self, other: "Node") -> bool:

        return self < other or self == other



    @compatibility(is_backward_compatible=True)

    def append(self, x: "Node") -> None:

        

        self._next.prepend(x)



    def _remove_from_list(self) -> None:

        p, n = self._prev, self._next

        p._next, n._prev = n, p



    @property

    def args(self) -> tuple[Argument, ...]:

        

        return self._args



    @args.setter

    def args(self, a: tuple[Argument, ...]) -> None:

        

                                                                        

                                                                          

        self._update_args_kwargs(a, self._kwargs)



    @property

    def kwargs(self) -> dict[str, Argument]:

        

        return self._kwargs



    @kwargs.setter

    def kwargs(self, k: dict[str, Argument]) -> None:

        

                                                                        

                                                                              

        self._update_args_kwargs(self._args, k)



    @property

    def all_input_nodes(self) -> list["Node"]:

        

        return list(self._input_nodes.keys())



    @compatibility(is_backward_compatible=True)

    def update_arg(self, idx: int, arg: Argument) -> None:

        

        args = list(self.args)

        args[idx] = arg

        self.args = tuple(args)



    @compatibility(is_backward_compatible=True)

    def insert_arg(self, idx: int, arg: Argument) -> None:

        

        assert 0 <= idx <= len(self.args), (

            "insert_args index must be between 0 and len(self.args)"

        )

        args_left = self.args[:idx]

        args_right = self.args[idx:]



        self._args = args_left + (arg,) + args_right



        _new_input_nodes: dict[Node, None] = {}

        _fx_map_arg(arg, _new_input_nodes.setdefault)



        for new_use in _new_input_nodes.keys():

            if new_use not in self._input_nodes:

                self._input_nodes.setdefault(new_use)

                new_use.users.setdefault(self)



    @compatibility(is_backward_compatible=True)

    def update_kwarg(self, key: str, arg: Argument) -> None:

        

        self.kwargs = {**self.kwargs, key: arg}



    @property

    def stack_trace(self) -> Optional[str]:

        

        return self.meta.get("stack_trace", None)



    @stack_trace.setter

    def stack_trace(self, trace: Optional[str]) -> None:

        self.meta["stack_trace"] = trace



    def __repr__(self) -> str:

        if self._repr_fn:

            return self._repr_fn(self)

        return self.name



    @staticmethod

    def _pretty_print_target(target: object) -> str:

        

        if isinstance(target, str):

            return target

        if hasattr(target, "__module__"):

            name = getattr(target, "__name__", None)

            if name is None:

                                                                            

                                                                                  

                                                                              

                                                                            

                                                                            

                return _get_qualified_name(target)                          

            if target.__module__ == "builtins":

                return f"builtins.{name}"

            elif target.__module__ == "_operator":

                return f"operator.{name}"

        return _get_qualified_name(target)                          



    @compatibility(is_backward_compatible=True)

    def format_node(

        self,

        placeholder_names: Optional[list[str]] = None,

        maybe_return_typename: Optional[list[str]] = None,

        *,

        include_tensor_metadata: bool = False,

    ) -> Optional[str]:

        

        if self.op == "placeholder":

            assert isinstance(self.target, str)

            arg_str = self.target

            arg_str += arg_str + f": {_type_repr(self.type)}" if self.type else ""

            if placeholder_names:

                placeholder_names.append(arg_str)

                return None

            maybe_typename = f"{_type_repr(self.type)} " if self.type else ""

            default_val = "(default=" + str(self.args[0]) + ")" if self.args else ""

            return f"%{self.name} : {maybe_typename}[num_users={len(self.users)}] = {self.op}[target={self.target}]{default_val}"

        elif self.op == "get_attr":

            maybe_typename = (

                f"{_type_repr(self.type)} " if self.type is not None else ""

            )

            return (

                f"%{self.name} : {maybe_typename}[num_users={len(self.users)}] = "

                f"{self.op}[target={self._pretty_print_target(self.target)}]"

            )

        elif self.op == "output":

            if self.type and maybe_return_typename:

                maybe_return_typename[0] = f" -> {_type_repr(self.type)}"

            return f"return {self.args[0]}"

        else:



            def stringify_shape(shape: Iterable) -> str:

                return f"[{', '.join([str(x) for x in shape])}]"



            meta_val = self.meta.get(

                "val",

                self.meta.get("tensor_meta", self.meta.get("example_value", None)),

            )

            type_annotation = ""

            if (

                include_tensor_metadata

                and isinstance(meta_val, torch.Tensor)

                and meta_val.layout

                not in (

                    torch.sparse_csc,

                    torch.sparse_csr,

                )

            ):

                stride_annotation = f"{stringify_shape(meta_val.stride())}"

                device_annotation = f"{meta_val.device}"

                type_annotation = (

                    f'Tensor "{dtype_abbrs[meta_val.dtype]}{stringify_shape(meta_val.shape)}'

                    f'{stride_annotation}{device_annotation}"'

                )

            else:

                type_annotation = (

                    f"{_type_repr(self.type)} " if self.type is not None else ""

                )

            return (

                f"%{self.name} : {type_annotation}[num_users={len(self.users)}] = "

                f"{self.op}[target={self._pretty_print_target(self.target)}]("

                f"args = {_format_arg(self.args)}, kwargs = {_format_arg(self.kwargs)})"

            )



    @compatibility(is_backward_compatible=True)

    def replace_all_uses_with(

        self,

        replace_with: "Node",

        delete_user_cb: Callable[["Node"], bool] = lambda user: True,

        *,

        propagate_meta: bool = False,

    ) -> list["Node"]:

        

        if propagate_meta:

            assert len(replace_with.meta) == 0, (

                "Called node.replace_all_uses_with(replace_with, propagate_meta=True), "

                "but replace_with already has .meta keys"

            )

            for k, v in self.meta.items():

                replace_with.meta[k] = v

        to_process = list(self.users)

        skipped = []

        m = self.graph.owning_module

        for use_node in to_process:

            if not delete_user_cb(use_node):

                skipped.append(use_node)

                continue



            def maybe_replace_node(n: Node) -> Node:

                if n == self:

                    return replace_with

                else:

                    return n



            if getattr(m, "_replace_hooks", None):

                for replace_hook in m._replace_hooks:

                    replace_hook(old=self, new=replace_with.name, user=use_node)



            new_args = _fx_map_arg(use_node.args, maybe_replace_node)

            new_kwargs = _fx_map_arg(use_node.kwargs, maybe_replace_node)

            assert isinstance(new_args, tuple)

            assert isinstance(new_kwargs, dict)

            use_node._update_args_kwargs(new_args, new_kwargs)



        assert len(self.users) - len(skipped) == 0

        return [n for n in to_process if n not in skipped]



    @compatibility(is_backward_compatible=False)

    def is_impure(self, impure_random: bool = True) -> bool:

        

        if self.op in {"placeholder", "output"}:

            return True



        if self.op == "call_function":

            schema = getattr(self.target, "_schema", None)

            if schema is not None and schema.is_mutable:

                                                

                return True



            if impure_random:

                if getattr(self.target, "_nondeterministic_seeded", False):

                                                       

                    return True



                                                                                     

                                                               

                                                                                    

                                                              

            _random_functions = {

                torch.rand,

                torch.randn,

                torch.randint,

                torch.randperm,

                torch.rand_like,

                torch.randn_like,

                torch.randint_like,

                torch.normal,

                torch.poisson,

                torch.bernoulli,

                torch.multinomial,

            }



            if self.target in _random_functions:

                                                                                

                                                                                     

                return True



            return self.target in _side_effectful_functions



                                    

        if self.op == "call_module":

            assert self.graph.owning_module is not None, (

                "self.graph.owning_module not set for purity check"

            )

            target_mod = self.graph.owning_module.get_submodule(self.target)

            assert target_mod is not None, (

                f"Did not find expected submodule target {self.target}"

            )

            return getattr(target_mod, "_is_impure", False)



        return False



    @compatibility(is_backward_compatible=False)

    def normalized_arguments(

        self,

        root: torch.nn.Module,

        arg_types: Optional[tuple[Any]] = None,

        kwarg_types: Optional[dict[str, Any]] = None,

        normalize_to_only_use_kwargs: bool = False,

    ) -> Optional[ArgsKwargsPair]:

        

        if self.op == "call_function":

            assert callable(self.target)

            return normalize_function(

                self.target,

                self.args,                          

                self.kwargs,

                arg_types,

                kwarg_types,

                normalize_to_only_use_kwargs=normalize_to_only_use_kwargs,

            )

        elif self.op == "call_module":

            assert isinstance(self.target, str)

            return normalize_module(

                root,

                self.target,

                self.args,                          

                self.kwargs,

                normalize_to_only_use_kwargs=normalize_to_only_use_kwargs,

            )



        return None



    @compatibility(is_backward_compatible=True)

    def replace_input_with(self, old_input: "Node", new_input: "Node") -> None:

        



        def maybe_replace_node(n: Node) -> Node:

            return new_input if n == old_input else n



        m = self.graph.owning_module

        if getattr(m, "_replace_hooks", None):

            for replace_hook in m._replace_hooks:

                replace_hook(old=old_input, new=new_input.name, user=self)



        new_args = _fx_map_arg(self.args, maybe_replace_node)

        new_kwargs = _fx_map_arg(self.kwargs, maybe_replace_node)

        assert isinstance(new_args, tuple)

        assert isinstance(new_kwargs, dict)

        self._update_args_kwargs(new_args, new_kwargs)



    def _rename(self, candidate: str) -> None:

        if candidate == self.name:

            return

        name = self.graph._graph_namespace.create_name(candidate, None)

        self.name = name

        self.graph._graph_namespace._rename_object(self, name)



    def __setattr__(self, name: str, value: Any) -> None:

        if name == "name" and hasattr(self, "name"):

            m = self.graph.owning_module

            if getattr(m, "_replace_hooks", None):

                assert isinstance(value, str)

                for user in self.users:

                    for replace_hook in m._replace_hooks:

                        replace_hook(old=self, new=value, user=user)

        update = False

        if (

            hasattr(self, name)

            and hasattr(self.graph, "_find_nodes_lookup_table")

            and self in self.graph._find_nodes_lookup_table

        ):

            update = True

            self.graph._find_nodes_lookup_table.remove(self)

        object.__setattr__(self, name, value)

        if update:

            self.graph._find_nodes_lookup_table.insert(self)





@compatibility(is_backward_compatible=True)

def map_arg(a: ArgumentT, fn: Callable[[Node], Argument]) -> ArgumentT:

    

    assert callable(fn), "torch.fx.map_arg(a, fn): fn must be a callable"

    return _fx_map_arg(a, fn)





@compatibility(is_backward_compatible=True)

def map_aggregate(a: ArgumentT, fn: Callable[[Argument], Argument]) -> ArgumentT:

    

    return _fx_map_aggregate(a, fn)

