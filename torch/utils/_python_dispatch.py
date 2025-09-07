                          

import contextlib

import functools

import warnings

from collections import deque

from collections.abc import Sequence

from dataclasses import dataclass

from typing import Optional, overload, Protocol, Union

from typing_extensions import TypeIs



import torch

import torchgen

import torchgen.model

from torch._C import (

    _get_dispatch_stack_at,

    _len_torch_dispatch_stack,

    _pop_torch_dispatch_stack,

    _push_on_torch_dispatch_stack,

    DispatchKey,

)





                                                                                                 

                                                                   

                                                                            

                                                                             

                                                                                         



_is_in_torch_dispatch_mode = False

_is_in_non_infra_torch_dispatch_mode = False

                                                                

_is_in_any_mode_without_ignore_compile_internals = False





def is_in_torch_dispatch_mode(include_infra_modes=True) -> bool:

    return (

        _is_in_torch_dispatch_mode

        if include_infra_modes

        else _is_in_non_infra_torch_dispatch_mode

    )





def is_in_any_mode_without_ignore_compile_internals() -> bool:

    return _is_in_any_mode_without_ignore_compile_internals





class TorchDispatchMode:

    



                                                                                   

                               

                                                                                     

                                                                                    

    supports_higher_order_operators = False



    def __init__(self, _dispatch_key=None):

        if _dispatch_key is not None:

            assert isinstance(_dispatch_key, torch._C.DispatchKey)

            self.__dict__["_dispatch_key"] = _dispatch_key



        self.old_dispatch_mode_flags: deque[bool] = deque()

        self.old_non_infra_dispatch_mode_flags: deque[bool] = deque()

        self.old_without_ignore_compile_internals_dispatch_mode_flags: deque[bool] = (

            deque()

        )



    def _lazy_init_old_dispatch_mode_flags(self):

        if not hasattr(self, "old_dispatch_mode_flags"):

            self.old_dispatch_mode_flags: deque[bool] = deque()                          



        if not hasattr(self, "old_non_infra_dispatch_mode_flags"):

            self.old_non_infra_dispatch_mode_flags: deque[bool] = deque()                          



        if not hasattr(

            self, "old_without_ignore_compile_internals_dispatch_mode_flags"

        ):

            self.old_without_ignore_compile_internals_dispatch_mode_flags: deque[                          

                bool

            ] = deque()



    def __torch_dispatch__(self, func, types, args=(), kwargs=None):

        raise NotImplementedError



    def __enter__(self):

        global _is_in_torch_dispatch_mode

        global _is_in_non_infra_torch_dispatch_mode

        global _is_in_any_mode_without_ignore_compile_internals



                                                                       

                                                                         

                                                                           

                                    

        self._lazy_init_old_dispatch_mode_flags()

        self.old_dispatch_mode_flags.append(_is_in_torch_dispatch_mode)

        _is_in_torch_dispatch_mode = True

        self.old_non_infra_dispatch_mode_flags.append(

            _is_in_non_infra_torch_dispatch_mode

        )

        _is_in_non_infra_torch_dispatch_mode = (

            _is_in_non_infra_torch_dispatch_mode or not self.is_infra_mode()

        )

        self.old_without_ignore_compile_internals_dispatch_mode_flags.append(

            _is_in_any_mode_without_ignore_compile_internals

        )

        _is_in_any_mode_without_ignore_compile_internals = (

            _is_in_any_mode_without_ignore_compile_internals

            or not self.ignore_compile_internals()

        )

        _push_mode(self)

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        mb_dk_or_mode_key = self.__dict__.get("_dispatch_key", None)

        if mb_dk_or_mode_key is None:

                                                                                                        

                                              

            mb_dk_or_mode_key = self.__dict__.get("_mode_key", None)

        global _is_in_torch_dispatch_mode

        _is_in_torch_dispatch_mode = self.old_dispatch_mode_flags.pop()

        global _is_in_non_infra_torch_dispatch_mode

        _is_in_non_infra_torch_dispatch_mode = (

            self.old_non_infra_dispatch_mode_flags.pop()

        )

        global _is_in_any_mode_without_ignore_compile_internals

        _is_in_any_mode_without_ignore_compile_internals = (

            self.old_without_ignore_compile_internals_dispatch_mode_flags.pop()

        )

        _pop_mode(mb_dk_or_mode_key)



    @classmethod

    def push(cls, *args, **kwargs):

        warnings.warn(

            "`Mode.push()` is no longer necessary and can be replaced with just `with Mode()`"

        )

        instance = cls(*args, **kwargs)

        return instance



    @classmethod

    def is_infra_mode(cls):

        return False



    @classmethod

    def ignore_compile_internals(cls):

        

        if cls.is_infra_mode():

            return True

        return False





def _get_current_dispatch_mode():

    stack_len = _len_torch_dispatch_stack()

                                                      

    if stack_len > 0:

        return _get_dispatch_stack_at(stack_len - 1)

    return None





def _detect_infra_mode(key):

    assert key in [

        torch._C._TorchDispatchModeKey.FUNCTIONAL,

        torch._C._TorchDispatchModeKey.PROXY,

    ]

    from torch._ops import _get_dispatch_mode_pre_dispatch



    pre_dispatch_mode = _get_dispatch_mode_pre_dispatch(key)

    post_dispatch_mode = torch._C._get_dispatch_mode(key)



    assert (pre_dispatch_mode is None) or (post_dispatch_mode is None)



    if pre_dispatch_mode is None:

        return post_dispatch_mode



    return pre_dispatch_mode





def _unset_infra_mode(key):

    from torch._ops import _get_dispatch_mode_pre_dispatch, unset_mode_pre_dispatch



    pre_dispatch_mode = _get_dispatch_mode_pre_dispatch(key)

    post_dispatch_mode = torch._C._get_dispatch_mode(key)

    if pre_dispatch_mode and post_dispatch_mode:

        raise AssertionError(

            "Can't have active infra mode on both pre and post dispatch mode stack"

        )



    if pre_dispatch_mode:

        mode = unset_mode_pre_dispatch(key)

        return mode

    if post_dispatch_mode:

        return torch._C._unset_dispatch_mode(key)





def _disable_infra_mode(key):

    assert key in (

        torch._C._TorchDispatchModeKey.FUNCTIONAL,

        torch._C._TorchDispatchModeKey.PROXY,

    )

    mode_unset = _unset_infra_mode(key)

    try:

        yield mode_unset

    finally:

        if mode_unset is not None:

            _push_mode(mode_unset)





def _get_current_dispatch_mode_stack():

    stack_len = _len_torch_dispatch_stack()

    return [_get_dispatch_stack_at(i) for i in range(stack_len)]





def _push_mode(mode: TorchDispatchMode):

    k = mode._dispatch_key if hasattr(mode, "_dispatch_key") else None

    assert k is None or k == torch._C.DispatchKey.PreDispatch

    if k is None:

        _push_on_torch_dispatch_stack(mode)

        return



    from torch._ops import _set_mode_pre_dispatch, get_cached_ops



                                                           

                                                                                     

    ks = torch._C._functionality_to_backend_keys(k)

    for op in get_cached_ops():

        for key in ks:

            op._uncache_dispatch(key)

    _set_mode_pre_dispatch(mode)





def _pop_mode(k: Optional[Union[DispatchKey, torch._C._TorchDispatchModeKey]] = None):

    if k == torch._C.DispatchKey.PreDispatch:                              

        from torch._ops import _pop_mode_from_pre_dispatch



        return _pop_mode_from_pre_dispatch()



    if k is None or isinstance(k, torch._C._TorchDispatchModeKey):

        return _pop_torch_dispatch_stack(k)





@contextlib.contextmanager

def _pop_mode_temporarily(k: Optional[DispatchKey] = None):

    old = _pop_mode(k)

    try:

        yield old

    finally:

        _push_mode(old)





@contextlib.contextmanager

def _disable_current_modes():

    from torch._ops import (

        _len_torch_dispatch_stack_pre_dispatch,

        _pop_mode_from_pre_dispatch,

    )

    from torch._subclasses.functional_tensor import FunctionalTensorMode

    from torch._subclasses.schema_check_mode import SchemaCheckMode

    from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode



    mode_len_pre_dispatch = _len_torch_dispatch_stack_pre_dispatch()

    old_pre_dispatch_modes = [

        _pop_mode_from_pre_dispatch() for _ in range(mode_len_pre_dispatch)

    ]



    has_proxy_mode_in_pre_dispatch = False

    has_functional_mode_in_pre_dispatch = False

    has_schema_check_mode_in_pre_dispatch = False



    for i in old_pre_dispatch_modes:

        if isinstance(i, ProxyTorchDispatchMode):

            has_proxy_mode_in_pre_dispatch = True

        if isinstance(i, FunctionalTensorMode):

            has_functional_mode_in_pre_dispatch = True

        if isinstance(i, SchemaCheckMode):

            has_schema_check_mode_in_pre_dispatch = True



    mode_len = _len_torch_dispatch_stack()

    old_modes = [_pop_mode() for _ in range(mode_len)]



    for old in old_modes:

        if (

            isinstance(old, FunctionalTensorMode)

            and has_functional_mode_in_pre_dispatch

        ):

            raise AssertionError(

                "Can't have FunctionalMode available both in PreDispatch and Python Key"

            )

        if isinstance(old, ProxyTorchDispatchMode) and has_proxy_mode_in_pre_dispatch:

            raise AssertionError(

                "Can't have ProxyTorchDispatchMode available both in PreDispatch and Python Key"

            )

        if isinstance(old, SchemaCheckMode) and has_schema_check_mode_in_pre_dispatch:

            raise AssertionError(

                "Can't have SchemaCheckMode available both in PreDispatch and Python Key"

            )



                                                              

    try:

        yield old_pre_dispatch_modes + old_modes

    finally:

        for mode in reversed(old_modes):

            _push_mode(mode)

        for mode in reversed(old_pre_dispatch_modes):

            _push_mode(mode)





class BaseTorchDispatchMode(TorchDispatchMode):

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):

        if kwargs is None:

            kwargs = {}

        return func(*args, **kwargs)





                                                                  

class TensorWithFlatten(Protocol):

    def __tensor_flatten__(self) -> tuple[Sequence[str], object]: ...



    @staticmethod

    def __tensor_unflatten__(

        inner_tensors: int, flatten_spec: int, outer_size: int, outer_stride: int

    ) -> torch.Tensor: ...



                                                                  

                                                                   

                                                  



    shape: torch._C.Size



    @overload

    def stride(self, dim: None = None) -> tuple[int, ...]: ...



    @overload

    def stride(self, dim: int) -> int: ...



    @overload

    def size(self, dim: None = None) -> tuple[int, ...]: ...



    @overload

    def size(self, dim: int) -> int: ...



    def storage_offset(self) -> int: ...



    def dim(self) -> int: ...



    @overload

    def to(

        self,

        dtype: torch.types._dtype,

        non_blocking: bool = False,

        copy: bool = False,

        *,

        memory_format: Optional[torch.memory_format] = None,

    ) -> torch.Tensor: ...



    @overload

    def to(

        self,

        device: Optional["torch._prims_common.DeviceLikeType"] = None,

        dtype: Optional[torch.types._dtype] = None,

        non_blocking: bool = False,

        copy: bool = False,

        *,

        memory_format: Optional[torch.memory_format] = None,

    ) -> torch.Tensor: ...



    @overload

    def to(

        self,

        other: torch.Tensor,

        non_blocking: bool = False,

        copy: bool = False,

        *,

        memory_format: Optional[torch.memory_format] = None,

    ) -> torch.Tensor: ...





def is_traceable_wrapper_subclass(t: object) -> TypeIs[TensorWithFlatten]:

    

    is_subclass = isinstance(t, torch.Tensor) and type(t) is not torch.Tensor

    return (

        is_subclass

        and hasattr(t, "__tensor_flatten__")

        and hasattr(t, "__tensor_unflatten__")

    )





def is_traceable_wrapper_subclass_type(t: type) -> TypeIs[type[TensorWithFlatten]]:

    

    return (

        issubclass(t, torch.Tensor)

        and t is not torch.Tensor

        and hasattr(t, "__tensor_flatten__")

        and hasattr(t, "__tensor_unflatten__")

    )





def transform_subclass(t, callback, outer_size=None, outer_stride=None):

    

    outer_size = outer_size if outer_size is not None else t.size()

    outer_stride = outer_stride if outer_stride is not None else t.stride()



    attrs, ctx = t.__tensor_flatten__()

    transformed_tensors_dict = {}

    for attr in attrs:

        transformed_tensors_dict[attr] = callback(attr, getattr(t, attr))

    sub = type(t).__tensor_unflatten__(

        transformed_tensors_dict, ctx, outer_size, outer_stride

    )



                                                                        

                                                                                   

                                               

    assert sub.shape == outer_size, (

        f"Expected return value from {type(t)}__tensor_unflatten__() to have "

        f"shape equal to {outer_size}, but got: {sub.shape}"

    )

    assert sub.stride() == outer_stride, (

        f"Expected return value from {type(t)}__tensor_unflatten__() to have "

        f"stride equal to {outer_stride}, but got: {sub.stride()}"

    )



    return sub





def _correct_storage_aliasing(func, schema_info, args, outs):

    

    assert isinstance(func, torch._ops.OpOverload)

    assert isinstance(args, tuple)

    assert isinstance(outs, (list, tuple))



    def alias_non_inplace_storage(arg, ret):

                                                

                                                              

                                                                                  

                                                                               

                                                                                      

                                                                 

         

                                                                                   

                                                                                        

                                                                               

        arg_type = type(arg)

        ret_type = type(ret)

        if arg_type is not ret_type and (

            is_traceable_wrapper_subclass_type(arg_type)

            or is_traceable_wrapper_subclass_type(ret_type)

        ):

            ret_list = ret if isinstance(ret, list) else [ret]

            for r in ret_list:

                assert type(arg) == type(

                    r

                ), f"""Called {str(func)} with input of type {type(arg)}
and output of type {type(ret)}. But expected types to match."""

                                                                                

                                                         

                                                                             

                                                                                                       

              

                                                                                                                    

                                                                                                

                                                               

                                                                              

                                                                                            



        if isinstance(ret, list):

            for r in ret:

                torch._functionalize_unsafe_set(r, arg)

        else:

            assert isinstance(ret, torch.Tensor), f"type: {type(ret)}"

            torch._functionalize_unsafe_set(ret, arg)



    for arg_idx, schema_arg in enumerate(schema_info.args):

        for return_idx, schema_out in enumerate(schema_info.outs):

            is_read_only_alias_match = (

                schema_arg.alias_set & schema_out.alias_set

            ) and not schema_arg.is_write

            if is_read_only_alias_match:

                alias_non_inplace_storage(args[arg_idx], outs[return_idx])





                                                                   

                                                                                                                 

                                                                                                        

@dataclass

class AliasInfo:

    alias_set: set[str]

    is_write: bool

    name: Optional[str]





@dataclass

class SchemaInfo:

    args: list[AliasInfo]

    outs: list[AliasInfo]



                                                                                  

                                                                                    

                                                                                   

                                                                                      

                                                                                       

                                                                                   

    int_tags: list[int]





                                                        

                                                                      

@functools.cache

def get_alias_info(func) -> SchemaInfo:

                                                                                           

                                                    

    if func.namespace == "aten":

        torchgen_schema_str = str(func._schema)

        assert torchgen_schema_str.startswith("aten::")

                                                                                

                                                 

        torchgen_schema_str = torchgen_schema_str[6:]

        import re



                                                                                

                                   

        torchgen_schema_str = re.sub(r"=\[[0, ]+\]", "=0", torchgen_schema_str)

        torchgen_schema_str = re.sub(r"=\[[1, ]+\]", "=1", torchgen_schema_str)

                                      

        torchgen_schema_str = re.sub(

            r"=\[(-?[0-9]+), (-?[0-9]+)\]", r"=[\1,\2]", torchgen_schema_str

        )

        torchgen_schema = torchgen.model.FunctionSchema.parse(torchgen_schema_str)

        arg_schemas = [

            AliasInfo(

                alias_set=(

                    set() if a.annotation is None else set(a.annotation.alias_set)

                ),

                is_write=a.annotation is not None and a.annotation.is_write,

                name=a.name,

            )

            for a in torchgen_schema.arguments.flat_all

        ]

        out_schemas = [

            AliasInfo(

                alias_set=(

                    set() if a.annotation is None else set(a.annotation.alias_set)

                ),

                is_write=a.annotation is not None and a.annotation.is_write,

                name=a.name,

            )

            for a in torchgen_schema.returns

        ]

    else:

                                                                                         

        arg_schemas = [

            AliasInfo(

                alias_set=(

                    set() if a.alias_info is None else set(a.alias_info.before_set)

                ),

                is_write=a.alias_info is not None and a.alias_info.is_write,

                name=a.name,

            )

            for a in func._schema.arguments

        ]

        out_schemas = [

            AliasInfo(

                alias_set=(

                    set() if a.alias_info is None else set(a.alias_info.before_set)

                ),

                is_write=a.alias_info is not None and a.alias_info.is_write,

                name=a.name,

            )

            for a in func._schema.returns

        ]

    schema_info = SchemaInfo(

        args=arg_schemas, outs=out_schemas, int_tags=[int(x) for x in func.tags]

    )

    return schema_info





                                      

_TORCH_TAG_INPLACE_VIEW_INT = int(torch.Tag.inplace_view)                               





def return_and_correct_aliasing(func, args, kwargs, out):

    



                                                                                               

                                                              

    schema_info = get_alias_info(func)



    def get_write_alias(x):

        alias_set = x.alias_set

        if not alias_set or not x.is_write:

            return None

                                                                                                                   

        assert len(alias_set) == 1

                                                                                      

                                       

        return next(iter(alias_set))



    def get_arg_from_alias(output_alias, schema_info, args, kwargs):

        new_args, new_kwargs = torch.fx.operator_schemas.normalize_function(                      

            func, args=args, kwargs=kwargs

        )



        arg_indices = [

            i for i, a in enumerate(schema_info.args) if output_alias in a.alias_set

        ]

                                                                                                                               

        assert len(arg_indices) == 1

        idx = arg_indices[0]

        arg_info = schema_info.args[idx]

        if arg_info.name is not None and arg_info.name in new_kwargs:

            return new_kwargs[arg_info.name]

        return new_args[idx]



                                                                                          

                           

    _correct_storage_aliasing(

        func, schema_info, args, (out,) if not isinstance(out, tuple) else out

    )



                                                                                                 

                                

                                          

    if _TORCH_TAG_INPLACE_VIEW_INT in schema_info.int_tags:

                                                                                         

                                                            

        mutated_args = [

            x

            for i, x in enumerate(args)

            if get_write_alias(schema_info.args[i]) is not None

        ]

                                                                                                  

                                                                         

        assert len(mutated_args) == 1

                                                                                                            

                                                                                                           

                                                                                                  

        from torch._subclasses.functional_tensor import FunctionalTensor



        if not isinstance(mutated_args[0], FunctionalTensor):

            with torch.utils._mode_utils.no_dispatch():

                                                       

                                                                       

                meta_in_tls = torch._C._meta_in_tls_dispatch_include()

                torch._C._set_meta_in_tls_dispatch_include(True)

                try:

                    func(*args, **kwargs)

                finally:

                    torch._C._set_meta_in_tls_dispatch_include(meta_in_tls)



                                                                                                           



                                                       

    schema_info_outs_write_aliases = [get_write_alias(r) for r in schema_info.outs]

                                                                                              

    if not any(x is not None for x in schema_info_outs_write_aliases):

        return out



                                                                                                        

    if not all(x is not None for x in schema_info_outs_write_aliases):

        raise RuntimeError("Unsupported schema: " + str(func._schema))



    if len(schema_info_outs_write_aliases) == 1:

        return get_arg_from_alias(

            schema_info_outs_write_aliases[0], schema_info, args, kwargs

        )



                                                                                        

    outs_to_return = type(out)(

        [

            (get_arg_from_alias(write_alias, schema_info, args, kwargs))

            for write_alias in schema_info_outs_write_aliases

        ]

    )

    return outs_to_return

