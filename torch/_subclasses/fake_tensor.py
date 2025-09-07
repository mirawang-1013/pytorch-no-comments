                                

from __future__ import annotations



import atexit

import contextlib

import dataclasses

import functools

import logging

import math

import os

import threading

import traceback

import types

import typing

import weakref

from collections import defaultdict

from dataclasses import dataclass

from typing import Any, Callable, cast, Literal, Optional, TYPE_CHECKING, TypeVar, Union

from typing_extensions import Self, TypeGuard

from weakref import ReferenceType



import torch

import torch._library.utils as library_utils

from torch import SymBool, SymFloat, SymInt, Tensor

from torch._C._functorch import is_functorch_wrapped_tensor, is_legacy_batchedtensor

from torch._library.fake_class_registry import FakeScriptObject

from torch._library.fake_profile import MissingOpProfile

from torch._logging import dtrace_structured

from torch._prims_common import suggest_memory_format

from torch._subclasses.meta_utils import (

    assert_eq,

    assert_metadata_eq,

    is_sparse_any,

    is_sparse_compressed,

    MetaConverter,

)

from torch._utils import render_call

from torch.fx.immutable_collections import immutable_dict

from torch.fx.operator_schemas import normalize_function

from torch.multiprocessing.reductions import StorageWeakRef

from torch.overrides import TorchFunctionMode

from torch.types import IntLikeType, py_sym_types

from torch.utils._backport_slots import dataclass_slots

from torch.utils._mode_utils import no_dispatch

from torch.utils._python_dispatch import (

    is_traceable_wrapper_subclass,

    TorchDispatchMode,

)

from torch.utils._pytree import KeyPath, keystr, PyTree, tree_map, tree_map_, TreeSpec

from torch.utils._stats import count

from torch.utils._traceback import CapturedTraceback



from ._fake_tensor_utils import _CacheKeyState, _PySymInputStub, _SymIntOutputStub





if TYPE_CHECKING:

    from collections.abc import Generator, Iterable, Mapping, Sequence

    from types import TracebackType



    from torch._guards import Source

    from torch._ops import OpOverload

    from torch.fx.experimental.symbolic_shapes import ShapeEnv, SymbolicContext



log = logging.getLogger(__name__)

hc_log = torch._logging.getArtifactLogger(__name__, "hierarchical_compile")



                                                                      

                                                                        

try:

    not_implemented_log = torch._logging.getArtifactLogger(__name__, "not_implemented")

except ValueError as e:

    if "'not_implemented' not registered" in str(e):

        not_implemented_log = logging.getLogger(__name__ + ".not_implemented")

    else:

        raise e





DimList = list



pytree = torch.utils._pytree

T = TypeVar("T")



aten = torch._ops.ops.aten



CONSTANT_NUMEL_LIMIT = 1



RECURSION_COUNT = 0





                                                   

                                                      

                                                    

                                  

class IncrementRecursionCount:

    def __init__(self) -> None:

        global RECURSION_COUNT

        RECURSION_COUNT += 1



    def __del__(self) -> None:

        global RECURSION_COUNT

        RECURSION_COUNT -= 1





@dataclass

class UnsupportedFakeTensorException(RuntimeError):

    reason: str





@dataclass

class DynamicOutputShapeException(RuntimeError):

    func: OpOverload





@dataclass

class DataDependentOutputException(RuntimeError):

    func: OpOverload





@dataclass

class UnsupportedOperatorException(RuntimeError):

    func: OpOverload





@dataclass

class UnsupportedMutationAliasingException(RuntimeError):

    reason: str





@dataclass

class MetadataMismatchError(RuntimeError):

    reason: str





class FakeTensorTLS(threading.local):

                                                                

                                                            

    allow_non_fake_inputs_override: Optional[bool]



    def __init__(self) -> None:

        self.allow_non_fake_inputs_override = None





fake_tensor_tls = FakeTensorTLS()





def ordered_set(*items: T) -> dict[T, Literal[True]]:

    return dict.fromkeys(items, True)





@contextlib.contextmanager

def unset_fake_temporarily() -> Generator[Optional[TorchDispatchMode], None, None]:

    old = torch._C._unset_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE)

    try:

        yield old

    finally:

        if old is not None:

            torch._C._set_dispatch_mode(old)





@contextlib.contextmanager

def disable_fake_tensor_cache(fake_mode: FakeTensorMode) -> Generator[None, None, None]:

    old_value: bool = fake_mode.cache_enabled

    try:

        fake_mode.cache_enabled = False

        yield

    finally:

        fake_mode.cache_enabled = old_value





def get_plain_tensors(

    subclass: Tensor, *, out: list[Union[Tensor, int, SymInt]]

) -> list[Union[Tensor, int, SymInt]]:

                                                                    

    todo = [subclass]

    while todo:

        curr = todo.pop()

        if not is_traceable_wrapper_subclass(curr):

            out.append(curr)

            continue



        inner_keys, _ = curr.__tensor_flatten__()

        todo.extend(getattr(curr, key) for key in reversed(inner_keys))



    return out





def is_fake(x: object) -> TypeGuard[Tensor]:

    from torch._subclasses.functional_tensor import FunctionalTensor



    if isinstance(x, FakeTensor):

        return True

    if is_traceable_wrapper_subclass(x):

        attrs, _ = type(x).__tensor_flatten__(x)

        flattened_tensors = [getattr(x, attr) for attr in attrs]

        all_fake = all(is_fake(x) for x in flattened_tensors)

        any_fake = any(is_fake(x) for x in flattened_tensors)

        assert all_fake == any_fake, "got mixed fake and real tensors!"

        return all_fake

    elif isinstance(x, FunctionalTensor):

        return is_fake(x.elem)

    elif isinstance(x, Tensor) and torch._is_functional_tensor(x):

        reapply_views = torch._C._functionalization_reapply_views_tls()

        unwrapped = torch._C._functorch._unwrap_functional_tensor(x, reapply_views)

        return is_fake(unwrapped)

    elif isinstance(x, Tensor) and is_functorch_wrapped_tensor(x):

        unwrapped = torch._C._functorch.get_unwrapped(x)

        return is_fake(unwrapped)

    return False





def maybe_get_fake_mode(t: object) -> Optional[FakeTensorMode]:

    from torch._subclasses.functional_tensor import FunctionalTensor



    if isinstance(t, FakeTensor):

        return t.fake_mode

    if is_traceable_wrapper_subclass(t):

        inner_tensor_names, _ = t.__tensor_flatten__()

        modes = [

            maybe_get_fake_mode(getattr(t, t_name)) for t_name in inner_tensor_names

        ]

        m = modes[0]

        assert all(m is x for x in modes)

        return m

    elif isinstance(t, FunctionalTensor):

        return maybe_get_fake_mode(t.elem)

    elif isinstance(t, Tensor) and torch._is_functional_tensor(t):

        reapply_views = torch._C._functionalization_reapply_views_tls()

        unwrapped = torch._C._functorch._unwrap_functional_tensor(t, reapply_views)

        return maybe_get_fake_mode(unwrapped)

    elif isinstance(t, Tensor) and is_functorch_wrapped_tensor(t):

        unwrapped = torch._C._functorch.get_unwrapped(t)

        return maybe_get_fake_mode(unwrapped)

    return None





@functools.cache

def get_schema_info(func: OpOverload) -> torch._C._SchemaInfo:

    return torch._C._SchemaInfo(func._schema)





                                                                                  

                                                                                   

                                  

                                                                              

                                                   

@functools.cache

def torch_decomp_decompositions(func: OpOverload) -> bool:

    from torch._decomp import decomposition_table



    decompositions = torch._decomp.decompositions

                                                                

                                                                    

                                                      

    return decomposition_table[func].__module__.startswith(

        "torch._decomp"

    ) and decomposition_table[func].__name__ in dir(decompositions)





def tree_flatten_only(ty: type[T], tree: PyTree) -> list[T]:

    flat_vals = pytree.tree_leaves(tree)

    return [elem for elem in flat_vals if isinstance(elem, ty)]





def _is_plain_tensor(t: object) -> bool:

    return (

        type(t) is Tensor

        and t.layout == torch.strided

        and not (

            t.is_sparse

            or t.is_nested

            or is_functorch_wrapped_tensor(t)

            or is_legacy_batchedtensor(t)

            or torch._is_functional_tensor(t)

        )

    )





                                                            

                                                                      

                                                         

                                                 

class FakeTensorConverter:

    @property

    def tensor_memo(

        self,

    ) -> weakref.WeakValueDictionary:

                                

                                                                                                          

        return self.meta_converter.tensor_memo



    meta_converter: MetaConverter

    constant_storage_mapping: dict[StorageWeakRef, list[ReferenceType]]

    export: bool



    def __init__(self, *, copy_data: bool = False, export: bool = False) -> None:

        self.meta_converter = MetaConverter(copy_data=copy_data)

        self.export = export



                                                               

        self.constant_storage_mapping = {}



    def add_constant_storage_mapping(self, fake_tensor: FakeTensor) -> None:

                                                   

                                            

                                                       

        assert isinstance(fake_tensor, FakeTensor) and fake_tensor.constant is not None

        weak_st = StorageWeakRef(fake_tensor.constant._typed_storage())



                                                                       

                                                                         

                                                                            

        if weak_st not in self.constant_storage_mapping:

            self.constant_storage_mapping[weak_st] = []

        self.constant_storage_mapping[weak_st].append(weakref.ref(fake_tensor))



    def invalidate_constant_aliases(self, tensor: Tensor) -> None:

        assert not isinstance(tensor, FakeTensor)



        weak_st = StorageWeakRef(tensor._typed_storage())

        if weak_st not in self.constant_storage_mapping:

            return



        for weak_tensor_ref in self.constant_storage_mapping[weak_st]:

            ten = weak_tensor_ref()

            if ten is not None:

                ten._fix_weakref()

                ten.constant = None



        del self.constant_storage_mapping[weak_st]



    def _get_memo(self, t: Tensor) -> Optional[FakeTensor]:

        tid = self.meta_converter.describer.lookup_tensor.get(t)

        if tid is None:

            return None

        return self.tensor_memo.get(tid)



    def set_tensor_memo(self, t: Tensor, v: FakeTensor) -> None:

        tid = self.meta_converter.describer.get_tensor_id(t)

        self.meta_converter.tensor_memo[tid] = v



                                                                             

                                                                   

     

                                                                   

                                                                         

                                                                                

    def from_real_tensor(

        self,

        fake_mode: FakeTensorMode,

        t: Tensor,

        make_constant: bool = False,

        shape_env: Optional[ShapeEnv] = None,

        *,

        source: Optional[Source] = None,

        symbolic_context: Optional[SymbolicContext] = None,

        trace: bool = True,

    ) -> FakeTensor:

                                                           

        if not symbolic_context and not source and shape_env:

            if tracing_context := torch._guards.TracingContext.try_get():

                if t in tracing_context.tensor_to_context:

                    symbolic_context = tracing_context.tensor_to_context[t]

                    from torch.fx.experimental.symbolic_shapes import (

                        StatefulSymbolicContext,

                    )



                    assert isinstance(symbolic_context, StatefulSymbolicContext)

                    source = symbolic_context.tensor_source



        maybe_memo = self._get_memo(t)

        if maybe_memo is not None:

            return maybe_memo

                                          

        if t.is_quantized:

            raise UnsupportedFakeTensorException("quantized nyi in meta tensors")

        if type(t) is torch.nn.Parameter:

            assert not make_constant



        constant = t if make_constant else None



                                                                               

                                                                                 

                                 

        def mk_fake_tensor(

            make_meta_t: Callable[[], object], device: Union[torch.device, str]

        ) -> FakeTensor:

                                                            

                                                                      

                                                                    

                                                             

                                                                

                                                               

                                           

            with no_dispatch():

                return FakeTensor(

                    fake_mode,

                    make_meta_t(),

                    device,

                                                                            

                                                        

                    constant=constant,

                )



        out = self.meta_converter(

            t,

            shape_env=shape_env,

            callback=mk_fake_tensor,

            source=source,

            symbolic_context=symbolic_context,

            trace=trace,

        )

        if out is NotImplemented:

            raise UnsupportedFakeTensorException("meta converter nyi")



        from torch._dynamo.source import RandomValueSource



        value = None

        if (

            not self.export

            and _is_plain_tensor(t)                                           

            and t.dim() == 0

            and t.device.type == "cpu"

                                                                            

                                                                        

                                                                             

                                                                           

                                                

            and t.dtype

            in [torch.int64, torch.int32, torch.int16, torch.int8, torch.float64]

            and source is not None

                                                                           

                                                                              

                                                                            

                                                                           

                                                                             

                                                                           

                                                                              

                                                                          

                                                                            

                       

             

                                                               

                                                                          

                                                        

             

                                                                            

                                                                                  

            and not isinstance(source, RandomValueSource)

                                                                           

                                                                           

                                        

            and shape_env is not None

        ):

            from torch._dynamo.source import CallMethodItemSource, FloatTensorSource

            from torch.fx.experimental.symbolic_shapes import DimDynamic



            with no_dispatch():

                value = t.item()

            if not math.isnan(value) and not math.isinf(value):

                                                                          

                if isinstance(source, FloatTensorSource):

                    item_source = source.base

                else:

                    item_source = CallMethodItemSource(source)

                symbol = shape_env.create_unspecified_symbol(

                    value,

                    source=item_source,

                    dynamic_dim=DimDynamic.DYNAMIC,

                    symbolic_context=symbolic_context,

                )

                                                                          

                          

                if t.dtype == torch.int64:

                    out.item_memo = shape_env.create_symintnode(

                        symbol,

                        hint=value,

                        source=item_source,

                    )

                elif t.dtype == torch.float64:

                    out.item_memo = shape_env.create_symfloatnode(

                        symbol,

                        hint=value,

                        source=item_source,

                    )

        if make_constant:

            self.add_constant_storage_mapping(out)

                                         

        return out



                                                          

    def from_meta_and_device(

        self,

        fake_mode: FakeTensorMode,

        t: Tensor,

        device: torch.device,

        pytype: Optional[type[torch.Tensor]] = None,

        dispatch_keys: Optional[torch.DispatchKeySet] = None,

    ) -> FakeTensor:

        assert t.device.type == "meta", (

            f"tensor's device must be `meta`, got {t.device.type} instead"

        )

                                                                             

                                                                           

        maybe_memo = self._get_memo(t)

        if maybe_memo is not None:

            return maybe_memo

        out = FakeTensor(

            fake_mode, t, device, pytype=pytype, dispatch_keys=dispatch_keys

        )

        self.set_tensor_memo(t, out)

        return out





@functools.cache

def init_gpu_context(device: torch.device) -> None:

                                                                                               

    if torch.cuda.is_available() or torch.xpu.is_available():

        (

            torch.empty(1, device=device)

            if torch.version.hip is None

            else torch.zeros(1, device=device)

        )





@contextlib.contextmanager

def in_kernel_invocation_manager(

    fake_mode: FakeTensorMode,

) -> Generator[None, None, None]:

                                           

    prev_in_kernel = fake_mode.in_kernel_invocation

    meta_in_tls = torch._C._meta_in_tls_dispatch_include()

    assert meta_in_tls == prev_in_kernel, f"{meta_in_tls}, {prev_in_kernel}"



    with torch._C._DisableTorchDispatch():

        fake_mode.in_kernel_invocation = True

                                                                          

                                                            

        with torch._C._PreserveDispatchKeyGuard():

            torch._C._set_meta_in_tls_dispatch_include(True)

            try:

                yield

            finally:

                fake_mode.in_kernel_invocation = prev_in_kernel

                                                                            





                                                                 

def should_allow_numbers_as_tensors(func: OpOverload) -> bool:

    return torch._C._should_allow_numbers_as_tensors(

        func.name().split("::")[-1].split(".")[0]

    )





class FakeTensorConfig:

    debug = os.environ.get("TORCH_FAKE_TENSOR_DEBUG", "0") == "1"





                                                                              

                                                                          

                                                                

 

                                                                      

                                                                             

                                                                 

 

                                                                            

                                                                       

                                                          

class SymNumberMemoDescriptor:

    _name: str



                                                                              

                                                                          

                                                                             

                                                                                

                                              

    _is_nested_int: bool



    def __init__(self, *, is_nested_int: bool = False) -> None:

        self._is_nested_int = is_nested_int



    def __set_name__(self, owner: str, name: str) -> None:

        self._name = name



    def _memo(self, obj: FakeTensor) -> str:

        return f"_{self._name}"



    def _memo_vc(self, obj: FakeTensor) -> str:

        return f"_{self._name}_vc"



                                                                         

                                                                        

                                                                              

                                                  

    def _memo_epoch(self, obj: FakeTensor) -> str:

        return f"_{self._name}_epoch"



    def __get__(

        self, obj: FakeTensor, objtype: Optional[type[FakeTensor]] = None

    ) -> Optional[Union[torch.SymInt, torch.SymFloat]]:

        if (r := getattr(obj, self._memo(obj))) is None:

            return None



                                                                              

        if isinstance(r, torch.SymFloat) and r.node.hint is not None:

            return r



                                                                        

                

        if (

            not self._is_nested_int and getattr(obj, self._memo_vc(obj)) != obj._version

        ) or (

            not self._is_nested_int

            and getattr(obj, self._memo_epoch(obj)) != obj.fake_mode.epoch

        ):

            setattr(obj, self._memo(obj), None)

            return None

        return r



    def __set__(

        self, obj: FakeTensor, value: Optional[Union[torch.SymInt, torch.SymFloat]]

    ) -> None:

        if value is None:

            setattr(obj, self._memo(obj), None)

            setattr(obj, self._memo_vc(obj), None)

            setattr(obj, self._memo_epoch(obj), None)

        elif not obj.is_inference() or self._is_nested_int:

            setattr(obj, self._memo(obj), value)

            if not self._is_nested_int:

                setattr(obj, self._memo_vc(obj), obj._version)

            setattr(obj, self._memo_epoch(obj), obj.fake_mode.epoch)





class FakeTensor(Tensor):

    



    fake_device: torch.device

    fake_mode: FakeTensorMode

    constant: Optional[Tensor]

    real_tensor: Optional[Tensor]



                                                                     

                                                                     

                                     

    nonzero_memo = SymNumberMemoDescriptor()

    item_memo = SymNumberMemoDescriptor()

    unique_memo = SymNumberMemoDescriptor()

    unique_consecutive_memo = SymNumberMemoDescriptor()



                                                                     

                                                                     

                 

    nested_int_memo = SymNumberMemoDescriptor(is_nested_int=True)



                                                                        

                                                                     

                 

    pytype: Optional[type[Tensor]]

    dispatch_keys: Optional[torch.DispatchKeySet]



                                                            

                                                                

    _mode_key = torch._C._TorchDispatchModeKey.FAKE



    @property

    def device(self) -> torch.device:

        if self.fake_mode.in_kernel_invocation:

            return torch.device("meta")

        else:

            return self.fake_device



    @device.setter

    def device(self, _: torch.device) -> None:

        raise NotImplementedError



                                       

                                                                

                                                                    

                                                                      

                                                                             

                                                                       

                                                                   

                                                               

                                                              

                                                                        

                                                   

                                                                  

                                                                   

                                                                              



                                                 

    @property

    def names(self) -> list[str]:

        raise UnsupportedFakeTensorException(

            "torch.compile doesn't support named tensors"

        )



    @names.setter

    def names(self, _: list[str]) -> None:

        raise NotImplementedError



    @staticmethod

    def __new__(

        cls,

        fake_mode: FakeTensorMode,

        elem: Tensor,

        device: torch.device,

        constant: Optional[Tensor] = None,

        real_tensor: Optional[Tensor] = None,

        pytype: Optional[type[Tensor]] = None,

        dispatch_keys: Optional[torch.DispatchKeySet] = None,

    ) -> Self:

        self = Tensor._make_subclass(

            cls,

            elem,

            elem.requires_grad,

            dispatch_device=True,

            device_for_backend_keys=device,

        )

        if not fake_mode._allow_unsafe_data_ptr_access:

            torch._C._set_throw_on_mutable_data_ptr(self)

        else:

            torch._C._set_warn_deprecated_on_mutable_data_ptr(self)



        assert elem.device.type == "meta", elem.device.type

        device = device if isinstance(device, torch.device) else torch.device(device)

                                                                      

                                                                        

                                                                         

                                                                           

                                                                               

                                                                           

            

        if not fake_mode.allow_meta:

            assert device.type != "meta"

                           

        if device.type in ["cuda", "xpu"]:

            init_gpu_context(device)



        if (

            device.type

            in ["cuda", "hpu", "xpu", "mps", torch._C._get_privateuse1_backend_name()]

            and device.index is None

        ):

            if device.type != "mps" and getattr(torch, device.type).is_initialized():

                device = torch.device(

                    f"{device.type}:{getattr(torch, device.type).current_device()}"

                )

            else:

                device = torch.device(f"{device.type}:0")

        self.fake_device = device

        self.fake_mode = fake_mode

        self.constant = constant

        self.pytype = pytype

        self.dispatch_keys = dispatch_keys

        assert not isinstance(real_tensor, FakeTensor)

        self.real_tensor = real_tensor

        self.nonzero_memo = None

        self.item_memo = None

        self.unique_memo = None

        self.unique_consecutive_memo = None

        self.nested_int_memo = None



        if FakeTensorConfig.debug:

            self._debug_trace = CapturedTraceback.extract()                              

        return self



                                                              

                                                                     

                                                                            

                                                                     

                                           

     

                                                                             

     

                              

                                 

     

                         

     

                              

                                         

                                                          

                                                                     

     

    def __init__(self, *args: object, **kwargs: object) -> None:

        super().__init__()



    @staticmethod

    def from_tensor(t: Tensor, fake_mode: FakeTensorMode) -> FakeTensor:

        return fake_mode.from_tensor(t)



    @classmethod

    @count

    def __torch_dispatch__(                                 

        cls,

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object] = (),

        kwargs: Mapping[str, object] = immutable_dict(),

    ) -> object:

                                                         

                                    

        if func == torch.ops.prim.device.default:

            assert len(args) == 1 and isinstance(args[0], FakeTensor)

            if args[0].fake_mode.in_kernel_invocation:

                return torch.device("meta")

            else:

                return args[0].fake_device



                                                                                 

                                                                        

                                                                    

                                                                      

                                                                              

                                                            

                                                                         

                                                   

                                                            

        if handler := _DISPATCH_META_HANDLERS.get(func):

            return handler(args)



                                                                            

                                                                        

                                                                         

                                                                         

                                      

        unrecognized_types = [

            t for t in types if not issubclass(t, FakeTensor) and t is not Tensor

        ]

        if unrecognized_types:

            not_implemented_log.debug(

                "FakeTensor unrecognized subclass(es): %s", unrecognized_types

            )

            return NotImplemented



        fake_mode = None

        for arg in pytree.arg_tree_leaves(*args, **kwargs):

            if isinstance(arg, FakeTensor):

                fake_mode = arg.fake_mode

                break



        assert fake_mode is not None



                                                                      

                                                                       

                                                                           

                                                                           

                                                                 

                                                                       

                  

        maybe_cur_fake_mode = torch._C._get_dispatch_mode(

            torch._C._TorchDispatchModeKey.FAKE

        )

        if maybe_cur_fake_mode:

            not_implemented_log.debug(

                "FakeTensor mode already active: %s in %s",

                fake_mode,

                maybe_cur_fake_mode,

            )

            return NotImplemented



        assert not fake_mode.in_kernel_invocation



        with fake_mode:

            return func(*args, **kwargs)



    @staticmethod

    def _find_common_device(

        func: OpOverload, flat_args: Sequence[object]

    ) -> tuple[torch.device, bool]:

                                                          



                                                               

                                                                

                                                 

        common_device = None

        has_scalar_only_inputs = False

        is_cpu_zero_dim = None



                                                                            

        mixed_device_fns = ordered_set(

            aten._foreach_copy.default,

        )



                                                                                       

        bypass_zero_dim_cpu_tensor_check_ops = ordered_set(

            aten.nextafter.default,

        )



        def check_cpu_device(device: torch.device) -> bool:

            return device.type == "cpu"



        def cpu_zero_dim(t: Tensor) -> bool:

            return check_cpu_device(t.device) and t.dim() == 0



        def merge_devices(t: object) -> None:

            nonlocal common_device

            nonlocal is_cpu_zero_dim

            if not isinstance(t, FakeTensor):

                return



            if common_device is None:

                common_device = t.device

                is_cpu_zero_dim = cpu_zero_dim(t)

                return



            t_is_cpu_zero_dim = cpu_zero_dim(t)

            if t.device == common_device:

                if is_cpu_zero_dim:

                    is_cpu_zero_dim = t_is_cpu_zero_dim

                return



            is_bypass_zero_dim_cpu_tensor_check_op = (

                func in bypass_zero_dim_cpu_tensor_check_ops

            )



                                   

                                                                      

            if t_is_cpu_zero_dim and not is_bypass_zero_dim_cpu_tensor_check_op:

                return



                                                                

            if is_cpu_zero_dim and not is_bypass_zero_dim_cpu_tensor_check_op:

                common_device = t.device

                is_cpu_zero_dim = t_is_cpu_zero_dim

                return



                                                                         

                                                                        

                                                                              

                               

            if func in mixed_device_fns:

                if any(map(check_cpu_device, (common_device, t.device))):

                    return



                                                                               

            prefer_device_type = torch._functorch.config.fake_tensor_prefer_device_type

            if prefer_device_type is not None:

                common_has_preferred = prefer_device_type in common_device.type

                t_has_preferred = prefer_device_type in t.device.type



                if not common_has_preferred and t_has_preferred:

                                                         

                    common_device = t.device

                    is_cpu_zero_dim = t_is_cpu_zero_dim

                    return

                elif common_has_preferred and not t_has_preferred:

                                                             

                    return



                                                                

                                                                                             

            raise RuntimeError(

                f"Unhandled FakeTensor Device Propagation for {func}, found two different devices {common_device}, {t.device}"

            )



        for arg in flat_args:

            merge_devices(arg)



                                                                     

                                                                                       

                                         

        if should_allow_numbers_as_tensors(func) and common_device is None:

                                                                   

            has_scalar_only_inputs = True

            common_device = torch.device("cpu")



        assert common_device is not None, f"Could not find common device for {func}"



        return common_device, has_scalar_only_inputs



    def get_nested_int(

        self,

        *,

        coeff: Union[int, torch.SymInt] = 1,

    ) -> torch.SymInt:

        if self.nested_int_memo is None:

            self.nested_int_memo = self.fake_mode.create_symbolic_nested_int(

                nt_tensor_id=None

            )

        assert isinstance(self.nested_int_memo, torch.SymInt)

        return self.nested_int_memo * coeff



                                        

    def tolist(self) -> Any:

        if self.dim() == 0:

            return self.item()

        elif self.dim() == 1:

            return [elem.item() for elem in self]

        else:

            return [elem.tolist() for elem in self]





_MetadataIntLike = Union[IntLikeType, "_PySymInputStub", "_SymIntOutputStub"]





@dataclass_slots

@dataclass

class TensorMetadata:

    



    dtype: torch.dtype

    shape: tuple[_MetadataIntLike, ...]

    stride: tuple[_MetadataIntLike, ...]

    device: torch.device

    layout: torch.layout

    memory_format: Optional[torch.memory_format]

    storage_offset: _MetadataIntLike

    storage_bytes: Optional[_MetadataIntLike]

    requires_grad: bool

    is_quantized: bool

    is_conj: bool

    is_neg: bool

    is_inference: bool

    is_sparse: bool                       

    is_coalesced: Optional[bool]

    dense_dim: Optional[int]

    sparse_dim: Optional[int]



    def _flatten_into(

        self,

        result: list[object],

        mode: FakeTensorMode,

        state: _CacheKeyState,

    ) -> None:

                                                                          

                                                 

        for field in dataclasses.fields(self):

            value = getattr(self, field.name)

            if isinstance(value, (tuple, list, torch.Size)):

                                                                     

                                                 

                id_hashed_objects: list[object] = []

                mode._prep_args_for_hash(result, value, state, id_hashed_objects)

                id_hashed_objects.clear()

            elif isinstance(value, SymInt):

                state.convert_sym_int(result, value)

            else:

                result.append(value)





def extract_tensor_metadata(t: Tensor) -> TensorMetadata:

    

    memory_format = suggest_memory_format(t)

                                                                               

                                               

    if (

        t._has_symbolic_sizes_strides

        or is_sparse_any(t)

        or not t.is_contiguous(memory_format=memory_format)

    ):

        memory_format = None                            



    storage_offset = t.storage_offset()



    return TensorMetadata(

        t.dtype,

        t.shape,

        t.stride() if t.layout == torch.strided else (),

        t.device,

        t.layout,

        memory_format,

        storage_offset,

                                                                           

        t.untyped_storage().nbytes() if not is_sparse_any(t) else None,

        t.requires_grad,

        t.is_quantized,

        t.is_conj(),

        t.is_neg(),

        t.is_inference(),

        t.is_sparse,

        t.is_coalesced() if t.is_sparse else None,

        t.dense_dim() if is_sparse_any(t) else None,

        t.sparse_dim() if is_sparse_any(t) else None,

    )





@dataclass_slots

@dataclass

class _DispatchCacheKey:

    



    key: tuple[object, ...]

    hashvalue: int



    def __init__(self, tup: tuple[object, ...]) -> None:

        self.key = tup

        self.hashvalue = hash(tup)



    def __eq__(self, other: object) -> bool:

        return isinstance(other, _DispatchCacheKey) and self.key == other.key



    def __hash__(self) -> int:

        return self.hashvalue



    def strip_shape_env(self) -> None:

                                                                              

                                                              

        for v in self.key:

            if isinstance(v, _PySymInputStub):

                v.strip_shape_env()





                                                                            

                                                 

class SingletonConstant:

    pass





@dataclass_slots

@dataclass(frozen=True)

class _DispatchCacheEntryOutputInfo:

    



    inplace_idx: Optional[int]

    metadata: Optional[TensorMetadata]

    view_idx: Optional[int]

    constant_value: Optional[Any] = SingletonConstant





@dataclass_slots

@dataclass(frozen=True)

class _DispatchCacheValidEntry:

    



    output_infos: tuple[_DispatchCacheEntryOutputInfo]

    is_output_tuple: bool = False





@dataclass_slots

@dataclass(frozen=True)

class _DispatchCacheBypassEntry:

    



    reason: str





if TYPE_CHECKING:

    _DispatchCacheEntry = Union[_DispatchCacheValidEntry, _DispatchCacheBypassEntry]





@dataclass_slots

@dataclass(frozen=True)

class _BypassDispatchCache(Exception):

    



    reason: str





@dataclass_slots

@dataclass(frozen=True)

class DispatchCacheInfo:

    



    hits: int

    misses: int

    bypasses: dict[str, int]

    size: int





                                                             

                                              

                                                            

                                                                 

                                                         

                                                           

                                           





class FakeTensorMode(TorchDispatchMode):

    cache: dict[_DispatchCacheKey, _DispatchCacheEntry] = {}

    cache_hits: int = 0

    cache_misses: int = 0

    cache_bypasses: dict[str, int] = defaultdict(int)

                                                                        

                                                        

    epoch: int = 0

    in_kernel_invocation: bool = False

    static_shapes: bool

    shape_env: Optional[ShapeEnv]

    _stack: Optional[str]

    allow_meta: bool



                                                                         

                                                                          

                                                                           

                                                                           

                                                                           

                                                                                

                                                              

    nt_tensor_id_counter: int = -1

    nt_tensor_id_initial_count: int = -1



    def __init__(

        self,

        *,

        allow_fallback_kernels: bool = True,

        allow_non_fake_inputs: bool = False,

        shape_env: Optional[ShapeEnv] = None,

        static_shapes: Optional[bool] = None,

                                                

                                                                               

                                                                   

                                                                         

                                                                             

                                                                            

                                                                        

                                                                           

                                          

        export: bool = False,

    ) -> None:

        log.debug("create_mode 0x%x", id(self))

        super().__init__()

        self.allow_fallback_kernels = allow_fallback_kernels



        import torch._dynamo.config

        import torch._functorch.config



        self.propagate_real_tensors = (

            torch._functorch.config.fake_tensor_propagate_real_tensors

        )

        self.fake_tensor_converter = FakeTensorConverter(

            copy_data=self.propagate_real_tensors,

            export=export,

        )



        if static_shapes is not None:

            self.static_shapes = static_shapes

        else:

            self.static_shapes = shape_env is None



                                                                              

                                                                             

        self.allow_scalar_outputs = False



        self._allow_unsafe_data_ptr_access = (

            torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access

        )

        self.allow_meta = torch._functorch.config.fake_tensor_allow_meta

        self.cache_enabled: bool = (

            torch._dynamo.config.fake_tensor_cache_enabled

            and not self.propagate_real_tensors

        )

        self.cache_crosscheck_enabled = (

            torch._dynamo.config.fake_tensor_cache_crosscheck_enabled

        )



                                                                       

                                                       

        self.allow_non_fake_inputs = allow_non_fake_inputs



                                

                                                                        

                                                                              

                                                                              

                                                                               

                                                                             

                                                                               

                                                                                    

                                                                          

                             

        self.in_kernel_invocation = False



                                                                    

                                                                  

                              

                                                                                       

                                                                             

        self.enter_stack: list[

            tuple[bool, Optional[TorchDispatchMode], Optional[bool]]

        ] = []



        self.shape_env = shape_env



        self._stack_trace = traceback.extract_stack()

        self._stack = None



                                                                

                                                                    

        self._mode_key = torch._C._TorchDispatchModeKey.FAKE



        import torch.nested._internal.nested_tensor



        self.nt_tensor_id_initial_count = (

            torch.nested._internal.nested_tensor._tensor_id_counter

        )

        self.nt_tensor_id_counter = self.nt_tensor_id_initial_count



    def reset_nt_tensor_id_counter(self) -> None:

        self.nt_tensor_id_counter = self.nt_tensor_id_initial_count



                                                                          

                                                                            

                                                                        

                                                                        

                                                                              

                                                                          

                                                                           

                                                                          

     

                                                                           

                                                                            

                              

    def is_our_fake(self, t: object) -> TypeGuard[FakeTensor]:

        return isinstance(t, FakeTensor) and t.fake_mode is self



                                                                                

                                                                                   

                                                                     

                         

                                                                   

    @property

    def avoid_device_init(self) -> bool:

        if torch.xpu._is_compiled():

            assert not torch.cuda._is_compiled()

            return not torch.xpu.is_available()



        return not (

            torch.cuda.is_available()

            or (hasattr(torch, "hpu") and torch.hpu.is_available())

        )



    @property

    def stack(self) -> str:

        if self._stack is None:

            self._stack = "".join(traceback.format_list(self._stack_trace))

        return self._stack



    @count

    def __torch_dispatch__(

        self,

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object] = (),

        kwargs: Mapping[str, object] = immutable_dict(),

    ) -> object:

                                                                   

        assert (

            torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None

        ), func

        try:

            return self.dispatch(func, types, args, kwargs)

        except TypeError:

            log.exception("fake tensor raised TypeError")

            raise



                                               

    def __enter__(self) -> Self:

        import torch.nested._internal.nested_tensor



        prev_only_lift_cpu_tensors = None

        if self.avoid_device_init:

                                                                       

            prev_only_lift_cpu_tensors = torch._C._only_lift_cpu_tensors()

            torch._C._set_only_lift_cpu_tensors(True)

        maybe_prev_fake_mode = torch._C._unset_dispatch_mode(self._mode_key)

        if self is not maybe_prev_fake_mode:

            self.enter_stack.append(

                (True, maybe_prev_fake_mode, prev_only_lift_cpu_tensors)

            )

            return super().__enter__()

        else:

                                                                                 

            torch._C._set_dispatch_mode(self)

            self.enter_stack.append((False, None, prev_only_lift_cpu_tensors))

        return self



    def __exit__(

        self,

        a: Optional[type[BaseException]],

        b: Optional[BaseException],

        c: Optional[TracebackType],

    ) -> None:

        (

            live,

            maybe_prev_fake_mode,

            maybe_prev_only_lift_cpu_tensors,

        ) = self.enter_stack.pop()

        if live:

            super().__exit__(a, b, c)



                                                                 

            if maybe_prev_fake_mode is not None:

                torch._C._set_dispatch_mode(maybe_prev_fake_mode)

            if maybe_prev_only_lift_cpu_tensors is not None:

                torch._C._set_only_lift_cpu_tensors(maybe_prev_only_lift_cpu_tensors)



    @classmethod

    def is_infra_mode(cls) -> bool:

        return True



    @classmethod

    def cache_info(cls) -> DispatchCacheInfo:

        

        return DispatchCacheInfo(

            FakeTensorMode.cache_hits,

            FakeTensorMode.cache_misses,

            dict(FakeTensorMode.cache_bypasses),

            len(FakeTensorMode.cache),

        )



    @classmethod

    def cache_clear(cls) -> None:

        

        cls.cache_hits = 0

        cls.cache_misses = 0

        cls.cache_bypasses.clear()

        cls.cache.clear()



    def _cached_dispatch_impl(

        self,

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object],

        kwargs: Mapping[str, object],

    ) -> object:

        

        state = None

        key = None

        try:

            state = _CacheKeyState(self.shape_env)

            key = self._cache_key(state, func, args, kwargs)

        except _BypassDispatchCache as e:

                                                     

            if (

                isinstance(func, torch._ops.HigherOrderOperator)

                and func.name() == "invoke_subgraph"

            ):

                hc_log.debug(

                    "Fake tensor cache failed: identifier = %s, reason = %s",

                    args[1],

                    e.reason,

                )

            FakeTensorMode.cache_bypasses[e.reason] += 1



        if key is None:

                                                                        

                                                                                

                                    

            return self._dispatch_impl(func, types, args, kwargs)



        assert state is not None

        if state.cache_on_shape_env():

            assert state.shape_env is not None

            cache = state.shape_env.fake_tensor_cache

            set_cache_key = _set_cache_key_for_shape_env

        else:

            cache = FakeTensorMode.cache

            set_cache_key = _set_cache_key

        entry = cache.get(key, None)



        if entry is not None:

            if isinstance(entry, _DispatchCacheBypassEntry):

                                                                                  

                                                                         

                FakeTensorMode.cache_bypasses[entry.reason] += 1

                return self._dispatch_impl(func, types, args, kwargs)



                                    

            output = self._output_from_cache_entry(state, entry, key, func, args)

            FakeTensorMode.cache_hits += 1

            if self.cache_crosscheck_enabled:

                                                                               

                                                                               

                with disable_fake_tensor_cache(self):

                    self._crosscheck_cache_output(output, func, types, args, kwargs)

            return output



                                      

        output = self._dispatch_impl(func, types, args, kwargs)



        try:

            self._validate_cache_key(func, args, kwargs)

        except _BypassDispatchCache as e:

                                                                                

                                                                               

                    

            if (

                isinstance(func, torch._ops.HigherOrderOperator)

                and func.name() == "invoke_subgraph"

            ):

                hc_log.debug(

                    "Fake tensor cache failed: identifier = %s, reason = %s",

                    args[1],

                    e.reason,

                )

            FakeTensorMode.cache_bypasses[e.reason] += 1

            set_cache_key(cache, key, _DispatchCacheBypassEntry(e.reason))

            return output



        try:

            entry = self._make_cache_entry(state, key, func, args, kwargs, output)

        except _BypassDispatchCache as e:

                                                                               

                 

            FakeTensorMode.cache_bypasses[e.reason] += 1

            set_cache_key(cache, key, _DispatchCacheBypassEntry(e.reason))

            return output



        set_cache_key(cache, key, entry)

        FakeTensorMode.cache_misses += 1

        return output



    def _cache_key(

        self,

        state: _CacheKeyState,

        func: OpOverload,

        args: Sequence[object],

        kwargs: Mapping[str, object],

    ) -> _DispatchCacheKey:

        

        key_values = [

            func,

                                                                                     

                                                            

            torch.get_default_dtype(),

                                                                                 

                                                                             

            torch._C._get_default_device(),

                                                                                    

                               

            torch.is_inference_mode_enabled(),

                                                                                     

                                                                                    

                                                                         

            self.shape_env.settings if self.shape_env else None,

        ]

        if state.known_symbols:

                                                                               

                                                                   

            key_values.append(self.epoch)

                                                                          

        id_hashed_objects: list[object] = []

                                                    

        if args:

            self._prep_args_for_hash(key_values, args, state, id_hashed_objects)

        if kwargs:

            self._prep_args_for_hash(key_values, kwargs, state, id_hashed_objects)

        key = _DispatchCacheKey(tuple(key_values))



        for id_hashed_obj in id_hashed_objects:

            weakref.finalize(

                id_hashed_obj, functools.partial(evict_fake_tensor_cache_key, key=key)

            )

        id_hashed_objects.clear()

        return key



    def _validate_cache_key(

        self,

        func: OpOverload,

        args: Sequence[object],

        kwargs: Mapping[str, object],

    ) -> None:

        

        from torch._higher_order_ops.utils import registered_hop_fake_fns



                                                                                  

                                         

        if (

            isinstance(func, torch._ops.HigherOrderOperator)

            and func in registered_hop_fake_fns

        ):

            return



                                                                           

                                                                             

                     

        if torch.Tag.data_dependent_output in func.tags:

            raise _BypassDispatchCache("data dependent output")



        if torch.Tag.dynamic_output_shape in func.tags:

            if func is aten.index.Tensor:

                _, new_kwargs = normalize_function(                      

                    func,

                    args=args,                          

                    kwargs=kwargs,                          

                    normalize_to_only_use_kwargs=True,

                )

                for index in new_kwargs["indices"]:

                                                                       

                                                                             

                                                                                

                    if isinstance(index, torch.Tensor) and index.dtype in (

                        torch.bool,

                        torch.int8,

                    ):

                        raise _BypassDispatchCache("dynamic output shape")

                return



            raise _BypassDispatchCache("dynamic output shape")



        if torch.Tag.inplace_view in func.tags:

            raise _BypassDispatchCache("inplace view")



        if func == aten._unsafe_view.default:

            raise _BypassDispatchCache("unsafe view")



        if func in self.lift_fns:

            raise _BypassDispatchCache("lift")



        if func.name() == "inductor::resize_storage_bytes_":

            raise _BypassDispatchCache("inductor::resize_storage_bytes_")



        if not torch._library.utils.is_builtin(func):

            raise _BypassDispatchCache("non-builtin")



                                                                             

                                                                               

                                                                    

        if func.is_view and torch._C._dispatch_has_kernel_for_dispatch_key(

            func.name(), torch._C.DispatchKey.CompositeImplicitAutograd

        ):

            raise _BypassDispatchCache("CompositeImplicitAutograd")



    def _prep_args_for_hash(

        self,

        result: list[object],

        args: Union[Mapping[str, object], Sequence[object], Iterable[object]],

        state: _CacheKeyState,

        id_hashed_objects: list[object],

    ) -> None:

        

        from torch._higher_order_ops.auto_functionalize import (

            FunctionalCallableWithEpilogue,

        )

        from torch._higher_order_ops.utils import FunctionalizeCtxWrapper



        if isinstance(args, dict):

            self._prep_args_for_hash(result, args.keys(), state, id_hashed_objects)

            self._prep_args_for_hash(result, args.values(), state, id_hashed_objects)

            return



        for arg in args:

            if isinstance(arg, FakeTensor):

                if not self.is_our_fake(arg):

                    raise _BypassDispatchCache("not our fake")

                if arg.constant is not None:

                    raise _BypassDispatchCache("constant attribute")

                if is_sparse_any(arg):

                    raise _BypassDispatchCache(f"{arg.layout} tensor")

                metadata = extract_tensor_metadata(arg)

                metadata._flatten_into(result, self, state)

            elif isinstance(arg, Tensor):

                raise _BypassDispatchCache("non-fake tensor")

            elif isinstance(arg, SymInt):

                state.convert_sym_int(result, arg)

            elif isinstance(arg, (SymBool, SymFloat)):

                raise _BypassDispatchCache("symbolic shape")

            elif isinstance(arg, (list, tuple, dict)):

                self._prep_args_for_hash(result, arg, state, id_hashed_objects)

            elif isinstance(arg, types.FunctionType):

                raise _BypassDispatchCache("function argument")

            elif isinstance(arg, torch.fx.GraphModule):

                                                                                

                                          

                result.append(type(arg))

                result.append(id(arg))

                id_hashed_objects.append(arg)

            elif isinstance(arg, FunctionalizeCtxWrapper):

                                                                            

                                                                             

                result.append(hash(arg))

                                                                            

                                                            

                id_hashed_objects.append(arg.subgraph)

            elif isinstance(arg, FunctionalCallableWithEpilogue):

                result.append(type(arg))

                result.append(hash(arg))

                id_hashed_objects.append(arg.orig_callable)

            else:

                                                                                      

                                                                                  

                                

                result.append(type(arg))

                result.append(arg)



    def _validate_output_for_cache_entry(

        self,

        state: _CacheKeyState,

        key: _DispatchCacheKey,

        func: OpOverload,

        args: Sequence[object],

        kwargs: Mapping[str, object],

        output: Optional[FakeTensor],

    ) -> None:

                                                                                

                                                                               

                        

        if isinstance(output, (int, type(None))):

            return



        if _has_unrepresented_symbols(state, output):

                                                                              

                                                                               

                                

            raise _BypassDispatchCache("unrepresented symbol in output")



                                                                    

                                                

        if not isinstance(output, FakeTensor):

            raise _BypassDispatchCache("non-FakeTensor output")



                                                                       

                             

        if output.constant is not None:

            raise _BypassDispatchCache("constant attribute")



                                               

        if output.is_sparse:

            raise _BypassDispatchCache("sparse output")



        if is_sparse_compressed(output):

            raise _BypassDispatchCache("sparse compressed output")



                                                                          

                                                    

        for kval in kwargs.values():

            if id(kval) == id(output):

                raise _BypassDispatchCache("kwarg aliases output")



    def _get_output_info_for_cache_entry(

        self,

        state: _CacheKeyState,

        key: _DispatchCacheKey,

        func: OpOverload,

        args: Sequence[object],

        kwargs: Mapping[str, object],

        output: FakeTensor,

    ) -> _DispatchCacheEntryOutputInfo:

        if isinstance(output, (int, torch.SymInt, type(None))):

            return _DispatchCacheEntryOutputInfo(

                inplace_idx=None, metadata=None, view_idx=None, constant_value=output

            )



                                                                                  

        for idx in range(len(args)):

            if id(args[idx]) == id(output):

                return _DispatchCacheEntryOutputInfo(

                    inplace_idx=idx, metadata=None, view_idx=None

                )



                                                                               

        view_idx = None

        if isinstance(func, torch._ops.OpOverload) and func.is_view:

            idxs = [i for i, t in enumerate(args) if isinstance(t, Tensor)]

            assert len(idxs) == 1

            view_idx = idxs[0]



        metadata = extract_tensor_metadata(output)

        metadata.shape = tuple(state.convert_output(v) for v in metadata.shape)

        metadata.stride = tuple(state.convert_output(v) for v in metadata.stride)

        metadata.storage_offset = state.convert_output(metadata.storage_offset)

        metadata.storage_bytes = (

            None

            if metadata.storage_bytes is None

            else state.convert_output(metadata.storage_bytes)

        )



        entry = _DispatchCacheEntryOutputInfo(

            inplace_idx=None,

            metadata=metadata,

            view_idx=view_idx,

        )



                                                                             

                                                                                 

                                                                             

                                                                               

                      

        entry_for_synth_output = _DispatchCacheValidEntry(

            output_infos=(entry,), is_output_tuple=False

        )

        from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode



        try:

            synth_output = self._output_from_cache_entry(

                state, entry_for_synth_output, key, func, args

            )

        except GuardOnDataDependentSymNode:

                                                                                

                                                                               

                                                                       

                              

            raise _BypassDispatchCache("data dependent symnode") from None



                                                                                

                      

        synth_key_set = torch._C._dispatch_key_set(synth_output)

        key_set = torch._C._dispatch_key_set(output)

        if synth_key_set != key_set:

            raise _BypassDispatchCache("dispatch_key_set mismatch")



        return entry



    def _make_cache_entry(

        self,

        state: _CacheKeyState,

        key: _DispatchCacheKey,

        func: OpOverload,

        args: Sequence[object],

        kwargs: Mapping[str, object],

        output: Optional[FakeTensor],

    ) -> _DispatchCacheValidEntry:

        

        from torch._higher_order_ops.utils import registered_hop_fake_fns

        from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols



                                                                                

                                                                            

                  

                                                                               

                                                                          

        if (

            isinstance(func, torch._ops.HigherOrderOperator)

            and func in registered_hop_fake_fns

        ):

            assert isinstance(output, tuple)

            non_cacheable = any(

                isinstance(o, (torch.Tensor, torch.SymInt))

                and has_free_unbacked_symbols(o)

                for o in output

            )

            if non_cacheable:

                raise _BypassDispatchCache(f"unbacked symbol in HOP {func} output")



        if isinstance(output, (int, torch.SymInt, type(None))):

            output_info = _DispatchCacheEntryOutputInfo(

                inplace_idx=None, metadata=None, view_idx=None, constant_value=output

            )

            return _DispatchCacheValidEntry(

                output_infos=(output_info,), is_output_tuple=False

            )



        if isinstance(output, tuple):

            for out_element in output:

                self._validate_output_for_cache_entry(

                    state, key, func, args, kwargs, out_element

                )

        else:

            self._validate_output_for_cache_entry(

                state, key, func, args, kwargs, output

            )



        if isinstance(output, tuple):

            output_infos = [

                self._get_output_info_for_cache_entry(

                    state, key, func, args, kwargs, out_elem

                )

                for out_elem in output

            ]

            return _DispatchCacheValidEntry(

                output_infos=tuple(output_infos), is_output_tuple=True

            )



        else:

            output_info = self._get_output_info_for_cache_entry(

                state, key, func, args, kwargs, output

            )

            return _DispatchCacheValidEntry(

                output_infos=(output_info,), is_output_tuple=False

            )



    def _get_output_tensor_from_cache_entry(

        self,

        state: _CacheKeyState,

        entry: _DispatchCacheEntryOutputInfo,

        key: _DispatchCacheKey,

        func: OpOverload,

        args: Sequence[object],

    ) -> Optional[FakeTensor]:

        if (

            entry.inplace_idx is None

            and entry.metadata is None

            and entry.view_idx is None

        ):

            assert entry.constant_value is not SingletonConstant

            return entry.constant_value

        if entry.inplace_idx is not None:

                                                             

            inplace_arg = args[entry.inplace_idx]

            assert isinstance(inplace_arg, FakeTensor)

            return inplace_arg



                                                               

        metadata = entry.metadata

        if metadata is None:

            return None



        assert not is_sparse_any(metadata)



        def check_value(

            value: _MetadataIntLike, state: _CacheKeyState

        ) -> Union[IntLikeType]:

            if isinstance(value, _SymIntOutputStub):

                assert state.shape_env is not None

                return value.extract(key, state.shape_env)

            else:

                assert not isinstance(value, _PySymInputStub)

                return value



        shape = tuple(check_value(v, state) for v in metadata.shape)

        stride = tuple(check_value(v, state) for v in metadata.stride)

        storage_offset = check_value(metadata.storage_offset, state)

        if metadata.storage_bytes is not None:

            check_value(metadata.storage_bytes, state)



        maybe_suppress: Callable[[], typing.ContextManager] = contextlib.nullcontext

        if self.shape_env is not None:

            maybe_suppress = self.shape_env.suppress_guards



        with in_kernel_invocation_manager(self), maybe_suppress():

            empty = torch.empty_strided(

                shape,

                stride,

                dtype=metadata.dtype,

                layout=metadata.layout,

                device="meta",

                requires_grad=metadata.requires_grad,

            )



        if metadata.is_conj:

            torch._C._set_conj(empty, True)

        if metadata.is_neg:

            torch._C._set_neg(empty, True)



        if isinstance(func, torch._ops.OpOverload) and func.is_view:

                                                                               

            view_arg = args[cast(int, entry.view_idx)]

            assert isinstance(view_arg, FakeTensor)

            storage = view_arg.untyped_storage()

            with in_kernel_invocation_manager(self), maybe_suppress():

                empty.set_(storage, storage_offset, shape, stride)



        return FakeTensor(self, empty, metadata.device)



    def _output_from_cache_entry(

        self,

        state: _CacheKeyState,

        entry: _DispatchCacheValidEntry,

        key: _DispatchCacheKey,

        func: OpOverload,

        args: Sequence[object],

    ) -> Union[Optional[FakeTensor], tuple[Optional[FakeTensor], ...]]:

        



        if entry.is_output_tuple:

            outputs = [

                self._get_output_tensor_from_cache_entry(

                    state, output_info, key, func, args

                )

                for output_info in entry.output_infos

            ]

            return tuple(outputs)

        else:

            return self._get_output_tensor_from_cache_entry(

                state, entry.output_infos[0], key, func, args

            )



    def _crosscheck_cache_output(

        self,

        output: Union[Optional[FakeTensor], tuple[Optional[FakeTensor], ...]],

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object],

        kwargs: Mapping[str, object],

    ) -> None:

        



        def assert_helper(a: Any, b: Any) -> None:

            if isinstance(a, tuple):

                assert isinstance(b, tuple)

                assert len(a) == len(b)

                for l, r in zip(a, b):

                    assert_helper(l, r)

            elif isinstance(a, int):

                assert isinstance(b, int) and a == b

            elif a is None:

                assert b is None

            elif isinstance(a, py_sym_types):

                assert type(a) == type(b) and a.node is b.node

            elif isinstance(a, torch.Tensor):

                assert isinstance(b, torch.Tensor)

                assert_metadata_eq(assert_eq, a, b)

            else:

                raise RuntimeError(f"Unsupported type {type(a)}")



        try:

            true_output = self._dispatch_impl(func, types, args, kwargs)

        except Exception as e:

            raise RuntimeError(

                f"FakeTensor cache crosscheck failure: func={func}, "

                f"args={args}, kwargs={kwargs}: Dispatch raised={e}"

            ) from e

        try:

            assert_helper(true_output, output)

        except Exception as e:

            raise RuntimeError(

                f"FakeTensor cache crosscheck failure: func={func}, "

                f"args={args}, kwargs={kwargs}"

            ) from e



    def dispatch(

        self,

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object] = (),

        kwargs: Mapping[str, object] = immutable_dict(),

    ) -> object:

        kwargs = kwargs or {}

        with no_dispatch():

            log.debug("%s %s %s", func, args, kwargs)



        if func in _DISPATCH_META_HANDLERS:

            return _DISPATCH_META_HANDLERS[func](args)



        if log.getEffectiveLevel() <= logging.DEBUG:

            log.debug(

                "%sFakeTensorMode.__torch_dispatch__: %s", " " * RECURSION_COUNT, func

            )

                                                                   

            incr = IncrementRecursionCount()              



                                                              

                                               

        if func in _DISPATCH_HANDLE_DIRECTLY:

                                                                      

            with in_kernel_invocation_manager(self):

                return func(*args, **kwargs)



        if self.cache_enabled:

            return self._cached_dispatch_impl(func, types, args, kwargs)

        else:

            return self._dispatch_impl(func, types, args, kwargs)



    def _maybe_infer_fake(

        self, func: OpOverload, path: KeyPath, fake: object, real: object

    ) -> tuple[Optional[object], bool]:

        

        import sympy



        from torch._subclasses.fake_utils import _check_fake_real_tensors



        def _check_fake_real_vals(fake: Any, real: Any) -> None:

                                                                                                

            if isinstance(fake, (SymInt, SymFloat)):

                                                                                              

                assert self.shape_env is not None

                if (

                    not fake.node.expr.free_symbols

                    - self.shape_env.var_to_val.keys()

                    - self.shape_env.unbacked_var_to_val.keys()

                ):

                    if (

                        self.shape_env._maybe_evaluate_static(

                            sympy.Eq(fake.node.expr, real), compute_hint=True

                        )

                        is not sympy.S.true

                    ):

                        raise MetadataMismatchError(

                            f"mismatch between fake value {fake} and real value {real} "

                        )

            elif isinstance(

                fake, (int, float, bool)

            ):                                         

                if fake != real:

                    raise MetadataMismatchError(

                        f"mismatch between fake value {fake} and real value {real} "

                    )



        if isinstance(fake, torch.Tensor):

            try:

                _check_fake_real_tensors(

                    real,                          

                    fake,                          

                    context="Real tensor propagation found",

                    sizes=False,                      

                    strides=False,                

                    storage_offset=True,

                    requires_grad=False,                                                            

                )

            except MetadataMismatchError as exc:

                if torch._functorch.config.generate_fake_kernels_from_real_mismatches:

                    dtrace_structured(

                        "mismatched_fake_kernel",

                        metadata_fn=lambda: {

                            "op": str(func),

                            "reason": exc.reason,              

                        },

                    )

                    return _infer_fake_from_real_tensor(self, func, real), True                          

                raise MetadataMismatchError(

                    f"Real tensor propagation found a metadata mismatch between "

                    f"fake tensor {fake} and real tensor {real}, "

                    f" at output{keystr(path)}, for func: {func}"

                ) from exc



            for j, (s_fake, s_real) in enumerate(zip(fake.size(), real.size())):                              

                try:

                    _check_fake_real_vals(s_fake, s_real)

                except MetadataMismatchError as exc:

                    if torch._functorch.config.generate_fake_kernels_from_real_mismatches:

                        dtrace_structured(

                            "mismatched_fake_kernel",

                            metadata_fn=lambda: {

                                "op": str(func),

                                "reason": exc.reason,              

                            },

                        )

                        return _infer_fake_from_real_tensor(self, func, real), True                          

                    raise MetadataMismatchError(

                        f"Real tensor propagation found an output size mismatch between "

                        f"fake shape {s_fake} and real shape {s_real}, "

                        f"at output{keystr(path)}.size({j}), for func: {func}"

                    ) from exc

        elif fake is None and real is not None:

            if torch._functorch.config.generate_fake_kernels_from_real_mismatches:

                dtrace_structured(

                    "mismatched_fake_kernel",

                    metadata_fn=lambda: {

                        "op": str(func),

                        "reason": f"mismatch between fake value {fake} and real value {real}",              

                    },

                )

                return _infer_fake_from_real_tensor(self, func, real), True                          

            raise MetadataMismatchError(

                f"Real tensor propagation found a metadata mismatch between "

                f"fake tensor {fake} and real tensor {real}, "

                f" at output{keystr(path)}, for func: {func}"

            )

        else:

            try:

                _check_fake_real_vals(fake, real)

            except MetadataMismatchError as exc:

                raise MetadataMismatchError(

                    f"Real tensor propagation found an output value mismatch between "

                    f"fake output value {fake} and real output value {real}, "

                    f"at output{keystr(path)}, for func: {func}"

                ) from exc

        return fake, False



    def _maybe_infer_fake_kernel_from_pytree_out(

        self,

        func: OpOverload,

        fake_in: object,

        real_in: object,

        fake_out: object,

        real_out: object,

    ) -> Optional[object]:

        

        from torch._subclasses.fake_utils import _check_alias_info



                                                                                    

        pending_unbacked = None

        if self.shape_env:

            pending_unbacked = list(self.shape_env.pending_fresh_unbacked_symbols)



        def _clear_pending_unbacked() -> None:

            self.shape_env.pending_fresh_unbacked_symbols = list(                            

                set(self.shape_env.pending_fresh_unbacked_symbols).difference(                            

                    pending_unbacked                          

                )

            )



        fake_paths_leaves, fake_spec = pytree.tree_flatten_with_path(fake_out)

        real_leaves, _ = pytree.tree_flatten(real_out)

        try:

                                                                 

            _check_alias_info(

                "Real tensor propagation found", real_out, real_in, fake_out, fake_in

            )

        except MetadataMismatchError as exc:

                                                             

            if torch._functorch.config.generate_fake_kernels_from_real_mismatches:

                dtrace_structured(

                    "mismatched_fake_kernel",

                    metadata_fn=lambda: {

                        "op": str(func),

                        "reason": (

                            f"Mismatched aliasing spec between fake kernel and real kernel: {exc.reason}"              

                        ),

                    },

                )

                                                                                         

                                                                                      

                                                                                                           

                _clear_pending_unbacked()

                return tree_map(

                    lambda x: _infer_fake_from_real_tensor(self, func, x), real_out

                )

            else:

                raise MetadataMismatchError(

                    f"Real tensor propagation found an aliasing mismatch between "

                    f"fake output {fake_out} and real output {real_out}, "

                    f" for func: {func}"

                ) from exc



                                                                     

                                                                                                       

        fake_leaves, overrides = zip(

            *[

                self._maybe_infer_fake(func, _fake_path, _fake_out, _real_out)

                for (_fake_path, _fake_out), _real_out in zip(

                    fake_paths_leaves, real_leaves

                )

            ]

        )

        if (

            any(overrides) and pending_unbacked

        ):                                          

            _clear_pending_unbacked()

        return pytree.tree_unflatten(fake_leaves, fake_spec)



    def _dispatch_impl(

        self,

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object],

        kwargs: Mapping[str, object],

    ) -> Optional[FakeTensor]:

        from torch._higher_order_ops.utils import registered_hop_fake_fns



        flat_args, args_spec = pytree.tree_flatten((args, kwargs))



                                                            

                                                                                          

                                                                                      

                                     

                                                                        

                                                                        

                                                                          

                             

        has_unrecognized_types = _check_for_subclass(flat_args)

        if has_unrecognized_types:

            unrecognized_types = [

                type(x) for x in flat_args if _check_for_subclass_arg(x)

            ]

            not_implemented_log.debug(

                "FakeTensorMode unrecognized subclass(es): %s", unrecognized_types

            )

            return NotImplemented



        flat_arg_fake_tensors = [t for t in flat_args if self.is_our_fake(t)]

        has_symbolic_sizes = any(

            i._has_symbolic_sizes_strides for i in flat_arg_fake_tensors

        ) or any(isinstance(a, SymInt) for a in flat_args)



        converter = self.fake_tensor_converter



        is_lift_func = func in self.lift_fns

        device_conversion_skip_const_prop = (

            func is torch.ops.aten._to_copy.default

            and isinstance(args[0], torch.Tensor)

            and args[0].device.type == "meta"

        )



                                                        

                                                          

                                                   

                                                                          

                                                                             

                                                                        

                                                          

                                                                                        

        if (is_lift_func and not flat_arg_fake_tensors) or (

            should_allow_numbers_as_tensors(func)

            and not has_symbolic_sizes

            and not flat_arg_fake_tensors

            and not device_conversion_skip_const_prop

        ):

            assert all(t.constant is not None for t in flat_arg_fake_tensors), (

                f"{func} should not have fake inputs without constants"

            )

            const_flat_args = [

                a.constant if self.is_our_fake(a) else a for a in flat_args

            ]

            const_args, const_kwargs = pytree.tree_unflatten(const_flat_args, args_spec)

            out = func(*const_args, **const_kwargs)

            if type(out) is Tensor and self.may_turn_const(out):

                                                                               

                              

                                                                          

                                                                           

                                                     

                with no_dispatch():

                    out = out.clone()

                return converter.from_real_tensor(self, out, make_constant=True)



                                                                                        

                                                                           

                                        



                                                                       

                                                                        

        if is_lift_func:

            assert len(kwargs) == 0 and len(args) == 1, f"{args} {kwargs}"



            if type(args[0]) is Tensor:

                return converter.from_real_tensor(self, args[0])



                                                                               

                                                               

        avoiding_device_init = False

        if self.avoid_device_init:

            if (

                func == torch.ops.aten._to_copy.default

                and "device" in kwargs

                and kwargs["device"] != "cpu"

            ):

                avoiding_device_init = True

            if func == torch.ops.prims.device_put.default:

                avoiding_device_init = True



                                                                               

                                                                                 

        (flat_args, flat_arg_fake_tensors) = self.validate_and_convert_non_fake_tensors(

            func, converter, flat_args, args_spec

        )

        del args, kwargs               



                                                                    

                                                                                

                                                                              

                                                             

                                                                                    

                                                                                         

                                                                                           

                                 



                                                                                                   

        all_constant = all(e.constant is not None for e in flat_arg_fake_tensors)

        if (

            isinstance(func, torch._ops.OpOverload)

            and torch.Tag.nondeterministic_seeded not in func.tags

            and torch.Tag.inplace_view not in func.tags

            and all_constant

            and len(flat_arg_fake_tensors) != 0

            and not has_symbolic_sizes

            and not avoiding_device_init

            and func is not aten._nested_tensor_from_tensor_list.default

        ):

            const_flat_args = [

                a.constant if self.is_our_fake(a) else a for a in flat_args

            ]

            const_args, const_kwargs = pytree.tree_unflatten(const_flat_args, args_spec)



                                                                              

                     

            with no_dispatch():

                out = func(*const_args, **const_kwargs)



            flat_out = pytree.tree_leaves(out)

            flat_out_tensors = [t for t in flat_out if isinstance(t, Tensor)]

            all_constant = all(self.may_turn_const(t) for t in flat_out_tensors)



            if all_constant:

                return pytree.tree_map_only(

                    Tensor,

                    lambda t: converter.from_real_tensor(self, t, make_constant=True),

                    out,

                )



                                                           

                                                                              

            for ten in flat_out_tensors:

                converter.invalidate_constant_aliases(ten)



                                                                                         

                                           

        args, kwargs = pytree.tree_unflatten(flat_args, args_spec)



        if (

            isinstance(func, torch._ops.HigherOrderOperator)

            and func in registered_hop_fake_fns

        ):

                                                                            

            maybe_ignore_fresh_unbacked_symbols = (

                contextlib.nullcontext

                if self.shape_env is None

                else self.shape_env.ignore_fresh_unbacked_symbols

            )



            with self, maybe_ignore_fresh_unbacked_symbols():

                return registered_hop_fake_fns[func](*args, **kwargs)



        self.invalidate_written_to_constants(func, flat_arg_fake_tensors, args, kwargs)



        def maybe_to_real_tensor(

            t: T,

        ) -> Optional[Union[T, Tensor, torch._C.ScriptObject]]:

            if isinstance(t, FakeTensor):

                return t.real_tensor

            elif isinstance(t, py_sym_types):

                assert self.shape_env is not None

                return t.node.pytype(

                    t.node.expr.xreplace(self.shape_env.var_to_val).xreplace(

                        self.shape_env.unbacked_var_to_val

                    )

                )

            elif isinstance(t, FakeScriptObject):

                return t.real_obj

            else:

                return t



        from torch.fx.experimental.symbolic_shapes import (

            compute_unbacked_bindings,

            free_unbacked_symbols,

        )



        nil = object()



        real_out = nil

        if (

            self.propagate_real_tensors

            and all(e.real_tensor is not None for e in flat_arg_fake_tensors)

            and not any(

                (

                    isinstance(a, py_sym_types)

                    and (syms := free_unbacked_symbols(a))

                    and self.shape_env is not None

                    and any(s not in self.shape_env.unbacked_var_to_val for s in syms)

                )

                for a in flat_args

            )

        ):

            log.debug("propagate_real_tensors %s", func)

            real_flat_args = [maybe_to_real_tensor(a) for a in flat_args]

            real_args, real_kwargs = pytree.tree_unflatten(real_flat_args, args_spec)



            is_builtin = library_utils.is_builtin(func)

            if not is_builtin:

                mutation_checker = library_utils.MutationChecker(

                    func, real_flat_args, args_spec

                )



            try:

                real_out = func(*real_args, **real_kwargs)

            except ZeroDivisionError as exc:

                                                             

                                                                                     

                                                     

                log.debug(

                    "real-tensor fallback failed for %s: %s; silently ignoring",

                    func,

                    exc,

                )



            if not is_builtin:

                mutation_checker.check()                                    

                library_utils.check_aliasing_constraint(func._name, flat_args, real_out)



        elif self.propagate_real_tensors:

                                                                              

                                                                              

                                                                            

                                                                       

                                                                              

                                

            log.debug(

                "SKIPPED propagate_real_tensors %s(%s, %s) %s",

                func,

                flat_arg_fake_tensors,

                flat_args,

                self.shape_env.unbacked_var_to_val if self.shape_env else None,

            )



        def maybe_propagate_real_tensors(fake_out: T) -> T:

            import sympy



            log.debug("maybe_propagate_real_tensors %s", func)



            def go(t: object, real_t: Tensor) -> None:

                if isinstance(t, FakeTensor):

                                                   

                    log.debug(

                        "maybe_propagate_real_tensors %s -> %s", id(t), id(real_t)

                    )

                    t.real_tensor = real_t

                    for s, real_s in zip(t.size(), real_t.size()):

                        go(s, real_s)                          

                    for s, real_s in zip(t.stride(), real_t.stride()):

                        go(s, real_s)                          

                    go(t.storage_offset(), real_t.storage_offset())                          

                elif isinstance(t, py_sym_types) and free_unbacked_symbols(t):

                    if isinstance(t.node.expr, sympy.Symbol):

                        assert self.shape_env is not None

                        self.shape_env.set_unbacked_var_to_val(t.node.expr, real_t)

                    elif (

                        isinstance(s := t.node.expr, sympy.Eq)

                        and isinstance(s.lhs, sympy.Symbol)

                        and s.rhs == 1

                    ):

                        assert self.shape_env is not None

                        self.shape_env.set_unbacked_var_to_val(s, int(real_t))



            if real_out is not nil:

                                                                                               

                if not torch._functorch.config.generate_fake_kernels_from_real_mismatches:

                    self._maybe_infer_fake_kernel_from_pytree_out(

                        func,

                        (args, kwargs),

                        (real_args, real_kwargs),

                        fake_out,

                        real_out,

                    )

                else:

                                                                             

                    fake_out = self._maybe_infer_fake_kernel_from_pytree_out(                            

                        func,

                        (args, kwargs),

                        (real_args, real_kwargs),

                        fake_out,

                        real_out,

                    )



                                              

                if (

                    not isinstance(fake_out, Tensor)

                    and not isinstance(real_out, Tensor)

                    and type(fake_out) != type(real_out)

                ):

                                                                                      

                                                         

                    tree_map_(

                        go,

                        tuple(pytree.tree_flatten(fake_out)),

                        tuple(pytree.tree_flatten(real_out)),

                    )

                else:

                    tree_map_(go, fake_out, real_out)



                                                                       

                                                               

                                              

                compute_unbacked_bindings(self.shape_env, fake_out, peek=True)



            return fake_out



                          

        if has_symbolic_sizes:

            fast_impl = get_fast_op_impls().get(func)

            if fast_impl is not None:

                return maybe_propagate_real_tensors(fast_impl(self, *args, **kwargs))



                                                                      

        from torch._decomp import meta_table as meta_table



        if (

            func not in meta_table

            and not self.cpp_meta_supports_symint(func)

            and not (has_symbolic_sizes and func in self._view_fake_tensor_impl_ops)

        ):

            from torch._decomp import decomposition_table



                                                        

            if func in decomposition_table and (

                has_symbolic_sizes

                or (

                                                                          

                                       

                    torch_decomp_decompositions(func)

                    and all(not is_sparse_any(e) for e in flat_arg_fake_tensors)

                )

            ):

                with self:

                    return maybe_propagate_real_tensors(

                        decomposition_table[func](*args, **kwargs)

                    )



            with self:

                                                          

                r = func.decompose(*args, **kwargs)

                if r is not NotImplemented:

                    return maybe_propagate_real_tensors(r)



                                                                    

                                                                    

                                                              

                                   

                                                    

                                      

        if (

            "prims::" in func._schema.name

            and hasattr(func, "prim_meta_impl")

            and not stride_incorrect_op(func)

        ):

            with self:

                return maybe_propagate_real_tensors(

                    func.prim_meta_impl(*args, **kwargs)

                )



        profiles = torch._dynamo.config._custom_ops_profile

        if profiles is not None:

            if func in profiles.data:

                return profiles.generic_fake_kernel(func, self, *args, **kwargs)



        if (

            self.propagate_real_tensors

            and real_out is not nil

            and not library_utils.is_builtin(func)

            and self.shape_env is not None

        ):

                                                                   

            if not library_utils.has_fake_kernel(func):

                result = inferred_fake_kernel_from_real_out(self, func, real_out)



                dtrace_structured(

                    "missing_fake_kernel",

                    metadata_fn=lambda: {

                        "op": str(func),

                    },

                )

                return maybe_propagate_real_tensors(result)



                                                                  

                                  

        maybe_fake_impl = torch._library.simple_registry.singleton.find(

            func.name()

        ).fake_impl.kernel

        if maybe_fake_impl:

            try:

                ctx = torch._library.fake_impl.FakeImplCtx(self, func)

                with torch._library.fake_impl.set_ctx_getter(lambda: ctx), self:

                    result = maybe_fake_impl(*args, **kwargs)

                    return maybe_propagate_real_tensors(result)



            except MissingOpProfile as e:

                                                                               

                                                                                          

                if (

                    self.propagate_real_tensors

                    and real_out is not nil

                    and not library_utils.is_builtin(func)

                    and self.shape_env is not None

                ):

                    result = inferred_fake_kernel_from_real_out(self, func, real_out)



                    dtrace_structured(

                        "missing_fake_kernel",

                        metadata_fn=lambda: {

                            "op": str(func),

                        },

                    )

                    return maybe_propagate_real_tensors(result)

                else:

                    raise e



                                                                           

                                                                                

                                                           

        for run_impl_check, op_impl in op_implementations_checks:

            if run_impl_check(func):

                op_impl_out = op_impl(self, func, *args, **kwargs)

                if op_impl_out is not NotImplemented:

                    return maybe_propagate_real_tensors(op_impl_out)



        def maybe_run_unsafe_fallback(

            error: Optional[RuntimeError] = None,

        ) -> Optional[FakeTensor]:

                                                                        

                                                                        

                                               

            if torch._library.utils.can_generate_trivial_fake_impl(func):

                return None

                                                                          

            if has_symbolic_sizes or not self.can_run_unsafe_fallback(func):

                raise UnsupportedOperatorException(func)

            if error is None:

                error = UnsupportedOperatorException(func)

            return run_fallback_kernel(self, func, flat_args, args_spec, error)



                                                                                

                                                                               

        if not has_meta(func):

            fallback = maybe_run_unsafe_fallback()

            return maybe_propagate_real_tensors(fallback)



                                                               

                                                                                          

                                                                       

        try:

            with in_kernel_invocation_manager(self):

                r = func(*args, **kwargs)

        except NotImplementedError as not_implemented_error:

            return maybe_run_unsafe_fallback(not_implemented_error)

        except Exception:

            log.exception("failed while attempting to run meta for %s", func)

            raise



        return maybe_propagate_real_tensors(

            self.wrap_meta_outputs_with_default_device_logic(

                r, func, flat_args, device=kwargs.get("device")

            )

        )



                                                                                             

                                                                          

                                                                              

                                                                                        

                                             

    _can_run_unsafe_fallback_allowed_namespaces = ordered_set(

        "debugprims",

        "prims",

        "aten",

        "xla",

        "vision",

        "torchtext",

        "torchaudio",

        "quantized",

    )



    def can_run_unsafe_fallback(self, func: OpOverload) -> bool:

        if not self.allow_fallback_kernels:

            return False

                                                                         

                                                                                         

                                    

        return (

            func.namespace in self._can_run_unsafe_fallback_allowed_namespaces

            or func.name() == "fbgemm::gmm"

        )



    def validate_and_convert_non_fake_tensors(

        self,

        func: OpOverload,

        converter: FakeTensorConverter,

        flat_args: Sequence[object],

        args_spec: TreeSpec,

    ) -> tuple[list[object], list[FakeTensor]]:

        

        flat_arg_fake_tensors: list[FakeTensor] = []



        def validate(x: T) -> Union[T, FakeTensor]:

            if not isinstance(x, Tensor):

                return x



            nonlocal flat_arg_fake_tensors

            if not self.is_our_fake(x):

                if hasattr(func, "tags") and torch.Tag.inplace_view in func.tags:

                    args, kwargs = pytree.tree_unflatten(flat_args, args_spec)

                    raise AssertionError(

                        f"Can't call metadata mutating ops on non-Fake Tensor inputs. Found in {render_call(func, args, kwargs)}"

                    )

                allow_non_fake_inputs = (

                    self.allow_non_fake_inputs

                    if fake_tensor_tls.allow_non_fake_inputs_override is None

                    else fake_tensor_tls.allow_non_fake_inputs_override

                )

                if not allow_non_fake_inputs:

                    if isinstance(x, FakeTensor) and x.fake_mode is not self:

                        raise AssertionError("Mixing fake modes NYI")

                    args, kwargs = pytree.tree_unflatten(flat_args, args_spec)

                    raise AssertionError(

                        f"Please convert all Tensors to FakeTensors first or instantiate FakeTensorMode "

                        f"with 'allow_non_fake_inputs'. Found in {render_call(func, args, kwargs)}"

                    )



                out = converter.from_real_tensor(self, x)

            else:

                out = x



            flat_arg_fake_tensors.append(out)

            return out



        validated_args = [validate(a) for a in flat_args]

        return validated_args, flat_arg_fake_tensors



    def wrap_meta_outputs_with_default_device_logic(

        self,

        r: object,

        func: OpOverload,

        flat_args: Sequence[object],

        device: torch.device,

    ) -> PyTree:

        converter = self.fake_tensor_converter



                                                                 

        common_device = None

        has_scalar_only_inputs = False



        def wrap(e: T) -> Union[T, FakeTensor]:

            nonlocal common_device

            nonlocal has_scalar_only_inputs



            if not isinstance(e, Tensor):

                return e



            if common_device is None:

                (

                    common_device,

                    has_scalar_only_inputs,

                ) = FakeTensor._find_common_device(func, flat_args)



            is_our_fake = self.is_our_fake(e)

            if is_our_fake:

                torch._check(

                    e.device == common_device,

                    lambda: f"FakeTensor is wrapped to wrong device, found {e.device}, expected {common_device}",

                )

                return cast(T, e)

            elif converter is not None:

                if has_scalar_only_inputs:

                                                                                                        

                                                                                                              

                                                                          

                    return converter.from_real_tensor(self, e)

                else:

                    return converter.from_meta_and_device(

                        self, e, device or common_device

                    )

            else:

                return e



        return tree_map(wrap, r)



    def create_symbolic_nested_int(

        self, *, nt_tensor_id: Optional[int] = None

    ) -> torch.SymInt:

                                                  

                                                                                        

        import torch.nested._internal.nested_tensor

        from torch.nested._internal.nested_int import NestedIntNode



        if nt_tensor_id is None:

            nt_tensor_id = self.nt_tensor_id_counter

            assert self.enter_stack, "should only called while FakeTensorMode is active"

            self.nt_tensor_id_counter += 1

        hint = torch.SymInt(NestedIntNode(nt_tensor_id, 1))



        src = torch._dynamo.source.EphemeralSource("intermediate_offsets_or_lengths")

        assert self.shape_env is not None

        ret = self.shape_env.create_symintnode(

            sym=self.shape_env.create_symbol(

                val=hint,

                source=src,

            ),

            hint=hint,

            source=src,

        )

        return ret



    _cpp_meta_supports_symint = ordered_set(

        aten.empty.memory_format,

        aten.empty_strided.default,

        aten.as_strided_scatter.default,

        aten.as_strided.default,

        aten.as_strided_.default,

        aten.zeros.default,

        aten.detach.default,

        aten.view_as_real.default,

        aten.view_as_complex.default,

        aten.set_.source_Storage_storage_offset,

        aten._sparse_coo_tensor_with_dims_and_tensors.default,

    )



    _view_fake_tensor_impl_ops = ordered_set(

        aten.view.default, aten._unsafe_view.default

    )



    def cpp_meta_supports_symint(self, func: OpOverload) -> bool:

        if torch.Tag.view_copy in func.tags:

            return True

        return func in self._cpp_meta_supports_symint



    lift_fns = ordered_set(aten.lift_fresh.default, aten.lift_fresh_copy.default)



    def may_turn_const(self, t: Tensor) -> bool:

        return (

            t.numel() <= CONSTANT_NUMEL_LIMIT

            and not is_sparse_any(t)

            and not self.is_our_fake(t)

            and not t.device.type == "meta"

        )



    def invalidate_written_to_constants(

        self,

        func: OpOverload,

        flat_arg_fake_tensors: Sequence[FakeTensor],

        args: Sequence[object],

        kwargs: Mapping[str, object],

    ) -> None:

        any_constant = any(e.constant is not None for e in flat_arg_fake_tensors)

        schema_info = get_schema_info(func)

        if any_constant and schema_info.is_mutable():

            _, new_kwargs = normalize_function(                      

                func,

                args=args,                          

                kwargs=kwargs,                          

                normalize_to_only_use_kwargs=True,

            )

            for k, v in new_kwargs.items():

                k = k if (k != "input" or schema_info.has_argument(k)) else "self"

                if (

                    self.is_our_fake(v)

                    and schema_info.is_mutable(k)

                    and v.constant is not None

                ):

                    self.fake_tensor_converter.invalidate_constant_aliases(v.constant)



    def from_tensor(

        self,

        tensor: Tensor,

        *,

        static_shapes: Optional[bool] = None,

        source: Optional[Source] = None,

        symbolic_context: Optional[SymbolicContext] = None,

        trace: bool = True,

    ) -> FakeTensor:

        shape_env: Optional[ShapeEnv] = self.shape_env

        if static_shapes is None:

            static_shapes = self.static_shapes

        if static_shapes:

            assert symbolic_context is None, (

                "cannot set both static_shapes and symbolic_context"

            )

            shape_env = None

        return self.fake_tensor_converter.from_real_tensor(

            self,

            tensor,

            shape_env=shape_env,

            source=source,

            symbolic_context=symbolic_context,

            trace=trace,

        )





_StoragePointer = object





def _has_unrepresented_symbols(

    state: _CacheKeyState, output: Optional[FakeTensor]

) -> bool:

    from torch.fx.experimental.symbolic_shapes import _iterate_exprs



    for s in _iterate_exprs(output):

        for symbol in s.free_symbols:

            if symbol not in state.known_symbols:

                return True



    return False





                          

def run_fallback_kernel(

    fake_mode: FakeTensorMode,

    func: OpOverload,

    flat_args: Sequence[object],

    args_spec: PyTree,

    orig_not_implemented_exception: RuntimeError,

) -> FakeTensor:

                                                    

                                                                

                                                       

    if torch.Tag.inplace_view in func.tags:

        raise orig_not_implemented_exception



    inp_impls = {}



                                                                        

                                         

    with no_dispatch():



        def to_real_tensor(e: T) -> Union[T, Tensor]:

            if fake_mode.is_our_fake(e):

                out = torch.zeros_like(e, device=e.fake_device)

                if e.is_sparse:

                    out._coalesced_(e.is_coalesced())

                inp_impls[id(out)] = e

                return out

            return e



        flat_args = [to_real_tensor(a) for a in flat_args]

        args, kwargs = pytree.tree_unflatten(flat_args, args_spec)



        r = func(*args, **kwargs)



    storages: set[_StoragePointer] = set()



    for e in flat_args:

        if isinstance(e, Tensor):

            if not is_sparse_any(e):

                storages.add(e._typed_storage()._cdata)



                                                

                                                                           

                                                                       

                



    def map_out(e: T) -> Union[T, FakeTensor]:

        if id(e) not in inp_impls and (

            isinstance(e, Tensor)

            and not is_sparse_any(e)

            and e._typed_storage()._cdata in storages

        ):

            raise orig_not_implemented_exception



        if isinstance(e, Tensor):

            if id(e) in inp_impls:

                return inp_impls[id(e)]

            else:

                return fake_mode.fake_tensor_converter.from_real_tensor(fake_mode, e)

        else:

            return e



    return pytree.tree_map(map_out, r)





def _set_cache_key_for_shape_env(

    cache: dict[_DispatchCacheKey, _DispatchCacheEntry],

    key: _DispatchCacheKey,

    entry: _DispatchCacheEntry,

) -> None:

    key.strip_shape_env()

    cache[key] = entry





def _set_cache_key(

    cache: dict[_DispatchCacheKey, _DispatchCacheEntry],

    key: _DispatchCacheKey,

    entry: _DispatchCacheEntry,

) -> None:

    cache[key] = entry





                                                         

                          

class FakeCopyMode(TorchFunctionMode):

    def __init__(self, fake_mode: FakeTensorMode) -> None:

        self.fake_mode = fake_mode



    def __torch_function__(

        self,

        func: OpOverload,

        types: Sequence[type],

        args: Sequence[object] = (),

        kwargs: Optional[Mapping[str, object]] = None,

    ) -> FakeTensor:

        kwargs = kwargs if kwargs else {}



                                                     

        if func == torch._C.TensorBase.clone:

            assert isinstance(args[0], Tensor)

            return func(

                self.fake_mode.from_tensor(args[0], static_shapes=True), **kwargs

            )

        elif func == Tensor.__deepcopy__:

            assert len(args) == 2 and len(kwargs) == 0

            tensor = cast(Tensor, args[0])

            memo = cast(dict[int, FakeTensor], args[1])



            if id(tensor) in memo:

                return memo[id(tensor)]



            out = self.fake_mode.from_tensor(tensor, static_shapes=True)

            memo[id(tensor)] = out

            return out

        else:

            with torch._C.DisableTorchFunctionSubclass():

                return func(*args, **kwargs)





def _device_handler(args: Sequence[object]) -> torch.device:

                                                                

                                                                  

                                                                  

                                                                 

                                                                  

                               

    assert len(args) == 1 and isinstance(args[0], FakeTensor)

    if args[0].fake_mode.in_kernel_invocation:

        return torch.device("meta")

    else:

        return args[0].fake_device





                   

                                                                  

                                                           

                                                                 

                                                                                 

                                                               

                                                           

                                                                  

                                                                  

                                                                 

def _check_for_subclass(flat_args: Sequence[object]) -> bool:

    return any(_check_for_subclass_arg(x) for x in flat_args)





def _check_for_subclass_arg(x: object) -> bool:

    return (

        not isinstance(x, FakeTensor)

        and isinstance(x, Tensor)

        and type(x) is not Tensor

        and type(x) is not torch.nn.Parameter

    )





_DISPATCH_META_HANDLERS = {

    torch.ops.prim.device.default: _device_handler,

    torch.ops.aten.size.default: lambda args: tuple(

        int(s) for s in cast(Tensor, args[0]).size()

    ),

    torch.ops.aten.stride.default: lambda args: tuple(

        int(s) for s in cast(Tensor, args[0]).stride()

    ),

    torch.ops.aten.storage_offset.default: lambda args: int(

        cast(Tensor, args[0]).storage_offset()

    ),

}



_DISPATCH_HANDLE_DIRECTLY = ordered_set(

    torch.ops.aten.is_coalesced.default,

    torch.ops.aten.dense_dim.default,

    torch.ops.aten.sparse_dim.default,

                                                                           

               

    torch.ops.profiler._record_function_exit._RecordFunction,

)



from torch._subclasses.fake_impls import (              

    _device_not_kwarg_ops,

    _is_tensor_constructor,

    _like_tensor_constructors,

    contains_tensor_types,

    get_fast_op_impls,

    has_meta,

    op_implementations_checks,

    stride_incorrect_op,

)





def evict_fake_tensor_cache_key(key: _DispatchCacheKey) -> None:

    if key in FakeTensorMode.cache:

        FakeTensorMode.cache.pop(key)





@atexit.register

def dump_cache_stats() -> None:

    log.info("FakeTensor cache stats:")

    log.info("  cache_hits: %s", FakeTensorMode.cache_hits)

    log.info("  cache_misses: %s", FakeTensorMode.cache_misses)

    bypasses = FakeTensorMode.cache_bypasses

    if bypasses:

        log.info("  cache_bypasses:")

        width = max(len(k) for k in bypasses)

        for k, v in sorted(bypasses.items(), key=lambda i: -i[1]):

            log.info("    %-*s %s", width + 1, f"{k}:", v)





def _infer_fake_from_real_tensor(

    mode: FakeTensorMode, op: torch._ops.OpOverload, real_out: torch.Tensor

) -> torch.Tensor:

    def unsupported(reason: str) -> None:

        raise RuntimeError(

            f"propagate_real_tensors: we cannot infer a Fake kernel "

            f"(meta kernel) for operator {op._name} because {reason}. "

            f"Please use torch.library.register_fake to add a Fake kernel."

        )



    if real_out.storage_offset() != 0:

        unsupported(

            f"a return has a non-zero storage offset {real_out.storage_offset()}"

        )



                                                                        

                                                                          

                                           

     

                                                                           

                                                                            

                                                                           

                                               

                                                             

    fake_shape = [

        torch._library.fake_impl.allocate_size(mode.shape_env)

        for _ in range(real_out.dim())

    ]



                                                                         

                                                        

                                                     

                                                                                      

                            

                                                                  

                                    

    fake_strides = [-1] * real_out.dim()

    strides = [(s, idx) for idx, s in enumerate(real_out.stride())]

    strides.sort(key=lambda x: (x[0], -x[1]))

    expected = 1

    fake_stride = expected

    for s, idx in strides:

        if s != expected:

            unsupported(

                f"a return was not dense in memory (sizes {real_out.shape} strides {real_out.stride()})"

            )

        fake_strides[idx] = fake_stride

        expected = expected * real_out.shape[idx]

        fake_stride = fake_stride * fake_shape[idx]



    with mode:

        return torch.empty_strided(

            fake_shape,

            fake_strides,

            device=real_out.device,

            dtype=real_out.dtype,

            layout=real_out.layout,

        )





def inferred_fake_kernel_from_real_out(

    mode: FakeTensorMode, op: torch._ops.OpOverload, real_out: Any

) -> Any:

    assert mode.shape_env is not None



                                                         

                                                                       

                                                                    

    real_flat_out, spec = pytree.tree_flatten(real_out)

    if not all(isinstance(t, torch.Tensor) for t in real_flat_out):

        raise RuntimeError(

            f"propagate_real_tensors: we don't support operators that return "

            f"non-Tensors. Got {op._schema}"

        )



    fake_flat_out = [_infer_fake_from_real_tensor(mode, op, t) for t in real_flat_out]

    return pytree.tree_unflatten(fake_flat_out, spec)

