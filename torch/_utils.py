                          

import copyreg

import functools

import importlib

import logging

import sys

import traceback

import warnings

from collections import defaultdict

from types import ModuleType

from typing import Any, Callable, Generic, Optional, TYPE_CHECKING

from typing_extensions import deprecated, ParamSpec



import torch





def _type(self, dtype=None, non_blocking=False, **kwargs):

    

    non_blocking = _get_async_or_non_blocking("type", non_blocking, kwargs)

    if dtype is None:

        return self.__module__ + "." + self.__class__.__name__



    if isinstance(dtype, str):

        dtype = _import_dotted_name(dtype)

    if dtype == type(self):

        return self

    if self.is_sparse:

        if not dtype.is_sparse:

            raise RuntimeError("Cannot cast sparse tensor to dense tensor")

        new_module_name = dtype.__module__.replace(".sparse", "")

        new_values_type_name = new_module_name + "." + dtype.__name__

        new_values = torch.Tensor._values(self).type(new_values_type_name, non_blocking)

        new_indices_type_name = new_module_name + ".LongTensor"

        new_indices = torch.Tensor._indices(self).type(

            new_indices_type_name, non_blocking

        )

        return dtype(new_indices, new_values, self.size())

    if dtype.is_sparse:

        raise RuntimeError("Cannot cast dense tensor to sparse tensor")

    return dtype(self.size()).copy_(self, non_blocking)





def _to(self, device, non_blocking=False):

    

    if self.device == device:

        return self



    if device.type == "cpu":

        pin_memory = non_blocking and self.device.type in (

            "cuda",

            torch._C._get_privateuse1_backend_name(),

        )

        untyped_storage = torch.empty(

            self.nbytes(), dtype=torch.uint8, device=device, pin_memory=pin_memory

        ).untyped_storage()

        untyped_storage.copy_(self, non_blocking)

        return untyped_storage



    device_module = getattr(torch, device.type, None)

    assert device_module is not None, (

        f"{device.type.upper()} device module is not loaded"

    )

    with device_module.device(device):

        if self.is_sparse and hasattr(device_module, "sparse"):

            new_type = getattr(device_module.sparse, self.__class__.__name__)

            indices = getattr(torch.Tensor._indices(self), device.type)(

                device, non_blocking

            )

            values = getattr(torch.Tensor._values(self), device.type)(

                device, non_blocking

            )

            return new_type(indices, values, self.size())

        else:

            assert not self.is_sparse, (

                f"sparse storage is not supported for {device.type.upper()} tensors"

            )

            untyped_storage = torch.UntypedStorage(self.size(), device=device)

            untyped_storage.copy_(self, non_blocking)

            return untyped_storage





def _get_async_or_non_blocking(function_name, non_blocking, kwargs):

    

    if not kwargs:

        return non_blocking

    if len(kwargs) != 1 or "async" not in kwargs:

        message = "{}() got an unexpected keyword argument '{}'"

        argument = list(kwargs.keys()).pop()

        raise TypeError(message.format(function_name, argument))

    warnings.warn("'async' is deprecated; use 'non_blocking'")

    return kwargs["async"]





def _get_restore_location(device):

    



    map_location = torch.serialization._serialization_tls.map_location

    if map_location is None:

        return device

    else:

        if isinstance(map_location, dict):

            return map_location.get(device, device)

        elif isinstance(map_location, (str, torch.device)):

            return map_location

        else:

            assert callable(map_location)

            raise RuntimeError(

                "Callable map_location not supported with _rebuild_wrapper_subclass "

                "or _rebuild_device_tensor_from_numpy"

            )





                              

                              

                                                                              

                                                                          

                                               

 

                                                                  

                                                                       

                                                                   

 

                                                                

                                                                 

                                                                    

                                                                

                                                             

                                                               

                                                  

 

                                                                  

                                                                      

                                                                  

                                                                  

              

 

                                                                  

                                        

 

                                                                       

                                                                               

                                                                             

                                                                            

                                                              

 

                                                                    

                                                            





                                                                              

                   

def _rebuild_tensor(storage, storage_offset, size, stride):

                                                            

    t = torch.empty((0,), dtype=storage.dtype, device=storage._untyped_storage.device)

    return t.set_(storage._untyped_storage, storage_offset, size, stride)





def get_tensor_metadata(tensor):

                                        

                                                                          

                                 

    assert isinstance(tensor, torch.Tensor)

    return torch._C._get_tensor_metadata(tensor)                              





def set_tensor_metadata(tensor, metadata):

                                     

    assert isinstance(metadata, dict)

    assert isinstance(tensor, torch.Tensor)

    torch._C._set_tensor_metadata(tensor, metadata)                              





def _restore_device_fake_mode(tensor):

    if torch._guards.detect_fake_mode(None) is not None:

        if tensor.untyped_storage()._fake_device is not None:

            device = _get_restore_location(tensor.untyped_storage()._fake_device)

            if not isinstance(device, torch.device):

                device = torch.device(device)

            tensor.fake_device = torch.device(device)

    return tensor





def _rebuild_tensor_v2(

    storage,

    storage_offset,

    size,

    stride,

    requires_grad,

    backward_hooks,

    metadata=None,

):

    tensor = _rebuild_tensor(storage, storage_offset, size, stride)

    tensor.requires_grad = requires_grad

    if metadata:

        set_tensor_metadata(tensor, metadata)



                                                                

                                                            

                                                    

    tensor._backward_hooks = backward_hooks



    tensor = _restore_device_fake_mode(tensor)

    return tensor





def _rebuild_tensor_v3(

    storage,

    storage_offset,

    size,

    stride,

    requires_grad,

    backward_hooks,

    dtype,

    metadata=None,

):

    t = torch.empty(

        (0,),

        dtype=dtype,

        device=storage._untyped_storage.device,

        requires_grad=requires_grad,

    )

    t.set_(storage._untyped_storage, storage_offset, size, stride)

    if metadata:

        set_tensor_metadata(t, metadata)

    t._backward_hooks = backward_hooks

    t = _restore_device_fake_mode(t)

    return t





_sparse_tensors_to_validate: list["torch.Tensor"] = []





                                                                             

                                                                                

                                                                              

                                                                               

                                                                                

          

 

                                                                                

                                                                             

                                                      

def _validate_loaded_sparse_tensors():

    if not torch.sparse.check_sparse_tensor_invariants().is_enabled():

                                                             

                                                         

                                                                   

                   

        _sparse_tensors_to_validate.clear()

        return

    try:

                                                                     

                                                                

                                                                

        for t in _sparse_tensors_to_validate:

            if t.layout is torch.sparse_coo:

                torch._validate_sparse_coo_tensor_args(

                    t._indices(),

                    t._values(),

                    t.size(),

                    t.is_coalesced(),

                    check_pinning=False,

                )

            elif t.layout in {

                torch.sparse_csr,

                torch.sparse_csc,

                torch.sparse_bsr,

                torch.sparse_bsc,

            }:

                                                                            

                                                              

                if t.layout in {torch.sparse_csr, torch.sparse_bsr}:

                    compressed_indices, plain_indices = (

                        t.crow_indices(),

                        t.col_indices(),

                    )

                else:

                    compressed_indices, plain_indices = (

                        t.ccol_indices(),

                        t.row_indices(),

                    )

                torch._validate_sparse_compressed_tensor_args(

                    compressed_indices,

                    plain_indices,

                    t.values(),

                    t.size(),

                    t.layout,

                    check_pinning=False,

                )

            else:

                raise NotImplementedError(

                    f"_validate_loaded_sparse_tensors for layout `{t.layout}`"

                )



    finally:

        _sparse_tensors_to_validate.clear()





def _rebuild_sparse_tensor(layout, data):

    

    if layout == torch.sparse_coo:

        if len(data) == 3:

                     

            indices, values, size = data

            is_coalesced = None

        else:

            indices, values, size, is_coalesced = data

        result = torch.sparse_coo_tensor(

            indices, values, size, check_invariants=False, is_coalesced=is_coalesced

        )

        _sparse_tensors_to_validate.append(result)

        return result



    elif layout in {

        torch.sparse_csr,

        torch.sparse_csc,

        torch.sparse_bsr,

        torch.sparse_bsc,

    }:

        compressed_indices, plain_indices, values, size = data

        result = torch.sparse_compressed_tensor(

            compressed_indices,

            plain_indices,

            values,

            size,

            layout=layout,

            check_invariants=False,

        )

        _sparse_tensors_to_validate.append(result)

        return result



    raise NotImplementedError(f"rebuilding sparse tensor for layout {layout}")





def _rebuild_nested_tensor(buffer, sizes, strides, storage_offsets):

    return torch._nested_view_from_buffer(buffer, sizes, strides, storage_offsets)





def _rebuild_device_tensor_from_cpu_tensor(data, dtype, device, requires_grad):

    device = _get_restore_location(device)

    tensor = data.to(dtype=dtype, device=device)

    tensor.requires_grad = requires_grad

    return tensor





def _rebuild_device_tensor_from_numpy(data, dtype, device, requires_grad):

    device = _get_restore_location(device)

    tensor = torch.from_numpy(data).to(dtype=dtype, device=device)

    tensor.requires_grad = requires_grad

    return tensor





                                                                                                    

_rebuild_xla_tensor = _rebuild_device_tensor_from_numpy





def _rebuild_meta_tensor_no_storage(dtype, size, stride, requires_grad):

    return torch.empty_strided(

        size, stride, dtype=dtype, device="meta", requires_grad=requires_grad

    )





def _rebuild_wrapper_subclass(

    cls,

    dtype,

    size,

    stride,

    storage_offset,

    layout,

    device,

    requires_grad,

):

    device = _get_restore_location(device)

    return torch.Tensor._make_wrapper_subclass(

        cls,

        size,

        strides=stride,

        dtype=dtype,

        storage_offset=storage_offset,

        layout=layout,

        device=device,

        requires_grad=requires_grad,

    )





                                                                              

                   

def _rebuild_qtensor(

    storage,

    storage_offset,

    size,

    stride,

    quantizer_params,

    requires_grad,

    backward_hooks,

):

    qscheme = quantizer_params[0]

    if qscheme == torch.per_tensor_affine:

        _, scale, zero_point = quantizer_params

        tensor = torch._empty_affine_quantized(

            size,

            scale=scale,

            zero_point=zero_point,

            dtype=storage.dtype,

            device=storage.device,

        )

    elif qscheme in (torch.per_channel_affine, torch.per_channel_affine_float_qparams):

        _, scales, zero_points, axis = quantizer_params

        if type(scales) is list and type(zero_points) is list:

            if qscheme == torch.per_channel_affine:

                scales = torch.tensor(scales, dtype=torch.double, device=storage.device)

                zero_points = torch.tensor(

                    zero_points, dtype=torch.long, device=storage.device

                )

            else:

                scales = torch.tensor(scales, dtype=torch.float, device=storage.device)

                zero_points = torch.tensor(

                    zero_points, dtype=torch.float, device=storage.device

                )

        tensor = torch._empty_per_channel_affine_quantized(

            size,

            scales=scales,

            zero_points=zero_points,

            axis=axis,

            dtype=storage.dtype,

            device=storage.device,

        )

    else:

        raise RuntimeError(f"Can't deserialize quantized tensor with qscheme {qscheme}")

    tensor.set_(storage, storage_offset, size, stride)

    tensor.requires_grad = requires_grad

                                                                

                                                            

                                                    

    tensor._backward_hooks = backward_hooks

    return tensor





def _rebuild_parameter(data, requires_grad, backward_hooks):

    param = torch.nn.Parameter(data, requires_grad)

                                                                

                                                            

                                                    

    param._backward_hooks = backward_hooks



    return param





def _rebuild_parameter_with_state(data, requires_grad, backward_hooks, state):

    param = torch.nn.Parameter(data, requires_grad)

                                                                

                                                            

                                                    

    param._backward_hooks = backward_hooks



                                                  

    param = _set_obj_state(param, state)

    return param





def _get_obj_state(obj):

                                          

                                                                                          

                                                    

                                                                                                                

                                                                                         

                                          

    getstate_fn = getattr(obj, "__getstate__", None)

    if getstate_fn:

        state = getstate_fn()

    else:

        slots_to_save = copyreg._slotnames(obj.__class__)                              

        if slots_to_save:

            state = (

                obj.__dict__,

                {

                    name: getattr(obj, name)

                    for name in slots_to_save

                    if hasattr(obj, name)

                },

            )

        else:

            state = obj.__dict__



    return state





def _set_obj_state(obj, state):

    if isinstance(state, tuple):

        if not len(state) == 2:

            raise RuntimeError(f"Invalid serialized state: {state}")

        dict_state = state[0]

        slots_state = state[1]

    else:

        dict_state = state

        slots_state = None



                                                                         

                                                

    if dict_state:

        for k, v in dict_state.items():

            setattr(obj, k, v)



    if slots_state:

        for k, v in slots_state.items():

            setattr(obj, k, v)

    return obj





def _import_dotted_name(name):

    components = name.split(".")

    obj = __import__(components[0])

    for component in components[1:]:

        obj = getattr(obj, component)

    return obj





def _flatten_dense_tensors(tensors):

    

    return torch._C._nn.flatten_dense_tensors(tensors)





def _flatten_sparse_tensors(tensors):

    

    flat_indices = torch._C._nn.flatten_dense_tensors(

        [torch.Tensor._indices(t) for t in tensors]

    )

    flat_values = torch._C._nn.flatten_dense_tensors(

        [torch.Tensor._values(t) for t in tensors]

    )

    return flat_indices, flat_values





def _unflatten_dense_tensors(flat, tensors):

    

    return torch._C._nn.unflatten_dense_tensors(flat, tensors)





def _unflatten_sparse_tensors(flat, tensors):

    

    flat_indices, flat_values = flat

    indices = torch._C._nn.unflatten_dense_tensors(

        flat_indices, [torch.Tensor._indices(t) for t in tensors]

    )

    values = torch._C._nn.unflatten_dense_tensors(

        flat_values, [torch.Tensor._values(t) for t in tensors]

    )

    outputs = []

    for t, i, v in zip(tensors, indices, values):

        outputs.append(t.new(i, v, t.size()))

    return tuple(outputs)





def _reorder_tensors_as(tensors, ordered_tensors):

    

    type_dict = defaultdict(list)

    for tensor in tensors:

        type_dict[tensor.type()].append(tensor)

    type_dict_ = {t: iter(coll) for t, coll in type_dict.items()}

    return tuple(next(type_dict_[tensor.type()]) for tensor in ordered_tensors)





def _take_tensors(tensors, size_limit):

    

    buf_dict: defaultdict[str, list] = defaultdict(lambda: [[], 0])

    for tensor in tensors:

        t = tensor.type()

        if tensor.is_sparse:

            indices = torch.Tensor._indices(tensor)

            values = torch.Tensor._values(tensor)

            size = (

                indices.numel() * indices.element_size()

                + values.numel() * values.element_size()

            )

        else:

            size = tensor.numel() * tensor.element_size()

        buf_and_size = buf_dict[t]

        if buf_and_size[1] + size > size_limit and buf_and_size[1] > 0:

            yield buf_and_size[0]

            buf_and_size = buf_dict[t] = [[], 0]

        buf_and_size[0].append(tensor)

        buf_and_size[1] += size

    for buf, _ in buf_dict.values():

        if len(buf) > 0:

            yield buf





                                                                     

                          

def annotate(ret, **kwargs):

    def dec(fun):

        fun.__annotations__ = dict(kwargs)

        fun.__annotations__["return"] = ret

        return fun



    return dec





def render_call(fn, args, kwargs):

    str_fn = torch.overrides.resolve_name(fn)

    if str_fn is None:

        str_fn = str(fn)



    str_args: list[str] = []

    with torch._tensor_str.printoptions(threshold=0, edgeitems=0):

        str_args.extend(repr(a) for a in args)

        str_args.extend(f"{k}={repr(v)}" for k, v in kwargs.items())

        r = f"{str_fn}({', '.join(str_args)})"

    return r





                                                   

 

                                                                              

                                                                           

                                                                              

                                                                                

                                  





class KeyErrorMessage(str):

    



    __slots__ = ()



    def __repr__(self):

        return self





class ExceptionWrapper:

    



    def __init__(self, exc_info=None, where="in background"):

                                                           

                                                           

        if exc_info is None:

            exc_info = sys.exc_info()

        self.exc_type = exc_info[0]

        self.exc_msg = "".join(traceback.format_exception(*exc_info))

        self.where = where



    def reraise(self):

        

                                                                           

                                                                     

        msg = f"Caught {self.exc_type.__name__} {self.where}.\nOriginal {self.exc_msg}"

        if self.exc_type == KeyError:

                                                                              

                                                                             

                                                                        

            msg = KeyErrorMessage(msg)

        elif getattr(self.exc_type, "message", None):

                                                                           

                                

            raise self.exc_type(message=msg)

        try:

            exception = self.exc_type(msg)

        except Exception:

                                                                          

                                                                                 

            raise RuntimeError(msg) from None

        raise exception





def _get_available_device_type():

    if torch.cuda.is_available():

        return "cuda"

    if torch.backends.mps.is_available():

        return "mps"

    if hasattr(torch, "xpu") and torch.xpu.is_available():                              

        return "xpu"

    if hasattr(torch, "mtia") and torch.mtia.is_available():

        return "mtia"

    custom_backend_name = torch._C._get_privateuse1_backend_name()

    custom_device_mod = getattr(torch, custom_backend_name, None)

    if custom_device_mod and custom_device_mod.is_available():

        return custom_backend_name

                                          

    return None





def _get_device_attr(get_member):

    device_type = _get_available_device_type()

    if device_type and device_type.lower() == "cuda":

        return get_member(torch.cuda)

    if device_type and device_type.lower() == "mps":

        return get_member(torch.mps)

    if device_type and device_type.lower() == "xpu":

        return get_member(torch.xpu)                              

    if device_type and device_type.lower() == "mtia":

        return get_member(torch.mtia)

    if device_type == torch._C._get_privateuse1_backend_name():

        return get_member(getattr(torch, device_type))

                                          

    return None





def _get_current_device_index():

                          

    return _get_device_attr(lambda m: m.current_device())





def _get_all_device_indices():

                      

    return _get_device_attr(lambda m: list(range(m.device_count())))





def _get_devices_properties(device_ids):

                           

    return [_get_device_attr(lambda m: m.get_device_properties(i)) for i in device_ids]





def get_current_device_index() -> int:

    

    if torch.cuda.device_count() > 0:

        return torch.cuda.current_device()

    return -1





def _get_device_index(

    device: Any,

    optional: bool = False,

    allow_cpu: bool = False,

) -> int:

    

    if isinstance(device, str):

        device = torch.device(device)

    device_idx: Optional[int] = None

    if isinstance(device, torch.device):

        if not allow_cpu and device.type == "cpu":

            raise ValueError(f"Expected a non cpu device, but got: {device}")

        device_idx = -1 if device.type == "cpu" else device.index

    if isinstance(device, int):

        device_idx = device

    if device_idx is None:

        if optional:

                                                                                       

                                                                                          

                                                                                

                                                                                       

                              

            if torch.jit.is_scripting():

                device_idx = get_current_device_index()

            else:

                device_idx = _get_current_device_index()

        else:

            raise ValueError(

                f"Expected a torch.device with a specified index or an integer, but got:{device}"

            )

    return device_idx





def _handle_complex(tensor):

    

    return (

        torch.view_as_real(tensor)

        if not isinstance(tensor, torch.nn.UninitializedParameter)

        and tensor.is_complex()

        else tensor

    )





def _element_size(dtype):

    

    if not isinstance(dtype, torch.dtype):

        raise RuntimeError(f"expected torch.dtype, but got {type(dtype)}")



    if dtype.is_complex:

        return torch.finfo(dtype).bits >> 2

    elif dtype.is_floating_point:

        return torch.finfo(dtype).bits >> 3

    elif dtype == torch.bool:

                                                            

        return 1

    else:

        return torch.iinfo(dtype).bits >> 3





class _ClassPropertyDescriptor:

    def __init__(self, fget, fset=None):

        self.fget = fget



    def __get__(self, instance, owner=None):

        if owner is None:

            owner = type(instance)

        return self.fget.__get__(instance, owner)()





def classproperty(func):

    if not isinstance(func, (classmethod, staticmethod)):

        func = classmethod(func)

    return _ClassPropertyDescriptor(func)





if TYPE_CHECKING:

                                                

                                                        

    @deprecated(

        "`torch._utils.is_compiling` is deprecated. Use `torch.compiler.is_compiling` instead.",

        category=FutureWarning,

    )

    def is_compiling() -> bool:

        return torch.compiler.is_compiling()



else:



    def is_compiling() -> bool:

        

        warnings.warn(                                                

            "`torch._utils.is_compiling` is deprecated. Use `torch.compiler.is_compiling` instead.",

                                                                         

            stacklevel=2,

        )

        return torch.compiler.is_compiling()





def _functionalize_sync(t):

                                                                                              

                                    

    from torch._subclasses.functional_tensor import FunctionalTensor



    if isinstance(t, FunctionalTensor):

                                                                                                                  

                                        

              

                                                                                            

                                                                                            

                                                                                           

                                                     

                                                                              

                                                                                   

                                                                                             

                                                                                           

                                                                                 

        maybe_functional_mode = torch._C._unset_dispatch_mode(

            torch._C._TorchDispatchModeKey.FUNCTIONAL

        )

        try:

            torch._functionalize_sync(t.elem)                              

        finally:

            if maybe_functional_mode is not None:

                torch._C._set_dispatch_mode(maybe_functional_mode)

    else:

        torch._functionalize_sync(t)                              





@functools.lru_cache(2)

def _get_device_module(device_type: str):

    device_module = getattr(torch, device_type, None)

    if device_module is None:

        raise RuntimeError(

            f"Device '{device_type}' does not have a corresponding module registered as 'torch.{device_type}'."

        )

    return device_module





def _dummy_type(name: str) -> type:

    def get_err_fn(is_init: bool):

        def err_fn(obj, *args, **kwargs):

            if is_init:

                class_name = obj.__class__.__name__

            else:

                class_name = obj.__name__

            raise RuntimeError(f"Tried to instantiate dummy base class {class_name}")



        return err_fn



    return type(

        name, (object,), {"__init__": get_err_fn(True), "__new__": get_err_fn(False)}

    )





class _LazySeedTracker:

                                                               

                                                                  

                                                                  

                                  

    def __init__(self):

        self.manual_seed_all_cb = None

        self.manual_seed_cb = None

        self.call_order = []



    def queue_seed_all(self, cb, traceback):

        self.manual_seed_all_cb = (cb, traceback)

                                      

        self.call_order = [self.manual_seed_cb, self.manual_seed_all_cb]



    def queue_seed(self, cb, traceback):

        self.manual_seed_cb = (cb, traceback)

                                  

        self.call_order = [self.manual_seed_all_cb, self.manual_seed_cb]



    def get_calls(self) -> list:

        return self.call_order





logger = logging.getLogger(__name__)

P = ParamSpec("P")





class CallbackRegistry(Generic[P]):

    def __init__(self, name: str):

        self.name = name

        self.callback_list: list[Callable[P, None]] = []



    def add_callback(self, cb: Callable[P, None]) -> None:

        self.callback_list.append(cb)



    def fire_callbacks(self, *args: P.args, **kwargs: P.kwargs) -> None:

        for cb in self.callback_list:

            try:

                cb(*args, **kwargs)

            except Exception:

                logger.exception(

                    "Exception in callback for %s registered with gpu trace", self.name

                )





def try_import(module_name: str) -> Optional[ModuleType]:

                             

                                                                                           

    if (module := sys.modules.get(module_name, None)) is not None:

        return module



    if (spec := importlib.util.find_spec(module_name)) is not None:

        module = importlib.util.module_from_spec(spec)

        sys.modules[module_name] = module



                                                                                                

                                                       

        assert spec.loader is not None, "The loader attribute should always be set"

        spec.loader.exec_module(module)

        return module



    return None





                                                                                                                    

                                        



IMPORT_MAPPING = {

    "__builtin__": "builtins",

    "copy_reg": "copyreg",

    "Queue": "queue",

    "repr": "reprlib",

    "_abcoll": "collections.abc",

                          

    "UserDict": "collections",

    "UserList": "collections",

    "UserString": "collections",

    "whichdb": "dbm",

    "StringIO": "io",

    "cStringIO": "io",

}





                                                                         

                                                                         

                                                          

NAME_MAPPING = {

    ("__builtin__", "xrange"): ("builtins", "range"),

    ("__builtin__", "reduce"): ("functools", "reduce"),

    ("__builtin__", "intern"): ("sys", "intern"),

    ("__builtin__", "unichr"): ("builtins", "chr"),

    ("__builtin__", "unicode"): ("builtins", "str"),

    ("__builtin__", "long"): ("builtins", "int"),

    ("itertools", "izip"): ("builtins", "zip"),

    ("itertools", "imap"): ("builtins", "map"),

    ("itertools", "ifilter"): ("builtins", "filter"),

    ("itertools", "ifilterfalse"): ("itertools", "filterfalse"),

    ("itertools", "izip_longest"): ("itertools", "zip_longest"),

    ("UserDict", "IterableUserDict"): ("collections", "UserDict"),

    ("UserList", "UserList"): ("collections", "UserList"),

    ("UserString", "UserString"): ("collections", "UserString"),

                          

    ("__builtin__", "basestring"): ("builtins", "str"),

    ("exceptions", "StandardError"): ("builtins", "Exception"),

    ("UserDict", "UserDict"): ("collections", "UserDict"),

}

