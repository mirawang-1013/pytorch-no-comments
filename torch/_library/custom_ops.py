                          

import collections

import inspect

import logging

import weakref

from collections.abc import Iterable, Sequence

from contextlib import contextmanager

from typing import Any, Callable, Literal, Optional, overload, Union



import torch

from torch import _C, _ops, Tensor

from torch.types import _dtype

from torch.utils._exposed_in import exposed_in



from . import autograd, utils





device_types_t = Optional[Union[str, Sequence[str]]]

log = logging.getLogger(__name__)





@overload

def custom_op(

    name: str,

    fn: Literal[None] = None,

    /,

    *,

    mutates_args: Union[str, Iterable[str]],

    device_types: device_types_t = None,

    schema: Optional[str] = None,

) -> Callable[[Callable[..., object]], "CustomOpDef"]: ...





@overload

def custom_op(

    name: str,

    fn: Callable[..., object],

    /,

    *,

    mutates_args: Union[str, Iterable[str]],

    device_types: device_types_t = None,

    schema: Optional[str] = None,

) -> "CustomOpDef": ...





@exposed_in("torch.library")

def custom_op(

    name: str,

    fn: Optional[Callable] = None,

    /,

    *,

    mutates_args: Union[str, Iterable[str]],

    device_types: device_types_t = None,

    schema: Optional[str] = None,

    tags: Optional[Sequence[_C.Tag]] = None,

) -> Union[Callable[[Callable[..., object]], "CustomOpDef"], "CustomOpDef"]:

    



    def inner(fn: Callable[..., object]) -> CustomOpDef:

        import torch



        if schema is None:

            schema_str = torch.library.infer_schema(fn, mutates_args=mutates_args)

        else:

            schema_str = schema



        namespace, opname = name.split("::")

        result = CustomOpDef(namespace, opname, schema_str, fn, tags)

        if schema is not None:

                                                                                  

            expected = set()

            for arg in result._opoverload._schema.arguments:

                if arg.alias_info is not None and arg.alias_info.is_write:

                    expected.add(arg.name)

            if expected != set(mutates_args):

                raise ValueError(

                    f"Attempted to create a custom op with `mutates_args={mutates_args}` "

                    f"and `schema={schema}. The schema suggests that the op mutates {expected}"

                    f"which is different from what was provided to us in `mutates_args`. "

                    f"Please make these consistent."

                )

        result.register_kernel(device_types)(fn)

        return result



    if fn is None:

        return inner

    return inner(fn)





class CustomOpDef:

    



    def __init__(

        self,

        namespace: str,

        name: str,

        schema: str,

        fn: Callable,

        tags: Optional[Sequence[_C.Tag]] = None,

    ) -> None:

                                                              

        self._namespace = namespace

        self._name = name

        self._schema = schema

        self._tags = tags if tags is not None else []



        self._init_fn = fn



        self._backend_fns: dict[Union[str, None], Callable] = {}

        self._abstract_fn: Optional[Callable] = None

        self._setup_context_fn: Optional[Callable] = None

        self._backward_fn: Optional[Callable] = None

        self._torch_dispatch_fns: dict[type, Callable] = {}

        self._vmap_fn: Optional[Callable] = None

        self._autocast_cuda_dtype: Optional[_dtype] = None

        self._autocast_cpu_dtype: Optional[_dtype] = None



        self._lib = get_library_allowing_overwrite(self._namespace, self._name)

        self._register_to_dispatcher(self._tags)

        self._disabled_kernel: set = set()

        self._used_triton_kernels: list[Any] = list()

        OPDEFS[self._qualname] = self



    @property

    def _qualname(self) -> str:

        return f"{self._namespace}::{self._name}"



    def __repr__(self) -> str:

        return f"<CustomOpDef({self._qualname})>"



    @contextmanager

    def set_kernel_enabled(self, device_type: str, enabled: bool = True):

        

        action = "enable" if enabled else "disable"

        originally_disabled = device_type in self._disabled_kernel

        if device_type not in self._backend_fns:

            log.warning(

                "Attempted to %s kernel for %s but no kernel was registered for this device type.",

                action,

                device_type,

            )



        if not enabled:

            if originally_disabled:

                log.warning(

                    "Attempted to disable kernel for %s but it was already disabled.",

                    device_type,

                )

            else:

                self._disabled_kernel.add(device_type)

        else:                     

            if not originally_disabled:

                log.warning(

                    "Attempted to enable kernel for  %s but it was already enabled.",

                    device_type,

                )

            else:

                self._disabled_kernel.remove(device_type)



        try:

            yield

        finally:

                                    

            if originally_disabled:

                self._disabled_kernel.add(device_type)

            else:

                self._disabled_kernel.discard(device_type)



    def register_kernel(

        self, device_types: device_types_t, fn: Optional[Callable] = None, /

    ) -> Callable:

        



        def inner(fn):

            if device_types is None or isinstance(device_types, str):

                dtypes: list[Union[str, None]] = [device_types]

            else:

                dtypes = list(device_types)

            for device_type in dtypes:

                if device_type not in self._backend_fns:



                    def backend_impl(*args, **kwargs):

                        result = self._backend_fns[device_type](*args, **kwargs)



                        def get_module():

                            fn = self._backend_fns[device_type]

                            return inspect.getmodule(fn)



                        utils._c_check_aliasing_constraint(

                            self._name,

                            args,

                            kwargs,

                            result,

                            get_module,

                        )

                        return result



                    if device_type is None:

                        self._lib.impl(

                            self._name, backend_impl, "CompositeExplicitAutograd"

                        )

                    else:

                        self._lib.impl(

                            self._name,

                            backend_impl,

                            _C._dispatch_key_for_device(device_type),

                        )



                                                                                                   

                                                                        

                @torch._disable_dynamo

                def wrapped_fn(*args, **kwargs):

                    if device_type in self._disabled_kernel:

                        return self._init_fn(*args, **kwargs)

                    else:

                        return fn(*args, **kwargs)



                self._backend_fns[device_type] = wrapped_fn

            return fn



        if device_types is not None and not utils.has_tensor_arg(

            self._opoverload._schema

        ):

            device_arg_index = utils.get_device_arg_index(self._opoverload._schema)

            if device_arg_index is None:

                raise ValueError(

                    "Functions without tensor inputs are required to have a `device: torch.device` argument"

                )

            self._register_backend_select_dispatcher(device_arg_index)



                                                                  

        if fn is None:

            return inner

        return inner(fn)



    def register_fake(self, fn: Callable, /) -> Callable:

        

        self._abstract_fn = fn

        return fn



    def register_torch_dispatch(

        self, torch_dispatch_class: Any, fn: Optional[Callable] = None, /

    ) -> Callable:

        



        def register(fn):

            if torch_dispatch_class not in self._torch_dispatch_fns:



                def inner(*args, **kwargs):

                    return self._torch_dispatch_fns[torch_dispatch_class](

                        *args, **kwargs

                    )



                self._lib._register_torch_dispatch_rule(

                    self._name, torch_dispatch_class, inner

                )

            self._torch_dispatch_fns[torch_dispatch_class] = fn

            return fn



        if fn is None:

            return register

        else:

            return register(fn)



    def register_autograd(

        self,

        backward: Callable,

        /,

        *,

        setup_context: Optional[Callable] = None,

    ) -> None:

        

        schema = self._opoverload._schema

        if not utils.is_functional_schema(schema):

            raise RuntimeError(

                f"Cannot register autograd formula for non-functional operator "

                f"{self} with schema {schema}. Please create "

                f"a functional operator and register an autograd formula for that."

            )



        self._backward_fn = backward

        self._setup_context_fn = setup_context



    def _register_to_dispatcher(self, tags: Sequence[_C.Tag]) -> None:

        lib = self._lib

        schema_str = self._name + self._schema

        cpp_schema = _C.parse_schema(schema_str)

        if utils.has_kwarg_only_tensors(cpp_schema):

                                                              

                                                                         

                                                                               

            raise NotImplementedError(

                f"custom_op with kwarg-only Tensor args. Please make your "

                f"tensors not kwarg-only. Got: {schema_str}"

            )



        lib.define(

            schema_str,

            tags=[_C.Tag.pt2_compliant_tag, *tags],

        )

        self._opoverload = utils.lookup_op(self._qualname)



        def fake_impl(*args, **kwargs):

            if self._abstract_fn is None:

                if utils.can_generate_trivial_fake_impl(self._opoverload):

                    return None

                raise RuntimeError(

                    f"There was no fake impl registered for {self}. "

                    f"This is necessary for torch.compile/export/fx tracing to work. "

                    f"Please use `{self._init_fn.__name__}.register_fake` to add an "

                    f"fake impl."

                )

            return self._abstract_fn(*args, **kwargs)



        lib._register_fake(self._name, fake_impl, _stacklevel=4)



        autograd_impl = autograd.make_autograd_impl(self._opoverload, self)

        lib.impl(self._name, autograd_impl, "Autograd", with_keyset=True)



        schema = self._opoverload._schema

        if schema.is_mutable:

            mutated_idxs, mutated_keys = utils.mutated_args_kwargs(schema)



            def adinplaceorview_impl(keyset, *args, **kwargs):

                for idx in mutated_idxs:

                    increment_version(args[idx])

                for key in mutated_keys:

                    increment_version(kwargs[key])

                with _C._AutoDispatchBelowADInplaceOrView():

                    return self._opoverload.redispatch(

                        keyset & _C._after_ADInplaceOrView_keyset, *args, **kwargs

                    )



            lib.impl(

                self._name,

                adinplaceorview_impl,

                "ADInplaceOrView",

                with_keyset=True,

            )



    def _register_backend_select_dispatcher(self, device_arg_index: int):

        



        def backend_select(keyset, *args, **kwargs):

            device = args[device_arg_index].type

            if device not in self._backend_fns:

                raise RuntimeError(

                    f"{self._name} does not have a kernel registered for {device}. "

                    "Please use register_kernel to do so."

                )

            dispatch_key = _C._dispatch_key_for_device(device)

            dispatch_key = getattr(_C.DispatchKey, dispatch_key)

            return self._opoverload.redispatch(

                _C.DispatchKeySet(dispatch_key), *args, **kwargs

            )



        self._lib.impl(self._name, backend_select, "BackendSelect", with_keyset=True)



    def __call__(self, *args, **kwargs):

        return self._opoverload(*args, **kwargs)



    def register_vmap(

        self,

        func: Optional[Callable] = None,

    ):

        

        from torch._functorch.autograd_function import custom_function_call_vmap_helper

        from torch._functorch.pyfunctorch import retrieve_current_functorch_interpreter



        def register(func):

            need_register = self._vmap_fn is None

            self._vmap_fn = func



            if need_register:



                def wrapped_func(keyset, *args, **kwargs):

                    interpreter = retrieve_current_functorch_interpreter()

                    return custom_function_call_vmap_helper(

                        interpreter, self._vmap_fn, self._opoverload, *args, **kwargs

                    )



                self._lib.impl(

                    self._name, wrapped_func, "FuncTorchBatched", with_keyset=True

                )



        if func is None:

            return register

        else:

            return register(func)



    def register_autocast(

        self,

        device_type: str,

        cast_inputs: _dtype,

    ):

        

        if not isinstance(device_type, str):

            raise ValueError(

                f"Expected `device_type` of type `str`, got: `{type(device_type)}`"

            )

        if device_type not in ["cpu", "cuda"]:

            raise ValueError(f"Unknown device type: {device_type}")



        need_register_cuda = self._autocast_cuda_dtype is None

        need_register_cpu = self._autocast_cpu_dtype is None

        if device_type == "cuda":

            self._autocast_cuda_dtype = cast_inputs

        else:

            self._autocast_cpu_dtype = cast_inputs



        def kernel(_, *args, **kwargs):

            assert len(kwargs) == 0, "Custom ops do not support kwargs yet."

            autocast_keyset = torch._C.DispatchKeySet(

                torch._C.DispatchKey.AutocastCPU

            ) | torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)

            with torch._C._ExcludeDispatchKeyGuard(autocast_keyset):

                return self._opoverload(*_cast(args, device_type, cast_inputs))



        if need_register_cuda and self._autocast_cuda_dtype:

            self._lib.impl(self._name, kernel, "AutocastCUDA", with_keyset=True)

        elif need_register_cpu and self._autocast_cpu_dtype:

            self._lib.impl(self._name, kernel, "AutocastCPU", with_keyset=True)



        return kernel





                                                                               

                                                                        

def _cast(value, device_type: str, dtype: _dtype):

    if isinstance(value, torch.Tensor):

        is_eligible = (

            value.is_floating_point()

            and value.device.type == device_type

            and (value.dtype is not torch.float64)

        )

        return value.to(dtype) if is_eligible else value

    elif isinstance(value, (str, bytes)):

        return value

    elif isinstance(value, collections.abc.Iterable):

        iterable = (_cast(v, device_type, dtype) for v in value)

        if isinstance(value, (list, tuple)):

            return type(value)(iterable)

        else:

            return iterable

    else:

        return value





def increment_version(val: Any) -> None:

    if isinstance(val, Tensor):

        torch.autograd.graph.increment_version(val)

    elif isinstance(val, (tuple, list)):

        for v in val:

            if isinstance(v, Tensor):

                torch.autograd.graph.increment_version(v)





                                                      

 

                                                                   

              

 

                

                        

     

                                   

                                           

     

                               

                                        

                 

                      

 

                                                                             

                                                                           

                 

                                                                             

            





OPDEF_TO_LIB: dict[str, "torch.library.Library"] = {}

OPDEFS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()





def get_library_allowing_overwrite(

    namespace: str, name: str

) -> "torch.library.Library":

    qualname = f"{namespace}::{name}"



    if qualname in OPDEF_TO_LIB:

        OPDEF_TO_LIB[qualname]._destroy()

        del OPDEF_TO_LIB[qualname]



    lib = torch.library.Library(namespace, "FRAGMENT")                

    OPDEF_TO_LIB[qualname] = lib

    return lib





def _maybe_get_opdef(

    op: Union[CustomOpDef, _ops.OpOverload, str],

) -> Optional[CustomOpDef]:

    if isinstance(op, CustomOpDef):

        return op

    if isinstance(op, _ops.OpOverload):

        op = op._name

    assert isinstance(op, str)

    if op in OPDEFS:

        return OPDEFS[op]

    return None

