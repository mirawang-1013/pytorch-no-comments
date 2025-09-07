                          

import contextlib

import functools

import inspect

import re

import sys

import traceback

import weakref

from collections.abc import Sequence

from typing import (

    Any,

    Callable,

    Literal,

    Optional,

    overload,

    TYPE_CHECKING,

    TypeVar,

    Union,

)

from typing_extensions import deprecated, ParamSpec



import torch

import torch._library as _library

from torch._library.custom_ops import (

    _cast,

    _maybe_get_opdef,

    custom_op,

    CustomOpDef,

    device_types_t,

)

from torch._library.infer_schema import infer_schema              

from torch._library.triton import triton_op, wrap_triton

from torch._ops import OpOverload

from torch.types import _dtype





__all__ = [

    "Library",

    "impl",

    "define",

    "fallthrough_kernel",

    "impl_abstract",

    "register_autocast",

    "register_fake",

    "register_torch_dispatch",

    "register_vmap",

    "get_ctx",

    "get_kernel",

    "custom_op",

    "triton_op",

    "wrap_triton",

    "infer_schema",

]



_T = TypeVar("_T")

_P = ParamSpec("_P")



                                                                                                                 

                                                                                       

                                                                                                                 

                                                           

_impls: set[str] = set()

_defs: set[str] = set()



                                             

_reserved_namespaces = ["prim"]





def fallthrough_kernel():

    

    raise NotImplementedError("fallthrough_kernel() should never be called.")





class Library:

    



    def __init__(self, ns, kind, dispatch_key=""):

        from torch.fx.operator_schemas import _SCHEMA_TO_SIGNATURE_CACHE



        if kind not in ("IMPL", "DEF", "FRAGMENT"):

            raise ValueError("Unsupported kind: ", kind)



        if ns in _reserved_namespaces and (kind == "DEF" or kind == "FRAGMENT"):

            raise ValueError(

                ns,

                " is a reserved namespace. Please try creating a library with another name.",

            )



        frame = traceback.extract_stack(limit=3)[0]

        filename, lineno = frame.filename, frame.lineno

        self.m: Optional[Any] = torch._C._dispatch_library(

            kind, ns, dispatch_key, filename, lineno

        )

        self.ns = ns

        self._op_defs: set[str] = set()

        self._op_impls: set[str] = set()

        self._registration_handles: list[torch._library.utils.RegistrationHandle] = []

        self.kind = kind

        self.dispatch_key = dispatch_key

                                                                       

                                                                                 

                                                                          

                                                                              

        weakref.finalize(

            self,

            _del_library,

            _impls,

            self._op_impls,

            _defs,

            self._op_defs,

            self._registration_handles,

            self.m,

            _SCHEMA_TO_SIGNATURE_CACHE,

        )



    def __repr__(self):

        return f"Library(kind={self.kind}, ns={self.ns}, dispatch_key={self.dispatch_key})>"



    def define(self, schema, alias_analysis="", *, tags=()):

        



                                                                                                      

                                   

        if alias_analysis not in ["", "FROM_SCHEMA", "CONSERVATIVE"]:

            raise RuntimeError(f"Invalid alias_analysis type {alias_analysis}")

        assert self.m is not None

        if isinstance(tags, torch.Tag):

            tags = (tags,)



        name = schema.split("(")[0]

        packet_name = name.split(".")[0] if "." in name else name

        has_preexisting_packet = hasattr(torch.ops, self.ns) and hasattr(

            getattr(torch.ops, self.ns), packet_name

        )



        result = self.m.define(schema, alias_analysis, tuple(tags))

        name = schema.split("(")[0]

        qualname = self.ns + "::" + name



                                                                                

                                                                                  

        if has_preexisting_packet:

            ns = getattr(torch.ops, self.ns)

            packet = getattr(ns, packet_name)

            torch._ops._refresh_packet(packet)



        self._op_defs.add(qualname)

        _defs.add(qualname)

        return result



    def _register_fake(self, op_name, fn, _stacklevel=1, *, allow_override=False):

        



        source = torch._library.utils.get_source(_stacklevel + 1)

        frame = sys._getframe(_stacklevel)

        caller_module = inspect.getmodule(frame)

                                                                                   

                         

        caller_module_name = None if caller_module is None else caller_module.__name__



                                                                             

                                            

        if caller_module_name is not None and caller_module_name.startswith(

            "torchvision."

        ):

            caller_module_name = None



        qualname = f"{self.ns}::{op_name}"

        entry = torch._library.simple_registry.singleton.find(qualname)

        if caller_module_name is not None:

            func_to_register = _check_pystubs_once(fn, qualname, caller_module_name)

        else:

            func_to_register = fn



        handle = entry.fake_impl.register(

            func_to_register, source, lib=self, allow_override=allow_override

        )

        self._registration_handles.append(handle)



    def _register_torch_dispatch_rule(self, op_name, torch_dispatch_class, fn):

        



        qualname = f"{self.ns}::{op_name}"

        entry = torch._library.simple_registry.singleton.find(qualname)

        handle = entry.torch_dispatch_rules.register(torch_dispatch_class, fn)

        self._registration_handles.append(handle)



    def _impl_with_aoti_compile(self, op_name, dispatch_key=""):

        



        if dispatch_key == "":

            dispatch_key = self.dispatch_key

        assert torch.DispatchKeySet(dispatch_key).has(torch._C.DispatchKey.Dense)



        if isinstance(op_name, str):

            name = op_name

        elif isinstance(op_name, OpOverload):

            name = op_name._schema.name

            overload_name = op_name._schema.overload_name

            if overload_name != "":

                name = name + "." + overload_name

        else:

            raise RuntimeError(

                "_impl_with_aoti_compile should be passed either a name or an OpOverload object "

                "as the first argument"

            )



        key = self.ns + "/" + name.split("::")[-1] + "/" + dispatch_key

        if key in _impls:

                                                                                                          

                                                                                                                            

            raise RuntimeError(

                "This is not allowed since there's already a kernel registered from python overriding {}"

                "'s behavior for {} dispatch key and {} namespace.".format(

                    name.split("::")[-1], dispatch_key, self.ns

                )

            )



        assert self.m is not None

        impl_fn: Callable = self.m.impl_with_aoti_compile

        impl_fn(self.ns, name.split("::")[-1], dispatch_key)



        _impls.add(key)

        self._op_impls.add(key)



    def impl(

        self, op_name, fn, dispatch_key="", *, with_keyset=False, allow_override=False

    ):

        



        if not callable(fn):

            raise TypeError(

                f"Input function is required to be a callable but found type {type(fn)}"

            )

        if dispatch_key == "":

            dispatch_key = self.dispatch_key



        if isinstance(op_name, str):

            name = op_name

        elif isinstance(op_name, OpOverload):

            name = op_name._schema.name

            overload_name = op_name._schema.overload_name

            if overload_name != "":

                name = name + "." + overload_name

        else:

            raise RuntimeError(

                "impl should be passed either a name or an OpOverload object as the first argument"

            )



        key = self.ns + "/" + name.split("::")[-1] + "/" + dispatch_key

        if (not allow_override) and key in _impls:

                                                                                                          

                                                                                                         

            raise RuntimeError(

                "This is not allowed since there's already a kernel registered from python overriding {}"

                "'s behavior for {} dispatch key and {} namespace.".format(

                    name.split("::")[-1], dispatch_key, self.ns

                )

            )



        if dispatch_key == "Meta":

            dispatcher_op_name = name

            if "::" not in dispatcher_op_name:

                dispatcher_op_name = f"{self.ns}::{dispatcher_op_name}"



                                                                                         

                                                     

                                                                                              

                                          

            if torch._C._dispatch_has_kernel_for_dispatch_key(

                dispatcher_op_name, "CompositeImplicitAutograd"

            ):

                raise RuntimeError(

                    f"We should not register a meta kernel directly to the operator '{name}',"

                    " because it has a CompositeImplicitAutograd kernel in core."

                    " Instead we should let the operator decompose, and ensure that we have meta kernels"

                    " for the base ops that it decomposes into."

                )



        assert self.m is not None

        self.m.impl(

            name,

            dispatch_key if dispatch_key != "" else "CompositeImplicitAutograd",

            fn,

            with_keyset,

        )



        _impls.add(key)

        self._op_impls.add(key)



    def fallback(self, fn, dispatch_key="", *, with_keyset=False):

        



        if dispatch_key == "":

            dispatch_key = self.dispatch_key



        if self.ns != "_":

            raise RuntimeError(

                f"""Fallback can only be registered using library fragment on the global namespace "_" but it is {self.ns}"""

            )



        assert dispatch_key != ""

        assert self.m is not None



        self.m.fallback(dispatch_key, fn, with_keyset)



    def _destroy(self):

        if self.m is not None:

            self.m.reset()

        self.m = None

        for handle in self._registration_handles:

            handle.destroy()

        self._registration_handles.clear()

        global _impls

        _impls -= self._op_impls

        for name in self._op_defs:

                                                                      

                                                          

                                                                               

                                                         

                                                                              

                                                                       

            ns, name_with_overload = name.split("::")

            name = name_with_overload.split(".")[0]

            if not hasattr(torch.ops, ns):

                continue

            namespace = getattr(torch.ops, ns)

            if not hasattr(namespace, name):

                continue

            delattr(namespace, name)

            namespace._dir.remove(name)





def _del_library(

    captured_impls,

    op_impls,

    captured_defs,

    op_defs,

    registration_handles,

    m,

    schema_to_signature_cache,

):

    for op_def in op_defs:

        name = op_def

        overload_name = ""

        if "." in op_def:

            name, overload_name = op_def.split(".")

        if (

            name,

            overload_name,

        ) in schema_to_signature_cache:

            del schema_to_signature_cache[(name, overload_name)]



    captured_impls -= op_impls

    captured_defs -= op_defs

    for handle in registration_handles:

        handle.destroy()



    if m is not None:

        m.reset()





@contextlib.contextmanager

def _scoped_library(*args, **kwargs):

    try:

        lib = Library(*args, **kwargs)

        yield lib

    finally:

        lib._destroy()





_keep_alive: list[Library] = []





NAMELESS_SCHEMA = re.compile(r"\(.*\) -> .*")





@functools.singledispatch

def define(qualname, schema, *, lib=None, tags=()):

    

    if not isinstance(qualname, str):

        raise ValueError(

            f"define(qualname, schema): expected qualname "

            f"to be instance of str, got {type(qualname)}"

        )

    namespace, name = torch._library.utils.parse_namespace(qualname)

    if lib is None:

        lib = Library(namespace, "FRAGMENT")

        _keep_alive.append(lib)

    if not NAMELESS_SCHEMA.fullmatch(schema):

        raise ValueError(

            f"define(qualname, schema, ...): expected schema "

            f'to look like e.g. "(Tensor x) -> Tensor" but '

            f'got "{schema}"'

        )

    lib.define(name + schema, alias_analysis="", tags=tags)





@define.register

def _(lib: Library, schema, alias_analysis=""):

    



    def wrap(f):

        name = lib.define(schema, alias_analysis)

        lib.impl(name, f)

        return f



    return wrap





@overload

def impl(

    qualname: str,

    types: Union[str, Sequence[str]],

    func: Literal[None] = None,

    *,

    lib: Optional[Library] = None,

) -> Callable[[Callable[..., object]], None]: ...





@overload

def impl(

    qualname: str,

    types: Union[str, Sequence[str]],

    func: Callable[..., object],

    *,

    lib: Optional[Library] = None,

) -> None: ...





                   

@overload

def impl(

    lib: Library,

    name: str,

    dispatch_key: str = "",

) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]: ...





@functools.singledispatch

def impl(

    qualname: str,

    types: Union[str, Sequence[str]],

    func: Optional[Callable[_P, _T]] = None,

    *,

    lib: Optional[Library] = None,

) -> object:

    

    return _impl(qualname, types, func, lib=lib, disable_dynamo=False)





if not TYPE_CHECKING:



    @impl.register

    def _(

        lib: Library, name: str, dispatch_key: str = ""

    ) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:

        



        def wrap(f: Callable[_P, _T]) -> Callable[_P, _T]:

            lib.impl(name, f, dispatch_key)

            return f



        return wrap





@overload

def _impl(

    qualname: str,

    types: Union[str, Sequence[str]],

    func: Literal[None] = None,

    *,

    lib: Optional[Library] = None,

    disable_dynamo: bool = False,

) -> Callable[[Callable[..., object]], None]: ...





@overload

def _impl(

    qualname: str,

    types: Union[str, Sequence[str]],

    func: Callable[..., object],

    *,

    lib: Optional[Library] = None,

    disable_dynamo: bool = False,

) -> None: ...





def _impl(

    qualname: str,

    types: Union[str, Sequence[str]],

    func: Optional[Callable[..., object]] = None,

    *,

    lib: Optional[Library] = None,

    disable_dynamo: bool = False,

) -> Optional[Callable[[Callable[..., object]], None]]:

                

    if isinstance(types, str):

        types = (types,)

    keys = set({})

    for typ in types:

        is_dispatch_key = torch._C._parse_dispatch_key(typ)

        if is_dispatch_key:

                                                                                

                                                                              

                                                                             

                                                                    

                                                      

                                                            

            keys.add(typ)

        else:

            keys.add(_device_type_to_key(typ))



    def register_(func: Callable[..., object]) -> None:

        namespace, _ = torch._library.utils.parse_namespace(qualname)



        if lib is None:

            use_lib = Library(namespace, "FRAGMENT")

            _keep_alive.append(use_lib)

        else:

            use_lib = lib

        if disable_dynamo:



            @torch._disable_dynamo

            def func_no_dynamo(*args, **kwargs):

                return func(*args, **kwargs)



            for key in keys:

                use_lib.impl(qualname, func_no_dynamo, key)

        else:

            for key in keys:

                use_lib.impl(qualname, func, key)



    if func is None:

        return register_

    else:

        register_(func)

        return None





def _device_type_to_key(device_type: str) -> str:

    if device_type == "default":

                                                                           

                                                                 

                                                                          

                                                                          

        return "CompositeExplicitAutograd"

    return torch._C._dispatch_key_for_device(device_type)





@deprecated(

    "`torch.library.impl_abstract` was renamed to `torch.library.register_fake`. Please use that "

    "instead; we will remove `torch.library.impl_abstract` in a future version of PyTorch.",

    category=FutureWarning,

)

def impl_abstract(qualname, func=None, *, lib=None, _stacklevel=1):

    

    if func is not None:

        _stacklevel = _stacklevel + 1

    return register_fake(qualname, func, lib=lib, _stacklevel=_stacklevel)





_op_identifier = Union[

    str, "torch._ops.OpOverload", "torch._library.custom_ops.CustomOpDef"

]





def register_kernel(

    op: _op_identifier,

    device_types: device_types_t,

    func: Optional[Callable] = None,

    /,

    *,

    lib: Optional[Library] = None,

):

    



    if not isinstance(

        op, (str, torch._ops.OpOverload, torch._library.custom_ops.CustomOpDef)

    ):

        raise ValueError(

            f"register_kernel({op}): got unexpected type for op: {type(op)}"

        )

    if isinstance(op, torch._ops.OpOverload):

        op = op._name

    opdef = _maybe_get_opdef(op)

    if opdef is not None:

        return opdef.register_kernel(device_types, func)

    assert isinstance(op, str)

    if device_types is None:

        device_types = "CompositeExplicitAutograd"



    return _impl(op, device_types, func, lib=lib, disable_dynamo=True)





def register_autocast(

    op: _op_identifier,

    device_type: str,

    cast_inputs: _dtype,

    /,

    *,

    lib: Optional[Library] = None,

):

    

    if not isinstance(

        op, (str, torch._ops.OpOverload, torch._library.custom_ops.CustomOpDef)

    ):

        raise ValueError(

            f"register_autocast({op}): got unexpected type for op: {type(op)}"

        )

    if device_type not in ["cpu", "cuda"]:

        raise ValueError(f"Unknown device type: {device_type}")



    if isinstance(op, torch._ops.OpOverload):

        op = op._name

    opdef = _maybe_get_opdef(op)

    if opdef is not None:

        return opdef.register_autocast(device_type, cast_inputs)



    assert isinstance(op, str)

    qualname = op

    _op = torch._library.utils.lookup_op(qualname)



    namespace, opname = torch._library.utils.parse_namespace(qualname)

    if lib is None:

        lib = Library(namespace, "FRAGMENT")

        _keep_alive.append(lib)



    def _maybe_override_py_impl(op: torch._ops.OpOverload, dispatch_key):

        def inner(kernel):

            if op.has_kernel_for_dispatch_key(dispatch_key):

                op.py_kernels.pop(dispatch_key)

            return op.py_impl(dispatch_key)(kernel)



        return inner



    @_maybe_override_py_impl(_op, torch._C.DispatchKey.AutocastCPU)

    @_maybe_override_py_impl(_op, torch._C.DispatchKey.AutocastCUDA)

    def _autocast_py_impl(*args, **kwargs):

        assert len(kwargs) == 0, "Custom ops do not support kwargs yet."

        autocast_keyset = torch._C.DispatchKeySet(

            torch._C.DispatchKey.AutocastCPU

        ) | torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)

        with torch._C._ExcludeDispatchKeyGuard(autocast_keyset):

            return _op(*_cast(args, device_type, cast_inputs))



    def kernel(_, *args, **kwargs):

        assert len(kwargs) == 0, "Custom ops do not support kwargs yet."

        return _autocast_py_impl(*args, **kwargs)



    if device_type == "cuda":

        return lib.impl(opname, kernel, "AutocastCUDA", with_keyset=True)

    else:

                              

        return lib.impl(opname, kernel, "AutocastCPU", with_keyset=True)





def register_fake(

    op: _op_identifier,

    func: Optional[Callable] = None,

    /,

    *,

    lib: Optional[Library] = None,

    _stacklevel: int = 1,

    allow_override: bool = False,

):

    

    if not isinstance(

        op, (str, torch._ops.OpOverload, torch._library.custom_ops.CustomOpDef)

    ):

        raise ValueError(f"register_fake({op}): got unexpected type for op: {type(op)}")

    if isinstance(op, torch._ops.OpOverload):

        op = op._name

    opdef = _maybe_get_opdef(op)

    if opdef is not None:

        if func is None:

            return opdef.register_fake

        else:

            return opdef.register_fake(func)

    assert isinstance(op, str)



    stacklevel = _stacklevel



    def register(func):

        namespace, op_name = torch._library.utils.parse_namespace(op)

        if lib is None:

            use_lib = Library(namespace, "FRAGMENT")

            _keep_alive.append(use_lib)

        else:

            use_lib = lib

        use_lib._register_fake(

            op_name, func, _stacklevel=stacklevel + 1, allow_override=allow_override

        )

        return func



    if func is None:

        return register

    else:

        stacklevel += 1

        return register(func)





def register_autograd(

    op: _op_identifier,

    backward: Callable,

    /,

    *,

    setup_context: Optional[Callable] = None,

    lib=None,

) -> None:

    

    if not isinstance(

        op, (str, torch._ops.OpOverload, torch._library.custom_ops.CustomOpDef)

    ):

        raise ValueError(

            f"register_autograd({op}): got unexpected type for op: {type(op)}"

        )

    if isinstance(op, torch._ops.OpOverload):

        op = op._name

    opdef = _maybe_get_opdef(op)

    if opdef is not None:

        opdef.register_autograd(backward, setup_context=setup_context)

        return



    assert isinstance(op, str)

    qualname = op

    op = torch._library.utils.lookup_op(qualname)

    schema = op._schema

    if not _library.utils.is_functional_schema(schema):

        raise RuntimeError(

            f"Cannot register autograd formula for non-functional operator "

            f"{op} with schema {schema}. Please create "

            f"a functional operator and register an autograd formula for that."

        )

    if _library.utils.has_kwarg_only_tensors(schema):

        raise NotImplementedError(

            f"register_autograd with kwarg-only Tensor args. In the original "

            f"definition of the op, please make your tensors not kwarg-only. "

            f"Got: {schema}"

        )



    info = _library.autograd.Info(backward, setup_context)

    autograd_kernel = _library.autograd.make_autograd_impl(op, info)

    namespace, opname = torch._library.utils.parse_namespace(qualname)

    if lib is None:

        lib = Library(namespace, "FRAGMENT")

        _keep_alive.append(lib)

    lib.impl(opname, autograd_kernel, "Autograd", with_keyset=True)





def register_torch_dispatch(

    op: _op_identifier,

    torch_dispatch_class: Any,

    func: Optional[Callable] = None,

    /,

    *,

    lib: Optional[Library] = None,

):

    

    if not isinstance(

        op, (str, torch._ops.OpOverload, torch._library.custom_ops.CustomOpDef)

    ):

        raise ValueError(

            f"register_torch_dispatch({op}): got unexpected type for op: {type(op)}"

        )

    if isinstance(op, torch._ops.OpOverload):

        op = op._name

    opdef = _maybe_get_opdef(op)

    if opdef is not None:

        return opdef.register_torch_dispatch(torch_dispatch_class, func)

    assert isinstance(op, str)



    def register(func):

        namespace, op_name = torch._library.utils.parse_namespace(op)

        if lib is None:

            use_lib = Library(namespace, "FRAGMENT")

            _keep_alive.append(use_lib)

        else:

            use_lib = lib

        use_lib._register_torch_dispatch_rule(op_name, torch_dispatch_class, func)

        return func



    if func is None:

        return register

    else:

        return register(func)





def register_vmap(

    op: _op_identifier,

    func: Optional[Callable] = None,

    /,

    *,

    lib=None,

):

    

    if not isinstance(

        op, (str, torch._ops.OpOverload, torch._library.custom_ops.CustomOpDef)

    ):

        raise ValueError(f"register_vmap({op}): got unexpected type for op: {type(op)}")

    if isinstance(op, torch._ops.OpOverload):

        op = op._name

    opdef = _maybe_get_opdef(op)

    if opdef is not None:

        return opdef.register_vmap(func)

    assert isinstance(op, str)

    qualname = op

    op = torch._library.utils.lookup_op(qualname)

    schema = op._schema

    if _library.utils.has_kwarg_only_tensors(schema):

        raise NotImplementedError(

            f"register_vmap with kwarg-only Tensor args. In the original "

            f"definition of the op, please make your tensors not kwarg-only. "

            f"Got: {schema}"

        )



    def register(func):

        nonlocal op, lib



        namespace, opname = torch._library.utils.parse_namespace(qualname)

        if lib is None:

            lib = Library(namespace, "FRAGMENT")

            _keep_alive.append(lib)



        from torch._functorch.autograd_function import custom_function_call_vmap_helper

        from torch._functorch.pyfunctorch import retrieve_current_functorch_interpreter



        def wrapped_func(keyset, *args, **kwargs):

            interpreter = retrieve_current_functorch_interpreter()

            return custom_function_call_vmap_helper(

                interpreter, func, op, *args, **kwargs

            )



        lib.impl(opname, wrapped_func, "FuncTorchBatched", with_keyset=True)



    if func is None:

        return register

    else:

        return register(func)





                                                                      

                                                                  

                                                             

def _check_pystubs_once(func, qualname, actual_module_name):

    checked = False



    def inner(*args, **kwargs):

        nonlocal checked

        if checked:

            return func(*args, **kwargs)



        op = torch._library.utils.lookup_op(qualname)

        if op._defined_in_python:

            checked = True

            return func(*args, **kwargs)



        maybe_pystub = torch._C._dispatch_pystub(

            op._schema.name, op._schema.overload_name

        )

        if maybe_pystub is None:

            if torch._library.utils.requires_set_python_module():

                namespace = op.namespace

                cpp_filename = op._handle.debug()

                raise RuntimeError(

                    f"Operator '{qualname}' was defined in C++ and has a Python "

                    f"fake impl. In this situation, we require there to also be a "

                    f'companion C++ `m.set_python_module("{actual_module_name}")` '

                    f"call, but we could not find one. Please add that to "

                    f"to the top of the C++ TORCH_LIBRARY({namespace}, ...) block the "

                    f"operator was registered in ({cpp_filename})"

                )

        else:

            pystub_module = maybe_pystub[0]

            if actual_module_name != pystub_module:

                cpp_filename = op._handle.debug()

                raise RuntimeError(

                    f"Operator '{qualname}' specified that its python fake impl "

                    f"is in the Python module '{pystub_module}' but it was actually found "

                    f"in '{actual_module_name}'. Please either move the fake impl "

                    f"or correct the m.set_python_module call ({cpp_filename})"

                )

        checked = True

        return func(*args, **kwargs)



    return inner





                                           

                                                                               

                                                                              

                                         

 

                                                                              

                            

def get_ctx() -> "torch._library.fake_impl.FakeImplCtx":

    

    return torch._library.fake_impl.global_ctx_getter()





def get_kernel(

    op: _op_identifier, dispatch_key: Union[str, torch.DispatchKey]

) -> torch._C._SafeKernelFunction:

    

    if not isinstance(op, (str, torch._ops.OpOverload)):

        raise ValueError(f"get_kernel({op}): got unexpected type for op: {type(op)}")



    if isinstance(op, torch._ops.OpOverload):

        op = op._name



    if isinstance(dispatch_key, str):

        try:

            dispatch_key = torch._C.DispatchKey.__members__[dispatch_key]

        except KeyError:

            raise ValueError(f"Invalid dispatch key: {dispatch_key}") from None



    return torch._C._dispatch_get_computed_kernel_for_dispatch_key(op, dispatch_key)





_OPCHECK_DEFAULT_UTILS = (

    "test_schema",

    "test_autograd_registration",

    "test_faketensor",

    "test_aot_dispatch_dynamic",

)





def opcheck(

    op: Union[torch._ops.OpOverload, torch._ops.OpOverloadPacket, CustomOpDef],

    args: tuple[Any, ...],

    kwargs: Optional[dict[str, Any]] = None,

    *,

    test_utils: Union[str, Sequence[str]] = _OPCHECK_DEFAULT_UTILS,

    raise_exception: bool = True,

    atol=None,

    rtol=None,

) -> dict[str, str]:

    

    import torch.testing._internal.optests as optests



    return optests.opcheck(

        op,

        args,

        kwargs,

        test_utils=test_utils,

        raise_exception=raise_exception,

        rtol=rtol,

        atol=atol,

    )

