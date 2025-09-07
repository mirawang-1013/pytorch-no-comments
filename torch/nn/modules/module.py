                          



import functools

import inspect

import itertools

import warnings

import weakref

from collections import namedtuple, OrderedDict

from collections.abc import Iterator, Mapping

from typing import Any, Callable, Optional, overload, TypeVar, Union

from typing_extensions import Self



import torch

from torch import device, dtype, Tensor

from torch._prims_common import DeviceLikeType

from torch.nn.parameter import Buffer, Parameter

from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from torch.utils.hooks import BackwardHook, RemovableHandle





__all__ = [

    "register_module_forward_pre_hook",

    "register_module_forward_hook",

    "register_module_full_backward_pre_hook",

    "register_module_backward_hook",

    "register_module_full_backward_hook",

    "register_module_buffer_registration_hook",

    "register_module_module_registration_hook",

    "register_module_parameter_registration_hook",

    "Module",

]



_grad_t = Union[tuple[Tensor, ...], Tensor]

                                                                                                      

                                                                                                         

                                                            

T = TypeVar("T", bound="Module")





class _IncompatibleKeys(

    namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"]),

):

    __slots__ = ()



    def __repr__(self) -> str:

        if not self.missing_keys and not self.unexpected_keys:

            return "<All keys matched successfully>"

        return super().__repr__()



    __str__ = __repr__





def _addindent(s_, numSpaces):

    s = s_.split("\n")

                                             

    if len(s) == 1:

        return s_

    first = s.pop(0)

    s = [(numSpaces * " ") + line for line in s]

    s = "\n".join(s)

    s = first + "\n" + s

    return s





r"""This tracks hooks common to all modules that are executed immediately before
.registering the buffer/module/parameter"""

_global_buffer_registration_hooks: dict[int, Callable] = OrderedDict()

_global_module_registration_hooks: dict[int, Callable] = OrderedDict()

_global_parameter_registration_hooks: dict[int, Callable] = OrderedDict()





class _WrappedHook:

    def __init__(self, hook: Callable, module: Optional["Module"] = None) -> None:

        self.hook: Callable = hook

        functools.update_wrapper(self, hook)



        self.with_module: bool = False



        if module is not None:

            self.module: weakref.ReferenceType[Module] = weakref.ref(module)

            self.with_module = True



    def __call__(self, *args: Any, **kwargs: Any) -> Any:

        if self.with_module:

            module = self.module()

            if module is None:

                raise RuntimeError("You are trying to call the hook of a dead Module!")

            return self.hook(module, *args, **kwargs)

        return self.hook(*args, **kwargs)



    def __getstate__(self) -> dict:

        result = {"hook": self.hook, "with_module": self.with_module}

        if self.with_module:

            result["module"] = self.module()



        return result



    def __setstate__(self, state: dict):

        self.hook = state["hook"]

        self.with_module = state["with_module"]



        if self.with_module:

            if state["module"] is None:

                raise RuntimeError(

                    "You are trying to revive the hook of a dead Module!"

                )

            self.module = weakref.ref(state["module"])





r"""This tracks hooks common to all modules that are executed before/after
calling forward and backward. This is global state used for debugging/profiling
purposes"""

_global_backward_pre_hooks: dict[int, Callable] = OrderedDict()

_global_backward_hooks: dict[int, Callable] = OrderedDict()

_global_is_full_backward_hook: Optional[bool] = None

_global_forward_pre_hooks: dict[int, Callable] = OrderedDict()

_global_forward_hooks: dict[int, Callable] = OrderedDict()

_global_forward_hooks_always_called: dict[int, bool] = OrderedDict()

_global_forward_hooks_with_kwargs: dict[int, bool] = OrderedDict()





def _has_any_global_hook():

    return (

        _global_backward_pre_hooks

        or _global_backward_hooks

        or _global_forward_pre_hooks

        or _global_forward_hooks

        or _global_forward_hooks_always_called

        or _global_forward_hooks_with_kwargs

    )





_EXTRA_STATE_KEY_SUFFIX = "_extra_state"





def register_module_buffer_registration_hook(

    hook: Callable[..., None],

) -> RemovableHandle:

    

    handle = RemovableHandle(_global_buffer_registration_hooks)

    _global_buffer_registration_hooks[handle.id] = hook

    return handle





def register_module_module_registration_hook(

    hook: Callable[..., None],

) -> RemovableHandle:

    

    handle = RemovableHandle(_global_module_registration_hooks)

    _global_module_registration_hooks[handle.id] = hook

    return handle





def register_module_parameter_registration_hook(

    hook: Callable[..., None],

) -> RemovableHandle:

    

    handle = RemovableHandle(_global_parameter_registration_hooks)

    _global_parameter_registration_hooks[handle.id] = hook

    return handle





def register_module_forward_pre_hook(hook: Callable[..., None]) -> RemovableHandle:

    

    handle = RemovableHandle(_global_forward_pre_hooks)

    _global_forward_pre_hooks[handle.id] = hook

    return handle





def register_module_forward_hook(

    hook: Callable[..., None],

    *,

    with_kwargs: bool = False,

    always_call: bool = False,

) -> RemovableHandle:

    

    handle = RemovableHandle(

        _global_forward_hooks, extra_dict=_global_forward_hooks_always_called

    )

    _global_forward_hooks[handle.id] = hook

    if with_kwargs:

        _global_forward_hooks_with_kwargs[handle.id] = True

    if always_call:

        _global_forward_hooks_always_called[handle.id] = True

    return handle





def register_module_backward_hook(

    hook: Callable[["Module", _grad_t, _grad_t], Union[None, _grad_t]],

) -> RemovableHandle:

    

    global _global_is_full_backward_hook

    if _global_is_full_backward_hook is True:

        raise RuntimeError(

            "Cannot use both regular backward hooks and full backward hooks as a "

            "global Module hook. Please use only one of them."

        )



    _global_is_full_backward_hook = False



    handle = RemovableHandle(_global_backward_hooks)

    _global_backward_hooks[handle.id] = hook

    return handle





def register_module_full_backward_pre_hook(

    hook: Callable[["Module", _grad_t], Union[None, _grad_t]],

) -> RemovableHandle:

    

    handle = RemovableHandle(_global_backward_pre_hooks)

    _global_backward_pre_hooks[handle.id] = hook

    return handle





def register_module_full_backward_hook(

    hook: Callable[["Module", _grad_t, _grad_t], Union[None, _grad_t]],

) -> RemovableHandle:

    

    global _global_is_full_backward_hook

    if _global_is_full_backward_hook is False:

        raise RuntimeError(

            "Cannot use both regular backward hooks and full backward hooks as a "

            "global Module hook. Please use only one of them."

        )



    _global_is_full_backward_hook = True



    handle = RemovableHandle(_global_backward_hooks)

    _global_backward_hooks[handle.id] = hook

    return handle





                                                                         

                                                       

                                            

def _forward_unimplemented(self, *input: Any) -> None:

    

    raise NotImplementedError(

        f'Module [{type(self).__name__}] is missing the required "forward" function'

    )





class Module:

    



    dump_patches: bool = False



    _version: int = 1

    r"""This allows better BC support for :meth:`load_state_dict`. In
    :meth:`state_dict`, the version number will be saved as in the attribute
    `_metadata` of the returned state dict, and thus pickled. `_metadata` is a
    dictionary with keys that follow the naming convention of state dict. See
    ``_load_from_state_dict`` on how to use this information in loading.

    If new parameters/buffers are added/removed from a module, this number shall
    be bumped, and the module's `_load_from_state_dict` method can compare the
    version number and do appropriate changes if the state dict is from before
    the change."""



    training: bool

    _parameters: dict[str, Optional[Parameter]]

    _buffers: dict[str, Optional[Tensor]]

    _non_persistent_buffers_set: set[str]

    _backward_pre_hooks: dict[int, Callable]

    _backward_hooks: dict[int, Callable]

    _is_full_backward_hook: Optional[bool]

    _forward_hooks: dict[int, Callable]

                                                                          

                                                                             

                                                   

    _forward_hooks_with_kwargs: dict[int, bool]

                                                                               

    _forward_hooks_always_called: dict[int, bool]

    _forward_pre_hooks: dict[int, Callable]

                                                                          

                                                                             

                                                   

    _forward_pre_hooks_with_kwargs: dict[int, bool]

    _state_dict_hooks: dict[int, Callable]

    _load_state_dict_pre_hooks: dict[int, Callable]

    _state_dict_pre_hooks: dict[int, Callable]

    _load_state_dict_post_hooks: dict[int, Callable]

    _modules: dict[str, Optional["Module"]]

    call_super_init: bool = False

    _compiled_call_impl: Optional[Callable] = None



    def __init__(self, *args, **kwargs) -> None:

        

        torch._C._log_api_usage_once("python.nn_module")



                                                                                       

        if self.call_super_init is False and bool(kwargs):

            raise TypeError(

                f"{type(self).__name__}.__init__() got an unexpected keyword argument '{next(iter(kwargs))}'"

                ""

            )



        if self.call_super_init is False and bool(args):

            raise TypeError(

                f"{type(self).__name__}.__init__() takes 1 positional argument but {len(args) + 1} were"

                " given"

            )



        """
        Calls super().__setattr__('a', a) instead of the typical self.a = a
        to avoid Module.__setattr__ overhead. Module's __setattr__ has special
        handling for parameters, submodules, and buffers but simply calls into
        super().__setattr__ for all other attributes.
        """

        super().__setattr__("training", True)

        super().__setattr__("_parameters", {})

        super().__setattr__("_buffers", {})

        super().__setattr__("_non_persistent_buffers_set", set())

        super().__setattr__("_backward_pre_hooks", OrderedDict())

        super().__setattr__("_backward_hooks", OrderedDict())

        super().__setattr__("_is_full_backward_hook", None)

        super().__setattr__("_forward_hooks", OrderedDict())

        super().__setattr__("_forward_hooks_with_kwargs", OrderedDict())

        super().__setattr__("_forward_hooks_always_called", OrderedDict())

        super().__setattr__("_forward_pre_hooks", OrderedDict())

        super().__setattr__("_forward_pre_hooks_with_kwargs", OrderedDict())

        super().__setattr__("_state_dict_hooks", OrderedDict())

        super().__setattr__("_state_dict_pre_hooks", OrderedDict())

        super().__setattr__("_load_state_dict_pre_hooks", OrderedDict())

        super().__setattr__("_load_state_dict_post_hooks", OrderedDict())

        super().__setattr__("_modules", {})



        if self.call_super_init:

            super().__init__(*args, **kwargs)



    forward: Callable[..., Any] = _forward_unimplemented



    def register_buffer(

        self, name: str, tensor: Optional[Tensor], persistent: bool = True

    ) -> None:

        

        if persistent is False and isinstance(self, torch.jit.ScriptModule):

            raise RuntimeError("ScriptModule does not support non-persistent buffers")



        if "_buffers" not in self.__dict__:

            raise AttributeError("cannot assign buffer before Module.__init__() call")

        elif not isinstance(name, str):

            raise TypeError(

                f"buffer name should be a string. Got {torch.typename(name)}"

            )

        elif "." in name:

            raise KeyError('buffer name can\'t contain "."')

        elif name == "":

            raise KeyError('buffer name can\'t be empty string ""')

        elif hasattr(self, name) and name not in self._buffers:

            raise KeyError(f"attribute '{name}' already exists")

        elif tensor is not None and not (

            isinstance(tensor, torch.Tensor) or hasattr(tensor, "__torch_function__")

        ):

            raise TypeError(

                f"cannot assign '{torch.typename(tensor)}' object to buffer '{name}' "

                "(torch Tensor or None required)"

            )

        else:

            for hook in _global_buffer_registration_hooks.values():

                output = hook(self, name, tensor)

                if output is not None:

                    tensor = output

            self._buffers[name] = tensor

            if persistent:

                self._non_persistent_buffers_set.discard(name)

            else:

                self._non_persistent_buffers_set.add(name)



    def register_parameter(self, name: str, param: Optional[Parameter]) -> None:

        

        if "_parameters" not in self.__dict__:

            raise AttributeError(

                "cannot assign parameter before Module.__init__() call"

            )



        elif not isinstance(name, str):

            raise TypeError(

                f"parameter name should be a string. Got {torch.typename(name)}"

            )

        elif "." in name:

            raise KeyError('parameter name can\'t contain "."')

        elif name == "":

            raise KeyError('parameter name can\'t be empty string ""')

        elif hasattr(self, name) and name not in self._parameters:

            raise KeyError(f"attribute '{name}' already exists")



        if param is None:

            self._parameters[name] = None

        elif not isinstance(param, Parameter):

            raise TypeError(

                f"cannot assign '{torch.typename(param)}' object to parameter '{name}' "

                "(torch.nn.Parameter or None required)"

            )

        elif param.grad_fn:

            raise ValueError(

                f"Cannot assign non-leaf Tensor to parameter '{name}'. Model "

                f"parameters must be created explicitly. To express '{name}' "

                "as a function of another Tensor, compute the value in "

                "the forward() method."

            )

        else:

            for hook in _global_parameter_registration_hooks.values():

                output = hook(self, name, param)

                if output is not None:

                    param = output

            self._parameters[name] = param



    def add_module(self, name: str, module: Optional["Module"]) -> None:

        

        if not isinstance(module, Module) and module is not None:

            raise TypeError(f"{torch.typename(module)} is not a Module subclass")

        elif not isinstance(name, str):

            raise TypeError(

                f"module name should be a string. Got {torch.typename(name)}"

            )

        elif hasattr(self, name) and name not in self._modules:

            raise KeyError(f"attribute '{name}' already exists")

        elif "." in name:

            raise KeyError(f'module name can\'t contain ".", got: {name}')

        elif name == "":

            raise KeyError('module name can\'t be empty string ""')

        for hook in _global_module_registration_hooks.values():

            output = hook(self, name, module)

            if output is not None:

                module = output

        self._modules[name] = module



    def register_module(self, name: str, module: Optional["Module"]) -> None:

        

        self.add_module(name, module)



    def get_submodule(self, target: str) -> "Module":

        

        if target == "":

            return self



        atoms: list[str] = target.split(".")

        mod: torch.nn.Module = self



        for item in atoms:

            if not hasattr(mod, item):

                raise AttributeError(

                    mod._get_name() + " has no attribute `" + item + "`"

                )



            mod = getattr(mod, item)



            if not isinstance(mod, torch.nn.Module):

                raise AttributeError("`" + item + "` is not an nn.Module")



        return mod



    def set_submodule(

        self, target: str, module: "Module", strict: bool = False

    ) -> None:

        

        if target == "":

            raise ValueError("Cannot set the submodule without a target name!")



        atoms: list[str] = target.split(".")

        if not isinstance(module, torch.nn.Module):

            raise ValueError(

                "`" + "module" + f"` is not an nn.Module, found {type(module)}"

            )

        if len(atoms) == 1:

            parent: torch.nn.Module = self

        else:

            parent_key = ".".join(atoms[:-1])

            parent = self.get_submodule(parent_key)



        if strict and not hasattr(parent, atoms[-1]):

            raise AttributeError(

                parent._get_name() + " has no attribute `" + atoms[-1] + "`"

            )

        if hasattr(parent, atoms[-1]):

            mod = getattr(parent, atoms[-1])

            if not isinstance(mod, torch.nn.Module):

                raise AttributeError("`" + atoms[-1] + "` is not an nn.Module")

        setattr(parent, atoms[-1], module)



    def get_parameter(self, target: str) -> "Parameter":

        

        module_path, _, param_name = target.rpartition(".")



        mod: torch.nn.Module = self.get_submodule(module_path)



        if not hasattr(mod, param_name):

            raise AttributeError(

                mod._get_name() + " has no attribute `" + param_name + "`"

            )



        param: torch.nn.Parameter = getattr(mod, param_name)



        if not isinstance(param, torch.nn.Parameter):

            raise AttributeError("`" + param_name + "` is not an nn.Parameter")



        return param



    def get_buffer(self, target: str) -> "Tensor":

        

        module_path, _, buffer_name = target.rpartition(".")



        mod: torch.nn.Module = self.get_submodule(module_path)



        if not hasattr(mod, buffer_name):

            raise AttributeError(

                mod._get_name() + " has no attribute `" + buffer_name + "`"

            )



        buffer: torch.Tensor = getattr(mod, buffer_name)



        if buffer_name not in mod._buffers:

            raise AttributeError("`" + buffer_name + "` is not a buffer")



        return buffer



    def get_extra_state(self) -> Any:

        

        raise RuntimeError(

            "Reached a code path in Module.get_extra_state() that should never be called. "

            "Please file an issue at https://github.com/pytorch/pytorch/issues/new?template=bug-report.yml "

            "to report this bug."

        )



    def set_extra_state(self, state: Any) -> None:

        

        raise RuntimeError(

            "Reached a code path in Module.set_extra_state() that should never be called. "

            "Please file an issue at https://github.com/pytorch/pytorch/issues/new?template=bug-report.yml "

            "to report this bug."

        )



    def _apply(self, fn, recurse=True):

        if recurse:

            for module in self.children():

                module._apply(fn)



        def compute_should_use_set_data(tensor, tensor_applied) -> bool:

            if torch._has_compatible_shallow_copy_type(tensor, tensor_applied):

                                                                                      

                                                                                        

                                                                                       

                                                                                       

                                                                           

                                                                                

                                                                                  

                                                                     

                return not torch.__future__.get_overwrite_module_params_on_conversion()

            else:

                return False



        should_use_swap_tensors = (

            torch.__future__.get_swap_module_params_on_conversion()

        )



        for key, param in self._parameters.items():

            if param is None:

                continue

                                                                              

                                                                          

                                     

            with torch.no_grad():

                param_applied = fn(param)

            p_should_use_set_data = compute_should_use_set_data(param, param_applied)



            from torch._subclasses.fake_tensor import FakeTensor



                                                                                       

            p_should_use_swap_tensors = (

                should_use_swap_tensors

                or is_traceable_wrapper_subclass(param_applied)

                or isinstance(param, FakeTensor)

            )



            param_grad = param.grad

            if p_should_use_swap_tensors:

                try:

                    if param_grad is not None:

                                                                                                               

                                                                                

                        param.grad = None

                    param_applied = torch.nn.Parameter(

                        param_applied, requires_grad=param.requires_grad

                    )

                    torch.utils.swap_tensors(param, param_applied)

                except Exception as e:

                    if param_grad is not None:

                        param.grad = param_grad

                    raise RuntimeError(

                        f"_apply(): Couldn't swap {self._get_name()}.{key}"

                    ) from e

                out_param = param

            elif p_should_use_set_data:

                param.data = param_applied

                out_param = param

            else:

                assert isinstance(param, Parameter)

                assert param.is_leaf

                out_param = Parameter(param_applied, param.requires_grad)

                self._parameters[key] = out_param



            if param_grad is not None:

                with torch.no_grad():

                    grad_applied = fn(param_grad)

                g_should_use_set_data = compute_should_use_set_data(

                    param_grad, grad_applied

                )

                if p_should_use_swap_tensors:

                    grad_applied.requires_grad_(param_grad.requires_grad)

                    try:

                        torch.utils.swap_tensors(param_grad, grad_applied)

                    except Exception as e:

                        raise RuntimeError(

                            f"_apply(): Couldn't swap {self._get_name()}.{key}.grad"

                        ) from e

                    out_param.grad = param_grad

                elif g_should_use_set_data:

                    assert out_param.grad is not None

                    out_param.grad.data = grad_applied

                else:

                    assert param_grad.is_leaf

                    out_param.grad = grad_applied.requires_grad_(

                        param_grad.requires_grad

                    )



        for key, buf in self._buffers.items():

            if buf is not None:

                self._buffers[key] = fn(buf)



        return self



    def apply(self, fn: Callable[["Module"], None]) -> Self:

        

        for module in self.children():

            module.apply(fn)

        fn(self)

        return self



    def cuda(self, device: Optional[Union[int, device]] = None) -> Self:

        

        return self._apply(lambda t: t.cuda(device))



    def ipu(self, device: Optional[Union[int, device]] = None) -> Self:

        

        return self._apply(lambda t: t.ipu(device))



    def xpu(self, device: Optional[Union[int, device]] = None) -> Self:

        

        return self._apply(lambda t: t.xpu(device))



    def mtia(self, device: Optional[Union[int, device]] = None) -> Self:

        

        return self._apply(lambda t: t.mtia(device))



    def cpu(self) -> Self:

        

        return self._apply(lambda t: t.cpu())



    def type(self, dst_type: Union[dtype, str]) -> Self:

        

        return self._apply(lambda t: t.type(dst_type))



    def float(self) -> Self:

        

        return self._apply(lambda t: t.float() if t.is_floating_point() else t)



    def double(self) -> Self:

        

        return self._apply(lambda t: t.double() if t.is_floating_point() else t)



    def half(self) -> Self:

        

        return self._apply(lambda t: t.half() if t.is_floating_point() else t)



    def bfloat16(self) -> Self:

        

        return self._apply(lambda t: t.bfloat16() if t.is_floating_point() else t)



    def to_empty(

        self, *, device: Optional[DeviceLikeType], recurse: bool = True

    ) -> Self:

        

        return self._apply(

            lambda t: torch.empty_like(t, device=device), recurse=recurse

        )



    @overload

    def to(

        self,

        device: Optional[DeviceLikeType] = ...,

        dtype: Optional[dtype] = ...,

        non_blocking: bool = ...,

    ) -> Self: ...



    @overload

    def to(self, dtype: dtype, non_blocking: bool = ...) -> Self: ...



    @overload

    def to(self, tensor: Tensor, non_blocking: bool = ...) -> Self: ...



    def to(self, *args, **kwargs):

        

        device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(

            *args, **kwargs

        )



        if dtype is not None:

            if not (dtype.is_floating_point or dtype.is_complex):

                raise TypeError(

                    "nn.Module.to only accepts floating point or complex "

                    f"dtypes, but got desired dtype={dtype}"

                )

            if dtype.is_complex:

                warnings.warn(

                    "Complex modules are a new feature under active development whose design may change, "

                    "and some modules might not work as expected when using complex tensors as parameters or buffers. "

                    "Please file an issue at https://github.com/pytorch/pytorch/issues/new?template=bug-report.yml "

                    "if a complex module does not work as expected."

                )



        def convert(t):

            try:

                if convert_to_format is not None and t.dim() in (4, 5):

                    return t.to(

                        device,

                        dtype if t.is_floating_point() or t.is_complex() else None,

                        non_blocking,

                        memory_format=convert_to_format,

                    )

                return t.to(

                    device,

                    dtype if t.is_floating_point() or t.is_complex() else None,

                    non_blocking,

                )

            except NotImplementedError as e:

                if str(e) == "Cannot copy out of meta tensor; no data!":

                    raise NotImplementedError(

                        f"{e} Please use torch.nn.Module.to_empty() instead of torch.nn.Module.to() "

                        f"when moving module from meta to a different device."

                    ) from None

                else:

                    raise



        return self._apply(convert)



    def register_full_backward_pre_hook(

        self,

        hook: Callable[["Module", _grad_t], Union[None, _grad_t]],

        prepend: bool = False,

    ) -> RemovableHandle:

        

        handle = RemovableHandle(self._backward_pre_hooks)

        self._backward_pre_hooks[handle.id] = hook

        if prepend:

            self._backward_pre_hooks.move_to_end(handle.id, last=False)                              

        return handle



    def register_backward_hook(

        self, hook: Callable[["Module", _grad_t, _grad_t], Union[None, _grad_t]]

    ) -> RemovableHandle:

        

        if self._is_full_backward_hook is True:

            raise RuntimeError(

                "Cannot use both regular backward hooks and full backward hooks on a "

                "single Module. Please use only one of them."

            )



        self._is_full_backward_hook = False



        handle = RemovableHandle(self._backward_hooks)

        self._backward_hooks[handle.id] = hook

        return handle



    def register_full_backward_hook(

        self,

        hook: Callable[["Module", _grad_t, _grad_t], Union[None, _grad_t]],

        prepend: bool = False,

    ) -> RemovableHandle:

        

        if self._is_full_backward_hook is False:

            raise RuntimeError(

                "Cannot use both regular backward hooks and full backward hooks on a "

                "single Module. Please use only one of them."

            )



        self._is_full_backward_hook = True



        handle = RemovableHandle(self._backward_hooks)

        self._backward_hooks[handle.id] = hook

        if prepend:

            self._backward_hooks.move_to_end(handle.id, last=False)                              

        return handle



    def _get_backward_hooks(self):

        

        full_backward_hooks: list[Callable] = []

        if _global_is_full_backward_hook is True:

            full_backward_hooks += _global_backward_hooks.values()

        if self._is_full_backward_hook is True:

            full_backward_hooks += self._backward_hooks.values()



        non_full_backward_hooks: list[Callable] = []

        if _global_is_full_backward_hook is False:

            non_full_backward_hooks += _global_backward_hooks.values()

        if self._is_full_backward_hook is False:

            non_full_backward_hooks += self._backward_hooks.values()



        return full_backward_hooks, non_full_backward_hooks



    def _get_backward_pre_hooks(self):

        backward_pre_hooks: list[Callable] = []

        backward_pre_hooks += _global_backward_pre_hooks.values()

        backward_pre_hooks += self._backward_pre_hooks.values()



        return backward_pre_hooks



    def _maybe_warn_non_full_backward_hook(self, inputs, result, grad_fn) -> None:

        if not isinstance(result, torch.Tensor):

            if not (

                isinstance(result, tuple)

                and all(isinstance(r, torch.Tensor) for r in result)

            ):

                warnings.warn(

                    "Using non-full backward hooks on a Module that does not return a "

                    "single Tensor or a tuple of Tensors is deprecated and will be removed "

                    "in future versions. This hook will be missing some of the grad_output. "

                    "Please use register_full_backward_hook to get the documented behavior.",

                    FutureWarning,

                    stacklevel=2,

                )

                return

        else:

            result = (result,)



        if not isinstance(inputs, torch.Tensor):

            if not (

                isinstance(inputs, tuple)

                and all(isinstance(i, torch.Tensor) for i in inputs)

            ):

                warnings.warn(

                    "Using non-full backward hooks on a Module that does not take as input a "

                    "single Tensor or a tuple of Tensors is deprecated and will be removed "

                    "in future versions. This hook will be missing some of the grad_input. "

                    "Please use register_full_backward_hook to get the documented behavior.",

                    FutureWarning,

                    stacklevel=2,

                )

                return

        else:

            inputs = (inputs,)



                                                                               

        out_grad_fn = {r.grad_fn for r in result if r.grad_fn is not None}

        if len(out_grad_fn) == 0 or (

            len(out_grad_fn) == 1 and grad_fn not in out_grad_fn

        ):

            warnings.warn(

                "Using a non-full backward hook when outputs are nested in python data structure "

                "is deprecated and will be removed in future versions. This hook will be missing "

                "some grad_output.",

                FutureWarning,

                stacklevel=2,

            )

        elif len(out_grad_fn) > 1:

            warnings.warn(

                "Using a non-full backward hook when outputs are generated by different autograd Nodes "

                "is deprecated and will be removed in future versions. This hook will be missing "

                "some grad_output. Please use register_full_backward_hook to get the documented behavior.",

                FutureWarning,

                stacklevel=2,

            )

        else:

                                                                                        

            inputs_grad_fn = {i.grad_fn for i in inputs if i.grad_fn is not None}



            next_functions = {n[0] for n in grad_fn.next_functions}



            if inputs_grad_fn != next_functions:

                warnings.warn(

                    "Using a non-full backward hook when the forward contains multiple autograd Nodes "

                    "is deprecated and will be removed in future versions. This hook will be missing "

                    "some grad_input. Please use register_full_backward_hook to get the documented "

                    "behavior.",

                    FutureWarning,

                    stacklevel=2,

                )



    def register_forward_pre_hook(

        self,

        hook: Union[

            Callable[[T, tuple[Any, ...]], Optional[Any]],

            Callable[

                [T, tuple[Any, ...], dict[str, Any]],

                Optional[tuple[Any, dict[str, Any]]],

            ],

        ],

        *,

        prepend: bool = False,

        with_kwargs: bool = False,

    ) -> RemovableHandle:

        

        handle = RemovableHandle(

            self._forward_pre_hooks, extra_dict=self._forward_pre_hooks_with_kwargs

        )

        self._forward_pre_hooks[handle.id] = hook

        if with_kwargs:

            self._forward_pre_hooks_with_kwargs[handle.id] = True



        if prepend:

            self._forward_pre_hooks.move_to_end(handle.id, last=False)                              

        return handle



    def register_forward_hook(

        self,

        hook: Union[

            Callable[[T, tuple[Any, ...], Any], Optional[Any]],

            Callable[[T, tuple[Any, ...], dict[str, Any], Any], Optional[Any]],

        ],

        *,

        prepend: bool = False,

        with_kwargs: bool = False,

        always_call: bool = False,

    ) -> RemovableHandle:

        

        handle = RemovableHandle(

            self._forward_hooks,

            extra_dict=[

                self._forward_hooks_with_kwargs,

                self._forward_hooks_always_called,

            ],

        )

        self._forward_hooks[handle.id] = hook

        if with_kwargs:

            self._forward_hooks_with_kwargs[handle.id] = True

        if always_call:

            self._forward_hooks_always_called[handle.id] = True

        if prepend:

            self._forward_hooks.move_to_end(handle.id, last=False)                              

        return handle



    def _slow_forward(self, *input, **kwargs):

        tracing_state = torch._C._get_tracing_state()

        if not tracing_state or isinstance(self.forward, torch._C.ScriptMethod):

            return self.forward(*input, **kwargs)

        recording_scopes = torch.jit._trace._trace_module_map is not None

        if recording_scopes:

                                                                        

                                                                                            

            name = (

                torch.jit._trace._trace_module_map[self]                       

                if self in torch.jit._trace._trace_module_map                          

                else None

            )              

            if name:

                tracing_state.push_scope(name)

            else:

                recording_scopes = False

        try:

            result = self.forward(*input, **kwargs)

        finally:

            if recording_scopes:

                tracing_state.pop_scope()

        return result



    def _wrapped_call_impl(self, *args, **kwargs):

        if self._compiled_call_impl is not None:

            return self._compiled_call_impl(*args, **kwargs)                      

        else:

            return self._call_impl(*args, **kwargs)



                                                                 

              

    def _call_impl(self, *args, **kwargs):

        forward_call = (self._slow_forward if torch._C._get_tracing_state() else self.forward)

                                                                              

                                               

        if not (self._backward_hooks or self._backward_pre_hooks or self._forward_hooks or self._forward_pre_hooks

                or _global_backward_pre_hooks or _global_backward_hooks

                or _global_forward_hooks or _global_forward_pre_hooks):

            return forward_call(*args, **kwargs)



        result = None

        called_always_called_hooks = set()



        def inner():

            nonlocal result, args, kwargs



            full_backward_hooks, non_full_backward_hooks = [], []

            backward_pre_hooks = []

            if self._backward_pre_hooks or _global_backward_pre_hooks:

                backward_pre_hooks = self._get_backward_pre_hooks()



            if self._backward_hooks or _global_backward_hooks:

                full_backward_hooks, non_full_backward_hooks = self._get_backward_hooks()



            if _global_forward_pre_hooks or self._forward_pre_hooks:

                for hook_id, hook in (

                    *_global_forward_pre_hooks.items(),

                    *self._forward_pre_hooks.items(),

                ):

                    if hook_id in self._forward_pre_hooks_with_kwargs:

                        args_kwargs_result = hook(self, args, kwargs)                      

                        if args_kwargs_result is not None:

                            if isinstance(args_kwargs_result, tuple) and len(args_kwargs_result) == 2:

                                args, kwargs = args_kwargs_result

                            else:

                                raise RuntimeError(

                                    "forward pre-hook must return None or a tuple "

                                    f"of (new_args, new_kwargs), but got {args_kwargs_result}."

                                )

                    else:

                        args_result = hook(self, args)

                        if args_result is not None:

                            if not isinstance(args_result, tuple):

                                args_result = (args_result,)

                            args = args_result



            bw_hook = None

            if full_backward_hooks or backward_pre_hooks:

                bw_hook = BackwardHook(self, full_backward_hooks, backward_pre_hooks)

                args = bw_hook.setup_input_hook(args)



            result = forward_call(*args, **kwargs)

            if _global_forward_hooks or self._forward_hooks:

                for hook_id, hook in (

                    *_global_forward_hooks.items(),

                    *self._forward_hooks.items(),

                ):

                                                         

                    if hook_id in self._forward_hooks_always_called or hook_id in _global_forward_hooks_always_called:

                        called_always_called_hooks.add(hook_id)



                    if hook_id in self._forward_hooks_with_kwargs or hook_id in _global_forward_hooks_with_kwargs:

                        hook_result = hook(self, args, kwargs, result)

                    else:

                        hook_result = hook(self, args, result)



                    if hook_result is not None:

                        result = hook_result



            if bw_hook:

                if not isinstance(result, (torch.Tensor, tuple)):

                    warnings.warn("For backward hooks to be called,"

                                  " module output should be a Tensor or a tuple of Tensors"

                                  f" but received {type(result)}")

                result = bw_hook.setup_output_hook(result)



                                                

            if non_full_backward_hooks:

                var = result

                while not isinstance(var, torch.Tensor):

                    if isinstance(var, dict):

                        var = next(v for v in var.values() if isinstance(v, torch.Tensor))

                    else:

                        var = var[0]

                grad_fn = var.grad_fn

                if grad_fn is not None:

                    for hook in non_full_backward_hooks:

                        grad_fn.register_hook(_WrappedHook(hook, self))

                    self._maybe_warn_non_full_backward_hook(args, result, grad_fn)



            return result



                                                                              

                                                                              

                                                                            

                                                                              

                                                                           

                                                                       

                    

        if torch.compiler.is_compiling():

            return inner()



        try:

            return inner()

        except Exception:

                                                                       

                                                                                

                                                                                

            for hook_id, hook in _global_forward_hooks.items():

                if hook_id in _global_forward_hooks_always_called and hook_id not in called_always_called_hooks:                                    

                    try:

                        hook_result = hook(self, args, result)                                    

                        if hook_result is not None:

                            result = hook_result

                    except Exception as e:

                        warnings.warn("global module forward hook with ``always_call=True`` raised an exception "

                                      f"that was silenced as another error was raised in forward: {str(e)}")

                        continue



            for hook_id, hook in self._forward_hooks.items():

                if hook_id in self._forward_hooks_always_called and hook_id not in called_always_called_hooks:                                    

                    try:

                        if hook_id in self._forward_hooks_with_kwargs:

                            hook_result = hook(self, args, kwargs, result)                                    

                        else:

                            hook_result = hook(self, args, result)                                    

                        if hook_result is not None:

                            result = hook_result

                    except Exception as e:

                        warnings.warn("module forward hook with ``always_call=True`` raised an exception "

                                      f"that was silenced as another error was raised in forward: {str(e)}")

                        continue

                                                 

            raise

             



    __call__: Callable[..., Any] = _wrapped_call_impl



    def __getstate__(self):

        state = self.__dict__.copy()

        state.pop("_compiled_call_impl", None)

        return state



    def __setstate__(self, state):

        self.__dict__.update(state)



                                                                              

        if "_forward_pre_hooks" not in self.__dict__:

            self._forward_pre_hooks = OrderedDict()

        if "_forward_pre_hooks_with_kwargs" not in self.__dict__:

            self._forward_pre_hooks_with_kwargs = OrderedDict()

        if "_forward_hooks_with_kwargs" not in self.__dict__:

            self._forward_hooks_with_kwargs = OrderedDict()

        if "_forward_hooks_always_called" not in self.__dict__:

            self._forward_hooks_always_called = OrderedDict()

        if "_state_dict_hooks" not in self.__dict__:

            self._state_dict_hooks = OrderedDict()

        if "_state_dict_pre_hooks" not in self.__dict__:

            self._state_dict_pre_hooks = OrderedDict()

        if "_load_state_dict_pre_hooks" not in self.__dict__:

            self._load_state_dict_pre_hooks = OrderedDict()

        if "_load_state_dict_post_hooks" not in self.__dict__:

            self._load_state_dict_post_hooks = OrderedDict()

        if "_non_persistent_buffers_set" not in self.__dict__:

            self._non_persistent_buffers_set = set()

        if "_is_full_backward_hook" not in self.__dict__:

            self._is_full_backward_hook = None

        if "_backward_pre_hooks" not in self.__dict__:

            self._backward_pre_hooks = OrderedDict()



                                                                                           

                                                                                       

                                                    

    def __getattr__(self, name: str) -> Union[Tensor, "Module"]:

        if "_parameters" in self.__dict__:

            _parameters = self.__dict__["_parameters"]

            if name in _parameters:

                return _parameters[name]

        if "_buffers" in self.__dict__:

            _buffers = self.__dict__["_buffers"]

            if name in _buffers:

                return _buffers[name]

        if "_modules" in self.__dict__:

            modules = self.__dict__["_modules"]

            if name in modules:

                return modules[name]

        raise AttributeError(

            f"'{type(self).__name__}' object has no attribute '{name}'"

        )



    def __setattr__(self, name: str, value: Union[Tensor, "Module"]) -> None:

        def remove_from(*dicts_or_sets) -> None:

            for d in dicts_or_sets:

                if name in d:

                    if isinstance(d, dict):

                        del d[name]

                    else:

                        d.discard(name)



        params = self.__dict__.get("_parameters")

        if isinstance(value, Parameter):

            if params is None:

                raise AttributeError(

                    "cannot assign parameters before Module.__init__() call"

                )

            remove_from(

                self.__dict__,

                self._buffers,

                self._modules,

                self._non_persistent_buffers_set,

            )

            self.register_parameter(name, value)

        elif params is not None and name in params:

            if value is not None:

                raise TypeError(

                    f"cannot assign '{torch.typename(value)}' as parameter '{name}' "

                    "(torch.nn.Parameter or None expected)"

                )

            self.register_parameter(name, value)

        else:

            modules = self.__dict__.get("_modules")

            if isinstance(value, Module):

                if modules is None:

                    raise AttributeError(

                        "cannot assign module before Module.__init__() call"

                    )

                remove_from(

                    self.__dict__,

                    self._parameters,

                    self._buffers,

                    self._non_persistent_buffers_set,

                )

                for hook in _global_module_registration_hooks.values():

                    output = hook(self, name, value)

                    if output is not None:

                        value = output

                modules[name] = value

            elif modules is not None and name in modules:

                if value is not None:

                    raise TypeError(

                        f"cannot assign '{torch.typename(value)}' as child module '{name}' "

                        "(torch.nn.Module or None expected)"

                    )

                for hook in _global_module_registration_hooks.values():

                    output = hook(self, name, value)

                    if output is not None:

                        value = output

                modules[name] = value

            else:

                buffers = self.__dict__.get("_buffers")

                if isinstance(value, Buffer) or buffers is not None and name in buffers:

                    if value is not None and not (

                        isinstance(value, torch.Tensor)

                        or hasattr(value, "__torch_function__")

                    ):

                        raise TypeError(

                            f"cannot assign '{torch.typename(value)}' as buffer '{name}' "

                            "(torch.nn.Buffer, torch.Tensor or None expected)"

                        )

                    if isinstance(value, Buffer):

                        persistent = value.persistent

                    else:

                        persistent = name not in self._non_persistent_buffers_set

                                  

                                                            

                                                                   



                                                                                          

                                                                                 

                                                                                  

                                       

                    if (

                        getattr(self.register_buffer, "__func__", None)

                        is torch.nn.Module.register_buffer

                    ):

                        self.register_buffer(name, value, persistent)

                    else:

                        sign = inspect.signature(self.register_buffer)

                        if "persistent" in sign.parameters:

                            self.register_buffer(name, value, persistent)

                        else:

                            if not persistent:

                                raise RuntimeError(

                                    "Registering a non-persistent buffer "

                                    "on a Module subclass that implements "

                                    "register_buffer() without the persistent "

                                    "argument is not allowed."

                                )

                                                                                         

                                                                                          

                            self.register_buffer(name, value)

                                      

                else:

                    super().__setattr__(name, value)



    def __delattr__(self, name) -> None:

        if name in self._parameters:

            del self._parameters[name]

        elif name in self._buffers:

            del self._buffers[name]

            self._non_persistent_buffers_set.discard(name)

        elif name in self._modules:

            del self._modules[name]

        else:

            super().__delattr__(name)



    def _register_state_dict_hook(self, hook):

        

        if getattr(hook, "_from_public_api", False):

            raise RuntimeError(

                "Cannot register the same function as the state dict post hook that was "

                "previously registered via register_state_dict_post_hook"

            )

        handle = RemovableHandle(self._state_dict_hooks)

        self._state_dict_hooks[handle.id] = hook

        return handle



    def register_state_dict_post_hook(self, hook):

        

                                                                   

                                                                                 

                                                                          

                                                                                      

                                                                                    

                                                                                       

                                                                          

                                                                                     

                                                                                   

                                                                                 

                                                                               

        hook._from_public_api = True

        handle = RemovableHandle(self._state_dict_hooks)

        self._state_dict_hooks[handle.id] = hook

        return handle



    def register_state_dict_pre_hook(self, hook):

        

        handle = RemovableHandle(self._state_dict_pre_hooks)

        self._state_dict_pre_hooks[handle.id] = hook

        return handle



    def _save_to_state_dict(self, destination, prefix, keep_vars) -> None:

        

        for name, param in self._parameters.items():

            if param is not None:

                destination[prefix + name] = param if keep_vars else param.detach()

        for name, buf in self._buffers.items():

            if buf is not None and name not in self._non_persistent_buffers_set:

                destination[prefix + name] = buf if keep_vars else buf.detach()

        extra_state_key = prefix + _EXTRA_STATE_KEY_SUFFIX

        if (

            getattr(self.__class__, "get_extra_state", Module.get_extra_state)

            is not Module.get_extra_state

        ):

            destination[extra_state_key] = self.get_extra_state()



                                                                                                                 

                                                                                                

    T_destination = TypeVar("T_destination", bound=dict[str, Any])



    @overload

    def state_dict(

        self,

        *,

        destination: T_destination,

        prefix: str = ...,

        keep_vars: bool = ...,

    ) -> T_destination: ...



    @overload

    def state_dict(

        self,

        *,

        prefix: str = ...,

        keep_vars: bool = ...,

    ) -> dict[str, Any]: ...



                                                                                              

                                                     

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):

        

                                                                   

        if len(args) > 0:

                                                      

            warnings.warn(

                "Positional args are being deprecated, use kwargs instead. Refer to "

                "https://pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.state_dict"

                " for details.",

                FutureWarning,

                stacklevel=2,

            )

            if destination is None:

                destination = args[0]

            if len(args) > 1 and prefix == "":

                prefix = args[1]

            if len(args) > 2 and keep_vars is False:

                keep_vars = args[2]



        if destination is None:

            destination = OrderedDict()

            destination._metadata = OrderedDict()



        local_metadata = dict(version=self._version)

        if hasattr(destination, "_metadata"):

            destination._metadata[prefix[:-1]] = local_metadata



        for hook in self._state_dict_pre_hooks.values():

            hook(self, prefix, keep_vars)

        self._save_to_state_dict(destination, prefix, keep_vars)

        for name, module in self._modules.items():

            if module is not None:

                module.state_dict(

                    destination=destination,

                    prefix=prefix + name + ".",

                    keep_vars=keep_vars,

                )

        for hook in self._state_dict_hooks.values():

            hook_result = hook(self, destination, prefix, local_metadata)

            if not getattr(hook, "_from_public_api", False):

                if hook_result is not None:

                    destination = hook_result

            else:

                if hook_result is not None:

                    raise RuntimeError("state_dict post-hook must return None")

        return destination



    def _register_load_state_dict_pre_hook(self, hook, with_module=False):

        

        handle = RemovableHandle(self._load_state_dict_pre_hooks)

        self._load_state_dict_pre_hooks[handle.id] = _WrappedHook(

            hook, self if with_module else None

        )

        return handle



    def register_load_state_dict_pre_hook(self, hook):

        

        return self._register_load_state_dict_pre_hook(hook, with_module=True)



    def register_load_state_dict_post_hook(self, hook):

        

        handle = RemovableHandle(self._load_state_dict_post_hooks)

        self._load_state_dict_post_hooks[handle.id] = hook

        return handle



    def _load_from_state_dict(

        self,

        state_dict,

        prefix,

        local_metadata,

        strict,

        missing_keys,

        unexpected_keys,

        error_msgs,

    ) -> None:

        

        for hook in self._load_state_dict_pre_hooks.values():

            hook(

                state_dict,

                prefix,

                local_metadata,

                strict,

                missing_keys,

                unexpected_keys,

                error_msgs,

            )



        persistent_buffers = {

            k: v

            for k, v in self._buffers.items()

            if k not in self._non_persistent_buffers_set

        }

        local_name_params = itertools.chain(

            self._parameters.items(), persistent_buffers.items()

        )

        local_state = {k: v for k, v in local_name_params if v is not None}

        assign_to_params_buffers = local_metadata.get("assign_to_params_buffers", False)

        use_swap_tensors = torch.__future__.get_swap_module_params_on_conversion()



        for name, param in local_state.items():

            key = prefix + name

            if key in state_dict:

                input_param = state_dict[key]

                if not torch.overrides.is_tensor_like(input_param):

                    error_msgs.append(

                        f'While copying the parameter named "{key}", '

                        "expected torch.Tensor or Tensor-like object from checkpoint but "

                        f"received {type(input_param)}"

                    )

                    continue



                                                                             

                                                                                  

                                                                                  

                is_param_lazy = torch.nn.parameter.is_lazy(param)

                                                                                         

                if (

                    not is_param_lazy

                    and len(param.shape) == 0

                    and len(input_param.shape) == 1

                ):

                    input_param = input_param[0]



                if not is_param_lazy and input_param.shape != param.shape:

                                                                    

                    error_msgs.append(

                        f"size mismatch for {key}: copying a param with shape {input_param.shape} from checkpoint, "

                        f"the shape in current model is {param.shape}."

                    )

                    continue



                if (

                    param.is_meta

                    and not input_param.is_meta

                    and not assign_to_params_buffers

                ):

                    warnings.warn(

                        f"for {key}: copying from a non-meta parameter in the checkpoint to a meta "

                        "parameter in the current model, which is a no-op. (Did you mean to "

                        "pass `assign=True` to assign items in the state dictionary to their "

                        "corresponding key in the module instead of copying them in place?)"

                    )



                try:

                    with torch.no_grad():

                        if use_swap_tensors:

                            new_input_param = param.module_load(

                                input_param, assign=assign_to_params_buffers

                            )

                            if id(new_input_param) == id(input_param) or id(

                                new_input_param

                            ) == id(param):

                                raise RuntimeError(

                                    "module_load returned one of self or other, please .detach() "

                                    "the result if returning one of the inputs in module_load"

                                )

                            if isinstance(param, torch.nn.Parameter):

                                if not isinstance(new_input_param, torch.nn.Parameter):

                                    new_input_param = torch.nn.Parameter(

                                        new_input_param,

                                        requires_grad=param.requires_grad,

                                    )

                                else:

                                    new_input_param.requires_grad_(param.requires_grad)

                            torch.utils.swap_tensors(param, new_input_param)

                            del new_input_param

                        elif assign_to_params_buffers:

                                                                 

                            if isinstance(param, torch.nn.Parameter):

                                if not isinstance(input_param, torch.nn.Parameter):

                                    input_param = torch.nn.Parameter(

                                        input_param, requires_grad=param.requires_grad

                                    )

                                else:

                                    input_param.requires_grad_(param.requires_grad)

                            setattr(self, name, input_param)

                        else:

                            param.copy_(input_param)

                except Exception as ex:

                    action = "swapping" if use_swap_tensors else "copying"

                    error_msgs.append(

                        f'While {action} the parameter named "{key}", '

                        f"whose dimensions in the model are {param.size()} and "

                        f"whose dimensions in the checkpoint are {input_param.size()}, "

                        f"an exception occurred : {ex.args}."

                    )

            elif strict:

                missing_keys.append(key)



        extra_state_key = prefix + _EXTRA_STATE_KEY_SUFFIX

        if (

            getattr(self.__class__, "set_extra_state", Module.set_extra_state)

            is not Module.set_extra_state

        ):

            if extra_state_key in state_dict:

                self.set_extra_state(state_dict[extra_state_key])

            elif strict:

                missing_keys.append(extra_state_key)

        elif strict and (extra_state_key in state_dict):

            unexpected_keys.append(extra_state_key)



        if strict:

            for key in state_dict.keys():

                if key.startswith(prefix) and key != extra_state_key:

                    input_name = key[len(prefix) :].split(".", 1)

                                                          

                    if len(input_name) > 1:

                        if input_name[0] not in self._modules:

                            unexpected_keys.append(key)

                    elif input_name[0] not in local_state:

                        unexpected_keys.append(key)



    def load_state_dict(

        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False

    ):

        

        if not isinstance(state_dict, Mapping):

            raise TypeError(

                f"Expected state_dict to be dict-like, got {type(state_dict)}."

            )



        missing_keys: list[str] = []

        unexpected_keys: list[str] = []

        error_msgs: list[str] = []



                                                                

        metadata = getattr(state_dict, "_metadata", None)

        state_dict = OrderedDict(state_dict)

        if metadata is not None:

                                                                    

            state_dict._metadata = metadata                              



        def load(module, local_state_dict, prefix="") -> None:

            local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})

            if assign:

                local_metadata["assign_to_params_buffers"] = assign

            module._load_from_state_dict(

                local_state_dict,

                prefix,

                local_metadata,

                True,

                missing_keys,

                unexpected_keys,

                error_msgs,

            )

            for name, child in module._modules.items():

                if child is not None:

                    child_prefix = prefix + name + "."

                    child_state_dict = {

                        k: v

                        for k, v in local_state_dict.items()

                        if k.startswith(child_prefix)

                    }

                    load(child, child_state_dict, child_prefix)              



                                                                             

            incompatible_keys = _IncompatibleKeys(missing_keys, unexpected_keys)

            for hook in module._load_state_dict_post_hooks.values():

                out = hook(module, incompatible_keys)

                assert out is None, (

                    "Hooks registered with ``register_load_state_dict_post_hook`` are not"

                    "expected to return new values, if incompatible_keys need to be modified,"

                    "it should be done inplace."

                )



        load(self, state_dict)

        del load



        if strict:

            if len(unexpected_keys) > 0:

                error_msgs.insert(

                    0,

                    "Unexpected key(s) in state_dict: {}. ".format(

                        ", ".join(f'"{k}"' for k in unexpected_keys)

                    ),

                )

            if len(missing_keys) > 0:

                error_msgs.insert(

                    0,

                    "Missing key(s) in state_dict: {}. ".format(

                        ", ".join(f'"{k}"' for k in missing_keys)

                    ),

                )



        if len(error_msgs) > 0:

            raise RuntimeError(

                "Error(s) in loading state_dict for {}:\n\t{}".format(

                    self.__class__.__name__, "\n\t".join(error_msgs)

                )

            )

        return _IncompatibleKeys(missing_keys, unexpected_keys)



    def _named_members(

        self, get_members_fn, prefix="", recurse=True, remove_duplicate: bool = True

    ):

        

        memo = set()

        modules = (

            self.named_modules(prefix=prefix, remove_duplicate=remove_duplicate)

            if recurse

            else [(prefix, self)]

        )

        for module_prefix, module in modules:

            members = get_members_fn(module)

            for k, v in members:

                if v is None or v in memo:

                    continue

                if remove_duplicate:

                    memo.add(v)

                name = module_prefix + ("." if module_prefix else "") + k

                yield name, v



    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:

        

        for _name, param in self.named_parameters(recurse=recurse):

            yield param



    def named_parameters(

        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True

    ) -> Iterator[tuple[str, Parameter]]:

        

        gen = self._named_members(

            lambda module: module._parameters.items(),

            prefix=prefix,

            recurse=recurse,

            remove_duplicate=remove_duplicate,

        )

        yield from gen



    def buffers(self, recurse: bool = True) -> Iterator[Tensor]:

        

        for _, buf in self.named_buffers(recurse=recurse):

            yield buf



    def named_buffers(

        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True

    ) -> Iterator[tuple[str, Tensor]]:

        

        gen = self._named_members(

            lambda module: module._buffers.items(),

            prefix=prefix,

            recurse=recurse,

            remove_duplicate=remove_duplicate,

        )

        yield from gen



    def children(self) -> Iterator["Module"]:

        

        for _name, module in self.named_children():

            yield module



    def named_children(self) -> Iterator[tuple[str, "Module"]]:

        

        memo = set()

        for name, module in self._modules.items():

            if module is not None and module not in memo:

                memo.add(module)

                yield name, module



    def modules(self) -> Iterator["Module"]:

        

        for _, module in self.named_modules():

            yield module



    def named_modules(

        self,

        memo: Optional[set["Module"]] = None,

        prefix: str = "",

        remove_duplicate: bool = True,

    ):

        

        if memo is None:

            memo = set()

        if self not in memo:

            if remove_duplicate:

                memo.add(self)

            yield prefix, self

            for name, module in self._modules.items():

                if module is None:

                    continue

                submodule_prefix = prefix + ("." if prefix else "") + name

                yield from module.named_modules(

                    memo, submodule_prefix, remove_duplicate

                )



    def train(self, mode: bool = True) -> Self:

        

        if not isinstance(mode, bool):

            raise ValueError("training mode is expected to be boolean")

        self.training = mode

        for module in self.children():

            module.train(mode)

        return self



    def eval(self) -> Self:

        

        return self.train(False)



    def requires_grad_(self, requires_grad: bool = True) -> Self:

        

        for p in self.parameters():

            p.requires_grad_(requires_grad)

        return self



    def zero_grad(self, set_to_none: bool = True) -> None:

        

        if getattr(self, "_is_replica", False):

            warnings.warn(

                "Calling .zero_grad() from a module created with nn.DataParallel() has no effect. "

                "The parameters are copied (in a differentiable manner) from the original module. "

                "This means they are not leaf nodes in autograd and so don't accumulate gradients. "

                "If you need gradients in your forward method, consider using autograd.grad instead."

            )



        for p in self.parameters():

            if p.grad is not None:

                if set_to_none:

                    p.grad = None

                else:

                    if p.grad.grad_fn is not None:

                        p.grad.detach_()

                    else:

                        p.grad.requires_grad_(False)

                    p.grad.zero_()



    def share_memory(self) -> Self:

        

        return self._apply(lambda t: t.share_memory_())



    def _get_name(self):

        return self.__class__.__name__



    def extra_repr(self) -> str:

        

        return ""



    def __repr__(self) -> str:

                                                                        

        extra_lines = []

        extra_repr = self.extra_repr()

                                                   

        if extra_repr:

            extra_lines = extra_repr.split("\n")

        child_lines = []

        for key, module in self._modules.items():

            mod_str = repr(module)

            mod_str = _addindent(mod_str, 2)

            child_lines.append("(" + key + "): " + mod_str)

        lines = extra_lines + child_lines



        main_str = self._get_name() + "("

        if lines:

                                                                        

            if len(extra_lines) == 1 and not child_lines:

                main_str += extra_lines[0]

            else:

                main_str += "\n  " + "\n  ".join(lines) + "\n"



        main_str += ")"

        return main_str



    def __dir__(self):

        module_attrs = dir(self.__class__)

        attrs = list(self.__dict__.keys())

        parameters = list(self._parameters.keys())

        modules = list(self._modules.keys())

        buffers = list(self._buffers.keys())

        keys = module_attrs + attrs + parameters + modules + buffers



                                                                  

        keys = [key for key in keys if not key[0].isdigit()]



        return sorted(keys)



    def _replicate_for_data_parallel(self):

        replica = self.__new__(type(self))

        replica.__dict__ = self.__dict__.copy()



                                                                                         

                 

        replica._parameters = {}

        replica._buffers = replica._buffers.copy()

        replica._modules = replica._modules.copy()

        replica._is_replica = True                            



        return replica



    def compile(self, *args, **kwargs):

        

        self._compiled_call_impl = torch.compile(self._call_impl, *args, **kwargs)

