                  

                          

import collections

import io

import sys

import types

from collections.abc import Iterator, Mapping

from typing import Any, Callable, Optional, TypeVar, Union

from typing_extensions import Self



import torch

import torch.distributed.rpc as rpc

from torch import device, dtype, nn, Tensor

from torch.distributed import _remote_device

from torch.distributed.nn.jit import instantiator

from torch.distributed.rpc.internal import _internal_rpc_pickler

from torch.nn import Module

from torch.nn.parameter import Parameter

from torch.utils.hooks import RemovableHandle





__all__ = ["RemoteModule"]



_grad_t = Union[tuple[Tensor, ...], Tensor]

                                                                                                      

                                                                                                         

                                                            

T = TypeVar("T", bound="Module")



_NON_SCRIPTABLE_REMOTE_MODULE_MODULE = (

    instantiator.instantiate_non_scriptable_remote_module_template()

)



_REMOTE_MODULE_PICKLED_ATTRIBUTES = (

    "on",

    "device",

    "is_device_map_set",

    "is_scriptable",

    "generated_methods",

    "module_rref",

)



_SerializedRemoteModule = collections.namedtuple(                      

    "_SerializedRemoteModule",

    _REMOTE_MODULE_PICKLED_ATTRIBUTES,

)



                                                                                                 

                                                                                       

                                                   

                                    

_REMOTE_MODULE_ATTRIBUTES_IGNORE_FOR_PICKLING = (

    "training",

    "_parameters",

    "_buffers",

    "_non_persistent_buffers_set",

    "_backward_hooks",

    "_backward_pre_hooks",

    "_is_full_backward_hook",

    "_forward_hooks",

    "_forward_hooks_with_kwargs",

    "_forward_hooks_always_called",

    "_forward_pre_hooks",

    "_forward_pre_hooks_with_kwargs",

    "_state_dict_hooks",

    "_state_dict_pre_hooks",

    "_load_state_dict_pre_hooks",

    "_load_state_dict_post_hooks",

    "_state_dict_pre_hooks",

    "_modules",

                                                                                     

    "forward_async",

    "forward",

)





              

def _instantiate_template(module_interface_cls, enable_moving_cpu_tensors_to_cuda):

    instantiator.instantiate_scriptable_remote_module_template(

        module_interface_cls, enable_moving_cpu_tensors_to_cuda

    )





def _create_module(module_cls, args, kwargs, device):

    module = module_cls(*args, **kwargs)

    if not isinstance(module, nn.Module):

        raise ValueError(

            "Expect `module_cls(*args, **kwargs)` returns an instance of <class nn.Module>, "

            f"but it returns an instance of {type(module)}."

        )

    module.to(device)

    return module





def _create_module_with_interface(

    module_cls, args, kwargs, device, module_interface_cls

):

    module = _create_module(module_cls, args, kwargs, device)

    if module_interface_cls is not None:

        module = torch.jit.script(module)

    return rpc.RRef(module, module_interface_cls)





def _param_rrefs(module_rref, recurse) -> list[rpc.RRef[Parameter]]:

    ret: list[rpc.RRef[Parameter]] = [

        rpc.RRef(param) for param in module_rref.local_value().parameters(recurse)

    ]

    return ret





def _raise_not_supported(name: str) -> None:

    raise ValueError(f"Method ``{name}`` not supported for RemoteModule")





class _RemoteModule(nn.Module):

    def __new__(cls, *args, **kwargs):

                                           

        torch._C._log_api_usage_once("torch.distributed.nn.api.remote_module")

        return super().__new__(cls)



    def __init__(

        self,

        remote_device: str,

        module_cls: type[nn.Module],

        args: Optional[tuple] = None,

        kwargs: Optional[dict[str, Any]] = None,

        _module_interface_cls: Any = None,

    ):

        

        super().__init__()



        enable_moving_cpu_tensors_to_cuda = self._prepare_init(remote_device)



                                        

        args = args if args is not None else ()

        kwargs = kwargs if kwargs is not None else {}



        if _module_interface_cls is not None:

                                                                                                   

            self.is_scriptable = True



                                                  

            fut = rpc.rpc_async(

                self.on,

                _instantiate_template,

                (_module_interface_cls, enable_moving_cpu_tensors_to_cuda),

            )



            self._init_template(

                _module_interface_cls, enable_moving_cpu_tensors_to_cuda

            )



                                                  

            fut = rpc.rpc_async(

                self.on,

                _instantiate_template,

                (_module_interface_cls, enable_moving_cpu_tensors_to_cuda),

            )



                                                   

            fut.wait()                                                         



                                                                                                        

                                                                                                           

                                                                                   

            self.module_rref = rpc.rpc_sync(

                self.on,

                _create_module_with_interface,

                (module_cls, args, kwargs, self.device, _module_interface_cls),

            )

        else:

            self.is_scriptable = False

            self.generated_methods = (

                _NON_SCRIPTABLE_REMOTE_MODULE_MODULE._generated_methods

            )

                                                   

            self.module_rref = rpc.remote(

                self.on,

                _create_module,

                (module_cls, args, kwargs, self.device),

            )



        self._install_generated_methods()

        self._check_attribute_picklability()



    def remote_parameters(self, recurse: bool = True) -> list[rpc.RRef[Parameter]]:

        

        return rpc.rpc_sync(self.on, _param_rrefs, args=(self.module_rref, recurse))



    def get_module_rref(self) -> rpc.RRef[nn.Module]:

        

        return self.module_rref



    @torch.jit.export

    def __getstate__(self):

        raise RuntimeError(

            "Cannot pickle RemoteModule in python pickler. RemoteModule can only be pickled when using RPC"

        )



    @torch.jit.export

    def __setstate__(self, state):

        raise RuntimeError(

            "Cannot unpickle RemoteModule in python pickler. RemoteModule can only be unpickled when using RPC"

        )



    def register_buffer(

        self, name: str, tensor: Optional[Tensor], persistent: bool = True

    ) -> None:

        _raise_not_supported(self.register_buffer.__name__)



    def register_parameter(self, name: str, param: Optional[Parameter]) -> None:

        _raise_not_supported(self.register_parameter.__name__)



    def add_module(self, name: str, module: Optional[Module]) -> None:

        _raise_not_supported(self.add_module.__name__)



    def apply(self, fn: Callable[[Module], None]) -> Self:                        

        _raise_not_supported(self.apply.__name__)



    def cuda(self, device: Optional[Union[int, device]] = None) -> Self:                        

        _raise_not_supported(self.cuda.__name__)



    def ipu(self, device: Optional[Union[int, device]] = None) -> Self:                        

        _raise_not_supported(self.ipu.__name__)



    def xpu(self, device: Optional[Union[int, device]] = None) -> Self:                        

        _raise_not_supported(self.xpu.__name__)



    def cpu(self) -> Self:                        

        _raise_not_supported(self.cpu.__name__)



    def type(self, dst_type: Union[dtype, str]) -> Self:                        

        _raise_not_supported(self.type.__name__)



    def float(self) -> Self:                        

        _raise_not_supported(self.float.__name__)



    def double(self) -> Self:                        

        _raise_not_supported(self.double.__name__)



    def half(self) -> Self:                        

        _raise_not_supported(self.half.__name__)



    def bfloat16(self) -> Self:                        

        _raise_not_supported(self.bfloat16.__name__)



    def to(self, *args, **kwargs) -> T:                                        

        _raise_not_supported(self.to.__name__)



    def register_backward_hook(                        

        self, hook: Callable[[Module, _grad_t, _grad_t], Union[None, _grad_t]]

    ) -> RemovableHandle:

        _raise_not_supported(self.register_backward_hook.__name__)



    def register_forward_pre_hook(                        

        self,

        hook: Union[

            Callable[[T, tuple[Any, ...]], Optional[Any]],

            Callable[

                [T, tuple[Any, ...], dict[str, Any]],

                Optional[tuple[Any, dict[str, Any]]],

            ],

        ],

        prepend: bool = False,

        with_kwargs: bool = False,

    ) -> RemovableHandle:

        _raise_not_supported(self.register_forward_pre_hook.__name__)



    def register_forward_hook(                                  

        self,

        hook: Union[

            Callable[[T, tuple[Any, ...], Any], Optional[Any]],

            Callable[[T, tuple[Any, ...], dict[str, Any], Any], Optional[Any]],

        ],

        prepend: bool = False,

        with_kwargs: bool = False,

    ) -> RemovableHandle:

        _raise_not_supported(self.register_forward_hook.__name__)



    def state_dict(self, *args, **kwargs):

        _raise_not_supported(self.state_dict.__name__)



    def load_state_dict(

        self,

        state_dict: Mapping[str, Any],

        strict: bool = True,

        assign: bool = False,

    ):

        _raise_not_supported(self.load_state_dict.__name__)



    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:

        raise ValueError(

            "Method ``parameters`` not supported for RemoteModule. Please use ``remote_parameters`` instead."

        )



    def named_parameters(                        

        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True

    ) -> Iterator[tuple[str, Parameter]]:

        _raise_not_supported(self.named_parameters.__name__)



    def buffers(self, recurse: bool = True) -> Iterator[Tensor]:                        

        _raise_not_supported(self.buffers.__name__)



    def named_buffers(                        

        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True

    ) -> Iterator[tuple[str, Tensor]]:

        _raise_not_supported(self.named_buffers.__name__)



    def children(self) -> Iterator[Module]:                        

        _raise_not_supported(self.children.__name__)



    def named_children(self) -> Iterator[tuple[str, Module]]:                        

        _raise_not_supported(self.named_children.__name__)



    def modules(self) -> Iterator[Module]:                        

        _raise_not_supported(self.modules.__name__)



    def named_modules(

        self,

        memo: Optional[set[Module]] = None,

        prefix: str = "",

        remove_duplicate: bool = True,

    ):

        _raise_not_supported(self.named_modules.__name__)



    def train(self, mode: bool = True) -> Self:

        return self.module_rref.rpc_sync().train()                                      



    def eval(self) -> Self:

        return self.module_rref.rpc_sync().eval()                                      



    def requires_grad_(self, requires_grad: bool = True) -> Self:                        

        _raise_not_supported(self.requires_grad_.__name__)



    def zero_grad(self, set_to_none: bool = True) -> None:

        _raise_not_supported(self.zero_grad.__name__)



    def share_memory(self) -> Self:                        

        _raise_not_supported(self.share_memory.__name__)



    def extra_repr(self) -> str:                        

        _raise_not_supported(self.extra_repr.__name__)



    def _prepare_init(self, remote_device_str: str) -> bool:

        

                       

        assert rpc._is_current_rpc_agent_set(), "RemoteModule only works in RPC."



        remote_device = _remote_device(remote_device_str)

        self.on = (

            remote_device.worker_name()

            if remote_device.worker_name() is not None

            else remote_device.rank()

        )

        self.device = str(remote_device.device())

        agent = rpc._get_current_rpc_agent()

                                                        

                                                                           

        self.is_device_map_set = bool(

            agent._get_device_map(agent.get_worker_info(self.on))                          

        )

                                                                                          

                                                                                          

                                                                                  

                                                                                   

        enable_moving_cpu_tensors_to_cuda = torch.device(self.device).type == "cuda"

        return enable_moving_cpu_tensors_to_cuda



    def _init_template(self, module_interface_cls, enable_moving_cpu_tensors_to_cuda):

        

        generated_module = instantiator.instantiate_scriptable_remote_module_template(

            module_interface_cls, enable_moving_cpu_tensors_to_cuda

        )

        self.generated_methods = generated_module._generated_methods



    def _check_attribute_picklability(self):

        

        for k in self.__dict__.keys():

            if (

                k not in _REMOTE_MODULE_PICKLED_ATTRIBUTES

                and k not in _REMOTE_MODULE_ATTRIBUTES_IGNORE_FOR_PICKLING

            ):

                raise AttributeError(

                    f"Attribute {k} must be either in ``_REMOTE_MODULE_PICKLED_ATTRIBUTES`` or "

                    "``_REMOTE_MODULE_ATTRIBUTES_IGNORE_FOR_PICKLING``."

                )



    def _install_generated_methods(self):

        for method in self.generated_methods:

            method_name = method.__name__

            method = torch.jit.export(method)

            setattr(self, method_name, types.MethodType(method, self))



    @staticmethod

    def init_from_module_rref(

        remote_device: str,

        module_rref: rpc.RRef[nn.Module],

        _module_interface_cls: Any = None,

    ):

        

                                                                              

                                                                           



        remote_module = object.__new__(RemoteModule)



        enable_moving_cpu_tensors_to_cuda = remote_module._prepare_init(remote_device)



        if _module_interface_cls is not None:

                                                                                                   

            remote_module.is_scriptable = True



            remote_module._init_template(

                _module_interface_cls, enable_moving_cpu_tensors_to_cuda

            )

        else:

            remote_module.is_scriptable = False

            remote_module.generated_methods = (

                _NON_SCRIPTABLE_REMOTE_MODULE_MODULE._generated_methods

            )

        remote_module.module_rref = module_rref



        remote_module._install_generated_methods()

        remote_module._check_attribute_picklability()



        return remote_module





class RemoteModule(_RemoteModule):

    



    def __init__(

        self,

        remote_device: str,

        module_cls: type[nn.Module],

        args: Optional[tuple] = None,

        kwargs: Optional[dict[str, Any]] = None,

    ):

        super().__init__(remote_device, module_cls, args, kwargs)





def _remote_module_receiver(

    *remote_module_pickled_attrs,

):

    

    serialized_remote_module = _SerializedRemoteModule._make(

        remote_module_pickled_attrs

    )

    m = object.__new__(RemoteModule)

    m.__dict__.update(serialized_remote_module._asdict())



                                                                                        

    m.module_rref = rpc.PyRRef._deserialize(m.module_rref)



                                               

    for method in m.generated_methods:

        method_name = method.__name__

        method = torch.jit.export(method)

        setattr(m, method_name, types.MethodType(method, m))



    return m





def _remote_module_reducer(remote_module):

    

    pickled_attrs = {}

    for k, v in remote_module.__dict__.items():

                                                                                        

        if k == "module_rref":

            pickled_attrs[k] = v._serialize()

        elif k in _REMOTE_MODULE_PICKLED_ATTRIBUTES:

            pickled_attrs[k] = v

                                                                                                 

        elif k not in _REMOTE_MODULE_ATTRIBUTES_IGNORE_FOR_PICKLING:

            print(

                f"The new attribute ``{k}`` of RemoteModule is ignored during RPC pickling. "

                "To pickle this attribute, please add it to ``_REMOTE_MODULE_PICKLED_ATTRIBUTES``. "

                "Otherwise, please explicitly add it to ``_REMOTE_MODULE_ATTRIBUTES_IGNORE_FOR_PICKLING``.",

                file=sys.stderr,

            )



    return (

        _remote_module_receiver,

        tuple(pickled_attrs.values()),

    )





def _recursive_script_module_receiver(

    recursive_script_module_serialized,

):

    

    f = io.BytesIO(recursive_script_module_serialized)

    m = torch.jit.load(f)

    return m





def _recursive_script_module_reducer(recursive_script_module):

    

    if hasattr(recursive_script_module._c, "module_rref"):

        raise RuntimeError(

            "Passing a script RemoteModule over RPC is not supported. Please create a RemoteModule in the sender, "

            "send the `module_rref` to the receiver, and create a new instance on the receiver end by passing this `module_rref`."

        )



    f = io.BytesIO()

    torch.jit.save(recursive_script_module, f)

    return (_recursive_script_module_receiver, (f.getvalue(),))





_internal_rpc_pickler._register_reducer(RemoteModule, _remote_module_reducer)

_internal_rpc_pickler._register_reducer(

    torch.jit.RecursiveScriptModule, _recursive_script_module_reducer

)

