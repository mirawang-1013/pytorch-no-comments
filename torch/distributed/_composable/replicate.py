                          

import weakref

from collections.abc import Iterable

from typing import Any, NoReturn, Optional



import torch

import torch.nn as nn

from torch.distributed._composable_state import _State

from torch.nn.parallel import DistributedDataParallel



from .contract import _get_registry, contract





_ROOT_MODULE_PREFIX = ""





class _ReplicateState(_State):

    _ddp_weakref: weakref.ref



    def __init__(self) -> None:

        super().__init__()

        self.module: nn.Module = nn.ParameterList()

        self.has_initialized: bool = False

        self._param_list: nn.ParameterList = nn.ParameterList()

                                                                          

                                         

        self._orig_module = self.module

        self._param_names: list[str] = []

        self._no_sync: bool = False

        self._init_args: Optional[tuple[Any, ...]] = None

        self._init_kwargs: dict[str, Any] = {}

        self._comm_hook_args: list[Any] = []



    def _collect_params(

        self,

        module: nn.Module,

        ignored_modules: set[nn.Module],

        ignored_params: set[nn.Parameter],

        prefix: str = _ROOT_MODULE_PREFIX,

    ) -> None:

                                              

        if _is_fully_sharded(module):

            return



                                                                            

        if module in ignored_modules:

            return



        recurse_prefix = (

            f"{prefix}." if prefix != _ROOT_MODULE_PREFIX else _ROOT_MODULE_PREFIX

        )



        for n, p in module.named_parameters(recurse=False):

            if p not in ignored_params:

                self._param_list.append(p)

                self._param_names.append(f"{recurse_prefix}{n}")



        for name, child_module in module.named_children():

            self._collect_params(

                child_module,

                ignored_modules,

                ignored_params,

                prefix=f"{recurse_prefix}{name}",

            )



    def lazy_init(self) -> None:

        @torch._disable_dynamo(recursive=True)

        def _lazy_init():

            assert self._init_args is not None

            self.init(*self._init_args, **self._init_kwargs)

            self.register_comm_hook()

            self._init_args = ()

            self._init_kwargs = {}



        _lazy_init()



    def init(

        self,

        module: nn.Module,

        ignored_modules: set[nn.Module],

        **kwargs,

    ) -> None:

        if self.has_initialized:

            return



        self.has_initialized = True

        self.module = module

        ignored_params = {p for m in ignored_modules for p in m.parameters()}

        for submodule in module.modules():

            if _is_fully_sharded(submodule):

                ignored_params.update(submodule.parameters())

        from torch.distributed.tensor.parallel.ddp import _localize_dtensor



        _localize_dtensor(module, ignored_params=ignored_params)

        self._collect_params(module, ignored_modules, ignored_params)



        if "device_id" in kwargs:

                                                                      

                                                                               

                                                                              

                                                                              

            if kwargs["device_id"] is not None:

                device_id = kwargs["device_id"]

                                                         

                if isinstance(device_id, torch.device) and device_id.type == "cpu":

                                                         

                    kwargs["device_ids"] = None

                else:

                                                                 

                    kwargs["device_ids"] = [device_id]

            else:

                kwargs["device_ids"] = None

            kwargs.pop("device_id")



        self._ddp = DistributedDataParallel(self._param_list, **kwargs)

                                                                         

        replicate.state(self.module)._ddp_weakref = weakref.ref(self._ddp)



    def register_comm_hook(self) -> None:

        for comm_args, comm_kwargs in self._comm_hook_args:

            self._ddp.register_comm_hook(*comm_args, **comm_kwargs)

        self._comm_hook_args.clear()



    def record_init_args(self, *args, **kwargs) -> None:

        self._init_args = args

        self._init_kwargs = kwargs



    def forward_pre_hook(

        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]

    ) -> Any:

        if self._init_args or self._init_kwargs:

            self.lazy_init()

        self._ddp.require_backward_grad_sync = not self._no_sync

        return self._ddp._pre_forward(*args, **kwargs)



    def forward_post_hook(

        self,

        module: nn.Module,

        input: tuple[torch.Tensor],

        output: torch.Tensor,

    ) -> torch.Tensor:

        return self._ddp._post_forward(output)





def unimplemented_deepcopy(*args: Any, **kwargs: Any) -> NoReturn:

    raise AssertionError(

        "DDP does not support deepcopy. Please use state dict for serialization."

    )





                                             

class DDP:

    def __new__(cls, *args, **kwargs):

        

                                                                             

                                               

        orig_cls = cls.__mro__[2]

        return orig_cls.__new__(orig_cls, *args, **kwargs)



    def set_requires_gradient_sync(self, requires_gradient_sync: bool) -> None:

        

        replicate.state(self)._no_sync = not requires_gradient_sync                          



    def register_comm_hook(self, *args, **kwargs) -> None:

        replicate.state(self)._comm_hook_args.append((args, kwargs))                          





@contract(state_cls=_ReplicateState)

def replicate(

    module: nn.Module,

    ignored_modules: Optional[Iterable[torch.nn.Module]] = None,

    **kwargs,

) -> nn.Module:

    

    torch._C._log_api_usage_once("torch.distributed.replicate")



                                                                           

                                            

    if "device_id" in kwargs:

        if not isinstance(kwargs["device_id"], (int, torch.device)):

            raise RuntimeError(

                "Expected device_id to be int or torch.device, "

                f"but got {type(kwargs['device_id'])}"

            )



    if _is_fully_sharded(module):

        raise RuntimeError(

            "Cannot apply `replicate()` on a Module already managed by `fully_shard`"

        )



    if ignored_modules is None:

        ignored_modules = {}

    else:

        ignored_modules = set(ignored_modules)



    state = replicate.state(module)

    module.register_forward_pre_hook(state.forward_pre_hook, with_kwargs=True)

    device_mesh = kwargs.get("device_mesh", None)

    if device_mesh is not None:

        from torch.distributed.device_mesh import _mesh_resources



        root_mesh = _mesh_resources.get_root_mesh(device_mesh)

                                                        

                                                                   

        if root_mesh != device_mesh:

                                                                       

                                                                            

                                                            

             

                                                                              

                                                                    

            from torch.distributed.tensor.parallel.ddp import (

                _localize_dtensor,

                _reconstruct_dtensor,

            )



            module.register_forward_pre_hook(_reconstruct_dtensor)

            module.register_forward_hook(_localize_dtensor)



    module.register_forward_hook(state.forward_post_hook)                          



    state.record_init_args(module, ignored_modules, **kwargs)



                                                                            

    cls = module.__class__

    dct = {"__deepcopy__": unimplemented_deepcopy}

    new_cls = type(f"DDP{cls.__name__}", (DDP, cls), dct)

    module.__class__ = new_cls

    return module





def _is_fully_sharded(module: nn.Module) -> bool:

    

    registry = _get_registry(module)

    if registry is None:

        return False

    return "fully_shard" in registry

