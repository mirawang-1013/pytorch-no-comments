                          

from __future__ import annotations



import logging

from typing import Callable, Optional, TYPE_CHECKING, Union



import torch

import torch.distributed as dist

import torch.nn as nn

from torch.distributed._composable_state import _get_module_state, _insert_module_state

from torch.distributed.device_mesh import _get_device_handle

from torch.distributed.fsdp._fully_shard._fsdp_api import (

    MixedPrecisionPolicy,

    OffloadPolicy,

)

from torch.distributed.fsdp._fully_shard._fsdp_common import (

    detect_compiled_autograd,

    HSDPMeshInfo,

)

from torch.distributed.fsdp._fully_shard._fsdp_init import (

    _get_device_from_mesh,

    _get_managed_states,

    _get_post_forward_mesh_info,

    _init_default_fully_shard_mesh,

    _move_states_to_device,

)

from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from torch.distributed.fsdp._fully_shard._fsdp_state import (

    _register_group_forward_hooks,

    FSDPState,

)

from torch.distributed.fsdp._fully_shard._fully_shard import (

    _unimplemented_deepcopy,

    FSDPModule,

)

from torch.distributed.tensor import DeviceMesh, init_device_mesh

from torch.distributed.utils import _get_root_modules



from .contract import _get_registry, contract





if TYPE_CHECKING:

    from torch.distributed.tensor import Shard





cls_to_replicate_cls: dict[type, type] = {}



_ROOT_MODULE_PREFIX = ""



logger = logging.getLogger("torch.distributed._composable.replicate_with_fsdp")





class _ReplicateStateContext:

    



    def __init__(self) -> None:

                                                              

        self.all_states: list[_ReplicateState] = []

                                                                             

                                                                               

                                                                    

        self.iter_forward_root: Optional[_ReplicateState] = None

                                                                

        self.post_backward_final_callback_queued: bool = False

                                                                        

        self.is_last_backward: bool = True

                                                                       

                                                               

        self.post_optim_event: Optional[torch.Event] = None





def _get_module_replicate_state(module: nn.Module) -> Optional[_ReplicateState]:

    

    state = _get_module_state(module)

    if isinstance(state, _ReplicateState):

        return state

    return None





class _ReplicateState(FSDPState):

    



    def __init__(self) -> None:

        super().__init__()

        self._state_ctx = _ReplicateStateContext()                            



                                                                       

    def init(

        self,

        modules: tuple[nn.Module, ...],

        device: torch.device,

        mp_policy: MixedPrecisionPolicy,

        auto_reshard_after_forward: bool,

    ) -> None:

        for module in modules:

            _insert_module_state(module, self)

        self._modules = modules

        self._device = device

        self._device_handle = _get_device_handle(device.type)

        self._mp_policy = mp_policy

        self._auto_reshard_after_forward = auto_reshard_after_forward

        if len(modules) == 1:

            self._pre_forward_hook_handle = modules[0].register_forward_pre_hook(

                self._pre_forward, prepend=True, with_kwargs=True

            )

            self._post_forward_hook_handle = modules[0].register_forward_hook(

                self._post_forward, prepend=False

            )

        else:

            hook_handle = _register_group_forward_hooks(

                modules,

                self._pre_forward,

                self._post_forward,

                self._modules_to_run_forward,

            )

            self._pre_forward_hook_handle = hook_handle

            self._post_forward_hook_handle = hook_handle



    def _lazy_init(self) -> None:

        

        if self._is_root is not None:

            return                              

        self._is_root = True

        if len(self._modules) > 1:

            raise RuntimeError(

                f"Replicate requires a single root module but got {self._modules}"

            )

        detect_compiled_autograd()

        root_module = self._modules[0]

        visited_states: set[_ReplicateState] = set()

        for module_name, module in root_module.named_modules():

            if (state := _get_module_replicate_state(module)) is None:

                continue

            if module is not root_module:

                if state not in visited_states and state._is_root is not None:

                    raise RuntimeError(

                        "Replicate state has already been lazily initialized for "

                        f"{module_name}\nReplicate requires running forward through "

                        "the root module first"

                    )

                state._is_root = False

            self._state_ctx.all_states.append(state)

            visited_states.add(state)

        if self._fsdp_param_group and self._auto_reshard_after_forward:

                                                                            

                                                                        

            self._fsdp_param_group.post_forward_mesh_info = None

        self._init_fqns()

        self._init_shared_state()

                                                                             

                        

        for state in self._state_ctx.all_states:                            

            if state._fsdp_param_group:                            

                state._fsdp_param_group.lazy_init()                            





def replicate_impl(

    module,

    mesh: DeviceMesh,

    *,

    device_id: Optional[Union[int, torch.device]] = None,

    reshard_after_forward: Optional[Union[bool, int]] = None,

    shard_placement_fn: Optional[Callable[[nn.Parameter], Optional[Shard]]] = None,

    mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),

    offload_policy: OffloadPolicy = OffloadPolicy(),

    ignored_params: Optional[set[nn.Parameter]] = None,

):

    torch._C._log_api_usage_once("torch.distributed._composable.replicate_with_fsdp")

    if isinstance(module, (nn.ModuleList, nn.ModuleDict)):

        raise ValueError(

            f"replicate does not support containers that do not implement forward: {module}"

        )



    mesh = mesh or _init_default_fully_shard_mesh()

    if mesh.ndim != 2:

        raise ValueError(f"replicate expects a 2D DeviceMesh but got {mesh}")



    else:

        if mesh.mesh_dim_names is None:

            raise AssertionError(

                "Please init the 2D mesh for HSDP with mesh_dim_names specified"

            )

        mesh_info = HSDPMeshInfo(mesh, shard_mesh_dim=1, replicate_mesh_dim=0)

    device = _get_device_from_mesh(mesh)

    auto_reshard_after_forward = reshard_after_forward is None

                                                                                

                                                                                            

    post_forward_mesh_info = _get_post_forward_mesh_info(

        reshard_after_forward if not auto_reshard_after_forward else True,                          

        mesh_info,

    )



    arg_module = module

    modules = (

        (module,) if isinstance(module, nn.Module) else tuple(_get_root_modules(module))

    )

    state = replicate.state(modules[0])                                        

    state.init(modules, device, mp_policy, auto_reshard_after_forward)



    managed_modules = _get_managed_modules(modules, ignored_params)

    params, buffers = _get_managed_states(managed_modules, ignored_params)



    _move_states_to_device(params, buffers, device)

    if params:

        state._fsdp_param_group = FSDPParamGroup(

            params,

            modules,

            mesh_info,

            post_forward_mesh_info,

            device,

            shard_placement_fn,

            mp_policy,

            offload_policy,

        )



                                                                                  

    for module in modules:

        cls = module.__class__

        new_cls = cls_to_replicate_cls.get(cls, None)

        if not new_cls:

            dct = {"__deepcopy__": _unimplemented_deepcopy}

            new_cls = type(f"Replicate{cls.__name__}", (FSDPModule, cls), dct)

            cls_to_replicate_cls[cls] = new_cls

        module.__class__ = new_cls

    return arg_module





@contract(state_cls=_ReplicateState)

def replicate(

    module: nn.Module,

    **kwargs,

) -> nn.Module:

    



    if "device_id" in kwargs:

        if not isinstance(kwargs["device_id"], (int, torch.device)):

            raise RuntimeError(

                "Expected device_id to be int or torch.device, "

                f"but got {type(kwargs['device_id'])}"

            )



    if not is_composable_with_replicate(module):

        raise RuntimeError(

            "Cannot apply `replicate()` on a Module already managed by `fully_shard`"

        )



    device_mesh = kwargs.pop("device_mesh", None)

    if device_mesh is None:

        device_mesh = replicate_mesh()



    module = replicate_impl(module, mesh=device_mesh, **kwargs)

    return module





def _get_managed_modules(

    root_modules: tuple[nn.Module, ...],

    ignored_params: Optional[set[nn.Parameter]] = None,

) -> list[nn.Module]:

    modules: list[nn.Module] = []

    root_modules_set = set(root_modules)

                                                                            

    visited_modules: set[nn.Module] = set()



    def dfs(module: nn.Module) -> None:

        

        if not is_composable_with_replicate(module):

            return

        elif (

            module not in root_modules_set

            and _get_module_replicate_state(module) is not None

        ):

            return                               

        visited_modules.add(module)

        for submodule in module.children():

            if submodule not in visited_modules:

                dfs(submodule)

        modules.append(module)



    for root_module in root_modules:

        dfs(root_module)



    if ignored_params is None:

        return modules



    adjusted_modules = _adjust_managed_modules(modules, ignored_params)

    return adjusted_modules





def is_composable_with_replicate(module: nn.Module) -> bool:

    

    registry = _get_registry(module)

    if registry is None:

        return True

                                    

    return "fully_shard" not in registry





def replicate_mesh():

    

    if not dist.distributed_c10d.is_initialized():

        dist.distributed_c10d.init_process_group()

    default_pg = dist.distributed_c10d._get_default_group()

    device = torch._C._get_accelerator()

    mesh = init_device_mesh(

        device.type,

        mesh_shape=(default_pg.size(), 1),

        mesh_dim_names=("replicate", "shard"),

    )

    return mesh





def _adjust_managed_modules(

    modules: list[nn.Module], ignored_params: set[nn.Parameter]

) -> list[nn.Module]:

    

    ignore_decision: dict[nn.Module, bool] = {}

    new_modules = []

    for module in modules:

        ignored = _ignore_module(module, ignored_params, ignore_decision)

        if not ignored:

            new_modules.append(module)

    return new_modules





def _ignore_module(

    module: nn.Module,

    ignored_params: set[nn.Parameter],

    ignore_decision: dict[nn.Module, bool],

) -> bool:

    

    if module in ignore_decision:

        return ignore_decision[module]



    if len(list(module.buffers(recurse=False))) > 0:

                                                

        ignore_decision[module] = False

        return False



    for _, param in module.named_parameters(recurse=False):

        if param not in ignored_params:

                                                                             

            ignore_decision[module] = False

            return False



                                            

    for child in list(module.children()):

        ignore_child = _ignore_module(child, ignored_params, ignore_decision)

        if not ignore_child:

                                                                        

            ignore_decision[module] = False

            return False



                           

    ignore_decision[module] = True

    return True

