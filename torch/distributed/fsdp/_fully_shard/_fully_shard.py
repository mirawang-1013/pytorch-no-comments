                                

                          



from __future__ import annotations



import functools

from typing import (

    Any,

    Callable,

    cast,

    NoReturn,

    Optional,

    overload,

    TYPE_CHECKING,

    Union,

)

from typing_extensions import deprecated



import torch

import torch.nn as nn

from torch.distributed._composable import contract

from torch.distributed.utils import _get_root_modules



from ._fsdp_api import AllGather, MixedPrecisionPolicy, OffloadPolicy, ReduceScatter

from ._fsdp_common import FSDPMeshInfo, HSDPMeshInfo

from ._fsdp_init import (

    _get_device_from_mesh,

    _get_managed_modules,

    _get_managed_states,

    _get_post_forward_mesh_info,

    _init_default_fully_shard_mesh,

    _move_states_to_device,

)

from ._fsdp_param_group import FSDPParamGroup

from ._fsdp_state import _get_module_fsdp_state, FSDPState





if TYPE_CHECKING:

    from collections.abc import Iterable



    from torch.distributed.tensor import DeviceMesh, Shard



__all__ = [

    "fully_shard",

    "FSDPModule",

    "UnshardHandle",

    "register_fsdp_forward_method",

]





cls_to_fsdp_cls: dict[type, type] = {}





@overload

def fully_shard(

    module: nn.Module,

    *,

    mesh: Optional[DeviceMesh] = ...,

    reshard_after_forward: Union[bool, int] = ...,

    shard_placement_fn: Optional[Callable[[nn.Parameter], Optional[Shard]]] = ...,

    mp_policy: MixedPrecisionPolicy = ...,

    offload_policy: OffloadPolicy = ...,

    ignored_params: Optional[set[nn.Parameter]] = ...,

) -> FSDPModule: ...





@overload

def fully_shard(

    module: list[nn.Module],

    *,

    mesh: Optional[DeviceMesh] = ...,

    reshard_after_forward: Union[bool, int] = ...,

    shard_placement_fn: Optional[Callable[[nn.Parameter], Optional[Shard]]] = ...,

    mp_policy: MixedPrecisionPolicy = ...,

    offload_policy: OffloadPolicy = ...,

    ignored_params: Optional[set[nn.Parameter]] = ...,

) -> list[FSDPModule]: ...





                                                                        

                                                                   

                                                                           

                                                           

                                                                         

@contract(state_cls=FSDPState)                                

def fully_shard(

    module,

    *,

    mesh: Optional[DeviceMesh] = None,

    reshard_after_forward: Optional[Union[bool, int]] = None,

    shard_placement_fn: Optional[Callable[[nn.Parameter], Optional[Shard]]] = None,

    mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),

    offload_policy: OffloadPolicy = OffloadPolicy(),

    ignored_params: Optional[set[nn.Parameter]] = None,

):

    

    torch._C._log_api_usage_once("torch.distributed.fsdp.fully_shard")

    if isinstance(module, (nn.ModuleList, nn.ModuleDict)):

        raise ValueError(

            f"fully_shard does not support containers that do not implement forward: {module}"

        )

    mesh = mesh or _init_default_fully_shard_mesh()

    if mesh.ndim not in (1, 2):

        raise ValueError(f"fully_shard expects a 1D or 2D DeviceMesh but got {mesh}")

    elif mesh.ndim == 1:

        mesh_info = FSDPMeshInfo(mesh, shard_mesh_dim=0)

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

    state = fully_shard.state(modules[0])                                        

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



                

    for managed_module in managed_modules:

        managed_module._is_fsdp_managed_module = True                            

        managed_module._fsdp_use_orig_params = True                            



                                                                             

    for module in modules:

        cls = module.__class__

        new_cls = cls_to_fsdp_cls.get(cls, None)

        if not new_cls:

            dct = {"__deepcopy__": _unimplemented_deepcopy}

            new_cls = type(f"FSDP{cls.__name__}", (FSDPModule, cls), dct)

            cls_to_fsdp_cls[cls] = new_cls

        module.__class__ = new_cls

    return arg_module





def _unimplemented_deepcopy(*args: Any, **kwargs: Any) -> NoReturn:

    raise AssertionError(

        "FSDP does not support deepcopy. Please use state dict for serialization."

    )





class FSDPModule:

    def __new__(cls, *args, **kwargs):

        

                                                                              

                                                      

        orig_cls = cls.__mro__[2]

        self = orig_cls.__new__(orig_cls, *args, **kwargs)

        self.__init__(*args, **kwargs)

        return self



    def reshard(self) -> None:

        

        state = self._get_fsdp_state()

        if fsdp_param_group := state._fsdp_param_group:

            fsdp_param_group.reshard()



    def unshard(self, async_op: bool = False) -> Optional[UnshardHandle]:

        

        state = self._get_fsdp_state()

        fsdp_param_group = state._fsdp_param_group

        if fsdp_param_group is not None:

            fsdp_param_group.lazy_init()

            fsdp_param_group.unshard(async_op=async_op)

        handle = _UnshardHandleImpl(fsdp_param_group)

        if async_op:

            return handle

        handle.wait()

        return None



    def set_is_last_backward(self, is_last_backward: bool) -> None:

        

        state = self._get_fsdp_state()

        state._state_ctx.is_last_backward = is_last_backward



    def set_requires_gradient_sync(

        self, requires_gradient_sync: bool, *, recurse: bool = True

    ) -> None:

        

        self_module = cast(nn.Module, self)

        modules = list(self_module.modules()) if recurse else [self_module]

        for module in modules:

            if isinstance(module, FSDPModule):

                state = module._get_fsdp_state()

                if fsdp_param_group := state._fsdp_param_group:

                    fsdp_param_group.reduce_grads = requires_gradient_sync

                    fsdp_param_group.all_reduce_grads = requires_gradient_sync



    def set_requires_all_reduce(

        self, requires_all_reduce: bool, *, recurse: bool = True

    ) -> None:

        

        self_module = cast(nn.Module, self)

        modules = list(self_module.modules()) if recurse else [self_module]

        for module in modules:

            if isinstance(module, FSDPModule):

                state = module._get_fsdp_state()

                if fsdp_param_group := state._fsdp_param_group:

                    fsdp_param_group.all_reduce_grads = requires_all_reduce



    def set_reshard_after_forward(

        self, reshard_after_forward: bool, recurse: bool = True

    ) -> None:

        

        if not isinstance(reshard_after_forward, bool):

            raise ValueError(

                f"reshard_after_forward should be a bool, got {type(reshard_after_forward)}"

            )

        self_module = cast(nn.Module, self)

        modules = list(self_module.modules()) if recurse else [self_module]

        for module in modules:

            if isinstance(module, FSDPModule):

                state = module._get_fsdp_state()

                state._auto_reshard_after_forward = False

                if fsdp_param_group := state._fsdp_param_group:

                    fsdp_param_group.post_forward_mesh_info = (

                        _get_post_forward_mesh_info(

                            reshard_after_forward, fsdp_param_group.mesh_info

                        )

                    )



    def set_reshard_after_backward(

        self, reshard_after_backward: bool, *, recurse: bool = True

    ) -> None:

        

        self_module = cast(nn.Module, self)

        modules = list(self_module.modules()) if recurse else [self_module]

        for module in modules:

            if isinstance(module, FSDPModule):

                state = module._get_fsdp_state()

                if fsdp_param_group := state._fsdp_param_group:

                    fsdp_param_group.reshard_after_backward = reshard_after_backward



    def set_modules_to_forward_prefetch(self, modules: list[FSDPModule]) -> None:

        

        _assert_all_fsdp_modules(modules)

        self._get_fsdp_state()._states_to_forward_prefetch = [

            module._get_fsdp_state() for module in modules

        ]



    def set_modules_to_backward_prefetch(self, modules: list[FSDPModule]) -> None:

        

        _assert_all_fsdp_modules(modules)

        self._get_fsdp_state()._states_to_backward_prefetch = [

            module._get_fsdp_state() for module in modules

        ]



    def set_custom_all_gather(self, comm: AllGather) -> None:

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group._all_gather_comm = comm



    def set_custom_reduce_scatter(self, comm: ReduceScatter) -> None:

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group._reduce_scatter_comm = comm



    def set_all_reduce_hook(

        self,

        hook: Callable[[torch.Tensor], None],

        *,

        stream: Optional[torch.cuda.Stream] = None,

    ):

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group._all_reduce_hook = hook

            if stream is not None:

                if fsdp_param_group._is_hsdp:

                    raise ValueError("stream cannot be set when using native HSDP")

                fsdp_param_group._all_reduce_hook_stream = stream



    def set_post_optim_event(self, event: torch.Event) -> None:

        

        self._get_fsdp_state()._state_ctx.post_optim_event = event



    @deprecated("Use `set_gradient_divide_factor` instead")

    def set_reduce_scatter_divide_factor(self, factor: float) -> None:

        

        self.set_gradient_divide_factor(factor)



    def set_gradient_divide_factor(self, factor: float) -> None:

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group.gradient_divide_factor = factor



    def set_force_sum_reduction_for_comms(self, enable: bool) -> None:

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group.force_sum_reduction_for_comms = enable



    def set_unshard_in_backward(self, unshard_in_backward: bool) -> None:

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group.unshard_in_backward = unshard_in_backward



    def set_allocate_memory_from_process_group_for_comm(self, enable: bool) -> None:

        

        state = self._get_fsdp_state()

        if (fsdp_param_group := state._fsdp_param_group) is not None:

            fsdp_param_group.set_allocate_memory_from_process_group(enable)



    def _set_unshard_async_op(self, async_op: bool):

        

        self_module = cast(nn.Module, self)

        for module in self_module.modules():

            if isinstance(module, FSDPModule):

                state = module._get_fsdp_state()

                if fsdp_param_group := state._fsdp_param_group:

                    fsdp_param_group.unshard_async_op = async_op



    def _get_fsdp_state(self) -> FSDPState:

        if (state := _get_module_fsdp_state(cast(nn.Module, self))) is None:

            raise AssertionError(f"No FSDP state found on {self}")

        return state



    def _apply(self, *args: Any, **kwargs: Any) -> Any:

                                                                  

        self.reshard()

        ret = super()._apply(*args, **kwargs)                      

        state = self._get_fsdp_state()

        if not (fsdp_param_group := state._fsdp_param_group):

            return ret

                                                                             

                                                          

        with torch.no_grad():

            for fsdp_param in fsdp_param_group.fsdp_params:

                fsdp_param.reset_sharded_param()

        return ret





class UnshardHandle:

    



    def wait(self) -> None:

        

        return





class _UnshardHandleImpl(UnshardHandle):

    def __init__(self, fsdp_param_group: Optional[FSDPParamGroup]):

        self._fsdp_param_group = fsdp_param_group



    def wait(self):

        if self._fsdp_param_group is not None:

            self._fsdp_param_group.wait_for_unshard()

                                       

            self._fsdp_param_group = None





def register_fsdp_forward_method(module: nn.Module, method_name: str) -> None:

    

    if not isinstance(module, FSDPModule):

                                                                      

        return

    if not hasattr(module, method_name):

        raise ValueError(f"{type(module)} does not have a method {method_name}")

    orig_method = getattr(module, method_name)



    @functools.wraps(orig_method)

    def wrapped_method(self, *args, **kwargs):

        fsdp_state = self._get_fsdp_state()

        args, kwargs = fsdp_state._pre_forward(self, args, kwargs)

        out = orig_method(*args, **kwargs)

        return fsdp_state._post_forward(self, args, out)



                                                               

    setattr(

        module,

        method_name,

        wrapped_method.__get__(module, type(module)),                             

    )





def _assert_all_fsdp_modules(modules: Iterable[Any]) -> None:

    for module in modules:

        if not isinstance(module, FSDPModule):

            raise ValueError(f"Expects FSDPModule but got {type(module)}: {module}")

