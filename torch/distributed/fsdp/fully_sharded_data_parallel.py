                     



import contextlib

import copy

import functools

import math

import traceback

import warnings

from collections.abc import Generator, Iterable, Iterator

from contextlib import contextmanager

from enum import auto, Enum

from typing import Any, Callable, Optional, Union



import torch

import torch.distributed as dist

import torch.distributed.fsdp._traversal_utils as traversal_utils

import torch.nn as nn

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (

    _CHECKPOINT_WRAPPED_MODULE,

    ActivationWrapper,

)

from torch.distributed.algorithms._comm_hooks import LOW_PRECISION_HOOKS

from torch.distributed.fsdp._common_utils import (

    _FSDPState,

    _get_param_to_fqns,

    FSDP_PREFIX,

    FSDP_WRAPPED_MODULE,

    HandleTrainingState,

    TrainingState,

)

from torch.distributed.fsdp._dynamo_utils import _annotate_modules_for_dynamo

from torch.distributed.fsdp._init_utils import (

    _check_orig_params_flattened,

    _init_buffer_state,

    _init_core_state,

    _init_device_handle,

    _init_extension,

    _init_ignored_module_states,

    _init_param_handle_from_module,

    _init_prefetching_state,

    _init_process_group_state,

    _init_runtime_state,

    _init_state_dict_state,

    HYBRID_SHARDING_STRATEGIES,

    ProcessGroupType,

)

from torch.distributed.fsdp._runtime_utils import (

    _get_fsdp_root_states,

    _is_fsdp_root,

    _lazy_init,

    _post_forward,

    _post_forward_reshard,

    _pre_forward,

    _pre_forward_unshard,

    _root_pre_forward,

    _unshard,

    _wait_for_computation_stream,

)

from torch.distributed.fsdp._wrap_utils import _auto_wrap

from torch.distributed.fsdp.api import (

    BackwardPrefetch,

    CPUOffload,

    FullOptimStateDictConfig,

    FullStateDictConfig,

    LocalOptimStateDictConfig,

    LocalStateDictConfig,

    MixedPrecision,

    OptimStateDictConfig,

    ShardedOptimStateDictConfig,

    ShardedStateDictConfig,

    ShardingStrategy,

    StateDictConfig,

    StateDictSettings,

    StateDictType,

)

from torch.distributed.tensor import DeviceMesh

from torch.distributed.utils import _p_assert



from ._flat_param import FlatParameter, FlatParamHandle

from ._optim_utils import (

    _flatten_optim_state_dict,

    _get_param_id_to_param_from_optim_input,

    _get_param_key_to_param,

    _get_param_to_param_id_from_optim_input,

    _get_param_to_param_key,

    _optim_state_dict,

    _rekey_sharded_optim_state_dict,

    _set_optim_use_dtensor,

)

from ._state_dict_utils import _register_all_state_dict_hooks

from ._unshard_param_utils import (

    _deregister_orig_params,

    _register_flat_param,

    _register_orig_params,

    _unshard_params,

    _unshard_params_for_summon,

)

from .wrap import CustomPolicy, ModuleWrapPolicy





__all__ = [

    "FullyShardedDataParallel",

    "OptimStateKeyType",

]





FLAT_PARAM = "_flat_param"





class OptimStateKeyType(Enum):

    



    PARAM_NAME = auto()

    PARAM_ID = auto()





class FullyShardedDataParallel(nn.Module, _FSDPState):

    



    def __init__(

        self,

        module: nn.Module,

        process_group: ProcessGroupType = None,

        sharding_strategy: Optional[ShardingStrategy] = None,

        cpu_offload: Optional[CPUOffload] = None,

        auto_wrap_policy: Optional[

            Union[Callable, ModuleWrapPolicy, CustomPolicy]

        ] = None,

        backward_prefetch: Optional[BackwardPrefetch] = BackwardPrefetch.BACKWARD_PRE,

        mixed_precision: Optional[MixedPrecision] = None,

        ignored_modules: Optional[Iterable[torch.nn.Module]] = None,

        param_init_fn: Optional[Callable[[nn.Module], None]] = None,

        device_id: Optional[Union[int, torch.device]] = None,

        sync_module_states: bool = False,

        forward_prefetch: bool = False,

        limit_all_gathers: bool = True,

        use_orig_params: bool = False,

        ignored_states: Union[

            Optional[Iterable[torch.nn.Parameter]], Optional[Iterable[torch.nn.Module]]

        ] = None,

        device_mesh: Optional[DeviceMesh] = None,

    ):

        torch._C._log_api_usage_once("torch.distributed.fsdp")

        super().__init__()

        if isinstance(module, (nn.ModuleList, nn.ModuleDict)):

            warnings.warn(

                "FSDP will not all-gather parameters for containers that do "

                f"not implement forward: {module}",

                stacklevel=2,

            )

        _init_ignored_module_states(self, module, ignored_modules, ignored_states)

        _init_device_handle(self, module, self._ignored_params, device_id)



                                                                              

        _annotate_modules_for_dynamo(module, self._ignored_modules, use_orig_params)



                                                                                   

                                                                                  

                                                                                                  

                                                                                                

                                                               

        self._device_mesh = device_mesh

        _init_process_group_state(

            self,

            process_group,

            sharding_strategy,

            auto_wrap_policy,

            device_mesh,

        )

        if auto_wrap_policy is not None:

            root_kwargs = {

                "process_group": process_group,

                "sharding_strategy": sharding_strategy,

                "cpu_offload": cpu_offload,

                "backward_prefetch": backward_prefetch,

                "mixed_precision": mixed_precision,

                "param_init_fn": param_init_fn,

                "device_id": device_id,

                "sync_module_states": sync_module_states,

                "forward_prefetch": forward_prefetch,

                "limit_all_gathers": limit_all_gathers,

                "use_orig_params": use_orig_params,

                "ignored_states": self._ignored_params,

                "device_mesh": device_mesh,

            }

            if sharding_strategy in HYBRID_SHARDING_STRATEGIES and device_mesh is None:

                                                                     

                                                                        

                                 

                root_kwargs["process_group"] = (self.process_group, self._inter_node_pg)



            _auto_wrap(

                module,

                auto_wrap_policy,

                self._ignored_modules,

                self._ignored_params,

                root_kwargs,

                FullyShardedDataParallel,

            )



        backward_prefetch_limit = 1

        forward_prefetch_limit = 1

        _init_core_state(

            self,

            sharding_strategy,

            mixed_precision,

            cpu_offload,

            limit_all_gathers,

            use_orig_params,

            backward_prefetch_limit,

            forward_prefetch_limit,

        )

        _init_runtime_state(self)

        _init_prefetching_state(self, backward_prefetch, forward_prefetch)

        _init_buffer_state(self, module)

                                                                             

        _init_extension(self, device_mesh)

        _init_param_handle_from_module(

            self,

            module,

            device_id,

            param_init_fn,

            sync_module_states,

        )

        self._fsdp_wrapped_module = module

        if not use_orig_params:

            _check_orig_params_flattened(self, self._ignored_params)

            _register_flat_param(self, self)



                                                                           

                                                        

        _init_state_dict_state(self)

        _register_all_state_dict_hooks(self)

        self._zero_scalar = None



    @property

    def module(self) -> nn.Module:

        

                                                                          

                                                                              

        if isinstance(self._fsdp_wrapped_module, ActivationWrapper):

            return getattr(self._fsdp_wrapped_module, _CHECKPOINT_WRAPPED_MODULE)

        return self._fsdp_wrapped_module



    @property

    def _has_params(self) -> bool:

        

        return hasattr(self, "_handle") and self._handle is not None



    @property

    def _flat_param(self) -> Optional[FlatParameter]:

        return self._handle.flat_param if self._handle else None



    def __getattr__(self, name: str) -> Any:

        

        try:

            return super().__getattr__(name)                              

        except AttributeError:

            return getattr(self._fsdp_wrapped_module, name)



    def __getitem__(self, key: int) -> Any:

        

        if hasattr(self, FSDP_WRAPPED_MODULE):

            return self._fsdp_wrapped_module.__getitem__(key)                          

        return super().__getitem__(key)



    def check_is_root(self) -> bool:

        

        return _is_fsdp_root(self, self)



    @staticmethod

    def fsdp_modules(

        module: nn.Module,

        root_only: bool = False,

    ) -> list["FullyShardedDataParallel"]:

        

        if root_only:

            return _get_fsdp_root_states(module)

        return traversal_utils._get_fsdp_states(module)



    def apply(self, fn: Callable[[nn.Module], None]) -> "FullyShardedDataParallel":

        

        uninitialized = self._is_root is None

        self._assert_state(TrainingState.IDLE)

                                                                            

                                                                 

                                                                       

                                                               

        with _unshard_params_for_summon(

            self,

            self,

            writeback=True,

            rank0_only=False,

            offload_to_cpu=False,

            with_grads=False,

        ):

            ret = super().apply(fn)



                                                                        

                                                                             

                                                                   

        if uninitialized and self._is_root:

            for module in traversal_utils._get_fsdp_states(self):

                module._reset_lazy_init()



        return ret



    def _mixed_precision_enabled_for_buffers(self) -> bool:

        

        return self.mixed_precision.buffer_dtype is not None



    def _low_precision_hook_enabled(self) -> bool:

        

        return self._comm_hook is not None and self._comm_hook in LOW_PRECISION_HOOKS



    def _reset_lazy_init(self) -> None:

        

        self._is_root: Optional[bool] = None



    @staticmethod

    def set_state_dict_type(

        module: nn.Module,

        state_dict_type: StateDictType,

        state_dict_config: Optional[StateDictConfig] = None,

        optim_state_dict_config: Optional[OptimStateDictConfig] = None,

    ) -> StateDictSettings:

        

        warnings.warn(

            "FSDP.state_dict_type() and FSDP.set_state_dict_type() are being "

            "deprecated. Please use APIs, get_state_dict() and set_state_dict(), "

            "which can support different parallelisms, FSDP1, FSDP2, DDP. "

            "API doc: https://pytorch.org/docs/stable/distributed.checkpoint.html"

            "#torch.distributed.checkpoint.state_dict.get_state_dict ."

            "Tutorial: https://pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html .",

            FutureWarning,

        )

        _state_dict_type_to_config = {

            StateDictType.FULL_STATE_DICT: FullStateDictConfig,

            StateDictType.LOCAL_STATE_DICT: LocalStateDictConfig,

            StateDictType.SHARDED_STATE_DICT: ShardedStateDictConfig,

        }

        _optim_state_dict_type_to_config = {

            StateDictType.FULL_STATE_DICT: FullOptimStateDictConfig,

            StateDictType.LOCAL_STATE_DICT: LocalOptimStateDictConfig,

            StateDictType.SHARDED_STATE_DICT: ShardedOptimStateDictConfig,

        }



                                                                   

        state_dict_config_type = _state_dict_type_to_config[state_dict_type]

        optim_state_dict_config_type = _optim_state_dict_type_to_config[state_dict_type]

        if state_dict_config is None:

            state_dict_config = state_dict_config_type()

        if optim_state_dict_config is None:

            optim_state_dict_config = optim_state_dict_config_type()

        if state_dict_config_type != type(state_dict_config):

            raise RuntimeError(

                f"Expected state_dict_config of type {state_dict_config_type} "

                f"but got {type(state_dict_config)}"

            )

        if optim_state_dict_config_type != type(optim_state_dict_config):

            raise RuntimeError(

                f"Expected optim_state_dict_config of type {optim_state_dict_config_type} "

                f"but got {type(optim_state_dict_config)}"

            )



                                                     

        prev_state_dict_type = None

        prev_state_dict_config = None

        prev_optim_state_dict_config = None

        for submodule in traversal_utils._get_fsdp_states(module):

            if prev_state_dict_type is None:

                prev_state_dict_type = submodule._state_dict_type

            else:

                assert prev_state_dict_type == submodule._state_dict_type, (

                    "All FSDP modules should have the same state_dict_type."

                )

            if prev_state_dict_config is None:

                prev_state_dict_config = submodule._state_dict_config

            else:

                assert isinstance(

                    submodule._state_dict_config, type(prev_state_dict_config)

                ), "All FSDP modules must have the same type of state_dict_config."

            if prev_optim_state_dict_config is None:

                prev_optim_state_dict_config = submodule._optim_state_dict_config

            else:

                assert isinstance(

                    submodule._optim_state_dict_config,

                    type(prev_optim_state_dict_config),

                ), (

                    "All FSDP modules must have the same type of optim_state_dict_config."

                )



            submodule._state_dict_type = state_dict_type

            submodule._state_dict_config = state_dict_config

            submodule._optim_state_dict_config = optim_state_dict_config



        return StateDictSettings(

            prev_state_dict_type, prev_state_dict_config, prev_optim_state_dict_config

        )



    @staticmethod

    def get_state_dict_type(module: nn.Module) -> StateDictSettings:

        

        state_dict_settings: Optional[StateDictSettings] = None

        for submodule in FullyShardedDataParallel.fsdp_modules(module):

            if state_dict_settings is None:

                state_dict_settings = StateDictSettings(

                    state_dict_type=submodule._state_dict_type,

                    state_dict_config=submodule._state_dict_config,

                    optim_state_dict_config=submodule._optim_state_dict_config,

                )

                _set_optim_use_dtensor(submodule, state_dict_settings)

            else:

                submodule_settings = StateDictSettings(

                    submodule._state_dict_type,

                    submodule._state_dict_config,

                    submodule._optim_state_dict_config,

                )

                assert state_dict_settings == submodule_settings, (

                    "All FSDP modules must have the same state dict settings."

                    f"Got {submodule_settings} and {state_dict_settings}."

                )

                _set_optim_use_dtensor(submodule, submodule_settings)

        return state_dict_settings



    @staticmethod

    @contextlib.contextmanager

    def state_dict_type(

        module: nn.Module,

        state_dict_type: StateDictType,

        state_dict_config: Optional[StateDictConfig] = None,

        optim_state_dict_config: Optional[OptimStateDictConfig] = None,

    ) -> Generator:

        

        prev_state_dict_settings = FullyShardedDataParallel.set_state_dict_type(

            module,

            state_dict_type,

            state_dict_config,

            optim_state_dict_config,

        )

        yield

        FullyShardedDataParallel.set_state_dict_type(

            module,

            prev_state_dict_settings.state_dict_type,

            prev_state_dict_settings.state_dict_config,

            prev_state_dict_settings.optim_state_dict_config,

        )



    def forward(self, *args: Any, **kwargs: Any) -> Any:

        

        handle = self._handle

        with torch.autograd.profiler.record_function(

            "FullyShardedDataParallel.forward"

        ):

            args, kwargs = _root_pre_forward(self, self, args, kwargs)

            unused = None

            args, kwargs = _pre_forward(

                self,

                handle,

                _pre_forward_unshard,

                self._fsdp_wrapped_module,

                args,

                kwargs,

            )

            if handle:

                _p_assert(

                    handle.flat_param.device == self.compute_device,

                    "Expected `FlatParameter` to be on the compute device "

                    f"{self.compute_device} but got {handle.flat_param.device}",

                )

            output = self._fsdp_wrapped_module(*args, **kwargs)

            return _post_forward(

                self, handle, _post_forward_reshard, self, unused, output

            )



    @staticmethod

    @contextlib.contextmanager

    def summon_full_params(

        module: nn.Module,

        recurse: bool = True,

        writeback: bool = True,

        rank0_only: bool = False,

        offload_to_cpu: bool = False,

        with_grads: bool = False,

    ) -> Generator:

        

        with _unshard_params(

            module, recurse, writeback, rank0_only, offload_to_cpu, with_grads

        ):

            yield



    @contextlib.contextmanager

    def _deregister_orig_params_ctx(self):

        

        _p_assert(

            self._use_orig_params,

            "`_deregister_orig_params_ctx()` should only be called when "

            "`_use_orig_params=True`",

        )

        for fsdp_module in traversal_utils._get_fsdp_states(self):

            _deregister_orig_params(fsdp_module, fsdp_module)

        try:

            yield

        finally:

            for fsdp_module in traversal_utils._get_fsdp_states(self):

                _register_orig_params(fsdp_module, fsdp_module)



    def _apply(self, *args, **kwargs):

        

                                                                            

                                                                             

                                                                       

                                                                              

                                                                             

                                                        

        context = (

            self._deregister_orig_params_ctx()

            if self._use_orig_params

            else contextlib.nullcontext()

        )

        with context:

            return super()._apply(*args, **kwargs)



    def named_buffers(

        self,

        *args,

        **kwargs,

    ) -> Iterator[tuple[str, torch.Tensor]]:

        

        should_clean_name = self.training_state == TrainingState.SUMMON_FULL_PARAMS

        for buffer_name, buffer in super().named_buffers(*args, **kwargs):

            if should_clean_name:

                                                                             

                                                                

                buffer_name = buffer_name.replace(FSDP_PREFIX, "")

            yield (buffer_name, buffer)



    def named_parameters(

        self,

        *args,

        **kwargs,

    ) -> Iterator[tuple[str, torch.nn.Parameter]]:

        

        should_clean_name = self.training_state == TrainingState.SUMMON_FULL_PARAMS

        for param_name, param in super().named_parameters(*args, **kwargs):

            if should_clean_name:

                                                                             

                                                                

                param_name = param_name.replace(FSDP_PREFIX, "")

            yield (param_name, param)



    def _assert_state(self, state: Union[TrainingState, list[TrainingState]]) -> None:

        

                                                                

                                                             

                                           

        if isinstance(state, TrainingState):

            state = [state]

        if self.training_state not in state:

            msg = (

                f"expected to be in states {state} but current state "

                f"is {self.training_state}"

            )

                                                                               

                                                                         

            if self.rank == 0:

                print(f"Asserting FSDP instance is: {self}")

                print(f"ERROR: {msg}")

                traceback.print_stack()

            raise ValueError(msg)



    @contextmanager

    def no_sync(self) -> Generator:

        

        _lazy_init(self, self)

        if not self._is_root:

            raise RuntimeError(

                "`no_sync()` on inner FSDP instances is not supported. Please call `no_sync()` on root FSDP module."

            )

        self._assert_state(TrainingState.IDLE)

        old_flags = []

        for m in self.modules():

            if isinstance(m, FullyShardedDataParallel):

                old_flags.append((m, m._sync_gradients))

                m._sync_gradients = False

        try:

            yield

        finally:

            for m, old_flag in old_flags:

                assert not m._sync_gradients, (

                    "`_sync_gradients` was incorrectly set to "

                    "`True` while in the `no_sync()` context manager"

                )

                m._sync_gradients = old_flag



    @torch.no_grad()

    def clip_grad_norm_(

        self, max_norm: Union[float, int], norm_type: Union[float, int] = 2.0

    ) -> torch.Tensor:

        

        _lazy_init(self, self)

        if not self._is_root:

            raise RuntimeError(

                "`clip_grad_norm_()` should only be called on the root FSDP instance"

            )

        if self._zero_scalar is None:

            self._zero_scalar = torch.tensor(0.0, device=self.compute_device)

        self._assert_state(TrainingState.IDLE)

                                                                          

                                                             

        all_no_shard = all(

            not handle.uses_sharded_strategy for handle in self._all_handles

        )

        if all_no_shard:

            return torch.nn.utils.clip_grad_norm_(

                self.parameters(), max_norm, norm_type

            )

                                                                              

                                                                             

        max_norm = float(max_norm)

        norm_type = float(norm_type)

        sharded_params_set = set()

        nonsharded_params_set = set()                                  

                                                                           

                                                                        

        sharded_params = []

        nonsharded_params = []

        grads: list[torch.Tensor] = []

        for handle in self._all_handles:

            if handle.uses_sharded_strategy:

                target_set = sharded_params_set

                target_list = sharded_params

            else:

                target_set = nonsharded_params_set

                target_list = nonsharded_params

            if handle._use_orig_params:

                for param in handle.flat_param._params:

                    if param not in target_set:

                        target_set.add(param)

                        target_list.append(param)

                        if param.grad is not None:

                            grads.append(param.grad)

            else:

                if handle.flat_param not in target_set:

                    target_set.add(handle.flat_param)

                    target_list.append(handle.flat_param)

                    if handle.flat_param.grad is not None:

                        grads.append(handle.flat_param.grad)

        for param in self.parameters():

            not_fsdp_managed = (

                param not in sharded_params_set and param not in nonsharded_params_set

            )

            if not_fsdp_managed:

                nonsharded_params_set.add(param)

                nonsharded_params.append(param)

                if param.grad is not None:

                    grads.append(param.grad)

                                                    

        local_sharded_norm = _get_grad_norm(

            sharded_params, norm_type, self._zero_scalar, self.compute_device

        )

        local_nonsharded_norm = (

            _get_grad_norm(

                nonsharded_params, norm_type, self._zero_scalar, self.compute_device

            )

            if nonsharded_params

            else None

        )

                                                                        

        if norm_type == math.inf:

            total_norm = (

                torch.maximum(local_sharded_norm, local_nonsharded_norm)

                if local_nonsharded_norm is not None

                else local_sharded_norm

            )

            dist.all_reduce(

                total_norm, op=torch.distributed.ReduceOp.MAX, group=self.process_group

            )

        else:

            total_norm = local_sharded_norm**norm_type

            dist.all_reduce(total_norm, group=self.process_group)

                                                                             

                                   

            if local_nonsharded_norm is not None:

                total_norm += local_nonsharded_norm**norm_type

            total_norm = total_norm ** (1.0 / norm_type)

        if self.cpu_offload.offload_params:

            total_norm = total_norm.cpu()



        clip_coef = max_norm / (total_norm + 1e-6)

                                                                          

                                                                               

                            

        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

        for grad in grads:

            grad.mul_(clip_coef_clamped.to(grad.device, grad.dtype))

                                                                             

                                                                           

        if len(grads) == 0:

                                                                         

                                                                              

                                                                      

            warnings.warn(

                f"Called FSDP.clip_grad_norm_() on rank {self.rank} with no "

                "gradients -- returning the total norm in the default dtype "

                f"{total_norm.dtype}"

            )                                           

            return total_norm

        total_norm_dtype = functools.reduce(

            torch.promote_types,

            [grad.dtype for grad in grads],

        )

        return total_norm.to(total_norm_dtype)



    @staticmethod

    def _warn_optim_input(optim_input, *, stacklevel: int = 1):

        if optim_input is not None:

            warnings.warn(

                "The `optim_input` argument is deprecated and will be removed after PyTorch 1.13. "

                "You may remove it from your code without changing its functionality.",

                FutureWarning,

                stacklevel=stacklevel + 1,

            )



    @staticmethod

    def _is_using_optim_input(optim_input, optim) -> bool:

        if optim_input is None and optim is None:

                                                        

            return True

        if optim_input is not None:

                                             

            return True

                                   

        return False



    @staticmethod

    def _warn_legacy_optim_state_dict(curr: str, new: str, *, stacklevel: int = 1):

        warnings.warn(

            f"``FullyShardedDataParallel.{curr}``is being deprecated and is "

            f"replaced by ``FullyShardedDataParallel.{new}``. "

            f"``FullyShardedDataParallel.{curr}`` may be removed after PyTorch 2.2.",

            FutureWarning,

            stacklevel=stacklevel + 1,

        )



    @staticmethod

    def _optim_state_dict_impl(

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

        optim_state_dict: dict[str, Any],

        optim_input: Optional[

            Union[

                list[dict[str, Any]],

                Iterable[torch.nn.Parameter],

            ]

        ] = None,

        rank0_only: bool = True,

        full_state_dict: bool = True,

        group: Optional[dist.ProcessGroup] = None,

        cpu_offload: bool = True,

        *,

        _stacklevel: int = 1,

    ) -> dict[str, Any]:

        

        if full_state_dict:

            FullyShardedDataParallel._warn_optim_input(

                optim_input, stacklevel=_stacklevel + 1

            )

            using_optim_input = FullyShardedDataParallel._is_using_optim_input(

                optim_input,

                optim,

            )

        else:

            using_optim_input = False

            assert optim_input is None and not rank0_only



        use_orig_params = FullyShardedDataParallel.fsdp_modules(model)[

            0

        ]._use_orig_params

        assert all(

            use_orig_params == m._use_orig_params

            for m in FullyShardedDataParallel.fsdp_modules(model)

        ), "Not all FSDP modules have the same _use_orig_params value"



        return _optim_state_dict(

            model=model,

            optim=optim,

            optim_state_dict=optim_state_dict,

            optim_input=optim_input,

            rank0_only=rank0_only,

            shard_state=not full_state_dict,

            group=group,

            using_optim_input=using_optim_input,

            use_orig_params=use_orig_params,

            cpu_offload=cpu_offload,

        )



    @staticmethod

    def _optim_state_dict_to_load_impl(

        optim_state_dict: dict[str, Any],

        model: torch.nn.Module,

        optim_input: Optional[

            Union[

                list[dict[str, Any]],

                Iterable[torch.nn.Parameter],

            ]

        ] = None,

        optim: Optional[torch.optim.Optimizer] = None,

        full_state_dict: bool = True,

        rank0_only: bool = False,

        is_named_optimizer: bool = False,

        group: Optional[dist.ProcessGroup] = None,

    ) -> dict[str, Any]:

        

        if full_state_dict:

            FullyShardedDataParallel._warn_optim_input(optim_input)

            using_optim_input = FullyShardedDataParallel._is_using_optim_input(

                optim_input,

                optim,

            )

        else:

            using_optim_input = False

            assert optim_input is None and not rank0_only



        use_orig_params = FullyShardedDataParallel.fsdp_modules(model)[

            0

        ]._use_orig_params

        assert all(

            use_orig_params == m._use_orig_params

            for m in FullyShardedDataParallel.fsdp_modules(model)

        ), "Not all FSDP modules have the same _use_orig_params value"



        if rank0_only and dist.get_rank(group) > 0:

            optim_state_dict = {}

        sharded_osd = _flatten_optim_state_dict(

            optim_state_dict,

            model=model,

            use_orig_params=use_orig_params,

            optim=(optim if is_named_optimizer else None),

            rank0_only=rank0_only,

            group=group,

        )

        return _rekey_sharded_optim_state_dict(

            sharded_osd,

            model=model,

            optim=optim,

            optim_input=optim_input,

            using_optim_input=using_optim_input,

            is_named_optimizer=is_named_optimizer,

        )



    @staticmethod

    def full_optim_state_dict(

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

        optim_input: Optional[

            Union[

                list[dict[str, Any]],

                Iterable[torch.nn.Parameter],

            ]

        ] = None,

        rank0_only: bool = True,

        group: Optional[dist.ProcessGroup] = None,

    ) -> dict[str, Any]:

        

        FullyShardedDataParallel._warn_legacy_optim_state_dict(

            "full_optim_state_dict",

            "optim_state_dict",

            stacklevel=2,

        )

        return FullyShardedDataParallel._optim_state_dict_impl(

            model=model,

            optim=optim,

            optim_state_dict=optim.state_dict(),

            optim_input=optim_input,

            rank0_only=rank0_only,

            group=group,

            full_state_dict=True,

            _stacklevel=2,

        )



    @staticmethod

    def sharded_optim_state_dict(

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

        group: Optional[dist.ProcessGroup] = None,

    ) -> dict[str, Any]:

        

        FullyShardedDataParallel._warn_legacy_optim_state_dict(

            "sharded_optim_state_dict",

            "optim_state_dict",

            stacklevel=2,

        )

        return FullyShardedDataParallel._optim_state_dict_impl(

            model=model,

            optim=optim,

            optim_state_dict=optim.state_dict(),

            optim_input=None,

            rank0_only=False,

            full_state_dict=False,

            group=group,

            _stacklevel=2,

        )



    @staticmethod

    def shard_full_optim_state_dict(

        full_optim_state_dict: dict[str, Any],

        model: torch.nn.Module,

        optim_input: Optional[

            Union[

                list[dict[str, Any]],

                Iterable[torch.nn.Parameter],

            ]

        ] = None,

        optim: Optional[torch.optim.Optimizer] = None,

    ) -> dict[str, Any]:

        

        FullyShardedDataParallel._warn_legacy_optim_state_dict(

            "shard_full_optim_state_dict",

            "optim_state_dict_to_load",

            stacklevel=2,

        )

        return FullyShardedDataParallel._optim_state_dict_to_load_impl(

            optim_state_dict=full_optim_state_dict,

            model=model,

            optim_input=optim_input,

            optim=optim,

            full_state_dict=True,

            is_named_optimizer=False,

        )



    @staticmethod

    def flatten_sharded_optim_state_dict(

        sharded_optim_state_dict: dict[str, Any],

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

    ) -> dict[str, Any]:

        

        FullyShardedDataParallel._warn_legacy_optim_state_dict(

            "flatten_sharded_optim_state_dict",

            "optim_state_dict_to_load",

            stacklevel=2,

        )

        return FullyShardedDataParallel._optim_state_dict_to_load_impl(

            optim_state_dict=sharded_optim_state_dict,

            model=model,

            optim_input=None,

            optim=optim,

            full_state_dict=False,

            is_named_optimizer=False,

        )



    @staticmethod

    def scatter_full_optim_state_dict(

        full_optim_state_dict: Optional[dict[str, Any]],

        model: torch.nn.Module,

        optim_input: Optional[

            Union[

                list[dict[str, Any]],

                Iterable[torch.nn.Parameter],

            ]

        ] = None,

        optim: Optional[torch.optim.Optimizer] = None,

        group: Optional[Any] = None,

    ) -> dict[str, Any]:

        

        FullyShardedDataParallel._warn_legacy_optim_state_dict(

            "scatter_full_optim_state_dict",

            "optim_state_dict_to_load",

            stacklevel=2,

        )

        return FullyShardedDataParallel._optim_state_dict_to_load_impl(

            optim_state_dict=full_optim_state_dict,

            model=model,

            optim_input=optim_input,

            optim=optim,

            full_state_dict=True,

            rank0_only=True,

            is_named_optimizer=False,

            group=group,

        )



    @staticmethod

    def rekey_optim_state_dict(

        optim_state_dict: dict[str, Any],

        optim_state_key_type: OptimStateKeyType,

        model: torch.nn.Module,

        optim_input: Optional[

            Union[

                list[dict[str, Any]],

                Iterable[torch.nn.Parameter],

            ]

        ] = None,

        optim: Optional[torch.optim.Optimizer] = None,

    ) -> dict[str, Any]:

        

        FullyShardedDataParallel._warn_optim_input(optim_input)

        using_optim_input = FullyShardedDataParallel._is_using_optim_input(

            optim_input,

            optim,

        )

        assert optim_state_key_type in (

            OptimStateKeyType.PARAM_NAME,

            OptimStateKeyType.PARAM_ID,

        )

        osd = optim_state_dict         

                                                                       

        uses_param_name_mask = [type(param_key) is str for param_key in osd["state"]]

        uses_param_id_mask = [type(param_key) is int for param_key in osd["state"]]

        if (any(uses_param_name_mask) and not all(uses_param_name_mask)) or (

            any(uses_param_id_mask) and not all(uses_param_id_mask)

        ):

            error_msg = f"Invalid parameter keys: {osd['state'].keys()}"

            raise ValueError(error_msg)

                                                                              

        if (

            optim_state_key_type == OptimStateKeyType.PARAM_NAME

            and all(uses_param_name_mask)

        ) or (

            optim_state_key_type == OptimStateKeyType.PARAM_ID

            and all(uses_param_id_mask)

        ):

            return osd

                                                   

        new_osd = {}

        if optim_state_key_type == OptimStateKeyType.PARAM_NAME:              

            param_id_to_param = (

                _get_param_id_to_param_from_optim_input(model, optim_input)

                if using_optim_input

                else _get_param_key_to_param(optim)

            )

            param_to_param_name = _get_param_to_fqn(model)

            param_id_to_param_name: list[str] = [

                param_to_param_name[param] for param in param_id_to_param.values()

            ]

            new_osd["state"] = {

                param_id_to_param_name[param_id]: param_state

                for param_id, param_state in osd["state"].items()

            }

            new_osd["param_groups"] = copy.deepcopy(osd["param_groups"])

            for param_group in new_osd["param_groups"]:

                param_group["params"] = sorted(

                    [

                        param_id_to_param_name[param_id]

                        for param_id in param_group["params"]

                    ]

                )

            return new_osd

        elif optim_state_key_type == OptimStateKeyType.PARAM_ID:              

            param_name_to_param = _get_fqn_to_param(model)

            param_to_param_id = (

                _get_param_to_param_id_from_optim_input(model, optim_input)

                if using_optim_input

                else _get_param_to_param_key(optim)

            )

                                                                             

                                                                          

            param_name_to_param_id = {

                param_name: param_to_param_id[param]

                for param_name, param in param_name_to_param.items()

                if param in param_to_param_id

            }

            new_osd["state"] = {

                param_name_to_param_id[param_name]: param_state

                for param_name, param_state in osd["state"].items()

            }

            new_osd["param_groups"] = copy.deepcopy(osd["param_groups"])

            for param_group in new_osd["param_groups"]:

                param_group["params"] = sorted(

                    [

                        param_name_to_param_id[param_name]

                        for param_name in param_group["params"]

                    ]

                )

            return new_osd

        return new_osd                           



    @staticmethod

    def optim_state_dict(

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

        optim_state_dict: Optional[dict[str, Any]] = None,

        group: Optional[dist.ProcessGroup] = None,

    ) -> dict[str, Any]:

        

        state_dict_settings = FullyShardedDataParallel.get_state_dict_type(model)

        if optim_state_dict is None:

            optim_state_dict = optim.state_dict()

        return FullyShardedDataParallel._optim_state_dict_impl(

            model=model,

            optim=optim,

            optim_state_dict=optim_state_dict,

            optim_input=None,

            rank0_only=getattr(

                state_dict_settings.optim_state_dict_config, "rank0_only", False

            ),

            full_state_dict=state_dict_settings.state_dict_type

            == StateDictType.FULL_STATE_DICT,

            group=group,

            cpu_offload=getattr(

                state_dict_settings.optim_state_dict_config, "offload_to_cpu", True

            ),

            _stacklevel=2,

        )



    @staticmethod

    def optim_state_dict_to_load(

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

        optim_state_dict: dict[str, Any],

        is_named_optimizer: bool = False,

        load_directly: bool = False,

        group: Optional[dist.ProcessGroup] = None,

    ) -> dict[str, Any]:

        

        state_dict_settings = FullyShardedDataParallel.get_state_dict_type(model)

        result = FullyShardedDataParallel._optim_state_dict_to_load_impl(

            optim_state_dict=optim_state_dict,

            model=model,

            optim_input=None,

            optim=optim,

            full_state_dict=(

                state_dict_settings.state_dict_type == StateDictType.FULL_STATE_DICT

            ),

            rank0_only=getattr(

                state_dict_settings.optim_state_dict_config, "rank0_only", False

            ),

            is_named_optimizer=is_named_optimizer,

            group=group,

        )

        if load_directly:

            optim.load_state_dict(result)

        return result



    def register_comm_hook(self, state: object, hook: callable):

        

        if not self.check_is_root():

            raise AssertionError(

                "register_comm_hook can only be called on a root instance."

            )

        for fsdp_state in traversal_utils._get_fsdp_states(self):

            if fsdp_state.sharding_strategy in HYBRID_SHARDING_STRATEGIES:

                raise AssertionError(

                    f"Communication hook is not supported for hybrid strategies: {fsdp_state.sharding_strategy}"

                )

            if fsdp_state._comm_hook is not None:

                raise AssertionError("A communication hook is already registered")

            if not callable(hook):

                raise ValueError(

                    f"The communication hook must be callable but got {hook}"

                )

            fsdp_state._comm_hook = hook

            fsdp_state._comm_hook_state = state



    def _unshard(self, async_op: bool = False):

        class UnshardHandle:

            def __init__(

                self,

                flat_param_handle: Optional[FlatParamHandle],

                unshard_event: torch.Event,

            ):

                self._flat_param_handle = flat_param_handle

                self._unshard_event = unshard_event



            def wait(self):

                if self._flat_param_handle is not None:

                    current_stream = (

                        self._flat_param_handle._device_handle.current_stream()

                    )

                    current_stream.wait_event(self._unshard_event)

                    self._flat_param_handle = None



        if self._handle:

            with self._use_training_state(

                TrainingState.FORWARD_BACKWARD, HandleTrainingState.FORWARD

            ):

                _unshard(

                    self, self._handle, self._unshard_stream, self._pre_unshard_stream

                )

                self._unshard_event = self._unshard_stream.record_event()

            self._handle._prefetched = True

        unshard_handle = UnshardHandle(self._handle, self._unshard_stream)

        if async_op:

            return unshard_handle

        unshard_handle.wait()

        return None



    def _wait_unshard_streams_on_current_stream(self):

        _wait_for_computation_stream(

            self._device_handle.current_stream(),

            self._unshard_stream,

            self._pre_unshard_stream,

        )



    @contextlib.contextmanager

    def _use_training_state(

        self, training_state: TrainingState, handle_training_state: HandleTrainingState

    ):

        prev_training_state = self.training_state

        self.training_state = training_state

        if self._handle:

            prev_handle_training_state = self._handle._training_state

            self._handle._training_state = handle_training_state

        try:

            yield

        finally:

            self.training_state = prev_training_state

            if self._handle:

                self._handle._training_state = prev_handle_training_state





def _get_grad_norm(

    params: Iterable[nn.Parameter],

    norm_type: float,

    zero: torch.Tensor,

    device: torch.device,

) -> torch.Tensor:

    

    params_with_grad = [param for param in params if param.grad is not None]

    if len(params_with_grad) == 0:

                                                     

        return zero

    grads = [param.grad for param in params_with_grad]

    grad_dtypes = {grad.dtype for grad in grads}

    if len(grad_dtypes) != 1:

        raise ValueError(

            f"Requires uniform dtype across all gradients but got {grad_dtypes}"

        )

                                                                          

                   

    grad_norm = torch.linalg.vector_norm(

        torch.stack(

            [

                torch.linalg.vector_norm(grad.detach(), norm_type, dtype=torch.float32)

                for grad in grads

            ],

        ),

        norm_type,

        dtype=torch.float32,

    )

    return grad_norm.to(device=device)





def _get_param_to_fqn(

    model: torch.nn.Module,

) -> dict[torch.nn.Parameter, str]:

    

    param_to_param_names = _get_param_to_fqns(model)

    for param_names in param_to_param_names.values():

        assert len(param_names) > 0, (

            "`_get_param_to_fqns()` should not construct empty lists"

        )

        if len(param_names) > 1:

            raise RuntimeError(

                "Each parameter should only map to one parameter name but got "

                f"{len(param_names)}: {param_names}"

            )

    param_to_param_name = {

        param: param_names[0] for param, param_names in param_to_param_names.items()

    }

    return param_to_param_name





def _get_fqn_to_param(

    model: torch.nn.Module,

) -> dict[str, torch.nn.Parameter]:

    

    param_to_param_name = _get_param_to_fqn(model)

    return dict(zip(param_to_param_name.values(), param_to_param_name.keys()))

