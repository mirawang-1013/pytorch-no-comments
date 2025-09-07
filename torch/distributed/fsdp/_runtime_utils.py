                          

import functools

import logging

from enum import auto, Enum

from typing import Any, Callable, no_type_check, Optional



import torch

import torch.distributed as dist

import torch.distributed.fsdp._traversal_utils as traversal_utils

import torch.nn as nn

import torch.nn.functional as F

from torch.autograd import Variable

from torch.autograd.graph import register_multi_grad_hook

from torch.distributed.algorithms._comm_hooks import LOW_PRECISION_HOOKS

from torch.distributed.fsdp._common_utils import (

    _assert_in_training_states,

    _FSDPState,

    _get_module_fsdp_state,

    _is_composable,

    _log_post_backward_hook,

    _no_dispatch_record_stream,

    clean_tensor_name,

    TrainingState,

)

from torch.distributed.fsdp._flat_param import (

    FlatParameter,

    FlatParamHandle,

    HandleShardingStrategy,

    HandleTrainingState,

    RESHARD_AFTER_FORWARD_HANDLE_STRATEGIES,

)

from torch.distributed.fsdp._init_utils import HYBRID_SHARDING_STRATEGIES

from torch.distributed.fsdp.api import BackwardPrefetch

from torch.distributed.utils import (

    _apply_to_tensors,

    _cast_forward_inputs,

    _p_assert,

    _to_kwargs,

)

from torch.utils import _pytree as pytree





logger = logging.getLogger(__name__)



                                                                     

HOMOGENEOUS_ATTR_NAMES = (

    "_use_orig_params",

    "limit_all_gathers",

    "_use_full_prec_in_eval",

)





class _PrefetchMode(Enum):

    BACKWARD = auto()

    FORWARD = auto()





def _get_fsdp_root_states_with_modules(

    module: nn.Module,

) -> tuple[list[_FSDPState], list[nn.Module]]:

    

    fsdp_root_states: list[_FSDPState] = []

    fsdp_root_modules: list[nn.Module] = []

    visited_fsdp_states: set[_FSDPState] = set()

                                                                            

    for submodule in module.modules():

        optional_state = _get_module_fsdp_state(submodule)

        if (

            optional_state is not None

            and optional_state not in visited_fsdp_states

            and _is_fsdp_root(optional_state, submodule)

        ):

            visited_fsdp_states.add(optional_state)

            fsdp_root_states.append(optional_state)

            fsdp_root_modules.append(submodule)

    return fsdp_root_states, fsdp_root_modules





def _get_fsdp_root_states(module: nn.Module) -> list[_FSDPState]:

    

    fsdp_root_states, _ = _get_fsdp_root_states_with_modules(module)

    return fsdp_root_states





def _is_fsdp_root(state: _FSDPState, module: nn.Module) -> bool:

    

                                                            

    _lazy_init(state, module)

    assert state._is_root is not None        

    return state._is_root





@no_type_check

def _lazy_init(

    state: _FSDPState,

    root_module: nn.Module,

) -> _FSDPState:

    

    if state._is_root is not None:

        return                                     

    if not state._device_handle.is_available():

                                                                            

                                      

        raise RuntimeError("FSDP does not support CPU only execution")

                                                                             

                                                     

    state._is_root = True

    _assert_in_training_states(state, [TrainingState.IDLE])

    _check_flat_params_on_expected_device(state, root_module)

    state._all_fsdp_states = traversal_utils._get_fsdp_states(root_module)

    _init_streams(state)

    buffers, buffer_dtypes = _get_buffers_and_dtypes_for_computation(state, root_module)

    _cast_buffers_to_dtype_and_device(buffers, buffer_dtypes, state.compute_device)

    state._exec_order_data.init(state, root_module, state.process_group)

    _share_state_and_init_handle_attrs(state, root_module)

    return state





def _check_flat_params_on_expected_device(state: _FSDPState, module: nn.Module):

    

    cpu_device = torch.device("cpu")

    for handle in traversal_utils._get_fsdp_handles(module):

        if (

            not handle._offload_params

            and handle.flat_param.device != state.compute_device

        ):

            raise RuntimeError(

                "An FSDP-managed module unexpectedly has parameters on "

                f"{handle.flat_param.device}. Make sure to move the module to "

                f"{state.compute_device} before training."

            )

        elif handle._offload_params and handle.flat_param.device != cpu_device:

            raise RuntimeError(

                "An FSDP-managed module with parameter CPU offloading enabled "

                f"has parameters on {handle.flat_param.device}. Make sure to "

                f"not move the module from CPU when offloading parameters."

            )





@no_type_check

def _share_state_and_init_handle_attrs(

    root_state: _FSDPState,

    root_module: nn.Module,

) -> None:

    

    handle = root_state._handle

    if handle:

        handle.init_flat_param_attributes()

    attr_name_to_values: dict[str, set[Any]] = {}

    for attr_name in HOMOGENEOUS_ATTR_NAMES:

        attr_name_to_values[attr_name] = set()

    root_state._all_handles = root_state._exec_order_data.all_handles                   

                                                    

    for handle in root_state._all_handles:

        flat_param = handle.flat_param

        if hasattr(flat_param, "_in_backward_optimizers"):

            raise RuntimeError(

                "FSDP optimizer in backward only supported with use_orig_params=True!"

            )

        handle._has_optim_in_backward = flat_param._params is not None and any(

            hasattr(param, "_in_backward_optimizers") for param in flat_param._params

        )

        if handle._has_optim_in_backward:

            torch._C._log_api_usage_once("fsdp.optimizer_in_backward")

    for fsdp_state in root_state._all_fsdp_states:

        for attr_name in HOMOGENEOUS_ATTR_NAMES:

            _p_assert(

                hasattr(fsdp_state, attr_name),

                f"FSDP state missing attribute {attr_name}",

            )

            attr_name_to_values[attr_name].add(getattr(fsdp_state, attr_name))

        if fsdp_state is root_state:

            continue

                                                                         

                                                                       

                                    

        _p_assert(

            fsdp_state._is_root is None or not fsdp_state._is_root,

            "Non-root FSDP instance's `_is_root` should not have been "

            "set yet or should have been set to `False`",

        )

        fsdp_state._is_root = False

        fsdp_state._unshard_stream = root_state._unshard_stream

        fsdp_state._post_backward_stream = root_state._post_backward_stream

        fsdp_state._pre_unshard_stream = root_state._pre_unshard_stream

        fsdp_state._all_reduce_stream = root_state._all_reduce_stream

        fsdp_state._default_stream = root_state._default_stream

        fsdp_state._exec_order_data = root_state._exec_order_data

        fsdp_state._free_event_queue = root_state._free_event_queue

        if fsdp_state._fsdp_extension is not None:

            fsdp_state._fsdp_extension.compute_stream = root_state._default_stream

        handle = fsdp_state._handle

        if handle:

            handle.init_flat_param_attributes()

    for attr_name, attr_values in attr_name_to_values.items():

        if len(attr_values) != 1:

            raise ValueError(

                f"Expects one homogeneous value for {attr_name} but got {attr_values}"

            )





@no_type_check

def _init_streams(

    state: _FSDPState,

) -> None:

    

    assert state._is_root

    assert state._device_handle.is_available()

    uses_hybrid_sharding = any(

        fsdp_state.sharding_strategy in HYBRID_SHARDING_STRATEGIES

        for fsdp_state in state._all_fsdp_states

    )

                                                                               

                                                  

    high_priority = -1 if state.limit_all_gathers and uses_hybrid_sharding else 0

                                    

    state._default_stream = state._device_handle.current_stream()

    if state._fsdp_extension is not None:

                                                      

        state._fsdp_extension.compute_stream = state._default_stream



                                                                               

                                            

    state._unshard_stream = state._device_handle.Stream(priority=high_priority)

                                                                               

                 

    state._post_backward_stream = state._device_handle.Stream(priority=high_priority)

                                                                         

                                                                    

    state._pre_unshard_stream = state._device_handle.Stream(priority=high_priority)

                                                              

    state._all_reduce_stream = (

        state._device_handle.Stream() if uses_hybrid_sharding else state._default_stream

    )





@no_type_check

def _unshard(

    state: _FSDPState,

    handle: FlatParamHandle,

    unshard_stream: torch.Stream,

    pre_unshard_stream: torch.Stream,

) -> None:

    

    if not handle:

        return

    with state._device_handle.stream(pre_unshard_stream):

        ran_pre_unshard = handle.pre_unshard()

    if ran_pre_unshard:

        unshard_stream.wait_stream(pre_unshard_stream)

    if state.limit_all_gathers:

        event = state._free_event_queue.dequeue_if_needed()

        if event:

            with torch.profiler.record_function(

                "FullyShardedDataParallel.rate_limiter"

            ):

                event.synchronize()

    with state._device_handle.stream(unshard_stream):

        handle.unshard()

        handle.post_unshard()





@no_type_check

def _reshard(

    state: _FSDPState,

    handle: FlatParamHandle,

    free_unsharded_flat_param: bool,

):

    

    handle.reshard(free_unsharded_flat_param)

    if state.limit_all_gathers and free_unsharded_flat_param:

        if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

                                                                           

                                                             

            free_event = state._device_handle.Event()

            free_event.record()

            state._free_event_queue.enqueue(free_event)

    handle.post_reshard()

                                                                            

                                                

    handle._prefetched = False





def _unshard_grads(

    handle: Optional[FlatParamHandle],

) -> None:

    if handle:

        handle.unshard_grad()





def _reshard_grads(

    handle: Optional[FlatParamHandle],

) -> None:

    if handle:

        handle.reshard_grad()





@no_type_check

def _pre_forward(

    state: _FSDPState,

    handle: Optional[FlatParamHandle],

    unshard_fn: Callable,

    module: nn.Module,

    args: tuple[Any, ...],

    kwargs: dict[str, Any],

) -> tuple[tuple[Any, ...], dict[str, Any]]:

    

    with torch.profiler.record_function("FullyShardedDataParallel._pre_forward"):

                                                                         

                            

        if handle and handle._training_state == HandleTrainingState.BACKWARD_PRE:

                                                                            

                                                                              

                                                                              

                                

            return args, kwargs

        state.training_state = TrainingState.FORWARD_BACKWARD

        state._exec_order_data.record_pre_forward(handle, module.training)

        if handle:

            handle._training_state = HandleTrainingState.FORWARD

        if unshard_fn is not None:

            unshard_fn(state, handle)

                                                                                   

                                                                                

                                   

        _register_post_backward_hook(state, handle)

                                                                  

                                                    

        if handle and handle._offload_params and handle.flat_param._cpu_grad is None:

            handle.flat_param._cpu_grad = torch.zeros_like(

                handle.flat_param._local_shard, device=torch.device("cpu")

            ).pin_memory()



        should_cast_forward_inputs = (

            state._handle and not state._handle._force_full_precision

        )



        if should_cast_forward_inputs and state.mixed_precision.cast_forward_inputs:

                                                                         

            input_dtype: Optional[torch.dtype] = state.mixed_precision.param_dtype

            args, kwargs = _cast_forward_inputs(input_dtype, *args, **kwargs)

        _register_post_backward_reshard_only_hook(state, handle, args, kwargs)

        return args, kwargs





@no_type_check

def _pre_forward_unshard(

    state: _FSDPState,

    handle: Optional[FlatParamHandle],

) -> None:

    

    if not handle:

        return

                                                                        

                        

    if not handle._prefetched:

        _unshard(state, handle, state._unshard_stream, state._pre_unshard_stream)

    handle._needs_pre_forward_unshard = False

                             

    if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

        current_stream = state._device_handle.current_stream()

        if state._unshard_event is not None:

            current_stream.wait_event(state._unshard_event)

            state._unshard_event = None

        else:

            current_stream.wait_stream(state._unshard_stream)

    with torch.profiler.record_function(

        "FullyShardedDataParallel._pre_forward_prefetch"

    ):

        _prefetch_handle(state, handle, _PrefetchMode.FORWARD)





@no_type_check

def _post_forward(

    state: _FSDPState,

    handle: Optional[FlatParamHandle],

    reshard_fn: Callable,

    module: nn.Module,

    input: Any,

    output: Any,

) -> Any:

    

    with torch.profiler.record_function("FullyShardedDataParallel._post_forward"):

                                                                          

                            

        if handle and handle._training_state == HandleTrainingState.BACKWARD_PRE:

            return output



        state._exec_order_data.record_post_forward(handle)

        if reshard_fn is not None:

            reshard_fn(state, handle)

                                                                            

                                          

        output = _register_pre_backward_hooks(state, module, output, handle)

        state.training_state = TrainingState.IDLE

        if handle:

            handle._training_state = HandleTrainingState.IDLE

        return output





@no_type_check

def _post_forward_reshard(

    state: _FSDPState,

    handle: FlatParamHandle,

) -> None:

    

    if not handle:

        return

                                                                            

                                                                    

                                               

    free_unsharded_flat_param = (

        not state._is_root

        and handle._sharding_strategy in RESHARD_AFTER_FORWARD_HANDLE_STRATEGIES

    )

    _reshard(state, handle, free_unsharded_flat_param)





@no_type_check

def _root_pre_forward(

    state: _FSDPState,

    module: nn.Module,

    args,

    kwargs,

) -> None:

    

    with torch.profiler.record_function("FullyShardedDataParallel._root_pre_forward"):

        _lazy_init(state, module)

        _p_assert(state._is_root is not None, "Expects a root FSDP to have been set")

        if not state._is_root:

                                                                                      

                                                                              

                                                                                           

                                                                                        

                                                                                             

                                                   

            if _is_composable(state):

                return _root_cast_forward_input(state, module, args, kwargs)

            return args, kwargs



                                                                                                                 

                                                                                                      

                              

        handle = state._handle

        if handle:

            should_cast_buffers_to_full_prec = handle._force_full_precision

        else:

                                                                             

                                                                              

                        

            handles = traversal_utils._get_fsdp_handles(module)

            should_cast_buffers_to_full_prec = any(

                handle._force_full_precision for handle in handles

            )



        if should_cast_buffers_to_full_prec:

            _cast_buffers_to_dtype_and_device(

                buffers=dict(module.named_buffers()).values(),

                buffer_dtypes=list(state._buffer_name_to_orig_dtype.values()),

                device=state.compute_device,

            )

                                                                                        

                                                                                           

                                    

            state._needs_buffer_dtype_restore_check = True

        elif getattr(state, "_needs_buffer_dtype_restore_check", False):

                                                                             

                        

            (

                buffers,

                buffer_dtypes_for_computation,

            ) = _get_buffers_and_dtypes_for_computation(state, module)

            if len(buffers) > 0 and len(buffer_dtypes_for_computation) > 0:

                if any(

                    buffer.dtype != buffer_dtype_for_computation

                    for buffer, buffer_dtype_for_computation in zip(

                        buffers, buffer_dtypes_for_computation

                    )

                ):

                                                                                

                    _cast_buffers_to_dtype_and_device(

                        buffers, buffer_dtypes_for_computation, state.compute_device

                    )

                                                                                              

            state._needs_buffer_dtype_restore_check = False



        if state.forward_prefetch:

            handles = [

                fsdp_state._handle

                for fsdp_state in state._all_fsdp_states

                if fsdp_state._handle

            ]

            for handle in handles:

                handle._needs_pre_forward_unshard = True

                handle._prefetched = False

        _wait_for_computation_stream(

            state._device_handle.current_stream(),

            state._unshard_stream,

            state._pre_unshard_stream,

        )

        _reset_flat_param_grad_info_if_needed(state._all_handles)



                                                                          

                                                                                 

                                   

        with torch.profiler.record_function("FullyShardedDataParallel._to_kwargs"):

            args_tuple, kwargs_tuple = _to_kwargs(

                args, kwargs, state.compute_device, False

            )

        args = args_tuple[0] if args_tuple else tuple()

        kwargs = kwargs_tuple[0] if kwargs_tuple else {}



        return _root_cast_forward_input(state, module, args, kwargs)





@no_type_check

def _root_cast_forward_input(

    state: _FSDPState, module: torch.nn.Module, args, kwargs

) -> tuple[Any, Any]:

    if state._handle:

        force_full_precision = not state._handle._force_full_precision

    else:

        force_full_precision = True



    should_cast_forward_inputs = (

        (module.training or not state._use_full_prec_in_eval) and force_full_precision

    ) and state.mixed_precision.cast_root_forward_inputs



    if should_cast_forward_inputs:

        input_dtype: Optional[torch.dtype] = state.mixed_precision.param_dtype

        args, kwargs = _cast_forward_inputs(input_dtype, *args, **kwargs)



    return args, kwargs





@no_type_check

def _pre_backward_hook(

    state: _FSDPState,

    module: nn.Module,

    handle: FlatParamHandle,

    grad,

    *unused: Any,

) -> Any:

    

                                                                              

                                     

    if (

        handle

        and hasattr(handle, "_ran_pre_backward_hook")

        and handle._ran_pre_backward_hook

    ):

        return grad



    with torch.profiler.record_function("FullyShardedDataParallel._pre_backward_hook"):

                                                                             

                                                                             

                                           

        if state._is_root and not state._post_backward_callback_queued:

            _register_post_backward_final_callback(state, module)

            _reset_flat_param_grad_info_if_needed(state._all_handles)

        elif handle:

            allowed_states = [TrainingState.IDLE]

            if _is_composable(state):

                allowed_states.append(TrainingState.FORWARD_BACKWARD)

            _assert_in_training_states(state, allowed_states)

        state.training_state = TrainingState.FORWARD_BACKWARD

                                                                           

                                                                             

                               

        if not handle:

            return grad

        handle._training_state = HandleTrainingState.BACKWARD_PRE



        if handle._needs_pre_backward_unshard:

                                                                           

                                     

            if not handle._prefetched:

                _unshard(

                    state,

                    handle,

                    state._unshard_stream,

                    state._pre_unshard_stream,

                )

                                     

            if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

                state._device_handle.current_stream().wait_stream(state._unshard_stream)



                                                                            

                                        

        handle._needs_pre_backward_unshard = False

        with torch.profiler.record_function(

            "FullyShardedDataParallel._pre_backward_prefetch"

        ):

            _prefetch_handle(state, handle, _PrefetchMode.BACKWARD)

        handle.prepare_gradient_for_backward()

        handle._ran_pre_backward_hook = True

        return grad





@no_type_check

@torch.no_grad()

def _post_backward_hook(

    state: _FSDPState,

    handle: FlatParamHandle,

    flat_param,

    *unused: Any,

):

    

    _log_post_backward_hook(state, handle, logger)

    flat_param = handle.flat_param

    flat_param._post_backward_called = True

    with torch.autograd.profiler.record_function(

        "FullyShardedDataParallel._post_backward_hook"

    ):

        _assert_in_training_states(state, [TrainingState.FORWARD_BACKWARD])

                                                                             

                                                                           

                                                                             

                                

        _p_assert(

            handle._training_state

            in (HandleTrainingState.BACKWARD_PRE, HandleTrainingState.BACKWARD_POST),

            f"Expects `BACKWARD_PRE` or `BACKWARD_POST` state but got {handle._training_state}",

        )

        handle._training_state = HandleTrainingState.BACKWARD_POST



        if flat_param.grad is None:

            return

        if flat_param.grad.requires_grad:

            raise RuntimeError("FSDP does not support gradients of gradients")



        _post_backward_reshard(state, handle)

        if not state._sync_gradients:

            if handle._use_orig_params:

                handle._use_unsharded_grad_views()

            return



                                                                               

                                                      

        if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

            state._post_backward_stream.wait_stream(

                state._device_handle.current_stream()

            )



        with state._device_handle.stream(state._post_backward_stream):

            autograd_computed_grad = flat_param.grad.data

            if (

                not _low_precision_hook_enabled(state)

                and flat_param.grad.dtype != handle._reduce_dtype

                                                                          

                                                                                                       

                and not handle._force_full_precision

            ):

                flat_param.grad.data = flat_param.grad.to(handle._reduce_dtype)

            if handle.uses_sharded_strategy:

                _reduce_grad(state, handle)

            else:

                _reduce_grad_no_shard(state, handle)

                                                                         

                                                                         

                                                             

            _no_dispatch_record_stream(

                autograd_computed_grad, state._post_backward_stream

            )





def _post_backward_reshard_only_hook(

    state: _FSDPState,

    handle: FlatParamHandle,

    *unused: Any,

) -> None:

    with torch.profiler.record_function(

        "FullyShardedDataParallel._post_backward_hook_reshard_only"

    ):

                                                   

                                                 

                                                            

        state.training_state = TrainingState.FORWARD_BACKWARD

        handle._training_state = HandleTrainingState.BACKWARD_POST

        _post_backward_reshard(state, handle)





def _post_backward_reshard(

    state: _FSDPState,

    handle: FlatParamHandle,

    *unused: Any,

) -> None:

    free_unsharded_flat_param = _should_free_in_backward(state, handle)

    _reshard(state, handle, free_unsharded_flat_param)



                                                                           

                                                                           

                       

    with torch.profiler.record_function(

        "FullyShardedDataParallel._post_backward_prefetch"

    ):

        _prefetch_handle(state, handle, _PrefetchMode.BACKWARD)





@no_type_check

def _should_free_in_backward(

    state: _FSDPState,

    handle: FlatParamHandle,

) -> bool:

    

    if not handle.uses_sharded_strategy:

        return False

                                                                              

                                                                          

                        

    return (

        state._sync_gradients

        or handle._sharding_strategy in RESHARD_AFTER_FORWARD_HANDLE_STRATEGIES

    )





@no_type_check

def _reduce_grad(state: _FSDPState, handle: FlatParamHandle) -> None:

    

    flat_param = handle.flat_param

    uses_hybrid_sharded_strategy = handle._sharding_strategy in (

        HandleShardingStrategy.HYBRID_SHARD,

        HandleShardingStrategy._HYBRID_SHARD_ZERO2,

    )

                                                                             

                                                                               

                                                                          

                                                                         

               

    unsharded_grad = flat_param.grad.data

    flat_param.grad = None

    padded_unsharded_grad, new_sharded_grad = _get_reduce_scatter_tensors(

        state, unsharded_grad

    )

    if state._comm_hook is None:                

        _div_if_needed(padded_unsharded_grad, state._gradient_predivide_factor)

        pg = (

            handle._fake_process_group

            if handle._use_fake_reduce

            else state.process_group

        )

        dist.reduce_scatter_tensor(

            new_sharded_grad,

            padded_unsharded_grad,

            group=pg,

        )

        if uses_hybrid_sharded_strategy:

                                     

            if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

                state._all_reduce_stream.wait_stream(state._post_backward_stream)

            with state._device_handle.stream(state._all_reduce_stream):

                                                                         

                                                                        

                                              

                _no_dispatch_record_stream(new_sharded_grad, state._all_reduce_stream)

                dist.all_reduce(new_sharded_grad, group=state._inter_node_pg)

                _div_if_needed(new_sharded_grad, state._gradient_postdivide_factor)

                grad_to_offload = _accumulate_sharded_grad(

                    state, handle, new_sharded_grad

                )

                _post_reduce_grad_callback(state, handle, grad_to_offload)

                return

        _div_if_needed(new_sharded_grad, state._gradient_postdivide_factor)

    else:

        state._comm_hook(

            state._comm_hook_state, padded_unsharded_grad, new_sharded_grad

        )

                                                                

    grad_to_offload = _accumulate_sharded_grad(state, handle, new_sharded_grad)

    _post_reduce_grad_callback(state, handle, grad_to_offload)





@no_type_check

def _get_reduce_scatter_tensors(

    state: _FSDPState, unsharded_grad: torch.Tensor

) -> tuple[torch.Tensor, torch.Tensor]:

    

    chunks = list(unsharded_grad.chunk(state.world_size))

    numel_to_pad = state.world_size * chunks[0].numel() - unsharded_grad.numel()

    padded_unsharded_grad = (

        F.pad(unsharded_grad, [0, numel_to_pad]) if numel_to_pad > 0 else unsharded_grad

    )

    new_sharded_grad = torch.empty_like(chunks[0])          

    return padded_unsharded_grad, new_sharded_grad





@no_type_check

def _accumulate_sharded_grad(

    state: _FSDPState,

    handle: FlatParamHandle,

    sharded_grad: torch.Tensor,

) -> torch.Tensor:

    

    flat_param = handle.flat_param

    _cast_grad_to_param_dtype(state, sharded_grad, flat_param)

                                                                          

                                                                         

                               

    accumulate_grad = hasattr(flat_param, "_saved_grad_shard")

    if accumulate_grad:

        _check_grad_to_accumulate(sharded_grad, flat_param._saved_grad_shard)

        flat_param._saved_grad_shard += sharded_grad

    else:

        flat_param._saved_grad_shard = sharded_grad

    grad_to_offload = flat_param._saved_grad_shard

    return grad_to_offload





@no_type_check

def _reduce_grad_no_shard(state: _FSDPState, handle: FlatParamHandle) -> None:

    

    flat_param = handle.flat_param

    if state._comm_hook is None:                

        _div_if_needed(flat_param.grad, state._gradient_predivide_factor)

        dist.all_reduce(flat_param.grad, group=state.process_group)

        _div_if_needed(flat_param.grad, state._gradient_postdivide_factor)

    else:

        state._comm_hook(state._comm_hook_state, flat_param.grad)

                                                                       

                                  

    if not handle._keep_low_precision_grads:

        _cast_grad_to_param_dtype(state, flat_param.grad, flat_param)

    grad_to_offload = flat_param.grad.data

    _post_reduce_grad_callback(state, handle, grad_to_offload)





@no_type_check

def _post_reduce_grad_callback(

    state: _FSDPState,

    handle: FlatParamHandle,

                                                        

    grad_to_offload: torch.Tensor,

):

    

    _offload_grad(state, handle, grad_to_offload)

    _post_backward_use_sharded_grad_views(handle)





@no_type_check

def _offload_grad(

    state: _FSDPState,

    handle: FlatParamHandle,

    grad_to_offload: torch.Tensor,

):

    if not handle._offload_params:

        return

                                                                               

                                              

                                                                    

                               

                                                                 

                                                                              

                                                                             

                                                                 

    non_blocking = handle.uses_sharded_strategy and not handle._has_optim_in_backward

    handle.flat_param._cpu_grad.copy_(

        grad_to_offload.detach(), non_blocking=non_blocking

    )                                              

                                                                      

                                                                        

                                          

    _no_dispatch_record_stream(grad_to_offload.data, state._post_backward_stream)





@no_type_check

def _post_backward_use_sharded_grad_views(handle: FlatParamHandle):

    if not handle._use_orig_params:

        return

                                                                               

                                             

    handle._reset_is_grad_none()

                                                                               

                                     

    handle._use_sharded_grad_views()

    if handle._has_optim_in_backward:

        handle.prepare_gradient_for_optim()

        for orig_param in handle.flat_param._params:

                                                                            

            if orig_param.grad is not None and hasattr(

                orig_param, "_in_backward_optimizers"

            ):

                                                                         

                                                                           

                                                                         

                              

                for optim in orig_param._in_backward_optimizers:

                    optim.step()



                optim.zero_grad(set_to_none=True)

        handle._reset_flat_param_grad_info_if_needed()

        if handle._offload_params:

            handle.flat_param._cpu_grad = None





def _div_if_needed(tensor: torch.Tensor, div_factor: float) -> None:

    if div_factor > 1:

        tensor.div_(div_factor)





@no_type_check

def _cast_grad_to_param_dtype(

    state: _FSDPState,

    sharded_grad: torch.Tensor,

    param: FlatParameter,

):

    

    _assert_in_training_states(state, [TrainingState.FORWARD_BACKWARD])

    if not _low_precision_hook_enabled(state) and sharded_grad.dtype != param.dtype:

        low_prec_grad_data = sharded_grad.data

        sharded_grad.data = sharded_grad.data.to(dtype=param.dtype)

                                                                           

                                                                          

                                                                        

                                                                         

                           

        _no_dispatch_record_stream(

            low_prec_grad_data, state._device_handle.current_stream()

        )





def _check_grad_to_accumulate(

    new_sharded_grad: torch.Tensor,

    accumulated_grad: torch.Tensor,

) -> None:

    _p_assert(

        accumulated_grad.shape == new_sharded_grad.shape,

        "Shape mismatch when accumulating gradients: "

        f"existing gradient shape={accumulated_grad.shape} "

        f"new gradient shape={new_sharded_grad.shape}",

    )

    _p_assert(

        accumulated_grad.device == new_sharded_grad.device,

        "Device mismatch when accumulating gradients: "

        f"existing gradient device={accumulated_grad.device} "

        f"new gradient device={new_sharded_grad.device}",

    )





@no_type_check

def _low_precision_hook_enabled(state: _FSDPState) -> bool:

    return state._comm_hook in LOW_PRECISION_HOOKS





@no_type_check

@torch.no_grad()

def _post_backward_final_callback(

    state: _FSDPState,

    module: nn.Module,

):

    

    _p_assert(

        state._is_root,

        "The post-backward callback should only be called on the root FSDP instance",

    )

    root_state = state



    if root_state._sync_gradients:

        current_stream = state._device_handle.current_stream()

                                                                                         

                                                                          

                                                                 

        current_stream.wait_stream(root_state._post_backward_stream)

        if root_state._all_reduce_stream is not current_stream:             

            current_stream.wait_stream(root_state._all_reduce_stream)

        if root_state.cpu_offload.offload_params:

                                                                               

                                                                             

                                                        

            state._device_handle.current_stream().synchronize()

    root_state._exec_order_data.next_iter()



    for fsdp_state in state._all_fsdp_states:

        _catch_all_reshard(fsdp_state)

        _finalize_params(fsdp_state)

        fsdp_state.training_state = TrainingState.IDLE

        handle = fsdp_state._handle

        if handle:

            handle._ran_pre_backward_hook = False

            handle._needs_pre_backward_unshard = False

            handle._post_forward_index = None

            handle._training_state = HandleTrainingState.IDLE

            handle._prefetched = False

                                                             

    root_state._post_backward_callback_queued = False





@no_type_check

def _catch_all_reshard(

    state: _FSDPState,

) -> None:

    

                                                                          

                     

    try:

        if state._handle:

                                                            

                                                             

            already_resharded = (

                state._handle.flat_param.data_ptr()

                == state._handle.flat_param._local_shard.data_ptr()

                                                                              

                                                                            

                                   

                and not state._handle._skipped_use_sharded_views

            )

            if already_resharded:

                return

            free_unsharded_flat_param = _should_free_in_backward(state, state._handle)

            _reshard(state, state._handle, free_unsharded_flat_param)

    except Exception as e:

        _p_assert(

            False,

            f"Got exception in the catch-all reshard for {state}: {str(e)}",

            raise_assertion_error=False,

        )

        raise e





@no_type_check

def _finalize_params(

    state: _FSDPState,

) -> None:

    

    handle = state._handle

    if not handle:

        return

    flat_param = handle.flat_param

    if torch.distributed._functional_collectives.is_torchdynamo_compiling():

        if hasattr(flat_param, "_post_backward_hook_handle"):

            pbhs_handle = flat_param._post_backward_hook_handle

            pbhs_handle.remove()

            del flat_param._post_backward_hook_handle

    else:

        if hasattr(flat_param, "_post_backward_hook_state"):

            post_backward_hook_state_len = len(flat_param._post_backward_hook_state)

            expected_post_backward_hook_state_len = int(flat_param.requires_grad) + 1

            _p_assert(

                post_backward_hook_state_len == expected_post_backward_hook_state_len,

                f"Invalid: ``_post_backward_hook_state``: {flat_param._post_backward_hook_state}",

            )

            flat_param._post_backward_hook_state[-1].remove()

            delattr(flat_param, "_post_backward_hook_state")

    if flat_param.requires_grad:

        if not state._sync_gradients:

                                                                           

                                                                           

                                                                         

                                                                   

            return

        if not handle._has_optim_in_backward:

            handle.prepare_gradient_for_optim()

        _p_assert(

            hasattr(flat_param, "_post_backward_called"),

            "Expects `_post_backward_called` to be set on the `FlatParameter`",

        )

        flat_param._post_backward_called = False





@no_type_check

def _prefetch_handle(

    state: _FSDPState,

    current_handle: Optional[FlatParamHandle],

    prefetch_mode: _PrefetchMode,

) -> None:

    

    if not current_handle:

        return

    handle = _get_handle_to_prefetch(state, current_handle)

    if not handle:

        return

                                                                        

                                                                 

    prev_training_state = handle._training_state

    if prefetch_mode == _PrefetchMode.BACKWARD:

        handle._training_state = HandleTrainingState.BACKWARD_PRE

    elif prefetch_mode == _PrefetchMode.FORWARD:

        handle._training_state = HandleTrainingState.FORWARD

    else:

        raise ValueError(f"Invalid prefetch mode on rank {state.rank}: {prefetch_mode}")

                                                                     

                                                                

    _unshard(state, handle, state._unshard_stream, state._pre_unshard_stream)

    handle._training_state = prev_training_state

    handle._prefetched = True





@no_type_check

def _get_handle_to_prefetch(

    state: _FSDPState,

    current_handle: FlatParamHandle,

) -> FlatParamHandle:

    

    training_state = _get_training_state(current_handle)

    valid_training_states = (

        HandleTrainingState.BACKWARD_PRE,

        HandleTrainingState.BACKWARD_POST,

        HandleTrainingState.FORWARD,

    )

    _p_assert(

        training_state in valid_training_states,

        f"Prefetching is only supported in {valid_training_states} but "

        f"currently in {training_state}",

    )

    eod = state._exec_order_data

    target_handle: Optional[FlatParamHandle] = None

    if (

        training_state == HandleTrainingState.BACKWARD_PRE

        and state.backward_prefetch == BackwardPrefetch.BACKWARD_PRE

    ) or (

        training_state == HandleTrainingState.BACKWARD_POST

        and state.backward_prefetch == BackwardPrefetch.BACKWARD_POST

    ):

        target_handle_candidate = eod.get_handle_to_backward_prefetch(current_handle)

        if (

            target_handle_candidate

            and target_handle_candidate._needs_pre_backward_unshard

            and not target_handle_candidate._prefetched

        ):

            target_handle = target_handle_candidate

        else:

            target_handle = None

    elif training_state == HandleTrainingState.FORWARD and state.forward_prefetch:

        target_handle_candidate = eod.get_handle_to_forward_prefetch(current_handle)

        if (

            target_handle_candidate

            and target_handle_candidate._needs_pre_forward_unshard

            and not target_handle_candidate._prefetched

        ):

            target_handle = target_handle_candidate

        else:

            target_handle = None



    return target_handle





def _get_training_state(

    handle: FlatParamHandle,

) -> HandleTrainingState:

    

    _p_assert(handle, "Expects a non-empty handle")

    return handle._training_state





@no_type_check

def _register_pre_forward_hook(

    state: _FSDPState,

    module: nn.Module,

) -> None:

    

    for forward_handle in state._pre_forward_handles:

        forward_handle.remove()

    state._pre_forward_handles.clear()

    module_param_handle = state._fully_sharded_module_to_handle.get(module, None)

    hook = functools.partial(

        _pre_forward, state, module_param_handle, _pre_forward_unshard

    )

    state._pre_forward_handles.append(

        module.register_forward_pre_hook(hook, prepend=True, with_kwargs=True)

    )





@no_type_check

def _register_post_forward_hook(

    state: _FSDPState,

    module: nn.Module,

) -> None:

    

    for forward_handle in state._post_forward_handles:

        forward_handle.remove()

    state._post_forward_handles.clear()

    module_param_handle = state._fully_sharded_module_to_handle.get(module, None)

    hook = functools.partial(

        _post_forward,

        state,

        module_param_handle,

        _post_forward_reshard,

    )

    state._post_forward_handles.append(module.register_forward_hook(hook))





@no_type_check

def _register_root_pre_forward_hook(

    state: _FSDPState,

    module: nn.Module,

):

    

    for forward_handle in state._root_pre_forward_handles:

        forward_handle.remove()

    state._root_pre_forward_handles.clear()

    hook = functools.partial(_root_pre_forward, state)

    state._root_pre_forward_handles.append(

        module.register_forward_pre_hook(hook, prepend=True, with_kwargs=True)

    )





@no_type_check

def _register_pre_backward_hooks(

    state: _FSDPState,

    module: nn.Module,

    outputs: Any,

    handle: FlatParamHandle,

) -> None:

    

                                                                    

                        

    if not torch.is_grad_enabled():

        return outputs

    if state._is_root:

        state._post_backward_callback_queued = False                            



    if handle:

        handle._needs_pre_backward_unshard = False

                                                                             

                                                                      

        handle._ran_pre_backward_hook = False



    def _register_hook(t: torch.Tensor) -> torch.Tensor:

        if t.requires_grad:

            t.register_hook(

                torch.utils.hooks.unserializable_hook(

                    functools.partial(_pre_backward_hook, state, module, handle)

                )

            )

            if handle:

                handle._needs_pre_backward_unshard = True

        return t



    return _apply_to_tensors(_register_hook, outputs)





def _register_post_backward_hook(

    state: _FSDPState,

    handle: Optional[FlatParamHandle],

) -> None:

    

                                                                    

                         

    if not torch.is_grad_enabled():

        return

    if not handle:

        return

    flat_param = handle.flat_param



    if torch.distributed._functional_collectives.is_torchdynamo_compiling():

        already_registered = hasattr(flat_param, "_post_backward_hook_handle")

        if already_registered or not flat_param.requires_grad:

            return

        hook = functools.partial(_post_backward_hook, state, handle)

        hook_handle = flat_param.register_post_accumulate_grad_hook(hook)

        flat_param._post_backward_hook_handle = hook_handle                              

    else:

        already_registered = hasattr(flat_param, "_post_backward_hook_state")

        if already_registered or not flat_param.requires_grad:

            return

                                         

        temp_flat_param = flat_param.expand_as(flat_param)

        _p_assert(

            temp_flat_param.grad_fn is not None,

            "The `grad_fn` is needed to access the `AccumulateGrad` and "

            "register the post-backward hook",

        )

        acc_grad = temp_flat_param.grad_fn.next_functions[0][0]                            

        assert acc_grad is not None

        hook_handle = acc_grad.register_hook(

            functools.partial(_post_backward_hook, state, handle)

        )

        flat_param._post_backward_hook_state = (acc_grad, hook_handle)                              





def _register_post_backward_reshard_only_hook(

    state: _FSDPState,

    handle: Optional[FlatParamHandle],

    args: tuple[Any, ...],

    kwargs: dict[str, Any],

) -> None:

    

                                                                    

                         

    if not torch.is_grad_enabled():

        return

                                                                          

                                                 

    inp_tensors: Optional[list[torch.Tensor]] = None

    if not handle:

        return

    flat_param = handle.flat_param



    if torch.distributed._functional_collectives.is_torchdynamo_compiling():

        already_registered = hasattr(flat_param, "_post_backward_hook_handle")

    else:

        already_registered = hasattr(flat_param, "_post_backward_hook_state")



    if already_registered or flat_param.requires_grad:

        return

    if inp_tensors is None:

        args_flat = pytree.arg_tree_leaves(*args, **kwargs)

        inp_tensors = [

            obj for obj in args_flat if torch.is_tensor(obj) and obj.requires_grad

        ]

    assert inp_tensors is not None        

    hook_handle = register_multi_grad_hook(

        inp_tensors, functools.partial(_post_backward_reshard_only_hook, state, handle)

    )

    if torch.distributed._functional_collectives.is_torchdynamo_compiling():

        flat_param._post_backward_hook_handle = hook_handle                                          

    else:

        flat_param._post_backward_hook_state = (hook_handle,)                                          





@no_type_check

def _register_post_backward_final_callback(

    state: _FSDPState, module: nn.Module

) -> None:

    

    _p_assert(

        state._is_root,

        "Only the root FSDP instance should register the post-backward callback",

    )

    if state._post_backward_callback_queued:

        return

    _assert_in_training_states(state, [TrainingState.IDLE])

                                       

    if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

        state._post_backward_callback_queued = True

        Variable._execution_engine.queue_callback(

            functools.partial(_post_backward_final_callback, state, module)

        )





def _wait_for_computation_stream(

    computation_stream: torch.Stream,

    unshard_stream: torch.Stream,

    pre_unshard_stream: torch.Stream,

):

    

                                   

    if torch.distributed._functional_collectives.is_torchdynamo_compiling():

        return

    unshard_stream.wait_stream(computation_stream)                              

                                                                             

                                                                            

                             

    pre_unshard_stream.wait_stream(computation_stream)                              





def _reset_flat_param_grad_info_if_needed(

    handles: list[FlatParamHandle],

):

    

    if not isinstance(handles, list):

        handles = [handles]

    for handle in handles:

        if handle._use_orig_params:

            handle._reset_flat_param_grad_info_if_needed()





@no_type_check

def _get_buffers_and_dtypes_for_computation(

    state: _FSDPState,

    root_module: nn.Module,

) -> tuple[list[torch.Tensor], list[Optional[torch.dtype]]]:

    

    _p_assert(state._is_root, "Expects the root to cast buffers")

    buffers: list[torch.Tensor] = []

    buffer_dtypes: list[Optional[torch.dtype]] = []

    visited_buffers: set[torch.Tensor] = set()

                                                                          

                                                        

    fsdp_states, fsdp_modules = traversal_utils._get_fsdp_states_with_modules(

        root_module

    )

    for fsdp_state, fsdp_module in zip(reversed(fsdp_states), reversed(fsdp_modules)):

        for buffer_name, buffer in fsdp_module.named_buffers():

            if buffer in visited_buffers:

                continue

            visited_buffers.add(buffer)

            if clean_tensor_name(buffer_name) in fsdp_state._ignored_buffer_names:

                continue

            buffers.append(buffer)

            buffer_dtypes.append(fsdp_state.mixed_precision.buffer_dtype)

    assert len(buffers) == len(buffer_dtypes), f"{len(buffers)} {len(buffer_dtypes)}"

    return buffers, buffer_dtypes





@no_type_check

def _get_orig_buffer_dtypes(

    state: _FSDPState,

    buffer_names: list[str],

) -> list[torch.dtype]:

    

    buffer_dtypes: list[torch.dtype] = []

    for buffer_name in buffer_names:

        _p_assert(

            buffer_name in state._buffer_name_to_orig_dtype,

            f"{buffer_name} is missing from pre-computed dict on rank "

            f"{state.rank}, which only has keys "

            f"{state._buffer_name_to_orig_dtype.keys()}",

        )

        buffer_dtypes.append(state._buffer_name_to_orig_dtype[buffer_name])

    return buffer_dtypes





def _cast_buffers_to_dtype_and_device(

    buffers: list[torch.Tensor],

    buffer_dtypes: list[Optional[torch.dtype]],

    device: torch.device,

) -> None:

    

    _p_assert(

        buffer_dtypes is None or len(buffers) == len(buffer_dtypes),

        f"Expects `buffers` and `buffer_dtypes` to have the same length if "

        f"`buffer_dtypes` is specified but got {len(buffers)} and "

        f"{len(buffer_dtypes)}",

    )

    for buffer, buffer_dtype in zip(buffers, buffer_dtypes):

        if not torch.is_floating_point(buffer) or buffer_dtype is None:

            buffer.data = buffer.to(device=device)

        else:

            buffer.data = buffer.to(device=device, dtype=buffer_dtype)

