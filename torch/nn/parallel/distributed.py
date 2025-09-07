                          

import copy

import functools

import inspect

import itertools

import logging

import os

import sys

import warnings

import weakref

from collections import defaultdict, deque

from contextlib import contextmanager

from dataclasses import dataclass, fields, is_dataclass

from enum import auto, Enum

from typing import Any, Callable, Optional, TYPE_CHECKING



import torch

import torch.distributed as dist

from torch._utils import _get_device_index

from torch.autograd import Function, Variable

from torch.distributed.algorithms.join import Join, Joinable, JoinHook

from torch.nn.modules import Module

from torch.nn.parallel.scatter_gather import gather, scatter_kwargs

from torch.utils._pytree import tree_flatten, tree_unflatten





RPC_AVAILABLE = False

if dist.is_available():

    from torch.distributed.distributed_c10d import (

        _get_default_group,

        _rank_not_in_group,

        ReduceOp,

    )

    from torch.distributed.utils import (

        _alloc_storage,

        _cast_forward_inputs,

        _free_storage,

        _sync_module_states,

        _to_kwargs,

        _verify_param_shape_across_processes,

    )

if dist.rpc.is_available():

    RPC_AVAILABLE = True

    from torch.distributed.rpc import RRef



if TYPE_CHECKING:

    from torch.utils.hooks import RemovableHandle





__all__ = ["DistributedDataParallel"]



logger = logging.getLogger(__name__)





@dataclass

class _MixedPrecision:

    



    param_dtype: Optional[torch.dtype] = None

    reduce_dtype: Optional[torch.dtype] = None

    buffer_dtype: Optional[torch.dtype] = None

                                                                

                                                                            

                                                                               

                                         





def _cast_buffers(mixed_precision_config, root_module):

    

    for buf in root_module.buffers():

        if hasattr(buf, "_ddp_ignored") and buf._ddp_ignored:

            continue



        buf.data = buf.to(dtype=mixed_precision_config.buffer_dtype)





def _setup_mixed_precision_params(mixed_precision_config, root_module):

    

    for param in root_module.parameters():

                                                                  

        if hasattr(param, "_ddp_ignored") and param._ddp_ignored:

            continue



        if not hasattr(param, "_mp_param"):

            param._mp_param = torch.zeros_like(

                param,

                device=param.device,

                dtype=mixed_precision_config.param_dtype,

                requires_grad=param.requires_grad,

            )

            _free_storage(param._mp_param)

                                                                                    

                                                       

            param._fp_param = param.data





def _tree_flatten_with_rref(output):

    output_is_rref = RPC_AVAILABLE and isinstance(output, RRef)

    if output_is_rref:

        output_tensor_list, treespec = tree_flatten(output.local_value())

    else:

        output_tensor_list, treespec = tree_flatten(output)

                                                                     

                                                                

    return output_tensor_list, treespec, output_is_rref





def _tree_unflatten_with_rref(output, treespec, output_is_rref):

    output = tree_unflatten(output, treespec)

    if output_is_rref:

        output = RRef(output)

    return output





def _find_tensors(obj):

    

    if RPC_AVAILABLE and isinstance(obj, RRef):

                                                                            

                       

                                       

        if obj.is_owner():

            return _find_tensors(obj.local_value())

    if isinstance(obj, torch.Tensor):

        return [obj]

    if isinstance(obj, (list, tuple)):

        return itertools.chain.from_iterable(map(_find_tensors, obj))

    if isinstance(obj, dict):

        return itertools.chain.from_iterable(map(_find_tensors, obj.values()))

    if is_dataclass(obj):

        return itertools.chain.from_iterable(

            map(_find_tensors, (getattr(obj, f.name) for f in fields(obj)))

        )



    return []





def _dump_DDP_relevant_env_vars():

    relevant_env_vars = [

        "RANK",

        "LOCAL_RANK",

        "WORLD_SIZE",

        "MASTER_PORT",

        "MASTER_ADDR",

        "CUDA_VISIBLE_DEVICES",

        "GLOO_SOCKET_IFNAME",

        "GLOO_DEVICE_TRANSPORT",

        "NCCL_SOCKET_IFNAME",

        "TORCH_NCCL_BLOCKING_WAIT",

        "NCCL_DEBUG",

        "NCCL_DEBUG_SUBSYS",

        "NCCL_IB_DISABLE",

                             

        "NCCL_P2P_DISABLE",

        "NCCL_P2P_LEVEL",

        "NCCL_SHM_DISABLE",

        "NCCL_SOCKET_NTHREADS",

        "NCCL_NSOCKS_PERTHREAD",

        "NCCL_BUFFSIZE",

        "NCCL_NTHREADS",

        "NCCL_RINGS",

        "NCCL_MAX_NCHANNELS",

        "NCCL_MIN_NCHANNELS",

        "NCCL_CHECKS_DISABLE",

        "NCCL_CHECK_POINTERS",

        "NCCL_LAUNCH_MODE",

        "NCCL_IB_HCA",

        "NCCL_IB_TIMEOUT",

        "NCCL_IB_RETRY_CNT",

        "NCCL_IB_GID_INDEX",

        "NCCL_IB_SL",

        "NCCL_IB_TC",

        "NCCL_IB_AR_THRESHOLD",

        "NCCL_IB_CUDA_SUPPORT",

        "NCCL_NET_GDR_LEVEL",

        "NCCL_NET_GDR_READ",

        "NCCL_SINGLE_RING_THRESHOLD",

        "NCCL_LL_THRESHOLD",

        "NCCL_TREE_THRESHOLD",

        "NCCL_ALGO",

        "NCCL_PROTO",

        "NCCL_IGNORE_CPU_AFFINITY",

        "NCCL_DEBUG_FILE",

        "NCCL_COLLNET_ENABLE",

        "NCCL_TOPO_FILE",

        "NCCL_TOPO_DUMP_FILE",

        "TORCH_NCCL_ASYNC_ERROR_HANDLING",

    ]

    formatted_output = ""

    for var in relevant_env_vars:

        value = os.environ[var] if var in os.environ else "N/A"

        formatted_output += f"env:{var}={value}\n"

    print(formatted_output)





class _BufferCommHookLocation(Enum):

    PRE_FORWARD = auto()

    POST_FORWARD = auto()





@dataclass

class _BufferCommHook:

    buffer_comm_hook: Callable

    buffer_comm_hook_state: Any

    buffer_comm_hook_location: _BufferCommHookLocation





                                                                       

                                                     

                                                                

               

class _DDPSink(Function):

    @staticmethod

    def forward(ctx, ddp_weakref, *inputs):

                                                                              

                                             

        ctx.set_materialize_grads(False)

        ctx.ddp_weakref = ddp_weakref

        ret = inputs

        if ddp_weakref()._ddp_sink_clone:

            ret = tuple(

                inp.clone() if isinstance(inp, torch.Tensor) else inp for inp in inputs

            )

        return ret



    @staticmethod

    def backward(ctx, *grad_outputs):

                                                                        

                    

        ddp_weakref = ctx.ddp_weakref()

        reducer = ddp_weakref.reducer

        static_graph = ddp_weakref.static_graph

        delay_ar_enqueued = (

            static_graph and ddp_weakref._static_graph_delay_allreduce_enqueued

        )

        if static_graph and not delay_ar_enqueued:

            Variable._execution_engine.queue_callback(                               

                reducer._delay_all_reduce

            )

            ddp_weakref._static_graph_delay_allreduce_enqueued = True



        return (None, *grad_outputs)





class _DDPJoinHook(JoinHook):

    def __init__(self, ddp, divide_by_initial_world_size):

        

        assert isinstance(ddp, DistributedDataParallel), (

            "DDP join hook requires passing in a DistributedDataParallel "

            "instance as the state"

        )

        assert ddp.logger is not None

        ddp.logger._set_uneven_input_join()

        self.ddp = ddp

        self.ddp._divide_by_initial_world_size = divide_by_initial_world_size

        super().__init__()



    def main_hook(self):

        

        ddp = self.ddp

                                                                

        ddp.reducer._rebuild_buckets()



                                                                      

                      

                                                                     

                                                                     

        ddp._check_and_sync_module_buffers()



                                                    

        should_sync_backwards = ddp._check_global_requires_backward_grad_sync(

            is_joined_rank=True

        )

                                                                        

                                                           

                                                  

        ddp.require_forward_param_sync = should_sync_backwards

        if not should_sync_backwards:

            return



                                                                          

                        

        ddp._match_all_reduce_for_bwd_pass()



                                                                 

        if ddp.find_unused_parameters:

            ddp._match_unused_params_allreduce()



                                                                          

        ddp.reducer._push_all_rebuilt_params()



    def post_hook(self, is_last_joiner: bool):

        

        self.ddp._sync_final_model(is_last_joiner)





class DistributedDataParallel(Module, Joinable):

    



                                                                                           

    _active_ddp_module: Optional["DistributedDataParallel"] = None



    def __init__(

        self,

        module,

        device_ids=None,

        output_device=None,

        dim=0,

        broadcast_buffers=True,

        init_sync=True,

        process_group=None,

        bucket_cap_mb=None,

        find_unused_parameters=False,

        check_reduction=False,

        gradient_as_bucket_view=False,

        static_graph=False,

        delay_all_reduce_named_params=None,

        param_to_hook_all_reduce=None,

        mixed_precision: Optional[_MixedPrecision] = None,

        device_mesh=None,

        skip_all_reduce_unused_params=False,

    ):

        super().__init__()

        Joinable.__init__(self)

        self._use_python_reducer = (

            torch._dynamo.utils.get_optimize_ddp_mode() == "python_reducer"

        )

        self.logger: Optional[dist.Logger] = None

        if bool(delay_all_reduce_named_params is not None) != bool(

            param_to_hook_all_reduce is not None

        ):

            self._log_and_throw(

                ValueError,

                "delay_all_reduce_named_params and param_to_hook_all_reduce "

                "need to be set at the same time.",

            )



        if process_group and device_mesh is not None:

            raise RuntimeError(

                "Cannot specify both process_group and device_mesh arguments."

            )

        elif process_group is None and device_mesh is None:

            self.process_group = _get_default_group()

        elif device_mesh is None:

            self.process_group = process_group

        else:

            if device_mesh.ndim != 1:

                raise RuntimeError(

                    f"Only 1D device mesh is supported, but got {device_mesh}."

                )

            self.device_mesh = device_mesh

            self.process_group = device_mesh.get_group(mesh_dim=0)

            from torch.distributed.device_mesh import _mesh_resources



            root_mesh = _mesh_resources.get_root_mesh(device_mesh)

                                                            

                                                                       

            if root_mesh != device_mesh:

                                                                           

                                                                                

                                                                

                                                                          

                from torch.distributed.tensor.parallel.ddp import (

                    _pre_dp_module_transform,

                )



                _pre_dp_module_transform(module)



        self._delay_all_reduce_params = []

        if hasattr(module, "_ddp_params_and_buffers_to_ignore"):

            self.parameters_to_ignore = set(module._ddp_params_and_buffers_to_ignore)

        else:

            self.parameters_to_ignore = set()

        if delay_all_reduce_named_params is not None:

            for name, param in delay_all_reduce_named_params:

                self.parameters_to_ignore.add(name)

                self._delay_all_reduce_params.append(param)



        self._module_parameters = [

            p

            for n, p in module.named_parameters()

            if n not in self.parameters_to_ignore

        ]

        if not any(p.requires_grad for p in self._module_parameters):

            if len(self._delay_all_reduce_params):

                logger.info("Delay the AllReduce of all parameters.")

            else:

                self._log_and_throw(

                    RuntimeError,

                    "DistributedDataParallel is not needed when a module "

                    "doesn't have any parameter that requires a gradient.",

                )



        if device_ids is not None and len(device_ids) > 1:

            self._log_and_throw(

                ValueError,

                "device_ids can only be None or contain a single element.",

            )



        self.is_multi_device_module = (

            len({p.device for p in self._module_parameters}) > 1

        )

        distinct_device_types = {

            p.device.type for p in self._module_parameters if p.device is not None

        }

        if len(distinct_device_types) != 1:

            self._log_and_throw(

                ValueError,

                "DistributedDataParallel's input module must be on "

                f"the same type of devices, but input module parameters locate in {distinct_device_types}.",

            )



        self.device_type = next(iter(distinct_device_types))



        if (

            device_ids is None

            or len(device_ids) == 0                               

            or self.device_type == "cpu"

            or self.is_multi_device_module

        ):

            if device_ids or output_device:

                self._log_and_throw(

                    ValueError,

                    "DistributedDataParallel device_ids and output_device arguments "

                    "only work with single-device/multiple-device GPU modules or CPU modules, "

                    f"but got device_ids {device_ids}, output_device {output_device}, "

                    f"and module parameters { ({p.device for p in self._module_parameters}) }.",                   

                )



            self.device_ids = None

            self.output_device = None

        else:

            self.device_ids = [_get_device_index(x, True) for x in device_ids]



            if output_device is None:

                output_device = device_ids[0]



            self.output_device = _get_device_index(output_device, True)



        self.static_graph = False

        self.dim = dim

        self.module = module

        self.device = next(iter(self._module_parameters)).device

        self.broadcast_buffers = broadcast_buffers

        self.find_unused_parameters = find_unused_parameters

        self.require_backward_grad_sync = True

        self.require_forward_param_sync = True

        self.gradient_as_bucket_view = gradient_as_bucket_view

        self.mixed_precision = mixed_precision

        if self.mixed_precision is not None:

            logger.warning("Received mixed precision config %s", self.mixed_precision)



        if check_reduction:

                                                               

                                                                     

                                       

            warnings.warn(

                "The `check_reduction` argument in `DistributedDataParallel` "

                "module is deprecated. Please avoid using it.",

                FutureWarning,

                stacklevel=2,

            )



                                                                    

        for param in self._module_parameters:

            if isinstance(param, torch.nn.parameter.UninitializedParameter):

                self._log_and_throw(

                    RuntimeError,

                    "Modules with uninitialized parameters can't be used with `DistributedDataParallel`. "

                    "Run a dummy forward pass to correctly initialize the modules",

                )

                                                                    

        self.broadcast_bucket_size = int(250 * 1024 * 1024)



                               

        if bucket_cap_mb is None:

                                                 

            bucket_cap_mb = 25

            self.bucket_bytes_cap_default = True

        else:

            self.bucket_bytes_cap_default = False

        self.bucket_bytes_cap = int(bucket_cap_mb * 1024 * 1024)



                                                                            

        self.use_side_stream_for_tensor_copies = (

            os.environ.get("PYTORCH_DDP_USE_SIDE_STREAM", "1") == "1"

        )



                                                                  

        self._delay_grad_buffer: Optional[torch.Tensor] = None

        self._delay_grad_views: list[torch.Tensor] = []

        self._delay_all_reduce_all_params = False

        if len(self._delay_all_reduce_params) != 0:

            self._register_delay_all_reduce_hook(

                bucket_cap_mb=bucket_cap_mb,

                param_to_hook_all_reduce=param_to_hook_all_reduce,

                device_ids=device_ids,

            )

            if self._delay_all_reduce_all_params:

                return



        self.skip_all_reduce_unused_params = skip_all_reduce_unused_params



                                       

        parameters, expect_sparse_gradient = self._build_params_for_reducer()



                                                                       

        if init_sync:

                                       

            _verify_param_shape_across_processes(self.process_group, parameters)

                                                                                          

            _sync_module_states(

                module=self.module,

                process_group=self.process_group,

                broadcast_bucket_size=self.broadcast_bucket_size,

                src=0,

                params_and_buffers_to_ignore=self.parameters_to_ignore,

                broadcast_buffers=self.broadcast_buffers,

            )



                                                                         

        param_to_name_mapping = self._build_debug_param_to_name_mapping(parameters)



                         

        self._ddp_init_helper(

            parameters,

            expect_sparse_gradient,

            param_to_name_mapping,

            static_graph,

        )

        self._comm_hooks: list[tuple[Callable, object]] = []



        if self.mixed_precision is not None:

            _setup_mixed_precision_params(self.mixed_precision, self.module)

            _cast_buffers(self.mixed_precision, self.module)

                                                         

            self._mp_stream = torch.Stream()

            self._submodule_to_event = defaultdict(deque)                               

                                                                             

                        

            self.module.register_forward_pre_hook(

                self._root_copy_hook, prepend=False, with_kwargs=True

            )

                                                                            

                                         

            for module in self.module.modules():

                module.register_forward_pre_hook(

                    self._module_wait_for_copy_hook,

                    prepend=False,

                    with_kwargs=True,

                )

                                                                           

                                                                        

                                                                             

                                          

            from torch.distributed.algorithms.ddp_comm_hooks.mixed_precision_hooks import (

                _AllreduceUpcastHookState,

                _reducer_allreduce_and_upcast_hook,

            )



            upcast_hook_state = _AllreduceUpcastHookState(

                ddp_weakref=weakref.ref(self),

                upcast_stream=torch.Stream(),

            )

            self.register_comm_hook(

                upcast_hook_state,

                _reducer_allreduce_and_upcast_hook,

            )

                                                                             

                                                         

            self.reducer._set_mixed_precision_param_dtype(                              

                self.mixed_precision.param_dtype

            )



        self._has_rebuilt_buckets = False



        if static_graph:

            self._set_static_graph()



        self._lazy_init_ran = False



                                                                   

                                                                          

                  

        self._accum_grad_hooks: list[RemovableHandle] = []

        if self._use_python_reducer:

            torch._inductor.config._fuse_ddp_communication = True

            torch._inductor.config._fuse_ddp_bucket_size = bucket_cap_mb

                                                                           

                                         

            torch._dynamo.trace_rules.LEGACY_MOD_INLINELIST.add(

                "torch.nn.parallel.distributed"

            )

            torch._dynamo.trace_rules.get_legacy_mod_inlinelist.cache_clear()

                                               

            self._register_accum_grad_hook()



                                                  

        self._ddp_sink_clone = True



    def _register_accum_grad_hook(self):

        import torch.distributed._functional_collectives as fcol



        def compiled_accum_grad_hook(

            param,

            *,

            param_index: int,

        ):

            if not self.require_backward_grad_sync:

                return



            if param.grad is None:

                return



            if self._comm_hooks:

                for hook, state in self._comm_hooks:

                    hook(state, (param.grad, param))

            else:

                gradient = param.grad / self.process_group.size()

                gradient = fcol.all_reduce(gradient, "sum", self.process_group)

                param.grad.copy_(gradient)



        for index, param in enumerate(self._module_parameters):

            if not param.requires_grad:

                continue

            self._accum_grad_hooks.append(

                param.register_post_accumulate_grad_hook(

                    functools.partial(

                        compiled_accum_grad_hook,

                        param_index=index,

                    )

                )

            )



    def _delayed_all_reduce_hook(self, grad):

        world_size = dist.get_world_size(self.process_group)



        self._delay_grad_buffer.div_(world_size)                            

        _ = dist.all_reduce(

            self._delay_grad_buffer, group=self.process_group, async_op=True

        )

        return grad



    def _register_delay_all_reduce_hook(

        self,

        bucket_cap_mb,

        param_to_hook_all_reduce,

        device_ids,

    ):

                                   

        device = torch.device("cpu") if device_ids is None else device_ids[0]

        self._delay_grad_buffer = torch.zeros(

            sum(p.numel() for p in self._delay_all_reduce_params),

            device=device,

        )



                                     

        detached_params = [p.detach() for p in self._delay_all_reduce_params]

        dist._broadcast_coalesced(self.process_group, detached_params, bucket_cap_mb, 0)



                                                       

        param_to_hook_all_reduce.register_hook(self._delayed_all_reduce_hook)



                                             

        offset = 0

        for param in self._delay_all_reduce_params:

            grad_view = self._delay_grad_buffer[offset : (offset + param.numel())].view(

                param.shape

            )

            self._delay_grad_views.append(grad_view)

            offset = offset + param.numel()



                                                                                  

        for module_name, module in self.module.named_modules():

            for param_name, param in module.named_parameters(recurse=False):

                if param.requires_grad:

                    full_name = f"{module_name}.{param_name}"

                    if full_name not in self.parameters_to_ignore:

                                                                                         

                                                                                           

                                  

                        return

        self._delay_all_reduce_all_params = True



    def _setup_in_backward_optimizers(self):

                                                                             

                                                   

                                                                                

                                                                        

                                                                         

                                                                            

                                                 

                                                          

                                                                             

                                                                   

        if any(hasattr(p, "_in_backward_optimizers") for p in self._module_parameters):

            torch._C._log_api_usage_once("ddp.optimizer_in_backward")

                                                                              

                                                                             

                            

            param_to_handle_map = (

                dist.optim.apply_optimizer_in_backward.param_to_optim_hook_handle_map

            )

            for p in self._module_parameters:

                for handle in param_to_handle_map.get(p, []):

                    handle.remove()



                                                                             

                                             

            ddp_weakref = weakref.ref(self)

                                                                               

                     

            from torch.distributed.algorithms.ddp_comm_hooks.optimizer_overlap_hooks import (

                _apply_optim_in_backward_hook,

            )



            self.register_comm_hook(

                ddp_weakref,

                _apply_optim_in_backward_hook(

                    gradient_is_bucket_view=self.gradient_as_bucket_view

                ),

            )



            self.reducer._set_optimizer_in_backward()                              



    def _fire_reducer_autograd_hook(self, idx, *unused):

        

        self.reducer._autograd_hook(idx)                              



    def _root_copy_hook(self, *args: Any, **kwargs: Any) -> None:

        

                                                                             

                                                                             

               

        self._submodule_to_event = defaultdict(deque)                               

        with self._mp_stream:

            for submodule in self.module.modules():

                for param in submodule.parameters(recurse=False):

                                                         

                    if hasattr(param, "_ddp_ignored") and param._ddp_ignored:

                        continue

                    _alloc_storage(param._mp_param, param.size())

                                                              

                    with torch.no_grad():

                        param._mp_param.copy_(param.data)

                                                                            

                                                                             

                                                                               

                                                                                

                                                                                

                                                                           

                                                                                

                                                                            

                                     

                        if param.grad is not None:

                            param.grad.data = param.grad.to(

                                self.mixed_precision.param_dtype                            

                            )

                    param.data = param._mp_param

                copy_event = torch.Event()

                copy_event.record()

                self._submodule_to_event[submodule].append(copy_event)



    def _module_wait_for_copy_hook(

        self,

        module,

        *args: Any,

        **kwargs: Any,

    ) -> None:

        

        try:

            event = self._submodule_to_event[module].popleft()

        except IndexError:

                                                   

            return



        event.wait(stream=torch.accelerator.current_stream())

        for p in module.parameters(recurse=False):

                                                                 

            if not p.requires_grad or (hasattr(p, "_ddp_ignored") and p._ddp_ignored):

                continue

                                                                          

                                                                             

                                                     

            tmp = p.expand_as(p)

            grad_acc = tmp.grad_fn.next_functions[0][0]



            hook = grad_acc.register_hook(

                functools.partial(self._fire_reducer_autograd_hook, p._idx)

            )

            p._ddp_mp_hook_state = (grad_acc, hook)



    def _log_and_throw(self, err_type, err_msg):

        if self.logger is not None:

            self.logger.set_error_and_log(f"{str(err_type)}: {err_msg}")

        raise err_type(err_msg)



    def _ddp_init_helper(

        self,

        parameters,

        expect_sparse_gradient,

        param_to_name_mapping,

        static_graph,

    ):

        

                                                                                  

                                                 

         

                                                                             

                                            

                                                                     

                                                                        

                                                                                                

                                                                                  

         

                                                                                                       

                                                                                             

                                          

         

                                                                         

                                                                

                                                                                                             



                                                          

        if static_graph is True or self.find_unused_parameters is False:

            bucket_size_limits = [sys.maxsize]

        else:

            if self.bucket_bytes_cap_default:

                bucket_size_limits = [

                    dist._DEFAULT_FIRST_BUCKET_BYTES,

                    self.bucket_bytes_cap,

                ]

            else:

                bucket_size_limits = [self.bucket_bytes_cap]

        (

            bucket_indices,

            per_bucket_size_limits,

        ) = dist._compute_bucket_assignment_by_size(

            parameters,

            bucket_size_limits,

            expect_sparse_gradient,

        )



                                                                           

                                                                      

        if self.mixed_precision is not None:

            for i, p in enumerate(parameters):

                p._idx = i



                                                                          

                                                                      

                                                                     

        self.reducer = dist.Reducer(

            parameters,

            list(reversed(bucket_indices)),

            list(reversed(per_bucket_size_limits)),

            self.process_group,

            expect_sparse_gradient,

                                                                    

                                                                             

                                                                                

                                                                             

                                                                                 

            self.bucket_bytes_cap,

            self.find_unused_parameters,

            self.gradient_as_bucket_view,

            param_to_name_mapping,

                                                                             

                     

            (

                dist._DEFAULT_FIRST_BUCKET_BYTES

                if self.bucket_bytes_cap_default

                else self.bucket_bytes_cap

            ),

            self.skip_all_reduce_unused_params,

            self._use_python_reducer,

        )



        self.logger = dist.Logger(self.reducer)

                                                                  

                             

        self.reducer.set_logger(self.logger)



        has_sync_bn = False

        for submodule in self.module.modules():

            if isinstance(submodule, torch.nn.SyncBatchNorm):

                has_sync_bn = True

                break



                                                                    

        self.logger.set_construction_data_and_log(

            self.module.__class__.__name__,

            [] if self.device_ids is None else self.device_ids,

            -1 if self.output_device is None else self.output_device,

            self.broadcast_buffers,

            has_sync_bn,

            static_graph,

        )



                                                          

        self._passing_sync_batchnorm_handle(self.module)



    def __getstate__(self):

        self._check_default_group()

        attrs = copy.copy(self.__dict__)

        del attrs["process_group"]

        del attrs["reducer"]

        del attrs["logger"]

        return attrs



    def __setstate__(self, state):

                                                                           

        self.process_group = _get_default_group()

        super().__setstate__(state)

        self.__dict__.setdefault("require_forward_param_sync", True)

        self.__dict__.setdefault("require_backward_grad_sync", True)

        parameters, expect_sparse_gradient = self._build_params_for_reducer()

                                                                         

        param_to_name_mapping = self._build_debug_param_to_name_mapping(parameters)

                         

        self._ddp_init_helper(

            parameters,

            expect_sparse_gradient,

            param_to_name_mapping,

            self.static_graph,

        )

        if self.static_graph:

            self.reducer._set_static_graph()

            assert self.logger is not None

            self.logger._set_static_graph()



    def _build_params_for_reducer(self):

                                                                                   

        modules_and_parameters = [

            (module, parameter)

            for module_name, module in self.module.named_modules()

            for parameter in [

                param

                                                                        

                                                                              

                                                                                

                                                        

                for param_name, param in module.named_parameters(recurse=False)

                if param.requires_grad

                and f"{module_name}.{param_name}" not in self.parameters_to_ignore

            ]

        ]



                                                                               

        memo = set()

        modules_and_parameters = [

                                                         

                                                                                                

            (m, p)

            for m, p in modules_and_parameters

            if p not in memo and not memo.add(p)                                    

        ]



                                   

        parameters = [parameter for _, parameter in modules_and_parameters]



                                                            

        def produces_sparse_gradient(module):

            if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag)):

                return module.sparse

            return False



                                                                           

                                                     

        expect_sparse_gradient = [

            produces_sparse_gradient(module) for module, _ in modules_and_parameters

        ]



        self._assign_modules_buffers()



        return parameters, expect_sparse_gradient



    def _assign_modules_buffers(self):

        

                                                                                    

        named_module_buffers = [

            (buffer, buffer_name)

            for buffer_name, buffer in self.module.named_buffers()

            if buffer_name not in self.parameters_to_ignore

        ]

        self.modules_buffers = [

            buffer for (buffer, buffer_name) in named_module_buffers

        ]

                                                                           

        self.named_module_buffers = {

            buffer_name: buffer for (buffer, buffer_name) in named_module_buffers

        }



    def _build_debug_param_to_name_mapping(self, parameters):

        param_to_param_index = {parameters[i]: i for i in range(len(parameters))}

        param_set = set(parameters)

        param_index_to_param_fqn = {}

        for module_name, module in self.module.named_modules():

            for param_name, param in module.named_parameters(recurse=False):

                fqn = f"{module_name}.{param_name}"

                                                                              

                                

                if fqn not in self.parameters_to_ignore and param.requires_grad:

                    if param not in param_set:

                        self._log_and_throw(

                            ValueError,

                            f"Param with name {fqn} found in module parameters, but not DDP parameters."

                            " This indicates a bug in DDP, please report an issue to PyTorch.",

                        )

                    param_index = param_to_param_index[param]

                    param_index_to_param_fqn[param_index] = fqn



                                          

        if len(param_set) != len(param_index_to_param_fqn):

            self._log_and_throw(

                ValueError,

                (

                    "Expected param to name mapping to cover all parameters, but"

                    f" got conflicting lengths: {len(param_set)} vs "

                    f"{len(param_index_to_param_fqn)}. This indicates a bug in DDP"

                    ", please report an issue to PyTorch."

                ),

            )



        return param_index_to_param_fqn



    def _get_parameters(self, m, recurse=True):

        



        def model_parameters(m):

            ps = (

                m._former_parameters.values()

                if hasattr(m, "_former_parameters")

                else m.parameters(recurse=False)

            )

            yield from ps



        for mod in m.modules() if recurse else [m]:

            yield from model_parameters(mod)



    def _check_default_group(self):

        pickle_not_supported = False

        try:

            if self.process_group != _get_default_group():

                pickle_not_supported = True

        except RuntimeError:

            pickle_not_supported = True



        if pickle_not_supported:

            self._log_and_throw(

                RuntimeError,

                "DDP Pickling/Unpickling are only supported "

                "when using DDP with the default process "

                "group. That is, when you have called "

                "init_process_group and have not passed "

                "process_group argument to DDP constructor",

            )



    @contextmanager

    def no_sync(self):

        

        old_require_backward_grad_sync = self.require_backward_grad_sync

        self.require_backward_grad_sync = False

        try:

            yield

        finally:

            self.require_backward_grad_sync = old_require_backward_grad_sync



    @classmethod

    def _get_active_ddp_module(cls):

        

        return cls._active_ddp_module



                                                                                         

                                        

                                                                         

    @contextmanager

    @torch._disable_dynamo(recursive=False)

    def _inside_ddp_forward(self):

        DistributedDataParallel._active_ddp_module = self

        try:

            yield

        finally:

            DistributedDataParallel._active_ddp_module = None



    def _run_ddp_forward(self, *inputs, **kwargs):

        if self._use_python_reducer:

            return self.module(*inputs, **kwargs)                       

        else:

            with self._inside_ddp_forward():

                return self.module(*inputs, **kwargs)                       



    def _clear_grad_buffer(self):

                                                                                      

                                                                                    

                                                                                    

                                                                   

        if self._delay_grad_buffer is not None:

                                                                           

                                                                

            all_param_grad_none = all(

                param.grad is None for param in self._delay_all_reduce_params

            )



            for index, param in enumerate(self._delay_all_reduce_params):

                if param.grad is None:

                    param.grad = self._delay_grad_views[index]

                    if not all_param_grad_none:

                        param.grad.zero_()



            if all_param_grad_none:

                self._delay_grad_buffer.zero_()



    def _lazy_init(self):

                                                                           

                                        

        self._setup_in_backward_optimizers()

        self._lazy_init_ran = True



    def _pre_forward(self, *inputs, **kwargs):

        if self._use_python_reducer:

            return inputs, kwargs



        if not self._lazy_init_ran and not torch.compiler.is_compiling():

            self._lazy_init()



        if self._delay_all_reduce_all_params:

            return inputs, kwargs



        if torch.is_grad_enabled() and self.require_backward_grad_sync:

            assert self.logger is not None

            self.logger.set_runtime_stats_and_log()

            self.reducer.prepare_for_forward()



                                                                      

                

        work = Join.notify_join_context(self)

        if work:

            self.reducer._set_forward_pass_work_handle(

                work,

                self._divide_by_initial_world_size,                          

            )



                                                              

                                                                     

                                                             

                                                                      

                                     

                                                                       

        if torch.is_grad_enabled() and self.reducer._rebuild_buckets():

            logger.info("Reducer buckets have been rebuilt in this iteration.")

            self._has_rebuilt_buckets = True



                                                                       

                                                           

        if self._check_sync_bufs_pre_fwd():

            self._sync_buffers()



        if self._join_config.enable:

                                                                                    

            self._check_global_requires_backward_grad_sync(is_joined_rank=False)



        if self.device_ids:

            moved_inputs, moved_kwargs = _to_kwargs(

                inputs,

                kwargs,

                torch.device(self.device_type, self.device_ids[0]),

                self.use_side_stream_for_tensor_copies,

            )

            args, kwargs = moved_inputs[0], moved_kwargs[0]

                                                         

            if self.mixed_precision is not None:

                args, kwargs = _cast_forward_inputs(

                    self.mixed_precision.param_dtype,

                    *args,

                    **kwargs,

                )

            return args, kwargs

        else:

                                                         

                                                    

            if self.mixed_precision is not None:

                inputs, kwargs = _cast_forward_inputs(

                    self.mixed_precision.param_dtype,

                    *inputs,

                    **kwargs,

                )

            return inputs, kwargs



    def _post_forward(self, output):

        if self._use_python_reducer:

            return output



        if self._delay_all_reduce_all_params:

            self._clear_grad_buffer()

            return output



                                                                       

                                                           

        if self._check_sync_bufs_post_fwd():

            self._sync_buffers()



        if torch.is_grad_enabled() and self.require_backward_grad_sync:

            self.require_forward_param_sync = True

                                                                            

                                                                         

                                                                             

                                                                             

                                                                         

            if self.find_unused_parameters and not self.static_graph:

                                                                

                self.reducer.prepare_for_backward(list(_find_tensors(output)))

            else:

                self.reducer.prepare_for_backward([])

        else:

            self.require_forward_param_sync = False



                                                                               

                                                    

        if (self.find_unused_parameters and not self.static_graph) or (

            self.static_graph and not self._static_graph_delay_allreduce_enqueued

        ):

            (

                output_tensor_list,

                treespec,

                output_is_rref,

            ) = _tree_flatten_with_rref(output)

            output_placeholders: list[Optional[torch.Tensor]] = [

                None for _ in range(len(output_tensor_list))

            ]

                                                                               

                                                                     

            for i, output in enumerate(output_tensor_list):

                if torch.is_tensor(output) and output.grad_fn is None:

                    output_placeholders[i] = output



                                                                                

                                                                             

                                                                          

                                                                         

                                                                     

            passthrough_tensor_list = _DDPSink.apply(

                weakref.ref(self),

                *output_tensor_list,

            )

            for i in range(len(output_placeholders)):

                if output_placeholders[i] is None:

                    output_placeholders[i] = passthrough_tensor_list[i]



                                                

            output = _tree_unflatten_with_rref(

                output_placeholders, treespec, output_is_rref

            )



                                                                              

        self._clear_grad_buffer()

        return output



    def forward(self, *inputs, **kwargs):

        with torch.autograd.profiler.record_function("DistributedDataParallel.forward"):

            inputs, kwargs = self._pre_forward(*inputs, **kwargs)

            output = (

                self.module.forward(*inputs, **kwargs)

                if self._delay_all_reduce_all_params

                else self._run_ddp_forward(*inputs, **kwargs)

            )

            return self._post_forward(output)



    def scatter(self, inputs, kwargs, device_ids):

        return scatter_kwargs(inputs, kwargs, device_ids, dim=self.dim)



    def to_kwargs(self, inputs, kwargs, device_id):

                     

        return _to_kwargs(

            inputs,

            kwargs,

            torch.device(self.device_type, device_id),

            self.use_side_stream_for_tensor_copies,

        )



    def gather(self, outputs, output_device):

        return gather(outputs, output_device, dim=self.dim)



    def train(self, mode=True):

        super().train(mode)

        return self



                                                                              

                                                                               

    def _check_global_requires_backward_grad_sync(self, is_joined_rank):

        if not is_joined_rank and self.require_backward_grad_sync:

            requires_sync_tensor = torch.ones(1, device=self.device)

        else:

            requires_sync_tensor = torch.zeros(1, device=self.device)



        work = dist.all_reduce(

            requires_sync_tensor, group=self.process_group, async_op=True

        )



                                                                         

                                                                          

                                                                           

                                                                            

                                  

        if is_joined_rank:

            work.wait()

            should_sync_backwards = requires_sync_tensor.item() != 0

            return should_sync_backwards

        else:

            return None                                           



                                                                              

                                                                              

    def _check_and_sync_module_buffers(self):

        if self._check_sync_bufs_pre_fwd():

            authoritative_rank = self._find_common_rank(self._distributed_rank, False)

            self._sync_module_buffers(authoritative_rank)



                                                                               

                                    

    def _sync_final_model(self, is_last_joiner):

                                                                           

                                                                             

                                                                         

        self._authoritative_rank = self._find_common_rank(

            self._distributed_rank, is_last_joiner

        )

        _sync_module_states(

            module=self.module,

            process_group=self.process_group,

            broadcast_bucket_size=self.broadcast_bucket_size,

            src=self._authoritative_rank,

            params_and_buffers_to_ignore=self.parameters_to_ignore,

            broadcast_buffers=self.broadcast_buffers,

        )



                                                                          

           

    def _match_all_reduce_for_bwd_pass(self):

        comm_work = []

                                                                         

                                                                                

                                                                               

                                       



                                                                              

                                         

        grad_buckets = self.reducer._get_zeros_like_grad_buckets()

        for grad_bucket in grad_buckets:

                                                                         

                                                                              

                                                                              

                                  

            work = self.reducer._run_comm_hook(grad_bucket)

            comm_work.append(work)

        for work in comm_work:

            work.wait()



                                                         

    def _match_unused_params_allreduce(self):

        locally_used_param_map = self.reducer._get_local_used_map()

        self.process_group.allreduce(locally_used_param_map)



    def join(

        self,

        divide_by_initial_world_size: bool = True,

        enable: bool = True,

        throw_on_early_termination: bool = False,

    ):

        

        return Join(

            [self],

            enable,

            throw_on_early_termination,

            divide_by_initial_world_size=divide_by_initial_world_size,

        )



    def join_hook(

        self,

        **kwargs,

    ):

        

        divide_by_initial_world_size = kwargs.get("divide_by_initial_world_size", True)

        return _DDPJoinHook(

            self, divide_by_initial_world_size=divide_by_initial_world_size

        )



    @property

    def join_device(self):

        return self.device



    @property

    def join_process_group(self):

        return self.process_group



    def _register_buffer_comm_hook(

        self,

        state,

        hook: Callable,

        comm_hook_location=_BufferCommHookLocation.POST_FORWARD,

    ):

        

        assert callable(hook)

        self.buffer_hook = _BufferCommHook(

            buffer_comm_hook=hook,

            buffer_comm_hook_state=state,

            buffer_comm_hook_location=comm_hook_location,

        )



    def register_comm_hook(self, state: object, hook: Callable):

        

        self._check_comm_hook(hook)

        assert self.logger is not None

        self.logger._set_comm_hook_name(hook.__qualname__)

        self._comm_hooks.append((hook, state))

        dist._register_comm_hook(self.reducer, state, hook)



    def _register_builtin_comm_hook(self, comm_hook_type):

        

        assert self.logger is not None

        self.logger._set_comm_hook_name(str(comm_hook_type))

        dist._register_builtin_comm_hook(self.reducer, comm_hook_type)



    def _register_fused_optim(self, optim: type, *args, optim_params=None, **kwargs):

        

                                                                           

                                                                                     

        from torch.distributed.algorithms._optimizer_overlap import _as_overlapped_optim



        overlapped_optim = _as_overlapped_optim(optim, optim_params, *args, **kwargs)

        try:

            overlapped_optim.register_ddp(self)

        except NotImplementedError as e:

            raise RuntimeError(

                f"{optim} does not support overlapped DDP. Please file an issue to PyTorch or the respective owner of {optim}."

            ) from e



    def _distributed_broadcast_coalesced(

        self, tensors, buffer_size, authoritative_rank=0

    ):

        dist._broadcast_coalesced(

            self.process_group, tensors, buffer_size, authoritative_rank

        )



    def _check_sync_bufs_post_fwd(self):

        return (

            self.will_sync_module_buffers()

            and hasattr(self, "buffer_hook")

            and self.buffer_hook.buffer_comm_hook_location

            == _BufferCommHookLocation.POST_FORWARD

        )



    def _check_sync_bufs_pre_fwd(self):

        return self.will_sync_module_buffers() and (

            not hasattr(self, "buffer_hook")

            or self.buffer_hook.buffer_comm_hook_location

            == _BufferCommHookLocation.PRE_FORWARD

        )



    def will_sync_module_buffers(self):

        return (

            self.require_forward_param_sync

            and self.broadcast_buffers

            and len(self.modules_buffers) > 0

        )



    def _find_common_rank(self, input_rank, rank_cond):

                                                                          

                     

        rank_to_use = torch.tensor(

            [input_rank if rank_cond else -1],

            device=self.device,

        )

        dist.all_reduce(rank_to_use, op=ReduceOp.MAX, group=self.process_group)

        if rank_to_use.item() == -1:

            self._log_and_throw(

                ValueError,

                "BUG! Expected rank_cond to be true for at least one process."

                " This indicates a bug in PyTorch, please report an issue.",

            )

        return rank_to_use.item()



    def _sync_buffers(self):

        with torch.no_grad():

                                

                                                   

                                                                           

                                                                       

                                                                     

            if self._join_config.enable:

                authoritative_rank = self._find_common_rank(

                    self._distributed_rank, True

                )

            else:

                                                                               

                authoritative_rank = 0

                                                                  

                         

            self._assign_modules_buffers()

            self._sync_module_buffers(authoritative_rank)



    def _sync_module_buffers(self, authoritative_rank):

        if not hasattr(self, "buffer_hook"):

            self._default_broadcast_coalesced(authoritative_rank=authoritative_rank)

        else:

            hook = self.buffer_hook.buffer_comm_hook

            state = self.buffer_hook.buffer_comm_hook_state

            futs = hook(state, self.named_module_buffers)

            if futs is not None:

                self.reducer._install_post_backward_futures(futs)



    def _default_broadcast_coalesced(

        self, bufs=None, bucket_size=None, authoritative_rank=0

    ):

        

        if bufs is None:

            bufs = self.modules_buffers

        if bucket_size is None:

            bucket_size = self.broadcast_bucket_size



        self._distributed_broadcast_coalesced(bufs, bucket_size, authoritative_rank)



    def _passing_sync_batchnorm_handle(self, module):

        for layer in module.modules():

            if isinstance(layer, torch.nn.modules.SyncBatchNorm):

                if self.device_type == "cpu":

                    self._log_and_throw(

                        ValueError,

                        "SyncBatchNorm layers only work with GPU modules",

                    )



    def _check_comm_hook(self, hook):

        if not callable(hook):

            self._log_and_throw(TypeError, "Communication hook must be callable.")



        sig = inspect.signature(hook)

        if (

            sig.parameters["bucket"].annotation != inspect._empty

            and sig.parameters["bucket"].annotation != dist.GradBucket

        ):

            self._log_and_throw(

                ValueError,

                "Communication hook: bucket annotation should be dist.GradBucket.",

            )



        if (

            sig.return_annotation != inspect._empty

            and sig.return_annotation != torch.futures.Future[torch.Tensor]

        ):

            self._log_and_throw(

                ValueError,

                "Communication hook: return annotation should be torch.futures.Future[torch.Tensor].",

            )



        if hook.__name__ in ["bf16_compress_hook", "bf16_compress_wrapper_hook"]:

            cuda_supported = (

                torch.version.cuda is not None

            ) or torch.version.hip is not None

            nccl_supported = (

                dist.is_available()

                and dist.is_nccl_available()

                and torch.cuda.nccl.version() >= (2, 10)

            )

            xpu_xccl_supported = (

                dist.is_available()

                and dist.is_xccl_available()

                and torch.xpu.is_available()

            )



            if not ((cuda_supported and nccl_supported) or xpu_xccl_supported):

                self._log_and_throw(

                    TypeError,

                    "BF16 all reduce communication hook required CUDA 11+ and NCCL 2.10+ or XPU and XCCL",

                )



    @property

    def _distributed_rank(self):

        return dist.get_rank(self.process_group)



    @staticmethod

    def _get_data_parallel_params(module, named_params=False):

        

        for param in (

            module.parameters() if not named_params else module.named_parameters()

        ):

            if not hasattr(param, "_ddp_ignored"):

                yield param



    @staticmethod

    def _set_params_and_buffers_to_ignore_for_model(

        module, params_and_buffers_to_ignore

    ):

        

                                                                              

                                                                              

                                                                                

        module._ddp_params_and_buffers_to_ignore = params_and_buffers_to_ignore

        for name, param in module.named_parameters():

            if name in params_and_buffers_to_ignore:

                param._ddp_ignored = True

        for name, buffer in module.named_buffers():

            if name in params_and_buffers_to_ignore:

                buffer._ddp_ignored = True



    def _get_ddp_logging_data(self):

        

        assert self.logger is not None

        ddp_logging_data = self.logger._get_ddp_logging_data()

        return {**ddp_logging_data.strs_map, **ddp_logging_data.ints_map}



    def _set_ddp_runtime_logging_sample_rate(self, sample_rate):

        

        if sample_rate < 1:

            self._log_and_throw(

                ValueError,

                "DDP runtime logging sample rate should be equal or greater than 1",

            )

        self.reducer._set_ddp_runtime_logging_sample_rate(sample_rate)



    def _set_static_graph(self):

        

                                                                    

        if self.static_graph:

            warnings.warn(

                "You've set static_graph to be True, no need to set it again."

            )

            return

        self.static_graph = True

        self._static_graph_delay_allreduce_enqueued = False

        self.reducer._set_static_graph()

        assert self.logger is not None

        self.logger._set_static_graph()

        if self.find_unused_parameters:

            warnings.warn(

                "You passed find_unused_parameters=true to DistributedDataParallel, "

                "`_set_static_graph` will detect unused parameters automatically, so "

                "you do not need to set find_unused_parameters=true, just be sure these "

                "unused parameters will not change during training loop while calling "

                "`_set_static_graph`."

            )



    def _remove_autograd_hooks(self):

        

        self.reducer._remove_autograd_hooks()



    def _check_reducer_finalized(self):

        

        self.reducer._check_reducer_finalized()



    def _set_sparse_metadata(self, global_unique_ids):

        self.reducer._set_sparse_metadata(global_unique_ids)



    def _update_process_group(self, new_process_group):

        

                                                                                    

                                                                              

                                                                                      

                  

        self._has_rebuilt_buckets = False

        self.reducer._reset_state()



        if not _rank_not_in_group(new_process_group):

            self.process_group = new_process_group

            self.reducer._update_process_group(new_process_group)



    def _set_ddp_sink_clone(self, val: bool):

        

        self._ddp_sink_clone = val

