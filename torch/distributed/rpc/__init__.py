                          

import logging

import os

import threading

import warnings

from collections.abc import Generator

from datetime import timedelta

from urllib.parse import urlparse



import torch

import torch.distributed as dist





__all__ = ["is_available"]





logger = logging.getLogger(__name__)





_init_counter = 0

_init_counter_lock = threading.Lock()





def is_available() -> bool:

    return hasattr(torch._C, "_rpc_init")





if is_available() and not torch._C._rpc_init():

    raise RuntimeError("Failed to initialize torch.distributed.rpc")





if is_available():

    _is_tensorpipe_available = hasattr(

        torch._C._distributed_rpc, "_TensorPipeRpcBackendOptionsBase"

    )



    import numbers



    import torch.distributed.autograd as dist_autograd

    from torch._C._distributed_c10d import Store

    from torch._C._distributed_rpc import (              

        _cleanup_python_rpc_handler,

        _DEFAULT_INIT_METHOD,

        _DEFAULT_RPC_TIMEOUT_SEC,

        _delete_all_user_and_unforked_owner_rrefs,

        _destroy_rref_context,

        _disable_jit_rref_pickle,

        _disable_server_process_global_profiler,

        _enable_jit_rref_pickle,

        _enable_server_process_global_profiler,

        _get_current_rpc_agent,

        _invoke_remote_builtin,

        _invoke_remote_python_udf,

        _invoke_remote_torchscript,

        _invoke_rpc_builtin,

        _invoke_rpc_python_udf,

        _invoke_rpc_torchscript,

        _is_current_rpc_agent_set,

        _reset_current_rpc_agent,

        _rref_context_get_debug_info,

        _set_and_start_rpc_agent,

        _set_profiler_node_id,

        _set_rpc_timeout,

        _UNSET_RPC_TIMEOUT,

        enable_gil_profiling,

        get_rpc_timeout,

        PyRRef,

        RemoteProfilerManager,

        RpcAgent,

        RpcBackendOptions,

        WorkerInfo,

    )



    if _is_tensorpipe_available:

        from torch._C._distributed_rpc import (              

            _DEFAULT_NUM_WORKER_THREADS,

            _TensorPipeRpcBackendOptionsBase,

            TensorPipeAgent,

        )



    from . import api, backend_registry, functions

    from .api import *                   

    from .backend_registry import BackendType

    from .options import TensorPipeRpcBackendOptions              

    from .server_process_global_profiler import _server_process_global_profile



    rendezvous_iterator: Generator[tuple[Store, int, int], None, None]



    __all__ += ["init_rpc", "BackendType", "TensorPipeRpcBackendOptions"]

    __all__ = __all__ + api.__all__ + backend_registry.__all__                 



    def init_rpc(

        name,

        backend=None,

        rank=-1,

        world_size=None,

        rpc_backend_options=None,

    ):

        

        torch._C._log_api_usage_once("torch.distributed.init_rpc")

        if backend is not None and not isinstance(

            backend, backend_registry.BackendType

        ):

            raise TypeError("Argument backend must be a member of BackendType")



        if rpc_backend_options is not None and not isinstance(

            rpc_backend_options, RpcBackendOptions

        ):

            raise TypeError(

                "Argument rpc_backend_options must be an instance of RpcBackendOptions"

            )



                                                    

        if backend is None and rpc_backend_options is not None:

            for candidate_backend in BackendType:

                if isinstance(

                    rpc_backend_options,

                    type(

                        backend_registry.construct_rpc_backend_options(

                            candidate_backend

                        )

                    ),

                ):

                    backend = candidate_backend

                    break

            else:

                raise TypeError(

                    f"Could not infer backend for options {rpc_backend_options}"

                )

                                                                                                      

            if backend != BackendType.TENSORPIPE:                              

                logger.warning(

                    "RPC was initialized with no explicit backend but with options "                              

                    "corresponding to %(backend)s, hence that backend will be used "

                    "instead of the default BackendType.TENSORPIPE. To silence this "

                    "warning pass `backend=%(backend)s` explicitly.",

                    {"backend": backend},

                )



        if backend is None:

            backend = BackendType.TENSORPIPE                              



        if rpc_backend_options is None:

                                                             

            rpc_backend_options = backend_registry.construct_rpc_backend_options(

                backend

            )



                                                                 

        if not world_size:

                                                                                                

                                                                     

            store = dist._create_store_from_options(rpc_backend_options, rank)

        else:

                                                                               

                                                                              

                            

            global rendezvous_iterator

            rendezvous_iterator = dist.rendezvous(

                rpc_backend_options.init_method, rank=rank, world_size=world_size

            )

            store, _, _ = next(rendezvous_iterator)

                                  

        store.set_timeout(timedelta(seconds=rpc_backend_options.rpc_timeout))



                                                                

        with _init_counter_lock:

            global _init_counter

            store = dist.PrefixStore(str(f"rpc_prefix_{_init_counter}"), store)

            _init_counter += 1



                                                                               

                                                                            

                                                                                

                                                                

                                                                           

                                                      

        dist_autograd._init(rank)



        _set_profiler_node_id(rank)

                         

        _init_rpc_backend(backend, store, name, rank, world_size, rpc_backend_options)



    def _validate_rpc_args(backend, store, name, rank, world_size, rpc_backend_options):

        type_mapping = {

            backend: backend_registry.BackendType,

            store: dist.Store,

            name: str,

            rank: numbers.Integral,

                                                        

            world_size: (numbers.Integral, type(None)),

            rpc_backend_options: RpcBackendOptions,

        }

        for arg, arg_type in type_mapping.items():

            if not isinstance(arg, arg_type):                          

                raise RuntimeError(

                    f"Argument {arg} must be of type {arg_type} but got type {type(arg)}"

                )



    def _init_rpc_backend(

        backend=BackendType.TENSORPIPE,                              

        store=None,

        name=None,

        rank=-1,

        world_size=None,

        rpc_backend_options=None,

    ):

        _validate_rpc_args(backend, store, name, rank, world_size, rpc_backend_options)



        if _is_current_rpc_agent_set():

            raise RuntimeError("RPC is already initialized")



                         

        rpc_agent = backend_registry.init_backend(

            backend,

            store=store,

            name=name,

            rank=rank,

            world_size=world_size,

            rpc_backend_options=rpc_backend_options,

        )



        api._init_rpc_states(rpc_agent)



    @api._require_initialized

    def _get_debug_info():

        info = _rref_context_get_debug_info()

        info.update(api._get_current_rpc_agent().get_debug_info())

        info.update(dist_autograd._get_debug_info())

        return info

