                          

import logging

import pdb

import sys

import traceback

import typing

from datetime import timedelta



import torch





log = logging.getLogger(__name__)





def is_available() -> bool:

    

    return hasattr(torch._C, "_c10d_init")





if is_available() and not torch._C._c10d_init():

    raise RuntimeError("Failed to initialize torch.distributed")



                                                           

DistError = torch._C._DistError

DistBackendError = torch._C._DistBackendError

DistNetworkError = torch._C._DistNetworkError

DistStoreError = torch._C._DistStoreError

QueueEmptyError = torch._C._DistQueueEmptyError



if is_available():

    from torch._C._distributed_c10d import (

        _broadcast_coalesced,

        _compute_bucket_assignment_by_size,

        _ControlCollectives,

        _DEFAULT_FIRST_BUCKET_BYTES,

        _make_nccl_premul_sum,

        _register_builtin_comm_hook,

        _register_comm_hook,

        _StoreCollectives,

        _test_python_store,

        _verify_params_across_processes,

        Backend as _Backend,

        BuiltinCommHookType,

        DebugLevel,

        FileStore,

        get_debug_level,

        GradBucket,

        Logger,

        PrefixStore,

        ProcessGroup as ProcessGroup,

        Reducer,

        set_debug_level,

        set_debug_level_from_env,

        Store,

        TCPStore,

        Work as _Work,

    )



    class _DistributedPdb(pdb.Pdb):

        



        def interaction(self, *args, **kwargs):

            _stdin = sys.stdin

            try:

                sys.stdin = open("/dev/stdin")

                pdb.Pdb.interaction(self, *args, **kwargs)

            finally:

                sys.stdin = _stdin



    _breakpoint_cache: dict[int, typing.Any] = {}



    def breakpoint(rank: int = 0, skip: int = 0, timeout_s=3600):

        

        if skip > 0:

            key = hash(str(traceback.format_exc()))

            counter = _breakpoint_cache.get(key, 0) + 1

            _breakpoint_cache[key] = counter

            if counter <= skip:

                log.warning("Skip the breakpoint, counter=%d", counter)

                return



                                                                                  

        if timeout_s is not None:

            for group in torch.distributed.distributed_c10d._pg_map:

                torch.distributed.distributed_c10d._set_pg_timeout(

                    timedelta(seconds=timeout_s), group

                )



        if get_rank() == rank:

            pdb = _DistributedPdb()

            pdb.message(

                "\n!!! ATTENTION !!!\n\n"

                f"Type 'up' to get to the frame that called dist.breakpoint(rank={rank})\n"

            )

            pdb.set_trace()

                                                                                      

                                                                   

        meta_in_tls = torch._C._meta_in_tls_dispatch_include()

        guard = torch._C._DisableTorchDispatch()                              

        torch._C._set_meta_in_tls_dispatch_include(False)

        try:

            barrier()

        finally:

            torch._C._set_meta_in_tls_dispatch_include(meta_in_tls)

            del guard



    if sys.platform != "win32":

        from torch._C._distributed_c10d import HashStore



    from .device_mesh import DeviceMesh, init_device_mesh



                                                              

                                                                                

           

    from .distributed_c10d import *              

    from .distributed_c10d import (

        _all_gather_base,

        _coalescing_manager,

        _CoalescingManager,

        _create_process_group_wrapper,

        _get_process_group_name,

        _rank_not_in_group,

        _reduce_scatter_base,

        _time_estimator,

        get_node_local_rank,

    )

    from .remote_device import _remote_device

    from .rendezvous import (

        _create_store_from_options,

        register_rendezvous_handler,

        rendezvous,

    )



    set_debug_level_from_env()



else:

                                    

                                                                        

                                                                 

                         

                                                               



    class _ProcessGroupStub:

        pass



    sys.modules["torch.distributed"].ProcessGroup = _ProcessGroupStub                              

