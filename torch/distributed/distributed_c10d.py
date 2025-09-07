                          

"""Distributed Collective Communication (c10d)."""



import collections.abc

import contextlib

import ctypes

import hashlib

import io

import itertools

import logging

import os

import pickle

import sys

import time

import warnings

from collections import namedtuple

from datetime import timedelta

from typing import Any, Callable, Optional, TYPE_CHECKING, Union

from typing_extensions import deprecated



import torch

from torch._C import _DistStoreError as DistStoreError

from torch._C._distributed_c10d import (

    _DistributedBackendOptions,

    _register_process_group,

    _resolve_process_group,

    _unregister_all_process_groups,

    _unregister_process_group,

    AllgatherOptions,

    AllreduceCoalescedOptions,

    AllreduceOptions,

    AllToAllOptions,

    BarrierOptions,

    BroadcastOptions,

    DebugLevel,

    GatherOptions,

    get_debug_level,

    PrefixStore,

    ProcessGroup,

    ReduceOp,

    ReduceOptions,

    ReduceScatterOptions,

    ScatterOptions,

    Store,

    Work,

)

from torch._utils_internal import set_pytorch_distributed_envs_from_justknobs

from torch.monitor import _WaitCounter

from torch.overrides import handle_torch_function, has_torch_function

from torch.utils._typing_utils import not_none



from .c10d_logger import _exception_logger, _time_logger

from .constants import default_pg_nccl_timeout, default_pg_timeout

from .rendezvous import register_rendezvous_handler, rendezvous              





__all__ = [

    "Backend",

    "BackendConfig",

    "GroupMember",

    "P2POp",

    "all_gather",

    "all_gather_coalesced",

    "all_gather_object",

    "all_reduce",

    "all_reduce_coalesced",

    "all_to_all",

    "all_to_all_single",

    "barrier",

    "batch_isend_irecv",

    "broadcast",

    "send_object_list",

    "recv_object_list",

    "broadcast_object_list",

    "destroy_process_group",

    "gather",

    "gather_object",

    "get_backend_config",

    "get_backend",

    "get_default_backend_for_device",

    "get_rank",

    "get_world_size",

    "get_pg_count",

    "group",

    "init_process_group",

    "irecv",

    "is_gloo_available",

    "is_initialized",

    "is_mpi_available",

    "is_backend_available",

    "is_nccl_available",

    "is_torchelastic_launched",

    "is_ucc_available",

    "is_xccl_available",

    "isend",

    "monitored_barrier",

    "new_group",

    "new_subgroups",

    "new_subgroups_by_enumeration",

    "recv",

    "reduce",

    "reduce_scatter",

    "scatter",

    "scatter_object_list",

    "send",

    "supports_complex",

    "AllreduceCoalescedOptions",

    "AllreduceOptions",

    "AllToAllOptions",

    "BarrierOptions",

    "BroadcastOptions",

    "GatherOptions",

    "PrefixStore",

    "ProcessGroup",

    "ReduceOp",

    "ReduceOptions",

    "ReduceScatterOptions",

    "ScatterOptions",

    "Store",

    "DebugLevel",

    "get_debug_level",

    "Work",

    "default_pg_timeout",

    "get_group_rank",

    "get_global_rank",

    "get_process_group_ranks",

    "reduce_op",

    "all_gather_into_tensor",

    "reduce_scatter_tensor",

    "get_node_local_rank",

    "split_group",

]



_MPI_AVAILABLE = True

_NCCL_AVAILABLE = True

_GLOO_AVAILABLE = True

_UCC_AVAILABLE = True

_XCCL_AVAILABLE = True



_pickler = pickle.Pickler

_unpickler = pickle.Unpickler





                                                                                         

def _export_c_types() -> None:

    _public_types_to_change_module = [

        AllreduceCoalescedOptions,

        AllreduceOptions,

        AllToAllOptions,

        BarrierOptions,

        BroadcastOptions,

        GatherOptions,

        PrefixStore,

        ProcessGroup,

        ReduceOp,

        ReduceOptions,

        ReduceScatterOptions,

        ScatterOptions,

        Store,

        DebugLevel,

        get_debug_level,

        Work,

    ]

    for type in _public_types_to_change_module:

        type.__module__ = "torch.distributed.distributed_c10d"





_export_c_types()



try:

    from torch._C._distributed_c10d import ProcessGroupMPI



    ProcessGroupMPI.__module__ = "torch.distributed.distributed_c10d"

    __all__ += ["ProcessGroupMPI"]

except ImportError:

    _MPI_AVAILABLE = False



try:

    from torch._C._distributed_c10d import ProcessGroupNCCL



    ProcessGroupNCCL.__module__ = "torch.distributed.distributed_c10d"

    __all__ += ["ProcessGroupNCCL"]

except ImportError:

    _NCCL_AVAILABLE = False



try:

    from torch._C._distributed_c10d import _ProcessGroupWrapper, ProcessGroupGloo



    ProcessGroupGloo.__module__ = "torch.distributed.distributed_c10d"

    __all__ += ["ProcessGroupGloo"]

except ImportError:

    _GLOO_AVAILABLE = False



try:

    from torch._C._distributed_c10d import ProcessGroupUCC



    ProcessGroupUCC.__module__ = "torch.distributed.distributed_c10d"

    __all__ += ["ProcessGroupUCC"]

except ImportError:

    _UCC_AVAILABLE = False



try:

    from torch._C._distributed_c10d import ProcessGroupXCCL



    ProcessGroupXCCL.__module__ = "torch.distributed.distributed_c10d"

    __all__ += ["ProcessGroupXCCL"]

except ImportError:

    _XCCL_AVAILABLE = False



logger = logging.getLogger(__name__)



PG_WRAPPER_STORE_PREFIX = "pg_wrapper"





                                                                                   

                                                                        

                                                                    

                                                                         

                               

                                                              

                                       

def supports_complex(reduceOp: ReduceOp) -> bool:

    

    denyList = [

        ReduceOp.MAX,

        ReduceOp.MIN,

        ReduceOp.PRODUCT,

        ReduceOp.BAND,

        ReduceOp.BOR,

        ReduceOp.BXOR,

    ]

    return reduceOp not in denyList





                                 

class Backend(str):                 

    



    UNDEFINED = "undefined"

    GLOO = "gloo"

    NCCL = "nccl"

    UCC = "ucc"

    MPI = "mpi"

    XCCL = "xccl"



    _BackendPlugin = namedtuple("_BackendPlugin", ["creator_fn", "extended_api"])



    _plugins: dict[str, _BackendPlugin] = {}



    backend_list = [UNDEFINED, GLOO, NCCL, XCCL, UCC, MPI]



                                                                     

    default_device_backend_map: dict[str, str] = {

        "cpu": GLOO,

        "cuda": NCCL,

        "xpu": XCCL,

        "mps": GLOO,

    }



    backend_capability: dict[str, list[str]] = {

        GLOO: ["cpu", "cuda"],

        NCCL: ["cuda"],

        XCCL: ["xpu"],

        UCC: ["cpu", "cuda"],

        MPI: ["cpu", "cuda"],

    }



    backend_type_map: dict[str, ProcessGroup.BackendType] = {

        UNDEFINED: ProcessGroup.BackendType.UNDEFINED,

        GLOO: ProcessGroup.BackendType.GLOO,

        NCCL: ProcessGroup.BackendType.NCCL,

        XCCL: ProcessGroup.BackendType.XCCL,

        UCC: ProcessGroup.BackendType.UCC,

        MPI: ProcessGroup.BackendType.MPI,

    }



    def __new__(cls, name: str):

        

        if not isinstance(name, str):

            raise ValueError("Backend constructor parameter must be string-ish")

        value = getattr(Backend, name.upper(), Backend.UNDEFINED)



        if value == Backend.UNDEFINED:

            value = name.lower()

        return value



    @classmethod

    def register_backend(

        cls,

        name,

        func,

        extended_api=False,

        devices: Optional[Union[str, list[str]]] = None,

    ) -> None:

        

                                                                                                            

        if not hasattr(Backend, name.upper()):

            setattr(Backend, name.upper(), name.lower())

        if name.lower() not in Backend.backend_list:

            Backend.backend_list.append(name.lower())



        if devices is not None:

            for device in devices:

                if device not in Backend.default_device_backend_map:

                    Backend.default_device_backend_map[device] = name.lower()

        Backend.backend_type_map[name.lower()] = ProcessGroup.BackendType.CUSTOM



                                                          

        if devices is None:

                                                                            

                                                               

            warnings.warn(

                f"Device capability of {name} unspecified, assuming `cpu` and "

                "`cuda`. Please specify it via the `devices` argument of "

                "`register_backend`."

            )

            Backend.backend_capability[name.lower()] = ["cpu", "cuda"]

        elif isinstance(devices, str):

                                                                     

            Backend.backend_capability[name.lower()] = [devices]

        else:

            Backend.backend_capability[name.lower()] = devices



        Backend._plugins[name.upper()] = Backend._BackendPlugin(func, extended_api)





class BackendConfig:

    



    def __init__(self, backend: Backend):

        

        self.device_backend_map: dict[str, Backend] = {}

        backend = str(backend)



        if backend == Backend.UNDEFINED:

                                                                         

                                        

            device_type = torch._C._get_accelerator().type

            try:

                backend_str = Backend.default_device_backend_map[device_type]

                self.device_backend_map[device_type] = Backend(backend_str)

            except KeyError:

                raise ValueError(

                    f"We detected accelerator {device_type} on your machine. "

                    f"But we don't know which communication backend to use for this accelerator. "

                    f"Please specify the `backend` argument in the `init_process_group` call."

                ) from None

        elif backend.lower() in Backend.backend_list:

                                                                              

                                               

            supported_devices = Backend.backend_capability[backend.lower()]

            backend_val = Backend(backend)

            self.device_backend_map = dict.fromkeys(supported_devices, backend_val)

        elif ":" in backend.lower():

                                                          

                                                                   

                                                                   

                                       

            backend_str_error_message = f"""The custom backend string argument is invalid: {backend}.
                Custom backend string is an experimental feature where the backend string must be in the format:
                "<device_type1>:<backend1>,<device_type2>:<backend2>...". e.g. 'cpu:gloo,cuda:nccl'"""



                                                                          

            for device_backend_pair_str in backend.lower().split(","):

                device_backend_pair = device_backend_pair_str.split(":")

                if len(device_backend_pair) != 2:

                    raise ValueError(

                        f"Invalid device:backend pairing: \
                                     {device_backend_pair_str}. {backend_str_error_message}"

                    )

                device, backend = device_backend_pair

                if device in self.device_backend_map:

                    raise ValueError(

                        f"Duplicate device type {device} \
                                     in backend string: {backend}. {backend_str_error_message}"

                    )

                self.device_backend_map[device] = Backend(backend)

        else:

                                                                             

                                                                             

                            

            warnings.warn(

                f"Device capability of {backend} unknown, assuming `cpu` and "

                "`cuda`. You can specify it in `device:backend` format in "

                "`init_process_group` call."

            )

            backend_val = Backend(backend)

            self.device_backend_map = {

                "cpu": backend_val,

                "cuda": backend_val,

                "xpu": backend_val,

            }



        logger.info("Using backend config: %s", self.device_backend_map)



    def __repr__(self):

        

        return ",".join(

            f"{device}:{backend}" for device, backend in self.device_backend_map.items()

        )



    def get_device_backend_map(self) -> dict[str, Backend]:

        

        return self.device_backend_map





class _reduce_op:

    



    def __init__(self) -> None:

                                                                        

        for k, v in ReduceOp.RedOpType.__members__.items():

            setattr(self, k, v)

        self.__members__ = ReduceOp.RedOpType.__members__



    @deprecated(

        "`torch.distributed.reduce_op` is deprecated, "

        "please use `torch.distributed.ReduceOp` instead",

        category=FutureWarning,

    )

    def __getattribute__(self, key):

        return object.__getattribute__(self, key)





reduce_op = _reduce_op()





class P2POp:

    



    def __init__(

        self,

        op: Callable,

        tensor: torch.Tensor,

        peer: Optional[int] = None,

        group: Optional[ProcessGroup] = None,

        tag: int = 0,

        group_peer: Optional[int] = None,

    ):

        

        self.op = op

        self.tensor = tensor

        self.group = _group_or_default_group(group)

        self.peer = _canonicalize_group_rank(

            self.group, peer, group_peer, return_global=True

        )

        self.tag = tag

        self.group_peer = _canonicalize_group_rank(self.group, peer, group_peer)



    def __new__(

        cls,

        op: Callable,

        tensor: torch.Tensor,

        peer: Optional[int] = None,

        group: Optional[ProcessGroup] = None,

        tag: int = 0,

        group_peer: Optional[int] = None,

    ):

        

        _check_op(op)

        _check_single_tensor(tensor, "tensor")



        return object.__new__(cls)



    def __repr__(self):

        my_group_rank = get_rank(self.group)

        op_name = self.op.__name__

        group_name = self.group.group_name if self.group else "default_pg"

        if "send" in op_name:

            s = my_group_rank

            d = self.group_peer

        elif "recv" in op_name:

            s = self.group_peer

            d = my_group_rank

        else:

            return super().__repr__()



        return f"P2POp({op_name} pg={group_name}, group_src={s}, group_dst={d},  {self.tensor.shape}, {self.tensor.dtype})"





class _CollOp:

    



    def __init__(

        self,

        op: Callable,

        tensor: torch.Tensor,

        dst_tensor: Optional[torch.Tensor] = None,

        redop: Optional[ReduceOp] = None,

        root: Optional[int] = None,

    ):

        self.op = op

        self.tensor = tensor

        self.dst_tensor = dst_tensor

        self.redop = redop

        self.root = root





                                   

                                                                               

_pg_map: dict[ProcessGroup, tuple[str, Store]] = {}

_pg_names: dict[ProcessGroup, str] = {}

_pg_group_ranks: dict[ProcessGroup, dict[int, int]] = {}

                                                          

_pg_backend_config: dict[ProcessGroup, str] = {}

_group_count = 0

_tags_to_pg: dict[str, list[ProcessGroup]] = {}

_pg_to_tag: dict[ProcessGroup, str] = {}

_backend: Optional[str] = None





class _World:

    



    def __init__(self) -> None:

        self._default_pg = None

        self._pg_coalesce_state: dict[ProcessGroup, list[_CollOp]] = {}



    @property

    def default_pg(self) -> Optional[ProcessGroup]:

        

        return self._default_pg



    @default_pg.setter

    def default_pg(self, value) -> None:

        self._default_pg = value



    @property

    def pg_map(self) -> dict[ProcessGroup, tuple[str, Store]]:

        

        global _pg_map

        return _pg_map



    @property

    def pg_names(self) -> dict[ProcessGroup, str]:

        

        global _pg_names

        return _pg_names



    @property

    def pg_group_ranks(self) -> dict[ProcessGroup, dict[int, int]]:

        

        global _pg_group_ranks

        return _pg_group_ranks



    @property

    def pg_backend_config(self) -> dict[ProcessGroup, str]:

        

        global _pg_backend_config

        return _pg_backend_config



    @property

    def group_count(self) -> int:

        

        global _group_count

        return _group_count



    @group_count.setter

    def group_count(self, value: int) -> None:

        

        global _group_count

        _group_count = value



    @property

    def tags_to_pg(self) -> dict[str, list[ProcessGroup]]:

        global _tags_to_pg

        return _tags_to_pg



    @property

    def pg_to_tag(self) -> dict[ProcessGroup, str]:

        global _pg_to_tag

        return _pg_to_tag



    @property

    def pg_coalesce_state(self) -> dict[ProcessGroup, list[_CollOp]]:

        return self._pg_coalesce_state



    @property

    def pg_config_info(self) -> list[dict[str, Any]]:

        

        config_info: list[dict[str, Any]] = []

        default_pg_size = _get_group_size(None)

        for pg in self.pg_map.keys():

            ranks = self.pg_group_ranks[pg]

            config_info.append(

                {

                    "pg_name": self.pg_names[pg],

                    "pg_desc": pg.group_desc,

                    "backend_config": self.pg_backend_config[pg],

                    "ranks": (

                        list(ranks.keys()) if len(ranks) != default_pg_size else []

                    ),                                                                

                    "group_size": len(ranks),

                    "group_count": self.group_count,

                }

            )

        return config_info





_world = _World()

"""Holds the singleton instance of ``_World`` used by c10. Experimental extension point to override it"""





class _WorldMeta(type):

    



                                                

    @property

    def WORLD(cls) -> Optional[ProcessGroup]:

        return _world.default_pg



    @WORLD.setter

    def WORLD(cls, pg: Optional[ProcessGroup]):

        _world.default_pg = pg





class group(metaclass=_WorldMeta):

    





class GroupMember(metaclass=_WorldMeta):

    



    NON_GROUP_MEMBER = -100





def _get_default_timeout(backend: Backend) -> timedelta:

                                                              

    if backend == Backend.NCCL:

        if not isinstance(default_pg_nccl_timeout, timedelta):

                                                                                                                    

                                                                     

            warnings.warn(

                "Attempted to get default timeout for nccl backend, but NCCL support is not compiled"

            )

            return default_pg_timeout

        return default_pg_nccl_timeout

    else:

        return default_pg_timeout





def _check_valid_timeout(timeout: Any) -> None:

    if not isinstance(timeout, timedelta):

        raise TypeError(

            f"Expected timeout argument to be of type datetime.timedelta, got {timeout}"

        )





                             

_default_pg_init_method: Optional[str] = None



STORE_BASED_BARRIER_PREFIX = "store_based_barrier_key"





def _get_object_coll_device(group: Optional[ProcessGroup] = None) -> str:

    

    group = group or _get_default_group()



    if not isinstance(group, ProcessGroup):

        warnings.warn(

            f"You are using a Backend {type(group)} as a ProcessGroup. "

            "This usage is deprecated since PyTorch 2.0. Please use a public API "

            "of PyTorch Distributed instead.",

        )

                                                                            

                                                                    

                                        

        if isinstance(group, ProcessGroupGloo):

                                                  

            return "cpu"

        else:

            raise ValueError(f"Expecting a ProcessGroup, but got a {type(group)}.")



    """
    ``group._device_types`` is a property pybind that returns the devices
    ("cpu", "cuda", etc) supported by ``group``. Can be multiple if the
    ``group`` supports multiple devices.
    """

    devices = group._device_types



    if len(devices) == 1:

                                                                

        return devices[0].type

    elif len(devices) == 0:

                                                                       

                                                                            

                                                                     

        return "cpu"

    elif torch.device("cpu") in devices:

                                                                       

                                                                             

               

        return "cpu"

    else:

                                                                     

        return devices[0].type





def _get_pg_default_device(group: Optional[ProcessGroup] = None) -> torch.device:

    



    warnings.warn(

        "`_get_pg_default_device` will be deprecated, it only stays for "

        "backward-compatiblity reason. If you need to find a device for object "

        "collectives, please use `_get_object_coll_device`. If you need to query "

        "the device types supported by group, please use "

        "`_device_capability(group)`. "

    )

    group = group or _get_default_group()



    if not isinstance(group, ProcessGroup):

                                                                            

                                                                    

                                        

        warnings.warn(

            f"You are using a Backend {type(group)} as a ProcessGroup. "

            "This usage is deprecated since PyTorch 2.0. Please use a public API "

            "of PyTorch Distributed instead.",

            FutureWarning,

            stacklevel=3,

        )

                                                                        

        return torch.device("cpu")



    """
    ``group._device_types`` is a property pybind that returns the devices
    ("cpu", "cuda", etc) supported by ``group``. Can be multiple if the
    ``group`` supports multiple devices.
    """

    devices = group._device_types



    if len(devices) == 1:

                                                                

        return devices[0]

    elif len(devices) == 0:

        raise RuntimeError(

            "Default device not found, because no backend has been registered "

            "with this ProcessGroup."

        )

    else:

                                                 

        if torch.device("cpu") in devices:

            rv = torch.device("cpu")

        else:

            rv = devices[0]

        warnings.warn(

            "Multiple backends are registered with this ProcessGroup. We cannot "

            f"determine which one is the default. Returning {rv}. "

            "Please consider using other APIs."

        )

        return rv





def _device_capability(group: Optional[ProcessGroup] = None) -> list[str]:

    

    group = group or _get_default_group()

    return [device.type for device in group._device_types]





@_time_logger

def _store_based_barrier(

    rank,

    store,

    group_name,

    rendezvous_count,

    timeout,

    logging_interval=timedelta(seconds=10),

) -> None:

    

    store_key = f"{STORE_BASED_BARRIER_PREFIX}:{group_name}"

    store.add(store_key, 1)

    logger.debug("Added key: %s to store for rank: %s", store_key, rank)



                                                          

    world_size = rendezvous_count

    worker_count = store.add(store_key, 0)



    last_worker_key = f"{store_key}:last_worker"

    if worker_count == world_size:

        store.set(last_worker_key, "1")



                                                                                                      

                                                           

    logging_interval = max(logging_interval, timedelta(seconds=10 + world_size / 1000))



    start = time.time()

    while True:

        try:

                                                                                           

                                                                                    

            store.wait([last_worker_key], logging_interval)

            break

        except RuntimeError as e:

            worker_count = store.add(store_key, 0)

                                                      

            logger.debug(

                "Waiting in store based barrier to initialize process group for %s seconds"

                "rank: %s, key: %s (world_size=%s, num_workers_joined=%s, timeout=%s error=%s)",

                time.time() - start,

                rank,

                store_key,

                world_size,

                worker_count,

                timeout,

                e,

            )



            if timedelta(seconds=(time.time() - start)) > timeout:

                raise DistStoreError(              

                    "Timed out initializing process group in store based barrier on "

                    f"rank {rank}, for key: {store_key} (world_size={world_size}, "

                    f"num_workers_joined={worker_count}, timeout={timeout} error={e})"

                )



    logger.info(

        "Rank %s: Completed store-based barrier for key:%s with %s nodes.",

        rank,

        store_key,

        world_size,

    )





def _rank_not_in_group(group: Optional[ProcessGroup]) -> bool:

    

    if group is None:

        return False

    return group == GroupMember.NON_GROUP_MEMBER





def _warn_not_in_group(op_name) -> None:

    global_rank = -1 if GroupMember.WORLD is None else GroupMember.WORLD.rank()

    warnings.warn(

        f"Running {op_name} on global rank {global_rank} which does not "

        "belong to the given group."

    )





def get_group_rank(group: ProcessGroup, global_rank: int) -> int:

    

    if group is GroupMember.WORLD:

        return global_rank

    if group not in _world.pg_group_ranks:

        raise ValueError(

            f"Group {group} is not registered, please create group with torch.distributed.new_group API"

        )

    group_ranks = _world.pg_group_ranks[group]

    if global_rank not in group_ranks:

        raise ValueError(f"Global rank {global_rank} is not part of group {group}")



    return group_ranks[global_rank]





def get_global_rank(group: ProcessGroup, group_rank: int) -> int:

    

    if group is GroupMember.WORLD:

        return group_rank

    if group not in _world.pg_group_ranks:

        raise ValueError(

            f"Group {group} is not registered, please create group with torch.distributed.new_group API"

        )

    for rank, grp_rank in _world.pg_group_ranks[group].items():

        if grp_rank == group_rank:

            return rank

    raise ValueError(f"Group rank {group_rank} is not part of group {group}")





                                                          

@deprecated(

    "`torch.distributed.distributed_c10d._get_global_rank` is deprecated, "

    "please use `torch.distributed.distributed_c10d.get_global_rank` instead",

    category=FutureWarning,

)

def _get_global_rank(group, rank) -> int:

    

    return get_global_rank(group, rank)





def get_process_group_ranks(group: Optional[ProcessGroup]) -> list[int]:

    

    return list(_world.pg_group_ranks[group or _get_default_group()].keys())





def _get_group_size(group) -> int:

    

    if group is GroupMember.WORLD or group is None:

        default_pg = _get_default_group()

        return default_pg.size()

    return group.size()





def _get_group_size_by_name(group_name: str) -> int:

    group = _resolve_process_group(group_name)

    return group.size()





def _resolve_group_name_by_ranks_and_tag(ranks: list[int], tag: str) -> str:

                                                                          

                                                              

    group = _find_pg_by_ranks_and_tag(tag, ranks)

    if group is None:

        raise ValueError("")

    return group.group_name





def _check_single_tensor(param, param_name) -> None:

    

    if not isinstance(param, torch.Tensor):

        raise TypeError(

            f"""Invalid function argument. Expected parameter `{param_name}` of type torch.Tensor
             but got {type(param)} instead."""

        )





def _check_tensor_list(param, param_name) -> None:

    

    if not isinstance(param, list):

        raise TypeError(

            f"""Invalid function argument. Expected parameter `{param_name}` of type List[torch.Tensor]
             but got {type(param)} instead."""

        )

    elif not all(isinstance(p, torch.Tensor) for p in param):

        raise TypeError(

            f"""Invalid function argument. Expected parameter `{param_name}` of type List[torch.Tensor]
             but got {type(param)} with elements of type {[type(p) for p in param]}."""

        )





def _group_or_default_group(group: Optional[ProcessGroup] = None) -> ProcessGroup:

    if group is None or group is GroupMember.WORLD:

        group = _get_default_group()

    return group





def _canonicalize_group_rank(

    group: ProcessGroup,

    global_rank: Optional[int] = None,

    group_rank: Optional[int] = None,

    return_global: bool = False,

) -> int:

    



    if group_rank is not None:

        if global_rank is not None:

            raise ValueError("Can't specify both group_rank and global_rank")

        if return_global:

            return get_global_rank(group, group_rank)

    else:

        if global_rank is None:

            raise ValueError("Must specify global_rank or group_rank")

        if return_global:

            return global_rank

        group_rank = get_group_rank(group, global_rank)

    return group_rank





def _check_not_self_rank(group: ProcessGroup, rank: int, rank_type: str):

    if group.rank() == rank:

        raise ValueError(

            f"Invalid {rank_type} rank: {rank_type} rank should not be the same as "

            "the rank of the current process."

        )





def _as_iterable(obj) -> collections.abc.Iterable:

    return obj if isinstance(obj, list) else (obj,)





def _ensure_all_tensors_same_dtype(*tensors) -> None:

    last_dtype = None

    for tensor in itertools.chain.from_iterable(map(_as_iterable, tensors)):

        tensor_dtype = tensor.dtype

                                                        

        if tensor_dtype.is_complex:

            tensor_dtype = (

                torch.float32 if tensor_dtype == torch.complex64 else torch.complex128

            )



        if last_dtype is None:

            last_dtype = tensor_dtype

        else:

            if last_dtype != tensor_dtype:

                raise ValueError(

                    "Invalid usage of tensors with different dtypes"

                    f"Found {last_dtype} and  {tensor.dtype}"

                )





def _check_op(op) -> None:

    

    if op not in [isend, irecv]:

        raise ValueError(

            "Invalid ``op``. Expected ``op`` "

            "to be of type ``torch.distributed.isend`` or "

            "``torch.distributed.irecv``."

        )





def _check_p2p_op_list(p2p_op_list) -> None:

    

    if not isinstance(p2p_op_list, list) or not all(

        isinstance(p2p_op, P2POp) for p2p_op in p2p_op_list

    ):

        raise ValueError(

            "Invalid ``p2p_op_list``. Each op is expected to "

            "to be of type ``torch.distributed.P2POp``."

        )



    group = p2p_op_list[0].group

    if not all(group == p2p_op.group for p2p_op in p2p_op_list):

        raise ValueError("All ops need to use the same group.")





def is_mpi_available() -> bool:

    

    return _MPI_AVAILABLE





def is_nccl_available() -> bool:

    

    return _NCCL_AVAILABLE





def is_gloo_available() -> bool:

    

    return _GLOO_AVAILABLE





def is_ucc_available() -> bool:

    

    return _UCC_AVAILABLE





def is_xccl_available() -> bool:

    

    return _XCCL_AVAILABLE





def is_backend_available(backend: str) -> bool:

    

                                                                                                          

    available_func = getattr(torch.distributed, f"is_{backend.lower()}_available", None)

    if available_func:

        return available_func()



    return backend.lower() in Backend.backend_list





def is_initialized() -> bool:

    

    return GroupMember.WORLD is not None





def is_torchelastic_launched() -> bool:

    

    return os.getenv("TORCHELASTIC_RUN_ID") is not None





def _is_barrier_after_init() -> int:

                                                                            

                                                                         

                                                     

                                                     

    return int(os.getenv("TORCH_DIST_INIT_BARRIER", "0"))





def _get_default_group() -> ProcessGroup:

    

    if not is_initialized():

        raise ValueError(

            "Default process group has not been initialized, "

            "please make sure to call init_process_group."

        )

    if TYPE_CHECKING:

        return not_none(GroupMember.WORLD)

    else:

        return GroupMember.WORLD





def _get_default_store() -> Store:

    

    if not is_initialized():

        raise ValueError(

            "Default process group has not been initialized, "

            "please make sure to call init_process_group."

        )

    default_pg = _get_default_group()

    _, default_store = _world.pg_map[default_pg]

    return default_store





def _update_default_pg(pg) -> None:

    _world.default_pg = pg

    rank = pg.rank() if pg is not None and pg != GroupMember.NON_GROUP_MEMBER else -1

    torch._C._distributed_c10d._set_global_rank(rank)





def get_backend_config(group: Optional[ProcessGroup] = None) -> str:

    

    pg = group or _get_default_group()

    if _rank_not_in_group(pg):

        raise ValueError("Invalid process group specified")

    backend_config = _world.pg_backend_config.get(pg)

    return str(not_none(backend_config))





def get_backend(group: Optional[ProcessGroup] = None) -> Backend:

    

    pg = group or _get_default_group()

    if _rank_not_in_group(pg):

        raise ValueError("Invalid process group specified")



    pg_store = _world.pg_map.get(pg, None)

    if pg_store is None:

        raise ValueError(

            f"Process group {pg} is not initialized in the world group map. Please initialize the group first."

        )



    return Backend(not_none(pg_store)[0])





def get_default_backend_for_device(device: Union[str, torch.device]) -> str:

    

    if isinstance(device, torch.device):

        device_str = device.type

    else:

        device_str = torch.device(device).type



    backend = Backend.default_device_backend_map.get(device_str)

    if backend is None:

        raise ValueError(f"Default backend not registered for device : {device}")



    return backend





def _get_process_group_uid(pg: ProcessGroup) -> int:

    backend = None

    try:

        backend = pg._get_backend(torch.device("cuda"))

    except RuntimeError:

        pass

    if is_nccl_available() and isinstance(backend, ProcessGroupNCCL):

        return backend.uid

    return -1





def _get_pg_config(group: Optional[ProcessGroup] = None) -> dict[str, Any]:

    

    pg = group or _get_default_group()

    return {

        "pg_name": _get_process_group_name(pg),

        "pg_desc": pg.group_desc,

        "backend_config": get_backend_config(pg),

        "pg_size": _get_group_size(pg),

        "ranks": get_process_group_ranks(pg),

    }





def _get_all_pg_configs() -> list[dict[str, Any]]:

    

    config_info: list[dict[str, Any]] = [

        _get_pg_config(pg) for pg in _world.pg_map.keys()

    ]

    return config_info





def get_pg_count() -> int:

    

    return _world.group_count





def get_node_local_rank(fallback_rank: Optional[int] = None) -> int:

    

    if "LOCAL_RANK" in os.environ:

        return int(os.environ["LOCAL_RANK"])

    elif fallback_rank is not None:

        return int(fallback_rank)

    raise RuntimeError(

        "LOCAL_RANK is not in the environment. Consider passing fallback_rank to allow `get_node_local_rank` to work, "

        "assuming you are not running in a multi-device context and want the code to run locally instead."

    )





def _add_ephemeral_timeout_for_all_pgs(timeout: timedelta) -> None:

    

    for pg in _world.pg_map.keys():

        devices = pg._device_types

        if torch.device("cuda") in devices:

            backend = pg._get_backend(torch.device("cuda"))

            if is_nccl_available() and isinstance(backend, ProcessGroupNCCL):

                backend._add_ephemeral_timeout(timeout)





def _set_pg_timeout(timeout: timedelta, group: Optional[ProcessGroup] = None) -> None:

    

    if group is None:

        group = _get_default_group()

    if _rank_not_in_group(group):

        raise ValueError("Invalid process group specified")

    assert isinstance(group, ProcessGroup)

    devices = group._device_types

    backends = set()

    if torch.device("cpu") in devices and is_gloo_available():

        backend = group._get_backend(torch.device("cpu"))

        if isinstance(backend, ProcessGroupGloo):

            backends.add(backend)

    if torch.device("cuda") in devices:

        backend = group._get_backend(torch.device("cuda"))

        if is_nccl_available() and isinstance(backend, ProcessGroupNCCL):

            backends.add(backend)                          

        elif is_gloo_available() and isinstance(backend, ProcessGroupGloo):

            backends.add(backend)                          

    if len(backends) == 0:

        warnings.warn("Set timeout is now only supported for either nccl or gloo.")

    for backend in backends:

        backend._set_default_timeout(timeout)





@_exception_logger

@_time_logger

def init_process_group(

    backend: Optional[str] = None,

    init_method: Optional[str] = None,

    timeout: Optional[timedelta] = None,

    world_size: int = -1,

    rank: int = -1,

    store: Optional[Store] = None,

    group_name: str = "",

    pg_options: Optional[Any] = None,

    device_id: Optional[Union[torch.device, int]] = None,

) -> None:

    



    global _world



    global _backend

    global _default_pg_init_method



    if GroupMember.WORLD is not None:

        raise ValueError("trying to initialize the default process group twice!")



    set_pytorch_distributed_envs_from_justknobs()



                                                                                

                                                                                

                                                                          

                                                                                 

                           

     

                                                                               

                                             

    if "torch._dynamo" in sys.modules:

        torch._dynamo.trace_rules.clear_lru_cache()



    assert (store is None) or (init_method is None), (

        "Cannot specify both init_method and store."

    )



    if store is not None:

        assert world_size > 0, "world_size must be positive if using store"

        assert rank >= 0, "rank must be non-negative if using store"

    elif init_method is None:

        init_method = "env://"



                                            

                                            

    acc = torch.accelerator.current_accelerator()



                             

    if isinstance(device_id, int):

        if acc is None:

            raise ValueError(

                "device_id is an int, but no accelerator support is found from the current compilation. "

                "Please use a different compiled version that supports your accelerator."

            )

        device_id = torch.device(acc.type, device_id)



                            

    if device_id is not None and device_id.type != "cpu":

              

        if acc is None or device_id.type != acc.type:

            raise ValueError(

                f"device_id {device_id} does not match the current compilation's accelerator support: {acc}. "

                "Please use a different compiled version that supports your accelerator."

            )

               

        if device_id.index is None:

            raise ValueError("Please use a device_id with index.")

               

        if device_id.index >= torch.accelerator.device_count():

            raise ValueError(

                f"device_id {device_id} is out of range. Please use a device index less than "

                f"the number of accelerators available: {torch.accelerator.device_count()}."

            )



    logger.info("Using device: %s", device_id)



                                                                             

                                              

                                                                     

    if backend is None and device_id is not None:

                                                                          

                            

        backend = Backend.default_device_backend_map.get(device_id.type)



                                            

                              

                                                     

    if backend is None:

        backend = "undefined"



                                        

    backend = Backend(backend)



    if timeout is None:

        timeout = _get_default_timeout(backend)



    _check_valid_timeout(timeout)



    """
    Group name is not visible to users unless they access
    internals of c10d. This means we can ignore the value
    they provide as it not exposed in a public way.
    """

    group_name = _process_group_name([], use_hashed_name=False)

    if backend == Backend.MPI:

        if world_size != -1 or rank != -1:

            warnings.warn(

                f"For MPI backend, world_size ({world_size}) and rank ({rank}) "

                "are ignored since they are assigned by the "

                "MPI runtime."

            )



        default_pg, _ = _new_process_group_helper(

            -1,

            -1,

            [],

            backend,

            Store(),                                                

            group_name,

            timeout=timeout,

            group_desc="default_pg",

        )

        _update_default_pg(default_pg)

    else:

                                 

        if store is None:

            rendezvous_iterator = rendezvous(

                not_none(init_method), rank, world_size, timeout=timeout

            )

            store, rank, world_size = next(rendezvous_iterator)

            store.set_timeout(timeout)



                                                                             

                                                                             

            store = PrefixStore("default_pg", store)



        default_pg, _ = _new_process_group_helper(

            world_size,

            rank,

            [],

            backend,

            store,

            group_name,

            backend_options=pg_options,

            timeout=timeout,

            device_id=device_id,

            group_desc="default_pg",

        )

        _update_default_pg(default_pg)



    _world.pg_group_ranks[GroupMember.WORLD] = {                       

        i: i

        for i in range(GroupMember.WORLD.size())                              

    }

    _backend = _world.pg_map[not_none(GroupMember.WORLD)][0]

    _default_pg_init_method = init_method



    old_hook = sys.excepthook

    excepthook_prefix = f"[rank{get_rank()}]"



    def _distributed_excepthook(*args):

        old_stderr = sys.stderr

        sys.stderr = buf = io.StringIO()

        try:

            old_hook(*args)

        finally:

            sys.stderr = old_stderr

        msg = buf.getvalue()

        msg = "\n".join(

            f"{excepthook_prefix}: {s}" if s != "" else "" for s in msg.split("\n")

        )

        sys.stderr.write(msg)

        sys.stderr.flush()



    sys.excepthook = _distributed_excepthook



    if _is_barrier_after_init() == 1:

                                                                                

                                                                        

                                 

                                                                              

                                                                            

                                                                          

                                                                             

                                                              

        logger.debug(

            "Performing barrier after ProcessGroup initialization since "

            "TORCH_DIST_INIT_BARRIER = 1"

        )

        if backend == Backend.MPI:

                                            

            barrier()

        else:

                                                                          

                                                                

            _store_based_barrier(rank, store, group_name, world_size, timeout)





def _get_split_source(pg):

    split_from = None

    if pg.bound_device_id:

        split_from = pg._get_backend(pg.bound_device_id)

    elif pg is _world.default_pg:

        try:

            split_from = pg._get_backend(torch.device("cuda"))

        except RuntimeError:

                                                         

            pass



    if not split_from or not split_from.supports_splitting:

        return None



                                                                   

                                                                

    while _GLOO_AVAILABLE and isinstance(split_from, _ProcessGroupWrapper):

        split_from = split_from.wrapped_pg



    return split_from





def _new_process_group_helper(

    group_size,

    group_rank,

    global_ranks_in_group,

    backend,

    store,

    group_name,

    backend_options=None,

    timeout=None,

    pg_tag=None,

    device_id=None,

    group_desc=None,

):

    

    global _world



    if group_name in _world.pg_names.values():

        raise ValueError(

            "The specified group name has already been "

            "created, please use a different group name"

        )



    if device_id is not None and (device_id.index is None or device_id.type == "cpu"):

        raise ValueError(

            "init_process_group device_id parameter must be an accelerator with an index"

        )



                                                                                                                   

    _check_valid_timeout(timeout)



    if pg_tag not in [None, ""]:

                                                                                   

        existing_group = _find_pg_by_ranks_and_tag(pg_tag, global_ranks_in_group)

        if existing_group:

            _, prefix_store = _world.pg_map[existing_group]

            return existing_group, prefix_store



    group_desc = "undefined" if group_desc is None else group_desc



                                                                           

    is_default_group = len(global_ranks_in_group) == 0



                                                           

                                                              

                                                         

                                                                    

                                                                                          

                                                                                      

    if is_initialized() and _get_default_group().bound_device_id:

        split_from = _get_split_source(_get_default_group())

    else:

        split_from = None



                                                                   

                                                                   

    if not is_default_group:

        global_rank = _get_default_group().rank()

        if global_rank not in global_ranks_in_group:

                                                                    

                                                                     

                                                                     

                                                                     

                                                                     

                          

            if split_from:

                split_from.perform_nocolor_split(_get_default_group().bound_device_id)

            return GroupMember.NON_GROUP_MEMBER, None



    prefix_store = PrefixStore(f"{group_name}/", store)

                                                                               

                                                   

    pg: ProcessGroup = ProcessGroup(

        prefix_store,

        group_rank,

        group_size,

    )

    backend_config = BackendConfig(backend)

                                                               

    if "," not in str(backend) and ":" not in str(backend):

        assert backend in Backend.backend_type_map, f"Unknown backend type {backend}"

        if backend == Backend.UNDEFINED:

                                                                                      

                                                                                   

                                                                                       

            if Backend.NCCL in backend_config.get_device_backend_map().values():

                pg._set_default_backend(ProcessGroup.BackendType.NCCL)

            else:

                pg._set_default_backend(ProcessGroup.BackendType.GLOO)

        else:

            pg._set_default_backend(Backend.backend_type_map[backend])

                                                                                   

                                     

    else:

        if Backend.NCCL in backend_config.device_backend_map.values():

            pg._set_default_backend(ProcessGroup.BackendType.NCCL)

        elif Backend._plugins.keys():

            custom_backend = next(iter(Backend._plugins.keys()))

            if custom_backend in backend_config.device_backend_map.values():

                pg._set_default_backend(ProcessGroup.BackendType.CUSTOM)

        else:

            pg._set_default_backend(ProcessGroup.BackendType.GLOO)



    if device_id:

        pg.bound_device_id = device_id

    backend_class: torch._C._distributed_c10d.Backend

    for device, backend_str in backend_config.get_device_backend_map().items():

                                                                      

                                                          

        backend_prefix_store = PrefixStore(f"{device}/", prefix_store)



        if backend_str == Backend.MPI:

            if not is_mpi_available():

                raise RuntimeError(

                    "Distributed package doesn't have MPI built in."

                    " MPI is only included if you build PyTorch from"

                    " source on a host that has MPI installed."

                )

            backend_class = ProcessGroupMPI.create(global_ranks_in_group)

            backend_type = ProcessGroup.BackendType.MPI

            if not backend_class:

                return GroupMember.NON_GROUP_MEMBER, None

                                                                  

            if pg.rank() == -1 and pg.size() == -1:

                pg = ProcessGroup(

                    backend_prefix_store,

                    backend_class.rank(),

                    backend_class.size(),

                )

                pg._set_default_backend(backend_type)

        elif backend_str == Backend.GLOO:

                                                                            

                                        

                                                                  

            if not is_gloo_available():

                raise RuntimeError("Distributed package doesn't have Gloo built in")

            backend_class = ProcessGroupGloo(

                backend_prefix_store, group_rank, group_size, timeout=timeout

            )

            backend_class.options.global_ranks_in_group = global_ranks_in_group

            backend_class.options.group_name = group_name

            backend_type = ProcessGroup.BackendType.GLOO

        elif backend_str == Backend.NCCL:

            if not is_nccl_available():

                raise RuntimeError("Distributed package doesn't have NCCL built in")

            if backend_options is not None:

                assert isinstance(backend_options, ProcessGroupNCCL.Options), (

                    "Expected backend_options argument to be of type ProcessGroupNCCL.Options"

                )

                if backend_options._timeout != timeout:

                    warnings.warn(

                        "backend_options._timeout was specified, "

                        "but timeout kwarg has a default value that will always override it. "

                    )

            else:

                                                  

                backend_options = ProcessGroupNCCL.Options()

                backend_options.is_high_priority_stream = False

            backend_options._timeout = timeout



            if split_from:

                backend_options.split_from = split_from

                backend_options.split_color = _process_group_color(

                    global_ranks_in_group

                )

            backend_options.global_ranks_in_group = global_ranks_in_group

            backend_options.group_name = group_name

            backend_class = ProcessGroupNCCL(

                backend_prefix_store, group_rank, group_size, backend_options

            )

            backend_type = ProcessGroup.BackendType.NCCL

        elif backend_str == Backend.UCC and is_ucc_available():

                                                               

                                                                    

                                                               



            backend_class = ProcessGroupUCC(

                backend_prefix_store, group_rank, group_size, timeout=timeout

            )

            backend_type = ProcessGroup.BackendType.UCC

        elif backend_str == Backend.XCCL:

            if not is_xccl_available():

                raise RuntimeError("Distributed package doesn't have XCCL built in")

            backend_options = ProcessGroupXCCL.Options()

            backend_options.global_ranks_in_group = global_ranks_in_group

            backend_options.group_name = group_name

            backend_options._timeout = timeout

            backend_class = ProcessGroupXCCL(

                backend_prefix_store, group_rank, group_size, backend_options

            )

            backend_type = ProcessGroup.BackendType.XCCL

        else:

            assert backend_str.upper() in Backend._plugins, (

                f"Unknown c10d backend type {backend_str.upper()}"

            )



            backend_plugin = Backend._plugins[backend_str.upper()]

            creator_fn = backend_plugin.creator_fn

            extended_api = backend_plugin.extended_api

            backend_type = ProcessGroup.BackendType.CUSTOM



            if not extended_api:

                backend_class = creator_fn(

                    backend_prefix_store, group_rank, group_size, timeout

                )

            else:

                dist_backend_opts = _DistributedBackendOptions()

                dist_backend_opts.store = backend_prefix_store

                dist_backend_opts.group_rank = group_rank

                dist_backend_opts.group_size = group_size

                dist_backend_opts.timeout = timeout

                dist_backend_opts.group_id = group_name

                dist_backend_opts.global_ranks_in_group = global_ranks_in_group



                backend_class = creator_fn(dist_backend_opts, backend_options)



                                                          

        if backend_str == Backend.GLOO:

            assert isinstance(backend_class, ProcessGroupGloo)

            backend_class._set_sequence_number_for_group()

        elif backend_str == Backend.NCCL:

            assert isinstance(backend_class, ProcessGroupNCCL)

            backend_class._set_sequence_number_for_group()



                                                                                              

                                                                                              

                               

        if issubclass(type(backend_class), ProcessGroup):

            pg = backend_class                            

            break



                                                                                                    

        if (

            backend_str in [Backend.GLOO, Backend.NCCL, Backend.UCC]

            or backend_str.upper() in Backend._plugins

        ):

                                                                               

                                                                     

            if get_debug_level() == DebugLevel.DETAIL:

                if not _GLOO_AVAILABLE:

                    logger.info(

                        """TORCH_DISTRIBUTED_DEBUG was set to DETAIL, but
                                GLOO is not available. Build with Gloo to
                                create a wrapper process group in debug mode
                                to aid collective desynchronization debugging."""

                    )

                else:

                    backend_class = _create_process_group_wrapper(

                        wrapped_pg=backend_class,

                        store_prefix=group_name,

                        store=backend_prefix_store,

                        rank=group_rank,

                        world_size=group_size,

                        timeout=timeout,

                    )



                                                                                            

        if len(set(backend_config.get_device_backend_map().values())) == 1:

            for device in backend_config.get_device_backend_map().keys():

                pg._register_backend(torch.device(device), backend_type, backend_class)



                                                                     

            break



        pg._register_backend(torch.device(device), backend_type, backend_class)



                                              

    assert group_name is not None

    assert group_desc is not None

    pg._set_group_name(group_name)

    pg._set_group_desc(group_desc)



    if device_id and pg._get_backend(device_id).supports_splitting:

        eager_backend = pg._get_backend(device_id)

        eager_backend.eager_connect_single_device(device_id)



                         

    _world.pg_map[pg] = (backend, prefix_store)

    _world.pg_names[pg] = group_name

    _register_process_group(group_name, pg)



    _world.pg_backend_config[pg] = str(backend_config)

                                        

    if pg_tag in [None, ""]:

        pg_tag = f"ptd:{group_name}"

        _world.tags_to_pg.setdefault("", []).append(pg)

    else:

        pg_tag = f"user:{pg_tag}"



    _world.tags_to_pg.setdefault(pg_tag, []).append(pg)

    _world.pg_to_tag[pg] = pg_tag

    return pg, prefix_store





def destroy_process_group(group: Optional[ProcessGroup] = None):

    

    global _world



    if group == GroupMember.NON_GROUP_MEMBER:

        return



    if group is None:

        pg = GroupMember.WORLD

    else:

        pg = group



    assert pg is not None

    if _world.pg_map.get(pg, None) is None:

        raise ValueError("Invalid process group specified")



                                                                              

                                                                              

                                                                           

                                                                                    

                                                                                  

                                                                                   

                                                                                  

                                      

    if type(pg) == ProcessGroup and pg._has_hooks():

        pg._wait_for_pending_works()



    if group is None or group == GroupMember.WORLD:

                                                                                        

                                                                           

        for pg_to_shutdown in sorted(

            _world.pg_names, key=lambda x: _world.pg_names[x], reverse=True

        ):

            pg_to_shutdown.shutdown()



        _update_default_pg(None)

        _world.pg_map.clear()

        _world.pg_names.clear()

        _world.pg_group_ranks.clear()

        _world.pg_backend_config.clear()

        _world.pg_to_tag.clear()

        _world.tags_to_pg.clear()

        _world.pg_coalesce_state.clear()

        _unregister_all_process_groups()



                                                                                

                                                                                    

                                                                              

                                                                          

                                                         

         

                                                                          

                                                                          

        _world.group_count = 0

    else:

        pg.shutdown()

        del _world.pg_map[pg]

        del _world.pg_names[pg]

        del _world.pg_group_ranks[pg]

        del _world.pg_backend_config[pg]

        if pg in _world.pg_coalesce_state.keys():

            warnings.warn(

                "Some coalesced collectives haven't been launched when "

                "ProcessGroup is destroyed. They will be cleaned."

            )

            del _world.pg_coalesce_state[pg]



        tag = _world.pg_to_tag.get(pg)

        del _world.pg_to_tag[pg]

        if tag is not None:

            try:

                _world.tags_to_pg[tag].remove(pg)

                if tag.startswith("ptd:"):

                    _world.tags_to_pg[""].remove(pg)

            except Exception:

                pass

        _unregister_process_group(pg.group_name)





def _abort_process_group(group: Optional[ProcessGroup] = None):

    

    global _world



    if group == GroupMember.NON_GROUP_MEMBER:

        return



    pg = group or GroupMember.WORLD



    assert pg is not None

    if _world.pg_map.get(pg, None) is None:

        raise ValueError("Invalid process group specified or has been destroyed.")



    try:

        backend = pg._get_backend(torch.device("cuda"))

    except RuntimeError:

        backend = None



    if group is None or group == GroupMember.WORLD:

                                                                  

                                                                           

                              

                                                                                   

        if is_nccl_available() and isinstance(backend, ProcessGroupNCCL):

            backend._group_start()

        for pg_to_abort in sorted(

            _world.pg_names, key=lambda x: _world.pg_names[x], reverse=True

        ):

            pg_to_abort.abort()

        if is_nccl_available() and isinstance(backend, ProcessGroupNCCL):

            backend._group_end()



        _update_default_pg(None)

        _world.pg_map.clear()

        _world.pg_names.clear()

        _world.pg_group_ranks.clear()

        _world.pg_backend_config.clear()

        _world.pg_to_tag.clear()

        _world.tags_to_pg.clear()

        _world.pg_coalesce_state.clear()

        _unregister_all_process_groups()



                                                                                

                                                                                    

                                                                              

                                                                          

                                                         

         

                                                                          

                                                                          

        _world.group_count = 0

    else:

        pg.abort()

        del _world.pg_map[pg]

        del _world.pg_names[pg]

        del _world.pg_group_ranks[pg]

        del _world.pg_backend_config[pg]

        if pg in _world.pg_coalesce_state.keys():

            warnings.warn(

                "Some coalesced collectives haven't been launched when "

                "ProcessGroup is aborted. They will be cleaned."

            )

            del _world.pg_coalesce_state[pg]



        tag = _world.pg_to_tag.get(pg)

        del _world.pg_to_tag[pg]

        if tag is not None:

            try:

                _world.tags_to_pg[tag].remove(pg)

                if tag.startswith("ptd:"):

                    _world.tags_to_pg[""].remove(pg)

            except Exception:

                pass

        _unregister_process_group(pg.group_name)





def get_rank(group: Optional[ProcessGroup] = None) -> int:

    

    if _rank_not_in_group(group):

        return -1



    default_pg = _get_default_group()

    if group is None or group is GroupMember.WORLD:

        return default_pg.rank()



    return get_group_rank(group, default_pg.rank())





def get_world_size(group: Optional[ProcessGroup] = None) -> int:

    

    if _rank_not_in_group(group):

        return -1



    return _get_group_size(group)





def isend(

    tensor: torch.Tensor,

    dst: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    tag: int = 0,

    group_dst: Optional[int] = None,

) -> Optional[Work]:

    

    group = _group_or_default_group(group)

    group_dst = _canonicalize_group_rank(group, dst, group_dst)

    _check_single_tensor(tensor, "tensor")

    if _rank_not_in_group(group):

        _warn_not_in_group("isend")

        return None



    if tensor.is_complex():

        tensor = torch.view_as_real(tensor)



    return group.send([tensor], group_dst, tag)





def irecv(

    tensor: torch.Tensor,

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    tag: int = 0,

    group_src: Optional[int] = None,

) -> Optional[Work]:

    

    _check_single_tensor(tensor, "tensor")

    if _rank_not_in_group(group):

        _warn_not_in_group("irecv")

        return None



    if tensor.is_complex():

        tensor = torch.view_as_real(tensor)



    group = _group_or_default_group(group)

    if src is None and group_src is None:

        return group.recv_anysource([tensor], tag)

    else:

        group_src = _canonicalize_group_rank(group, src, group_src)

        return group.recv([tensor], group_src, tag)





@_exception_logger

def send(

    tensor: torch.Tensor,

    dst: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    tag: int = 0,

    group_dst: Optional[int] = None,

) -> None:

    

    group = _group_or_default_group(group)

    group_dst = _canonicalize_group_rank(group, dst, group_dst)

    _check_not_self_rank(group, group_dst, "destination")

    work = isend(tensor, group=group, tag=tag, group_dst=group_dst)

    if work is not None:

        work.wait()





@_exception_logger

def recv(

    tensor: torch.Tensor,

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    tag: int = 0,

    group_src: Optional[int] = None,

) -> int:

    

    work = irecv(tensor, src=src, group=group, tag=tag, group_src=group_src)

    if work is None:

        return -1

    work.wait()

    if src is None:

        if group_src is None:

            group_src = work._source_rank()

        group = _group_or_default_group(group)

        _check_not_self_rank(group, group_src, "source")

        src = get_global_rank(group, group_src)

    return src





class _IllegalWork(Work):

    def __getattribute__(self, name):

        if name in [

            "is_success",

            "exception",

            "wait",

            "source_rank",

            "_source_rank",

            "result",

            "synchronize",

        ]:

            raise ValueError(f"Illegal to call {name} on IllegalWork object")





class _CoalescingManager:

    def __init__(self) -> None:

        self.works: list[Work] = []



    def append(self, work: Optional[Work] = None):

        if work:

            self.works.append(work)



    def wait(self):

        for work in self.works:

            work.wait()





@contextlib.contextmanager

def _coalescing_manager(

    group: Optional[ProcessGroup] = None,

    device: Optional[torch.device] = None,

    async_ops: bool = False,

):

    

    group = group or _get_default_group()

    op_list = _world.pg_coalesce_state.setdefault(group, [])

    if op_list:

        raise ValueError(

            "ProcessGroup has non-empty op list at the start of coalescing"

        )

    if device:

        group._start_coalescing(device)

    cm = _CoalescingManager()

    yield cm

    work = None

    op_list = _world.pg_coalesce_state.pop(group)

    if op_list:

                                                                     

                                                              

                              

                                  

                                              

                                             

        op0 = op_list[0].op

        if op0 == all_reduce:

            tensors = [op.tensor for op in op_list]

            all_reduce_opts = AllreduceCoalescedOptions()

            all_reduce_opts.reduceOp = not_none(op_list[0].redop)

            all_reduce_opts.asyncOp = async_ops

            work = group.allreduce_coalesced(tensors, all_reduce_opts)

        elif op0 == all_gather_into_tensor:

            inputs = []

            outputs = []

            for op in op_list:

                inputs.append(op.tensor)

                outputs.append(not_none(op.dst_tensor))

            all_gather_opts = AllgatherOptions()

            all_gather_opts.asyncOp = async_ops

            work = group.allgather_into_tensor_coalesced(outputs, inputs)

        elif op0 == reduce_scatter_tensor:

            inputs = []

            outputs = []

            for op in op_list:

                inputs.append(op.tensor)

                outputs.append(not_none(op.dst_tensor))

            reduce_opts = ReduceScatterOptions()

            reduce_opts.reduceOp = not_none(op_list[0].redop)

            reduce_opts.asyncOp = async_ops

            work = group.reduce_scatter_tensor_coalesced(outputs, inputs, reduce_opts)

        else:

            raise AssertionError(

                f"Coalescing manager does not support fast-path coalescing of {op0}, "

                f"yet {op0} is still recorded in op list. This is an internal error of c10d."

            )



    if device:

                                                                                                                   

        work = group._end_coalescing(device)



    if async_ops:

        cm.append(work)

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





class _TimeEstimator:

    def __init__(self) -> None:

        self.estimated_time: Optional[float] = None





@contextlib.contextmanager

def _time_estimator(

    group: Optional[ProcessGroup] = None,

    device: Optional[torch.device] = None,

):

    

                                                                          

    group = group or _get_default_group()

    device = device or _get_pg_default_device(group)

    backend = group._get_backend(device)

    if not backend.supports_time_estimate:

        raise NotImplementedError(

            f"collective time estimator is not supported in the current version of backend {backend}"

        )

    backend._start_time_estimate()                              

    cm = _TimeEstimator()

    yield cm

    cm.estimated_time = backend._end_time_estimate()                              





def batch_isend_irecv(p2p_op_list: list[P2POp]) -> list[Work]:

    

    _check_p2p_op_list(p2p_op_list)

    group = p2p_op_list[0].group

    if group is None:

        group = _get_default_group()

    device = p2p_op_list[0].tensor.device



    def peer_kwarg(op: P2POp) -> dict[str, int]:

        key = "group_dst" if op.op == isend else "group_src"

        return {key: op.group_peer}



    if type(group) == ProcessGroup and group._get_backend(device).supports_coalescing:

                               

        with _coalescing_manager(group, device, async_ops=True) as cm:

            for p2p_op in p2p_op_list:

                p2p_op.op(

                    p2p_op.tensor,

                    group=p2p_op.group,

                    tag=p2p_op.tag,

                    **peer_kwarg(p2p_op),

                )



        return cm.works

    else:

                                        

        reqs = []

        for p2p_op in p2p_op_list:

            work = p2p_op.op(

                p2p_op.tensor,

                group=p2p_op.group,

                tag=p2p_op.tag,

                **peer_kwarg(p2p_op),

            )

            if work:

                reqs.append(work)

        return reqs





@_exception_logger

def broadcast(

    tensor: torch.Tensor,

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    async_op: bool = False,

    group_src: Optional[int] = None,

):

    

    group = _group_or_default_group(group)

    group_src = _canonicalize_group_rank(group, src, group_src, return_global=False)

    _check_single_tensor(tensor, "tensor")

    if _rank_not_in_group(group):

        _warn_not_in_group("broadcast")

        return



    opts = BroadcastOptions()

    opts.rootRank = group_src

    opts.rootTensor = 0

    opts.asyncOp = async_op

    if tensor.is_complex():

        tensor = torch.view_as_real(tensor)

    work = group.broadcast([tensor], opts)

    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def all_reduce(tensor, op=ReduceOp.SUM, group=None, async_op=False):

    

                                                                                        

                                                                                      

                                                                      

    relevant_args = (tensor,)

    if has_torch_function(relevant_args):

        return handle_torch_function(

            all_reduce,

            relevant_args,

            tensor,

            op=op,

            group=group,

            async_op=async_op,

        )



    _check_single_tensor(tensor, "tensor")

    if _rank_not_in_group(group):

        _warn_not_in_group("all_reduce")

        return



    if tensor.is_complex():

        if not supports_complex(op):

            raise ValueError(f"all_reduce does not support {op} on complex tensors")

        tensor = torch.view_as_real(tensor)



    opts = AllreduceOptions()

    opts.reduceOp = op

    opts.asyncOp = async_op

    if group is None:

        group = _get_default_group()



    if group in _world.pg_coalesce_state.keys():

                                                                                                              

        coll = _CollOp(all_reduce, tensor, None, op, None)

        _world.pg_coalesce_state[group].append(coll)

        if async_op:

            return _IllegalWork()

        else:

            return None



    work = group.allreduce([tensor], opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

@deprecated(

    "`torch.distributed.all_reduce_coalesced` will be deprecated. If you must "

    "use it, please revisit our documentation later at "

    "https://pytorch.org/docs/main/distributed.html#collective-functions",

    category=FutureWarning,

)

def all_reduce_coalesced(tensors, op=ReduceOp.SUM, group=None, async_op=False):

    

    if isinstance(tensors, torch.Tensor):

        tensors = [tensors]

    _check_tensor_list(tensors, "tensor")

    _ensure_all_tensors_same_dtype(tensors)

    if _rank_not_in_group(group):

        _warn_not_in_group("all_reduce_coalesced")

        return



    if any(t.is_complex() for t in tensors) and not supports_complex(op):

        raise ValueError(f"all_reduce does not support {op} on complex tensors")



    tensors = [t if not t.is_complex() else torch.view_as_real(t) for t in tensors]



    opts = AllreduceCoalescedOptions()

    opts.reduceOp = op

    opts.asyncOp = async_op

    group = group or _get_default_group()

    work = group.allreduce_coalesced(tensors, opts)



    if async_op:

        return work.get_future()

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def reduce(

    tensor: torch.Tensor,

    dst: Optional[int] = None,

    op=ReduceOp.SUM,

    group: Optional[ProcessGroup] = None,

    async_op: bool = False,

    group_dst: Optional[int] = None,

):

    

    group = _group_or_default_group(group)

    group_dst = _canonicalize_group_rank(group, dst, group_dst, return_global=False)

    _check_single_tensor(tensor, "tensor")

    if _rank_not_in_group(group):

        _warn_not_in_group("reduce")

        return



    opts = ReduceOptions()

    opts.reduceOp = op

    opts.rootRank = group_dst

    opts.asyncOp = async_op

    work = group.reduce([tensor], opts)

    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





def _object_to_tensor(obj, device, group):

    with _WaitCounter("pytorch.wait_counter.c10d._object_to_tensor").guard():

        f = io.BytesIO()

        _pickler(f).dump(obj)

        byte_storage = torch.ByteStorage._from_buffer(f.getvalue())                              

                                                                                                         

                                                 

                                                              

        byte_tensor = torch.ByteTensor(byte_storage).to(device)

        if get_debug_level() == DebugLevel.DETAIL and is_nccl_available():

            backend = get_backend(group)

            if backend == Backend.NCCL:

                hash = torch._C._distributed_c10d._hash_tensors([byte_tensor])

                logger.warning(

                    "_object_to_tensor size: %s hash value: %s",

                    byte_tensor.numel(),

                    hash,

                )

        local_size = torch.LongTensor([byte_tensor.numel()]).to(device)

        return byte_tensor, local_size





def _tensor_to_object(tensor, tensor_size, group):

    with _WaitCounter("pytorch.wait_counter.c10d._tensor_to_object").guard():

        if get_debug_level() == DebugLevel.DETAIL and is_nccl_available():

            backend = get_backend(group)

            if backend == Backend.NCCL:

                hash = torch._C._distributed_c10d._hash_tensors([tensor])

                logger.warning(

                    "_tensor_to_object size: %s hash value: %s", tensor.numel(), hash

                )

        tensor = tensor.cpu()

        buf = tensor.numpy().tobytes()[:tensor_size]

        return _unpickler(io.BytesIO(buf)).load()





@_exception_logger

def all_gather_object(object_list, obj, group=None):

    

    if _rank_not_in_group(group):

        _warn_not_in_group("all_gather_object")

        return



    current_device = _get_object_coll_device(group)

    input_tensor, local_size = _object_to_tensor(obj, current_device, group)



                                                                                 

                                                            

    group_size = get_world_size(group=group)

    object_sizes_tensor = torch.zeros(

        group_size, dtype=torch.long, device=current_device

    )

    object_size_list = [

        object_sizes_tensor[i].unsqueeze(dim=0) for i in range(group_size)

    ]

                            

    all_gather(object_size_list, local_size, group=group)

    max_object_size = int(max(object_size_list).item())                          

                                                 

    input_tensor.resize_(max_object_size)

    coalesced_output_tensor = torch.empty(

        max_object_size * group_size, dtype=torch.uint8, device=current_device

    )

                                                                        

    output_tensors = [

        coalesced_output_tensor[max_object_size * i : max_object_size * (i + 1)]

        for i in range(group_size)

    ]

    all_gather(output_tensors, input_tensor, group=group)

                                         

    for i, tensor in enumerate(output_tensors):

        tensor = tensor.type(torch.uint8)

        tensor_size = object_size_list[i]

        object_list[i] = _tensor_to_object(tensor, tensor_size, group)





@_exception_logger

def gather_object(

    obj: Any,

    object_gather_list: Optional[list[Any]] = None,

    dst: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    group_dst: Optional[int] = None,

):

    

    group = _group_or_default_group(group)

    if dst is None and group_dst is None:

        dst = 0

    group_dst = _canonicalize_group_rank(group, dst, group_dst, return_global=False)

    if _rank_not_in_group(group):

        _warn_not_in_group("gather_object")

        return



                                                           

    my_group_rank = group.rank()

    _validate_output_list_for_rank(my_group_rank, group_dst, object_gather_list)

    current_device = _get_object_coll_device(group)

    input_tensor, local_size = _object_to_tensor(obj, current_device, group)



                                                                                 

                                                            

    group_size = get_world_size(group=group)

    object_sizes_tensor = torch.zeros(

        group_size, dtype=torch.long, device=current_device

    )

    object_size_list = [

        object_sizes_tensor[i].unsqueeze(dim=0) for i in range(group_size)

    ]

                                                                               

                                                                               

           

    all_gather(object_size_list, local_size, group=group)

    max_object_size = int(max(object_size_list).item())                          

                                                 

    input_tensor.resize_(max_object_size)

                                                                                   

    if my_group_rank == group_dst:

        coalesced_output_tensor = torch.empty(

            max_object_size * group_size, dtype=torch.uint8, device=current_device

        )

                                                                            

        output_tensors = [

            coalesced_output_tensor[max_object_size * i : max_object_size * (i + 1)]

            for i in range(group_size)

        ]

                                                     

    gather(

        input_tensor,

        gather_list=output_tensors if my_group_rank == group_dst else None,                                    

        group_dst=group_dst,

        group=group,

    )

    if my_group_rank != group_dst:

        return



    assert object_gather_list is not None, "Must provide object_gather_list on dst rank"

    for i, tensor in enumerate(output_tensors):

        tensor = tensor.type(torch.uint8)

        tensor_size = object_size_list[i]

        object_gather_list[i] = _tensor_to_object(tensor, tensor_size, group)





@_exception_logger

def send_object_list(

    object_list: list[Any],

    dst: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    device: Optional[torch.device] = None,

    group_dst: Optional[int] = None,

    use_batch: bool = False,

):

    

    group = _group_or_default_group(group)

    group_dst = _canonicalize_group_rank(group, dst, group_dst)

    _check_not_self_rank(group, group_dst, "destination")



    if _rank_not_in_group(group):

        _warn_not_in_group("send_object_list")

        return



                               

                                                                            

                                                                  

                                                                                

                                                                       

                          

    current_device = device or _get_object_coll_device(group)

                                                            

    tensor_list, size_list = zip(

        *[_object_to_tensor(obj, current_device, group) for obj in object_list]

    )

    object_sizes_tensor = torch.cat(size_list)



                       

    if use_batch:

        batch_isend_irecv(

            [P2POp(isend, object_sizes_tensor, group_peer=group_dst, group=group)]

        ).pop().wait()

    else:

        send(object_sizes_tensor, group_dst=group_dst, group=group)



                                                    

                                                                                            

                                                 

    if len(tensor_list) == 1:                                    

        object_tensor = tensor_list[0]

    else:

        object_tensor = torch.cat(tensor_list)



    if use_batch:

        batch_isend_irecv(

            [P2POp(isend, object_tensor, group_peer=group_dst, group=group)]

        ).pop().wait()

    else:

        send(object_tensor, group_dst=group_dst, group=group)





@_exception_logger

def recv_object_list(

    object_list: list[Any],

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    device: Optional[torch.device] = None,

    group_src: Optional[int] = None,

    use_batch: bool = False,

):

    

    group = _group_or_default_group(group)

    group_src = _canonicalize_group_rank(group, src, group_src)

    _check_not_self_rank(group, group_src, "source")



    if _rank_not_in_group(group):

        _warn_not_in_group("recv_object_list")

        return -1



                               

                                                                            

                                                                  

                                                                                

                                                                       

                              

    current_device = device or _get_object_coll_device(group)

    object_sizes_tensor = torch.empty(

        len(object_list), dtype=torch.long, device=current_device

    )



                          

    if use_batch:

        work = batch_isend_irecv(

            [

                P2POp(

                    irecv,

                    object_sizes_tensor,

                    group_peer=group_src,

                    group=group,

                )

            ]

        ).pop()

        work.wait()

        rank_sizes = get_global_rank(group, group_src)

    else:

        rank_sizes = recv(object_sizes_tensor, group=group, group_src=group_src)



                                                

    object_tensor = torch.empty(                               

        torch.sum(object_sizes_tensor).item(),                          

        dtype=torch.uint8,

        device=current_device,

    )



    if use_batch:

        work = batch_isend_irecv(

            [

                P2POp(

                    irecv,

                    object_tensor,

                    group_peer=group_src,

                    group=group,

                )

            ]

        ).pop()

        work.wait()

        rank_objects = get_global_rank(group, group_src)

    else:

        rank_objects = recv(object_tensor, group=group, group_src=group_src)

    assert rank_sizes == rank_objects, (

        "Mismatch in return ranks for object sizes and objects."

    )

                                                   

    offset = 0

    for i, obj_size in enumerate(object_sizes_tensor):

        obj_view = object_tensor[offset : offset + obj_size]

        obj_view = obj_view.type(torch.uint8)

        offset += obj_size

        object_list[i] = _tensor_to_object(obj_view, obj_size, group)

    return rank_objects





@_exception_logger

def broadcast_object_list(

    object_list: list[Any],

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    device: Optional[torch.device] = None,

    group_src: Optional[int] = None,

):

    

    group = _group_or_default_group(group)

    if src is None and group_src is None:

        src = 0

    group_src = _canonicalize_group_rank(group, src, group_src, return_global=False)

    if _rank_not_in_group(group):

        _warn_not_in_group("broadcast_object_list")

        return



                               

                                                                            

                                                                  

                                                                                

                                                                       

                                 

    current_device = device or _get_object_coll_device(group)

    my_group_rank = group.rank()

                                                            

    if my_group_rank == group_src:

        tensor_list, size_list = zip(

            *[_object_to_tensor(obj, current_device, group) for obj in object_list]

        )

        object_sizes_tensor = torch.cat(size_list)

    else:

        object_sizes_tensor = torch.empty(

            len(object_list), dtype=torch.long, device=current_device

        )



                            

    broadcast(object_sizes_tensor, group_src=group_src, group=group)



                                                         

                                                                                            

                                                 

    if my_group_rank == group_src:

        if len(tensor_list) == 1:                                    

            object_tensor = tensor_list[0]

        else:

            object_tensor = torch.cat(tensor_list)

    else:

        object_tensor = torch.empty(                               

            torch.sum(object_sizes_tensor).item(),                          

            dtype=torch.uint8,

            device=current_device,

        )



    broadcast(object_tensor, group_src=group_src, group=group)

                                                   

    offset = 0

    if my_group_rank != group_src:

        for i, obj_size in enumerate(object_sizes_tensor):

            obj_view = object_tensor[offset : offset + obj_size]

            obj_view = obj_view.type(torch.uint8)

            offset += obj_size

            object_list[i] = _tensor_to_object(obj_view, obj_size, group)





@_exception_logger

def scatter_object_list(

    scatter_object_output_list: list[Any],

    scatter_object_input_list: Optional[list[Any]] = None,

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    group_src: Optional[int] = None,

):

    

    group = _group_or_default_group(group)

    if src is None and group_src is None:

        src = 0

    group_src = _canonicalize_group_rank(group, src, group_src, return_global=False)

    if _rank_not_in_group(group):

        _warn_not_in_group("scatter_object_list")

        return



    if (

        not isinstance(scatter_object_output_list, list)

        or len(scatter_object_output_list) < 1

    ):

        raise ValueError(

            "Expected argument scatter_object_output_list to be a list of size at least 1."

        )



    my_group_rank = group.rank()

    pg_device = _get_object_coll_device(group)

    if my_group_rank == group_src:

        if scatter_object_input_list is None:

            raise ValueError(

                "source rank must provide non-None scatter_object_input_list"

            )

        tensor_list, tensor_sizes = zip(

            *[

                _object_to_tensor(obj, pg_device, group)

                for obj in scatter_object_input_list

            ]

        )

        tensor_list, tensor_sizes = list(tensor_list), list(tensor_sizes)



                                                                                    

                                                                   

        max_tensor_size = max(tensor_sizes)                                    

        for tensor in tensor_list:                                    

            tensor.resize_(max_tensor_size)

    else:

        max_tensor_size = torch.tensor([0], dtype=torch.long, device=pg_device)

    broadcast(max_tensor_size, group_src=group_src, group=group)



                                       

    output_tensor = torch.empty(

        max_tensor_size.item(), dtype=torch.uint8, device=pg_device

    )

    scatter(

        output_tensor,

        scatter_list=None if my_group_rank != group_src else tensor_list,                                    

        group_src=group_src,

        group=group,

    )



                                                                                

    obj_tensor_size = torch.tensor([0], dtype=torch.long, device=pg_device)

    scatter(

        obj_tensor_size,

        scatter_list=None if my_group_rank != group_src else tensor_sizes,                                    

        group_src=group_src,

        group=group,

    )



                                

    scatter_object_output_list[0] = _tensor_to_object(

        output_tensor, obj_tensor_size, group

    )





@_exception_logger

def all_gather(tensor_list, tensor, group=None, async_op=False):

    

                                                                                        

                                                                                      

                                                                      

    relevant_args = (tensor,)

    if has_torch_function(relevant_args):

        return handle_torch_function(

            all_gather,

            relevant_args,

            tensor_list,

            tensor,

            group=group,

            async_op=async_op,

        )



    _check_tensor_list(tensor_list, "tensor_list")

    _check_single_tensor(tensor, "tensor")

    _ensure_all_tensors_same_dtype(tensor_list, tensor)

    if _rank_not_in_group(group):

        _warn_not_in_group("all_gather")

        return



    tensor_list = [

        t if not t.is_complex() else torch.view_as_real(t) for t in tensor_list

    ]

    tensor = tensor if not tensor.is_complex() else torch.view_as_real(tensor)



    group = group or _get_default_group()

    opts = AllgatherOptions()

    opts.asyncOp = async_op

    work = group.allgather([tensor_list], [tensor], opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):

    

                                                                                        

                                                                                      

                                                                      

    relevant_args = (input_tensor,)

    if has_torch_function(relevant_args):

        return handle_torch_function(

            all_gather_into_tensor,

            relevant_args,

            output_tensor,

            input_tensor,

            group=group,

            async_op=async_op,

        )



    _check_single_tensor(input_tensor, "input_tensor")

    _check_single_tensor(output_tensor, "output_tensor")

    if _rank_not_in_group(group):

        _warn_not_in_group("all_gather_into_tensor")

        return



    output_tensor = (

        output_tensor

        if not output_tensor.is_complex()

        else torch.view_as_real(output_tensor)

    )

    input_tensor = (

        input_tensor

        if not input_tensor.is_complex()

        else torch.view_as_real(input_tensor)

    )



    opts = AllgatherOptions()

    opts.asyncOp = async_op



    group = group or _get_default_group()



    if group in _world.pg_coalesce_state.keys():

                                                                                                              

        coll = _CollOp(all_gather_into_tensor, input_tensor, output_tensor)

        _world.pg_coalesce_state[group].append(coll)

        if async_op:

            return _IllegalWork()

        else:

            return None



    work = group._allgather_base(output_tensor, input_tensor, opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

@deprecated(

    "`torch.distributed._all_gather_base` is a private function and will be deprecated. "

    "Please use `torch.distributed.all_gather_into_tensor` instead.",

    category=FutureWarning,

)

def _all_gather_base(output_tensor, input_tensor, group=None, async_op=False):

    

    return all_gather_into_tensor(output_tensor, input_tensor, group, async_op)





@_exception_logger

@deprecated(

    "`torch.distributed.all_gather_coalesced` will be deprecated. If you must use it, "

    "please revisit our documentation later at "

    "https://pytorch.org/docs/main/distributed.html#collective-functions",

    category=FutureWarning,

)

def all_gather_coalesced(

    output_tensor_lists, input_tensor_list, group=None, async_op=False

):

    

                                                                           

                                 

    if _rank_not_in_group(group):

        _warn_not_in_group("all_gather_coalesced")

        return

    _check_tensor_list(input_tensor_list, "input_tensor_list")

    _ensure_all_tensors_same_dtype(input_tensor_list)

    if not isinstance(output_tensor_lists, list):

        raise TypeError(

            "Invalid function argument: output_tensor_lists should be a list"

        )

    for output_tensor_list in output_tensor_lists:

        _check_tensor_list(output_tensor_list, "output_tensor_lists")

        _ensure_all_tensors_same_dtype(output_tensor_list)



    output_tensor_lists = [

        [t if not t.is_complex() else torch.view_as_real(t) for t in l]

        for l in output_tensor_lists

    ]

    input_tensor_list = [

        t if not t.is_complex() else torch.view_as_real(t) for t in input_tensor_list

    ]



    group = group or _get_default_group()

    opts = AllgatherOptions()

    opts.asyncOp = async_op

    work = group.allgather_coalesced(output_tensor_lists, input_tensor_list, opts)



    if async_op:

        return work.get_future()

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





def _validate_output_list_for_rank(my_rank, dst, gather_list):

    if dst == my_rank:

        if not gather_list:

            raise ValueError(

                "Argument ``gather_list`` must be specified on destination rank."

            )

    elif gather_list:

        raise ValueError(

            "Argument ``gather_list`` must NOT be specified on non-destination ranks."

        )





@_exception_logger

def gather(

    tensor: torch.Tensor,

    gather_list: Optional[list[torch.Tensor]] = None,

    dst: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    async_op: bool = False,

    group_dst: Optional[int] = None,

):

    

    _check_single_tensor(tensor, "tensor")



                                                                         

    if gather_list:

        _check_tensor_list(gather_list, "gather_list")

    else:

        gather_list = []

    _ensure_all_tensors_same_dtype(tensor, gather_list)

    group = _group_or_default_group(group)

    if _rank_not_in_group(group):

        _warn_not_in_group("gather")

        return

    if dst is None and group_dst is None:

        dst = 0

    group_dst = _canonicalize_group_rank(group, dst, group_dst, return_global=False)

    my_group_rank = group.rank()

    _validate_output_list_for_rank(my_group_rank, group_dst, gather_list)

    output_tensors = [gather_list] if group_dst == my_group_rank else []

    input_tensors = [tensor]



    opts = GatherOptions()

    opts.rootRank = group_dst

    opts.asyncOp = async_op

    work = group.gather(output_tensors, input_tensors, opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def scatter(

    tensor: torch.Tensor,

    scatter_list: Optional[list[torch.Tensor]] = None,

    src: Optional[int] = None,

    group: Optional[ProcessGroup] = None,

    async_op: bool = False,

    group_src: Optional[int] = None,

):

    

    _check_single_tensor(tensor, "tensor")

                                                                          

    if scatter_list:

        _check_tensor_list(scatter_list, "scatter_list")

    else:

        scatter_list = []

    _ensure_all_tensors_same_dtype(tensor, scatter_list)

    group = _group_or_default_group(group)

    if src is None and group_src is None:

        src = 0

    group_src = _canonicalize_group_rank(group, src, group_src, return_global=False)

    if _rank_not_in_group(group):

        _warn_not_in_group("scatter")

        return

    scatter_list = [

        t if not t.is_complex() else torch.view_as_real(t) for t in scatter_list

    ]

    tensor = tensor if not tensor.is_complex() else torch.view_as_real(tensor)



    my_group_rank = group.rank()

    if group_src == my_group_rank:

        if not scatter_list:

            raise ValueError(

                "Argument ``scatter_list`` must be specified on source rank."

            )

        input_tensors = [scatter_list]

        output_tensors = [tensor]

    else:

        if scatter_list:

            raise ValueError(

                "Argument ``scatter_list`` must NOT be specified on non-source ranks."

            )

        input_tensors = []

        output_tensors = [tensor]



    opts = ScatterOptions()

    opts.rootRank = group_src

    opts.asyncOp = async_op

    work = group.scatter(output_tensors, input_tensors, opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def reduce_scatter(output, input_list, op=ReduceOp.SUM, group=None, async_op=False):

    

    _check_single_tensor(output, "output")

    _check_tensor_list(input_list, "input_list")

    _ensure_all_tensors_same_dtype(output, input_list)

    if _rank_not_in_group(group):

        _warn_not_in_group("reduce_scatter")

        return



    opts = ReduceScatterOptions()

    opts.reduceOp = op

    opts.asyncOp = async_op



    group = group or _get_default_group()

    work = group.reduce_scatter([output], [input_list], opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def reduce_scatter_tensor(output, input, op=ReduceOp.SUM, group=None, async_op=False):

    

                                                                                        

                                                                                      

                                                                      

    relevant_args = (input,)

    if has_torch_function(relevant_args):

        return handle_torch_function(

            reduce_scatter_tensor,

            relevant_args,

            output,

            input,

            op=op,

            group=group,

            async_op=async_op,

        )



    _check_single_tensor(output, "output")

    _check_single_tensor(input, "input")



    if _rank_not_in_group(group):

        _warn_not_in_group("reduce_scatter_tensor")

        return



    opts = ReduceScatterOptions()

    opts.reduceOp = op

    opts.asyncOp = async_op



    group = group or _get_default_group()



                                           

                                                                                       

    if group in _world.pg_coalesce_state.keys():

        coll = _CollOp(reduce_scatter_tensor, input, output, op, None)

        _world.pg_coalesce_state[group].append(coll)

        if async_op:

            return _IllegalWork()

        else:

            return None



    work = group._reduce_scatter_base(output, input, opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@deprecated(

    "`torch.distributed._reduce_scatter_base` is a private function and will be deprecated. "

    "Please use `torch.distributed.reduce_scatter_tensor` instead.",

    category=FutureWarning,

)

def _reduce_scatter_base(output, input, op=ReduceOp.SUM, group=None, async_op=False):

    

    return reduce_scatter_tensor(output, input, op, group, async_op)





@_exception_logger

def all_to_all_single(

    output,

    input,

    output_split_sizes=None,

    input_split_sizes=None,

    group=None,

    async_op=False,

):

    

                                                                                        

                                                                                      

                                                                      

    relevant_args = (input,)

    if has_torch_function(relevant_args):

        return handle_torch_function(

            all_to_all_single,

            relevant_args,

            output,

            input,

            output_split_sizes=output_split_sizes,

            input_split_sizes=input_split_sizes,

            group=group,

            async_op=async_op,

        )



    if _rank_not_in_group(group):

        _warn_not_in_group("all_to_all_single")

        return



    opts = AllToAllOptions()

    opts.asyncOp = async_op

    _check_single_tensor(output, "output")

    _check_single_tensor(input, "input")

    _ensure_all_tensors_same_dtype(output, input)



    if input.is_complex():

        input = torch.view_as_real(input)

    if output.is_complex():

        output = torch.view_as_real(output)



    output_split_sizes = [] if output_split_sizes is None else output_split_sizes

    input_split_sizes = [] if input_split_sizes is None else input_split_sizes



    group = group or _get_default_group()

    work = group.alltoall_base(

        output, input, output_split_sizes, input_split_sizes, opts

    )



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def all_to_all(output_tensor_list, input_tensor_list, group=None, async_op=False):

    

    if _rank_not_in_group(group):

        _warn_not_in_group("all_to_all")

        return



    opts = AllToAllOptions()

    opts.asyncOp = async_op

    _check_tensor_list(output_tensor_list, "output_tensor_list")

    _check_tensor_list(input_tensor_list, "input_tensor_list")

    _ensure_all_tensors_same_dtype(output_tensor_list, input_tensor_list)



    input_tensor_list = [

        t if not t.is_complex() else torch.view_as_real(t) for t in input_tensor_list

    ]

    output_tensor_list = [

        t if not t.is_complex() else torch.view_as_real(t) for t in output_tensor_list

    ]



    group = group or _get_default_group()

    work = group.alltoall(output_tensor_list, input_tensor_list, opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





@_exception_logger

def barrier(

    group: Optional[ProcessGroup] = GroupMember.WORLD, async_op=False, device_ids=None

):

    

    group = group or _get_default_group()



    if _rank_not_in_group(group):

        _warn_not_in_group("barrier")

        return



    opts = BarrierOptions()

    opts.asyncOp = async_op

                                                                               

                  

    device = torch._C._get_accelerator()

    if isinstance(device_ids, list):

        opts.device_ids = device_ids

                                      

        opts.device = torch.device(device.type, device_ids[0])

    elif getattr(group, "bound_device_id", None) is not None:

                                                                

        opts.device = group.bound_device_id                            

    elif device.type == "cpu" or _get_object_coll_device(group) == "cpu":

        opts.device = torch.device("cpu")

    else:

                                                                               

                                                                             

                                       

        opts.device = device

        warnings.warn(                  

            "No device id is provided via `init_process_group` or `barrier `. Using the current device set by the user. "

        )



    work = group.barrier(opts=opts)



    if async_op:

        return work

    elif (

        work is not None

    ):                                                                  

        work.wait()

                                                     





def monitored_barrier(

    group: Optional[ProcessGroup] = GroupMember.WORLD,

    timeout=None,

    wait_all_ranks=False,

):

    

                                                                      

                                              

    if _rank_not_in_group(group):

        _warn_not_in_group("monitored_barrier")

        return



    if get_backend(group) != Backend.GLOO:

        raise ValueError("monitored_barrier is only implemented for GLOO backend.")



    if timeout is None:

        timeout = _get_default_timeout(get_backend(group))

    elif isinstance(timeout, float):

                                                                                                                 

        warnings.warn(

            "Please specify timeout arg as a timedelta. "

            f"Converting current value of {timeout} assuming it represents seconds",

        )

        timeout = timedelta(seconds=timeout)



    _check_valid_timeout(timeout)



    group_to_use = _get_default_group() if group is None else group

    return group_to_use.monitored_barrier(                             

        timeout, wait_all_ranks=wait_all_ranks

    )





def _create_process_group_wrapper(

    wrapped_pg: torch._C._distributed_c10d.Backend,

    store_prefix: str,

    store: Store,

    rank: int,

    world_size: int,

    timeout: timedelta = default_pg_timeout,

):

    assert _GLOO_AVAILABLE, "ProcessGroupWrapper unsupported without GLOO backend."



                                                                                                       



                                                                  

    prefix = f"{PG_WRAPPER_STORE_PREFIX}:{store_prefix}"

    store = PrefixStore(prefix, store)

    helper_pg = ProcessGroupGloo(store, rank, world_size, timeout=timeout)

                                                      

    wrapped_pg = _ProcessGroupWrapper(wrapped_pg, helper_pg)

    return wrapped_pg





                                                                           

        

def _hash_ranks_to_str(ranks: list[int]) -> str:

    rank_join: str = "_".join(map(str, ranks))

                                                                  

    unique_str = "_".join([rank_join, str(len(_world.pg_names))])

    return hashlib.sha1(bytes(unique_str, "utf-8"), usedforsecurity=False).hexdigest()





                                                     

def _process_group_color(ranks: list[int]) -> int:

                                               

    ranks = tuple(ranks)

    hash_value = hash(ranks)

                          

                               

                                                                              

                                                             

    max_c_int = 2 ** (ctypes.sizeof(ctypes.c_int) * 8 - 1)

    color = abs(hash_value) % max_c_int

    return color





def _process_group_name(ranks, use_hashed_name):

                                      

    global _world

    if use_hashed_name:

        pg_name = _hash_ranks_to_str(ranks)

    else:

        pg_name = str(_world.group_count)

        _world.group_count += 1

                                                                 

    return pg_name





def _get_backend_from_str(backend: Optional[str] = None) -> Backend:

                                                             

                                   

    if not backend:

        backend = get_backend(_get_default_group())

    return Backend(backend)





def _is_safe_to_split() -> bool:

    

    return False if _get_default_group().bound_device_id is None else True





@_time_logger

def split_group(

    parent_pg: Optional[ProcessGroup] = None,

    split_ranks: Optional[list] = None,

    timeout: Optional[timedelta] = None,

    pg_options: Optional[Any] = None,

    group_desc: Optional[str] = None,

) -> Optional[ProcessGroup]:

    

                  

    if split_ranks is None or len(split_ranks) == 0:

        raise ValueError("split_ranks cannot be None or empty")



    global _world

    default_pg = _get_default_group()

    device_id = default_pg.bound_device_id

    if not device_id:

        raise RuntimeError(

            "No device associated with the default pg, not safe to split any process groups"

        )

    global_rank = default_pg.rank()

    global_world_size = default_pg.size()



    if not parent_pg:

        parent_pg = default_pg

    if parent_pg not in _world.pg_group_ranks:

        raise ValueError(f"Group {parent_pg} is not registered")



    parent_global_to_group_ranks = _world.pg_group_ranks[parent_pg]

    parent_group_to_global_ranks = {

        group_rank: global_rank

        for global_rank, group_rank in parent_global_to_group_ranks.items()

    }



    if global_rank not in parent_global_to_group_ranks:

        raise ValueError(

            f"Global rank {global_rank} is not part of the parent group {parent_pg}"

        )



    parent_group_rank = parent_global_to_group_ranks[global_rank]

    parent_backend = parent_pg._get_backend(torch.device("cuda"))



                                                                   

                                                  

    if not parent_backend or not parent_backend.supports_splitting:

        raise RuntimeError(

            "No backend for the parent process group or its backend does not support splitting"

        )



                                                           

    if hasattr(parent_backend, "comm_split_count") and group_desc is None:

        group_desc = f"{parent_pg.group_desc}:split:{parent_backend.comm_split_count()}"                              



    parent_backend_str, _ = _world.pg_map[parent_pg]

                                                      

    backend = Backend(parent_backend_str)

    backend_config = BackendConfig(backend)



    if pg_options is None:

                                                             

        pg_options = parent_backend.options



                                                                                               

                                                       

    if timeout is None:

        timeout = _get_default_timeout(backend)

    _check_valid_timeout(timeout)



                                                                   

                                                                                          

                                

    my_group = split_ranks[0]



    for split_group in split_ranks:

        if len(split_group) == 0:

            raise ValueError("the split group cannot be empty")

        if len(split_group) > global_world_size:

            raise ValueError(

                "the split group's size should be less or equal to the world_size set by init_process_group"

            )

        if len(split_group) != len(set(split_group)):

            raise ValueError("the split group cannot have duplicate ranks")

        split_group = sorted(split_group)

        if parent_group_rank in split_group:

            my_group = split_group

            break



    group_name = _process_group_name(my_group, use_hashed_name=False)

    split_pg = parent_pg.split_group(

        my_group,

        timeout=timeout,

        opts=pg_options,

        group_name=group_name,

        group_desc=group_desc,

    )

    if split_pg is None:

        return None



    global_ranks_in_my_group = [parent_group_to_global_ranks[rank] for rank in my_group]

    split_pg.bound_device_id = device_id                            

    split_backend_class = split_pg._get_backend(torch.device("cuda"))

    split_backend_class._set_sequence_number_for_group()

    assert split_pg.group_name == group_name, (

        f"group name should be set to {group_name} but got {split_pg.group_name}"

    )



                         

    _world.pg_map[split_pg] = (backend, split_pg.get_group_store())

    _world.pg_names[split_pg] = group_name

    _register_process_group(group_name, split_pg)

    _world.pg_backend_config[split_pg] = str(backend_config)

    pg_tag = f"ptd:{group_name}"

    _world.tags_to_pg.setdefault(pg_tag, []).append(split_pg)

    _world.pg_to_tag[split_pg] = pg_tag



                                                  

    _world.pg_group_ranks[split_pg] = {

        global_rank: group_rank

        for group_rank, global_rank in enumerate(global_ranks_in_my_group)

    }



    return split_pg





@_time_logger

def new_group(

    ranks=None,

    timeout=None,

    backend=None,

    pg_options=None,

    use_local_synchronization=False,

    group_desc=None,

    device_id: Optional[torch.device] = None,

):

    

    return _new_group_with_tag(

        ranks,

        timeout,

        backend,

        pg_options,

        None,

        use_local_synchronization=use_local_synchronization,

        group_desc=group_desc,

        device_id=device_id,

    )





def _new_group_with_tag(

    ranks=None,

    timeout=None,

    backend=None,

    backend_options=None,

    pg_tag=None,

    use_local_synchronization=False,

    group_desc=None,

    device_id: Optional[torch.device] = None,

):

    

    global _world



    default_pg = _get_default_group()

    if device_id is None:

        device_id = default_pg.bound_device_id

    elif default_pg.bound_device_id is not None:

        assert device_id == default_pg.bound_device_id, (

            "Mismatched bound device between new pg and the default pg."

        )

    default_backend, default_store = _world.pg_map[default_pg]

    global_rank = default_pg.rank()

    global_world_size = default_pg.size()



                                                             

                                      

    if not backend:

        backend = default_backend

    backend = Backend(backend)



                                                                                               

                                                       

    if timeout is None:

        timeout = _get_default_timeout(backend)

    _check_valid_timeout(timeout)



    if use_local_synchronization:

                                                                              

        if backend == Backend.MPI:

            raise ValueError(

                "MPI backend doesn't support use_local_synchronization=True"

            )

        if ranks is not None and get_rank() not in ranks:

            return None



                            

    if ranks is not None:

        ranks = sorted(ranks)

        group_world_size = len(ranks)

        if group_world_size > global_world_size:

            raise ValueError(

                "the new group's world size should be less or "

                "equal to the world size set by "

                "init_process_group"

            )

                             

        for rank in ranks:

            if rank < 0 or rank >= global_world_size:

                raise ValueError(

                    "The new group's rank should be within "

                    "the world_size set by init_process_group"

                )

        if global_rank in ranks:

            group_rank = ranks.index(global_rank)

        else:

            group_rank = None

    else:

        ranks = list(range(global_world_size))

        group_world_size = global_world_size

        group_rank = global_rank



    group_name = _process_group_name(ranks, use_hashed_name=use_local_synchronization)



    pg, pg_store = _new_process_group_helper(

        group_world_size,

        group_rank,

        ranks,

        backend,

        default_store,

        group_name,

        backend_options=backend_options,

        timeout=timeout,

        pg_tag=pg_tag,

        device_id=device_id,

        group_desc=group_desc,

    )



                                                  

    _world.pg_group_ranks[pg] = {

        global_rank: group_rank for group_rank, global_rank in enumerate(ranks)

    }



    if _is_barrier_after_init() == 1:

                                                                                

                                                                        

                                 

                                                                              

                                                                            

                                                                          

                                                                             

                                                              

        logger.info(

            "Performing barrier after ProcessGroup initialization since "

            "TORCH_DIST_INIT_BARRIER = 1"

        )

        if backend == Backend.MPI:

                                     

            barrier()

        else:

            barrier_store = pg_store if use_local_synchronization else default_store

            world_size = len(ranks) if use_local_synchronization else get_world_size()

                                                                          

                                                                

            _store_based_barrier(

                global_rank, barrier_store, group_name, world_size, timeout

            )



    return pg





def new_subgroups(

    group_size=None,

    group=None,

    timeout=None,

    backend=None,

    pg_options=None,

    group_desc=None,

):

    

    if group_size is None:

        if not torch.cuda.is_available():

            raise ValueError(

                "Default group size only takes effect when CUDA is available."

                "If your subgroup using a backend that does not depend on CUDA,"

                "please pass in 'group_size' correctly."

            )

        group_size = torch.cuda.device_count()

    if group_size <= 0:

        raise ValueError(f"The arg 'group_size' ({group_size}) must be positive")



    world_size = get_world_size(group=group)

    if world_size < group_size:

        raise ValueError(

            f"The arg 'group_size' ({group_size}) must not exceed the world size ({world_size})"

        )

    if world_size % group_size != 0:

        raise ValueError(

            f"The world size ({world_size}) must be divisible by '{group_size=}'"

        )



                                                                                                                          

    ranks = get_process_group_ranks(group=group)

    ranks_per_subgroup_list = [

        ranks[i : i + group_size] for i in range(0, len(ranks), group_size)

    ]

    return new_subgroups_by_enumeration(

        ranks_per_subgroup_list,

        timeout=timeout,

        backend=backend,

        pg_options=pg_options,

        group_desc=group_desc,

    )





def new_subgroups_by_enumeration(

    ranks_per_subgroup_list,

    timeout=None,

    backend=None,

    pg_options=None,

    group_desc=None,

):

    

    if ranks_per_subgroup_list is None or len(ranks_per_subgroup_list) == 0:

        raise ValueError("The arg 'ranks_per_subgroup_list' cannot be empty")



    subgroups = []

    cur_subgroup = None

                                                                                       

    rank_to_ranks_dict = {}                               

    for ranks in ranks_per_subgroup_list:

        subgroup = new_group(

            ranks=ranks,

            timeout=timeout,

            backend=backend,

            pg_options=pg_options,

            group_desc=group_desc,

        )

        subgroups.append(subgroup)

        my_rank = get_rank()

        for rank in ranks:

            if rank in rank_to_ranks_dict:

                raise ValueError(

                    f"Rank {rank} has appeared in both subgroup {rank_to_ranks_dict[rank]} and {ranks}"

                )

            rank_to_ranks_dict[rank] = ranks

            if my_rank == rank:

                cur_subgroup = subgroup

                logger.info("Rank %s is assigned to subgroup %s", rank, ranks)



    return cur_subgroup, subgroups





def _find_pg_by_ranks_and_tag(tag: str, ranks: list[int]) -> Optional[ProcessGroup]:

    if len(tag) > 0 and not tag.startswith("ptd:") and not tag.startswith("user:"):

        tag = f"user:{tag}"



    for group in _world.tags_to_pg.get(tag, []):

        if group.size() != len(ranks):

            continue



        group_ranks = get_process_group_ranks(group)

        good = all(r in group_ranks for r in ranks)

        if good:

            return group

    return None





def _find_or_create_pg_by_ranks_and_tag(

    tag: str, ranks: list[int], stride: int

) -> ProcessGroup:

    assert len(ranks) % stride == 0, (

        f"Ranks length ({len(ranks)}) must be divisible by stride ({stride})"

    )



    my_rank = get_rank()

    my_ranks = None



    if stride == len(ranks):

        my_ranks = ranks.copy()

        assert my_rank in my_ranks, "rankset doesn't include the current node"

    else:

        for i in range(0, len(ranks), stride):

            rank_set = ranks[i : i + stride]

            if my_rank in rank_set:

                my_ranks = rank_set

        assert my_ranks is not None, "rankset doesn't include the current node"



    my_ranks = sorted(my_ranks)



    pg = _find_pg_by_ranks_and_tag(tag, my_ranks)

    if pg is not None:

        return pg

    if tag == "":

        raise ValueError("Cannot automatically create PG with empty tag")

                                                    

    return _new_group_with_tag(my_ranks, pg_tag=tag)





def _get_group_tag(pg: ProcessGroup) -> str:

    

    tag = _world.pg_to_tag[pg]

    tag = tag.removeprefix("user:")

    return tag





def _get_process_group_name(pg: ProcessGroup) -> str:

    return _world.pg_names.get(pg, "None")





def _get_process_group_store(pg: ProcessGroup) -> Store:

    return _world.pg_map[pg][1]

