                          

from __future__ import annotations                              



import copy

import operator

import threading

import warnings

import weakref

from dataclasses import dataclass

from functools import reduce

from typing import Callable, cast, Optional, TYPE_CHECKING

from typing_extensions import deprecated



import torch

import torch.distributed as dist

import torch.distributed._shard.sharding_spec as shard_spec

from torch._utils import _get_device_module

from torch.distributed import distributed_c10d, rpc

from torch.distributed._shard._utils import DEPRECATE_MSG

from torch.distributed._shard.sharding_spec._internals import (

    check_tensor,

    validate_non_overlapping_shards_metadata,

)

from torch.distributed._shard.sharding_spec.api import (

    _dispatch_custom_op,

    _has_custom_op,

)

from torch.distributed.remote_device import _remote_device

from torch.utils import _pytree as pytree



from .metadata import ShardedTensorMetadata, TensorProperties

from .reshard import reshard_local_shard, reshuffle_local_shard

from .shard import Shard

from .utils import (

    _flatten_tensor_size,

    _parse_and_validate_remote_device,

    _validate_output_tensor_for_gather,

    build_global_metadata,

    build_metadata_from_local_shards,

)





if TYPE_CHECKING:

    from collections.abc import Sequence



    from torch.distributed._shard.metadata import ShardMetadata





                                      

_sharded_tensor_lock = threading.Lock()

_sharded_tensor_current_id = 0

_sharded_tensor_map: dict[int, weakref.ReferenceType[ShardedTensor]] = {}



                     

_SHARDED_OPS: dict[Callable, Callable] = {}



                     

_CUSTOM_SHARDED_OPS: dict[Callable, Callable] = {}





def _register_remote_shards(

    sharded_tensor_id: int, rrefs: list[rpc.RRef[Shard]], rpc_rank: int

):

    with _sharded_tensor_lock:

        if sharded_tensor_id not in _sharded_tensor_map:

            raise RuntimeError(

                f"Could not find sharded_tensor_id: {sharded_tensor_id} in map: {_sharded_tensor_map.keys()}"

            )



        sharded_tensor = _sharded_tensor_map[sharded_tensor_id]()

        if sharded_tensor is None:

            raise RuntimeError("ShardedTensor weakref has been deallocated")

        else:

            sharded_tensor._register_remote_shards(rrefs, rpc_rank)





class ShardedTensorBase(torch.Tensor):

    _sharding_spec: shard_spec.ShardingSpec

    _metadata: ShardedTensorMetadata

    _local_shards: list[Shard]



    def __new__(cls, sharding_spec: shard_spec.ShardingSpec, *size, **kwargs):

                                                                         

                                          

        torch._C._log_api_usage_once("torch.distributed._shard.sharded_tensor")



                                                               

        if not isinstance(sharding_spec, shard_spec.ShardingSpec):

            raise ValueError(f"Expecting ShardingSpec but got: {type(sharding_spec)}")



        sizes = _flatten_tensor_size(size)

        dtype = kwargs["dtype"]

        layout = kwargs["layout"]

        pin_memory = kwargs["pin_memory"]

        requires_grad = kwargs["requires_grad"]



        if dtype is None:

            dtype = torch.get_default_dtype()



        tensor_properties = TensorProperties(

            dtype, layout, requires_grad, pin_memory=pin_memory

        )

        sharded_tensor_metadata = sharding_spec.build_metadata(

            sizes, tensor_properties=tensor_properties

        )



        r = torch.Tensor._make_wrapper_subclass(

            cls,

            sizes,

            dtype=dtype,

            layout=layout,

            pin_memory=pin_memory,

            requires_grad=requires_grad,

        )

                           

        r._sharding_spec = sharding_spec

                      

        r._metadata = sharded_tensor_metadata

                          

        r._local_shards = []

        return r



    def metadata(self) -> ShardedTensorMetadata:

        

        return self._metadata



    def local_shards(self) -> list[Shard]:

        

        return self._local_shards



    @classmethod

    def _init_from_local_shards_and_global_metadata(

        cls,

        local_shards: list[Shard],

        sharded_tensor_metadata: ShardedTensorMetadata,

        sharding_spec=None,

    ) -> ShardedTensorBase:

        

        shards_metadata = sharded_tensor_metadata.shards_metadata

        tensor_properties = sharded_tensor_metadata.tensor_properties



        if len(shards_metadata) == 0:

            raise ValueError("shards_metadata must not be empty!")



        if tensor_properties.layout != torch.strided:

            raise ValueError("Only torch.strided layout is currently supported")



        if sharding_spec is None:

            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)

        else:

            spec = sharding_spec



        sharded_tensor_base = ShardedTensorBase.__new__(

            ShardedTensor,

            spec,

            sharded_tensor_metadata.size,

            dtype=tensor_properties.dtype,

            layout=tensor_properties.layout,

            pin_memory=tensor_properties.pin_memory,

            requires_grad=tensor_properties.requires_grad,

        )



                                                      

        validate_non_overlapping_shards_metadata(shards_metadata)



                                                                                             

        check_tensor(shards_metadata, list(sharded_tensor_metadata.size))



                                           

        sharded_tensor_base._local_shards = local_shards

        return sharded_tensor_base



    @classmethod

    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):                          

        raise RuntimeError(

            f"A {cls.__name__} object is being used from c++ while calling {func.__module__}.{func.__name__} "

            "but the there is no custom __torch_dispatch__ implementation for it."

        )





class ShardedTensor(ShardedTensorBase):

    



    def __new__(cls, sharding_spec: shard_spec.ShardingSpec, *size, **kwargs):

        self = super().__new__(cls, sharding_spec, *size, **kwargs)

        return self



    def __init__(

        self,

        sharding_spec: shard_spec.ShardingSpec,

        *size,

        dtype=None,

        layout=torch.strided,

        requires_grad=False,

        pin_memory=False,

        memory_format=torch.contiguous_format,

        process_group=None,

        init_rrefs=False,

    ):

                                                        

                                             

        self._prepare_init(process_group=process_group, init_rrefs=init_rrefs)



        if layout != torch.strided:

            raise ValueError("Only torch.strided layout is currently supported")



        if memory_format != torch.contiguous_format:

            raise ValueError(

                "Only torch.contiguous_format memory_format is currently supported"

            )



        self._metadata.tensor_properties.memory_format = memory_format



        current_rank = dist.get_rank()               



        for shard_metadata in self._metadata.shards_metadata:

            rank, device = _parse_and_validate_remote_device(

                self._process_group, shard_metadata.placement

            )

            if rank == current_rank:

                local_tensor = _create_tensor_from_params(

                    shard_metadata.shard_sizes,

                    local_device=device,

                    tensor_properties=self._metadata.tensor_properties,

                )

                self._local_shards.append(Shard(local_tensor, shard_metadata))



                                                                                  

        self._post_init()



    def _prepare_init(self, process_group=None, init_rrefs=False):

        self._init_rrefs = init_rrefs

        self._sharded_tensor_id = None



        self._process_group = self._normalize_pg(process_group)

        self._remote_shards: dict[int, list[rpc.RRef[Shard]]] = {}



    def _post_init(self):

                                      

        if self._init_rrefs:

            with _sharded_tensor_lock:

                global _sharded_tensor_current_id, _sharded_tensor_map

                self._sharded_tensor_id = _sharded_tensor_current_id

                _sharded_tensor_map[self._sharded_tensor_id] = weakref.ref(self)

                _sharded_tensor_current_id += 1



            if not rpc._is_current_rpc_agent_set():

                raise RuntimeError(

                    "RPC Framework needs to be initialized using"

                    " torch.distributed.rpc.init_rpc if init_rrefs is set to True"

                )

            self._init_rpc()



    def __del__(self):

                                  

        with _sharded_tensor_lock:

            global _sharded_tensor_current_id, _sharded_tensor_map

            if (

                hasattr(self, "_sharded_tensor_id")

                and self._sharded_tensor_id in _sharded_tensor_map

            ):

                _sharded_tensor_map.pop(self._sharded_tensor_id)                               



    def _init_rpc(self):

                                          

        pg_rank = dist.get_rank()

        rpc_rank = rpc.get_worker_info().id

        if pg_rank != rpc_rank:

            raise ValueError(

                f"Default ProcessGroup and RPC ranks must be "

                f"the same for ShardedTensor, found process group rank: "

                f"{pg_rank} and RPC rank: {rpc_rank}"

            )



        self._remote_shards = {}



                                            

        worker_infos = rpc._get_current_rpc_agent().get_worker_infos()

        rank_to_name = {}

        name_to_rank = {}



        for worker_info in worker_infos:

            rank_to_name[worker_info.id] = worker_info.name

            name_to_rank[worker_info.name] = worker_info.id



        all_tensor_ids = rpc.api._all_gather(self._sharded_tensor_id)



                                                     

        futs = []

        rpc_rank = rpc.get_worker_info().id

        for rank in range(dist.get_world_size()):

                        

            if rank == dist.get_rank():

                continue



            if len(self.local_shards()) != 0:

                rrefs: list[rpc.RRef[Shard]] = [

                    rpc.RRef(shard) for shard in self.local_shards()

                ]

                fut = rpc.rpc_async(

                    rank,

                    _register_remote_shards,

                    args=(all_tensor_ids[rank_to_name[rank]], rrefs, rpc_rank),

                )

                futs.append(fut)



        torch.futures.wait_all(futs)



                                                      

        rpc.api._all_gather(None)



    def _get_preferred_device(self) -> torch.device:

        

        backend = dist.get_backend(self._process_group)

        if backend == dist.Backend.NCCL:

            return torch.device(torch.cuda.current_device())

        elif backend == dist.Backend.GLOO:

            return torch.device("cpu")

        else:

            backend_config = dist.BackendConfig(backend)

            for device, backend_str in backend_config.get_device_backend_map().items():

                if backend_str == backend and device != "cpu":

                    return torch.device(

                        device, _get_device_module(device).current_device()

                    )

        return torch.device("cpu")



    def gather(                          

        self,

        dst: int = 0,

        out: Optional[torch.Tensor] = None,

        enforce_dtype: bool = False,

        dtype: Optional[torch.dtype] = None,

    ) -> None:

        



        def shard_size(shard_md):

            return reduce(operator.mul, shard_md.shard_sizes)                              



        if enforce_dtype:

            warnings.warn(

                "`enforce_dtype` is deprecated. Please use `dtype` instead.",

                FutureWarning,

                stacklevel=2,

            )



        rank = dist.get_rank(self._process_group)

        full_size = self.metadata().size

        _validate_output_tensor_for_gather(rank, dst, full_size, out)



        local_shards = self.local_shards()

        world_size = dist.get_world_size(self._process_group)

        rank_sizes = [0 for _ in range(world_size)]

        max_rank_size = 0

        shard_placement: dict[ShardMetadata, tuple[int, int]] = {}

                       

        for shard_md in self.metadata().shards_metadata:

            shard_rank = cast(_remote_device, shard_md.placement).rank()

            assert shard_rank is not None



            shard_placement[shard_md] = (shard_rank, rank_sizes[shard_rank])

            rank_sizes[shard_rank] += shard_size(shard_md)

            max_rank_size = max(max_rank_size, rank_sizes[shard_rank])



        gather_list: Optional[list[torch.Tensor]]

        if rank == dst:

            assert out is not None

            if enforce_dtype:

                                                                                 

                dtype = out.dtype

                                                  

            gather_list = [

                torch.empty((max_rank_size,), device=out.device, dtype=dtype)

                for _ in range(world_size)

            ]

        else:

            gather_list = None



        with torch.no_grad():

            if enforce_dtype and len(local_shards) > 0:

                                                                                 

                dtype = local_shards[0].tensor.dtype

            data = torch.empty(

                max_rank_size, device=self._get_preferred_device(), dtype=dtype

            )



            for shard in local_shards:

                src = shard.tensor.flatten()

                if src.nelement() == 0:

                    warnings.warn(

                        "Gathering a tensor with zero elements on rank " + str(rank)

                    )

                    continue

                shard_offset = shard_placement[shard.metadata][1]

                data[shard_offset : shard_offset + src.numel()].copy_(src)



        dist.gather(

            tensor=data,

            gather_list=gather_list,

            dst=dst,

            group=self._process_group,

        )

        if rank != dst:

            return

                                                                                        

        out = cast(torch.Tensor, out)

        assert gather_list is not None



        full_size = self.metadata().size

        dims = len(full_size)

        for shard_md in self.metadata().shards_metadata:

            rank, rank_offset = shard_placement[shard_md]

            tensor = gather_list[rank]

            tensor = tensor[rank_offset : rank_offset + shard_size(shard_md)]

            tensor = tensor.view(shard_md.shard_sizes)



            out_narrow_view = out

            for dim in range(dims):

                out_narrow_view = out_narrow_view.narrow(

                    dim,

                    shard_md.shard_offsets[dim],

                    shard_md.shard_sizes[dim],

                )



            out_narrow_view.copy_(tensor)



    def cpu(

        self, memory_format=torch.preserve_format, process_group=None

    ) -> ShardedTensor:

        

                                                                              

                                                                                    

        if (

            memory_format != torch.preserve_format

            and memory_format != torch.contiguous_format

        ):

            raise RuntimeError(

                "Only `torch.contiguous_format` or "

                "`torch.preserve_format` is supported!"

            )

        all_on_cpu = True

        for meta in self.metadata().shards_metadata:

            all_on_cpu &= meta.placement.device().type == "cpu"                            



                                                                      

        if all_on_cpu:

            return self



                                                      

        list_shards: list[Shard] = []

                                                           

        for shard in self._local_shards:

            cpu_tensor = shard.tensor.cpu(memory_format=memory_format)                          

            metadata = copy.deepcopy(shard.metadata)

            metadata.placement._device = torch.device("cpu")                            

            list_shards.append(Shard(cpu_tensor, metadata))



        st_meta = copy.deepcopy(self.metadata())

        for meta in st_meta.shards_metadata:

            if meta.placement.device().type != "cpu":                            

                meta.placement._device = torch.device("cpu")                            



        pg = self._process_group if process_group is None else process_group

        st_cpu = ShardedTensor._init_from_local_shards_and_global_metadata(

            list_shards,

            sharded_tensor_metadata=st_meta,

            process_group=pg,

            init_rrefs=self._init_rrefs,

        )

        return st_cpu



    def cuda(

        self,

        device=None,

        non_blocking=False,

        memory_format=torch.preserve_format,

        process_group=None,

    ) -> ShardedTensor:

        

        if (

            memory_format != torch.preserve_format

            and memory_format != torch.contiguous_format

        ):

            raise RuntimeError(

                "Only `torch.contiguous_format` or "

                "`torch.preserve_format` is supported!"

            )



        if device is not None:

            device = torch.device(device) if isinstance(device, str) else device

            assert (

                isinstance(device, torch.device)

                and device.index == torch.cuda.current_device()

            ), (

                """Only device without device id (e.g. "cpu" or "cuda") is expected for ShardedTensor!"""

            )



        current_device = torch.device(torch.cuda.current_device())

                                                                

        list_shards: list[Shard] = []

                                                                      

                                                                   

                                                           

        for shard in self._local_shards:

            cuda_tensor = shard.tensor.cuda(

                device=current_device,

                non_blocking=non_blocking,

                memory_format=memory_format,

            )                          

            metadata = copy.deepcopy(shard.metadata)

            metadata.placement._device = current_device                            



            list_shards.append(Shard(cuda_tensor, metadata))



        st_meta = copy.deepcopy(self.metadata())

        for meta in st_meta.shards_metadata:

            if meta.placement.device().type != "cuda":                            

                meta.placement._device = current_device                            



        pg = self._process_group if process_group is None else process_group

                                                                              

                                                       

        st_cuda = ShardedTensor._init_from_local_shards_and_global_metadata(

            list_shards,

            sharded_tensor_metadata=st_meta,

            process_group=pg,

            init_rrefs=self._init_rrefs,

        )

        return st_cuda



    def to(self, *args, **kwargs) -> ShardedTensor:

        current_device: torch.device

        if self._local_shards:

            current_device = self._local_shards[0].tensor.device

        elif self._process_group._get_backend_name() == "gloo":

            current_device = torch.device("cpu")

        else:

            current_device = torch.device(torch.cuda.current_device())

        current_dtype = self.dtype

        device_to = current_device

        dtype_to = current_dtype

        if len(args) == 1:

            if isinstance(args[0], torch.dtype):

                dtype_to = args[0]

            elif isinstance(args[0], torch.device):

                device_to = args[0]

            elif isinstance(args[0], (str, int)):

                device_to = torch.device(args[0])

            elif isinstance(args[0], torch.Tensor):

                dtype_to = args[0].dtype

                device_to = args[0].device

            else:

                raise RuntimeError(f"ShardedTensor.to() have wrong arguments: {args}")

        elif len(args) == 2:

            device_to, dtype_to = args

        else:

            dtype_to = kwargs.get("dtype", current_dtype)

            device_to = kwargs.get("device", current_device)



        device_to = (

            torch.device(device_to) if isinstance(device_to, (str, int)) else device_to

        )



        if device_to.type == "cuda":

                                                                  

                                               

            current_idx = torch.cuda.current_device()

            if device_to.index != current_idx:

                warnings.warn(

                    "ShardedTensor.to only move tensor to its current device"

                    "If you want to put to different device, use `reshard` instead."

                )

            device_to = torch.device(current_idx)



        copy_tensor = kwargs.get("copy", False)

        non_blocking = kwargs.get("non_blocking", False)

        memory_format = kwargs.get("memory_format", torch.preserve_format)

        process_group = kwargs.get("process_group", None)



        if (

            not copy_tensor

            and dtype_to == current_dtype

            and device_to == current_device

        ):

                                                                  

            return self



                                                                

        list_shards: list[Shard] = []



        for shard in self._local_shards:

            new_tensor = shard.tensor.to(                               

                device=device_to,

                dtype=dtype_to,

                non_blocking=non_blocking,

                copy=copy_tensor,

                memory_format=memory_format,

            )

            metadata = copy.deepcopy(shard.metadata)

            if metadata.placement is not None:

                metadata.placement._device = device_to

            list_shards.append(Shard(new_tensor, metadata))



                         

        st_meta = copy.deepcopy(self.metadata())

        st_meta.tensor_properties.dtype = dtype_to

        for meta in st_meta.shards_metadata:

            meta.placement._device = device_to                            



        pg = self._process_group if process_group is None else process_group

                                                                              

                                                       

        st_to = ShardedTensor._init_from_local_shards_and_global_metadata(

            list_shards,

            sharded_tensor_metadata=st_meta,

            process_group=pg,

            init_rrefs=self._init_rrefs,

        )

        return st_to



    @classmethod

    def _normalize_pg(

        cls, process_group: Optional[dist.ProcessGroup]

    ) -> dist.ProcessGroup:

        if process_group is not None:

            return process_group

        return distributed_c10d._get_default_group()



    @classmethod

    def _init_from_local_shards(

        cls,

        local_shards: list[Shard],

        *global_size,

        process_group=None,

        init_rrefs=False,

    ):

                                                                                                    

                                                                                 

                                                                                                        

                                                                                  

                                                                                                            

                                                              

        recalc_metadata = False

        for dim in global_size:

            if dim is None:

                recalc_metadata = True

        if recalc_metadata:

            global_size = tuple(

                0 if dim_size is None else dim_size for dim_size in global_size

            )

                                                     

        process_group = cls._normalize_pg(process_group)

        current_rank = dist.get_rank()                                  

        world_size = dist.get_world_size(process_group)



        local_sharded_tensor_metadata: Optional[ShardedTensorMetadata] = None

        global_tensor_size = _flatten_tensor_size(global_size)



        if len(local_shards) > 0:

            local_sharded_tensor_metadata = build_metadata_from_local_shards(

                local_shards, global_tensor_size, current_rank, process_group

            )



                                                                                   

                                                           

        gathered_metadatas: list[Optional[ShardedTensorMetadata]] = []

        if world_size > 1:

            gathered_metadatas = [None for _ in range(world_size)]



            dist.all_gather_object(

                gathered_metadatas, local_sharded_tensor_metadata, group=process_group

            )

        else:

            gathered_metadatas = [local_sharded_tensor_metadata]



        global_sharded_tensor_metadata = build_global_metadata(

            gathered_metadatas, recalc_metadata=recalc_metadata

        )

        if recalc_metadata:

                                                                                      

                                                                 

            assert (

                len(local_shards) > 0

                and len(global_sharded_tensor_metadata.shards_metadata) > current_rank

            ), (

                f"# for metadata recalculation, local_shards must be larger than 0 "

                f"actual:{len(local_shards)}, # glb metadata must be greater than any rank id, "

                f"# metadata:{len(global_sharded_tensor_metadata.shards_metadata)}, rank id:{current_rank}"

            )

            local_md = [

                shard_md

                for shard_md in global_sharded_tensor_metadata.shards_metadata

                if shard_md.placement.rank() == current_rank

            ]

            assert len(local_md) == 1, (

                f"should has and only has one metadata for local rank, actual:{local_md}"

            )

            local_shards[0].metadata = local_md[0]

        tensor_properties = global_sharded_tensor_metadata.tensor_properties



                                                                                      

                                

        spec = shard_spec._infer_sharding_spec_from_shards_metadata(

            global_sharded_tensor_metadata.shards_metadata

        )

        sharded_tensor = cls.__new__(

            cls,

            spec,

            global_sharded_tensor_metadata.size,

            dtype=tensor_properties.dtype,

            layout=tensor_properties.layout,

            pin_memory=tensor_properties.pin_memory,

            requires_grad=tensor_properties.requires_grad,

        )

        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)



                                                          

        sharded_tensor._local_shards = local_shards



                                                                            

        sharded_tensor._post_init()

        return sharded_tensor



    @classmethod

    @deprecated(DEPRECATE_MSG, category=FutureWarning)

    def _init_from_local_tensor(

        cls,

        local_tensor: torch.Tensor,

        sharding_spec: shard_spec.ShardingSpec,

        *global_size: Sequence[int],

        process_group: Optional[dist.ProcessGroup] = None,

        init_rrefs=False,

    ) -> ShardedTensor:

        

        if not local_tensor.is_contiguous():

            raise ValueError("local_tensor is not a contiguous Tensor.")



        global_tensor_size = _flatten_tensor_size(global_size)

        tensor_properties = TensorProperties(

            dtype=local_tensor.dtype,

            layout=local_tensor.layout,

            requires_grad=local_tensor.requires_grad,

            memory_format=torch.contiguous_format,

            pin_memory=local_tensor.is_pinned(),

        )

        sharded_tensor_metadata = sharding_spec.build_metadata(

            global_tensor_size, tensor_properties

        )



        process_group = cls._normalize_pg(process_group)

        current_rank = dist.get_rank()                                  



        local_shards: list[Shard] = []

        for shard_metadata in sharded_tensor_metadata.shards_metadata:

            rank, _device = _parse_and_validate_remote_device(

                process_group, shard_metadata.placement

            )

            if rank == current_rank:

                local_shards.append(Shard(local_tensor, shard_metadata))



                                                                                  

                                                            

        return ShardedTensor._init_from_local_shards_and_global_metadata(

            local_shards,

            sharded_tensor_metadata,

            process_group=process_group,

            init_rrefs=init_rrefs,

            sharding_spec=sharding_spec,

        )



    @classmethod

    def _init_from_local_shards_and_global_metadata(                          

        cls,

        local_shards: list[Shard],

        sharded_tensor_metadata: ShardedTensorMetadata,

        process_group=None,

        init_rrefs=False,

        sharding_spec=None,

    ) -> ShardedTensor:

        

        process_group = cls._normalize_pg(process_group)

        current_rank = dist.get_rank()                                  



        shards_metadata = sharded_tensor_metadata.shards_metadata



        local_shard_metadatas = []



                                                                               

        for shard_metadata in shards_metadata:                              

            rank, local_device = _parse_and_validate_remote_device(

                process_group, shard_metadata.placement

            )



            if current_rank == rank:

                local_shard_metadatas.append(shard_metadata)



        if len(local_shards) != len(local_shard_metadatas):

            raise RuntimeError(

                f"Number of local shards ({len(local_shards)}) does not match number of local "

                f"shards metadata in sharded_tensor_metadata ({len(local_shard_metadatas)}) "

                f"on rank ({current_rank}) "

            )



        shards_metadata = sharded_tensor_metadata.shards_metadata

        tensor_properties = sharded_tensor_metadata.tensor_properties



        if len(shards_metadata) == 0:

            raise ValueError("shards_metadata must not be empty!")



        if tensor_properties.layout != torch.strided:

            raise ValueError("Only torch.strided layout is currently supported")



        if sharding_spec is None:

            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)

        else:

            spec = sharding_spec



        sharded_tensor = ShardedTensor.__new__(

            ShardedTensor,

            spec,

            sharded_tensor_metadata.size,

            dtype=tensor_properties.dtype,

            layout=tensor_properties.layout,

            pin_memory=tensor_properties.pin_memory,

            requires_grad=tensor_properties.requires_grad,

        )



        def _raise_if_mismatch(expected, actual, prop_name, rank, is_property=False):

            tensor_property_or_metadata = (

                "tensor property" if is_property else "local ShardMetadata"

            )

            if expected != actual:

                raise ValueError(

                    f"Local shards' tensor {prop_name} property is incompatible with "

                    f"{tensor_property_or_metadata} on rank {rank}: "

                    f"{tensor_property_or_metadata} {prop_name}={expected}, "

                    f"local shard tensor {prop_name}={actual}."

                )



        for shard in local_shards:

            shard_meta = shard.metadata

            local_shard_tensor = shard.tensor

            placement = shard_meta.placement

            assert placement is not None, "Must specify placement for `Shard`!"

            rank = placement.rank()

            local_device = placement.device()



            _raise_if_mismatch(

                tensor_properties.layout,

                local_shard_tensor.layout,

                "layout",

                rank,

                True,

            )

            if not local_shard_tensor.is_contiguous():

                raise ValueError(

                    "Only torch.contiguous_format memory_format is currently supported"

                )



            _raise_if_mismatch(

                shard_meta.shard_sizes,

                list(local_shard_tensor.size()),

                "size",

                rank,

            )

            _raise_if_mismatch(

                tensor_properties.pin_memory,

                local_shard_tensor.is_pinned(),

                "pin_memory",

                rank,

                True,

            )

            _raise_if_mismatch(local_device, local_shard_tensor.device, "device", rank)

            _raise_if_mismatch(

                tensor_properties.dtype,

                local_shard_tensor.dtype,

                "dtype",

                rank,

                True,

            )

            _raise_if_mismatch(

                tensor_properties.requires_grad,

                local_shard_tensor.requires_grad,

                "requires_grad",

                rank,

                True,

            )



                                                      

        validate_non_overlapping_shards_metadata(shards_metadata)



                                                                                             

        check_tensor(shards_metadata, list(sharded_tensor_metadata.size))



                                           

        sharded_tensor._local_shards = local_shards

        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)



                                                                            

        sharded_tensor._post_init()

        return sharded_tensor



    def sharding_spec(self) -> shard_spec.ShardingSpec:

        

        return self._sharding_spec



    @deprecated(DEPRECATE_MSG, category=FutureWarning)

    def reshard(self, resharding_spec: shard_spec.ShardingSpec) -> ShardedTensor:

        

        if not isinstance(

            resharding_spec, shard_spec.ChunkShardingSpec

        ) or not isinstance(self._sharding_spec, shard_spec.ChunkShardingSpec):

            raise NotImplementedError("Only ChunkShardingSpec supported for reshard.")

        if len(self.local_shards()) != 1:

            raise NotImplementedError("Only single local shard supported for reshard.")



        if self._sharding_spec.dim == resharding_spec.dim:                              

            if self._sharding_spec.placements == resharding_spec.placements:                              

                return self

            else:

                local_shards, shards_metadata = reshuffle_local_shard(

                    self.local_tensor(),

                    self.size(),                          

                    self._sharding_spec,

                    resharding_spec,

                    self._process_group,

                )

        else:

            local_shards, shards_metadata = reshard_local_shard(

                self.local_tensor(),

                self.size(),                          

                self._sharding_spec,

                resharding_spec,

                self._process_group,

            )

        self._local_shards = local_shards

        self._metadata.shards_metadata = shards_metadata

        self._sharding_spec = resharding_spec

        return self



    def local_tensor(self) -> torch.Tensor:

        

        if len(self.local_shards()) != 1:

            raise NotImplementedError("Only single local shard is supported.")

        return self.local_shards()[0].tensor



    @classmethod

    @deprecated(DEPRECATE_MSG, category=FutureWarning)

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        def dispatch(st: ShardedTensor, func: Callable):

                                                                     

            if func in _CUSTOM_SHARDED_OPS:

                return _CUSTOM_SHARDED_OPS[func](types, args, kwargs, st._process_group)



                                                                

            if _has_custom_op(st._sharding_spec, func):

                return _dispatch_custom_op(

                    st._sharding_spec, func, types, args, kwargs, st._process_group

                )



            if func in _SHARDED_OPS:

                return _SHARDED_OPS[func](types, args, kwargs, st._process_group)



            raise RuntimeError(

                f"torch function '{func.__name__}', with args: {args} and "

                f"kwargs: {kwargs} not supported for ShardedTensor!"

            )



                                                                             

        st_instance = None



        def find_sharded_tensor(e):

            nonlocal st_instance

            if st_instance is None and isinstance(e, ShardedTensor):

                st_instance = e



        pytree.tree_map_(find_sharded_tensor, args)

        pytree.tree_map_(find_sharded_tensor, kwargs)



        if st_instance is not None:

            return dispatch(st_instance, func)



        raise RuntimeError(

            f"torch function '{func.__name__}', with args: {args} and "

            f"kwargs: {kwargs} not supported for ShardedTensor!"

        )



    def is_pinned(self) -> bool:                          

        

        return self._metadata.tensor_properties.pin_memory



    def _register_remote_shards(

        self, remote_shards: list[rpc.RRef[Shard]], rpc_rank: int

    ):

        self._remote_shards[rpc_rank] = remote_shards



    def remote_shards(self) -> dict[int, list[rpc.RRef[Shard]]]:

        

        if not self._init_rrefs:

            raise RuntimeError(

                "ShardedTensor created with init_rrefs=False, no RRefs to remote shards available"

            )

        return self._remote_shards



    def __hash__(self):

        return id(self)



    def __repr__(self) -> str:                          

        return f"ShardedTensor({self._metadata})"



    @dataclass

    class ProcessGroupState:

        



        local_rank: int

        global_rank: int

        local_world_size: int

        global_world_size: int



    def __getstate__(self):

        pg_state = ShardedTensor.ProcessGroupState(

            distributed_c10d.get_rank(self._process_group),

            distributed_c10d.get_rank(),

            distributed_c10d.get_world_size(self._process_group),

            distributed_c10d.get_world_size(),

        )



        return (

            self._local_shards,

            self._metadata,

            pg_state,

            self._sharding_spec,

            self._init_rrefs,

        )



    def __setstate__(self, state):

        self._sharded_tensor_id = None

        if not distributed_c10d.is_initialized():

            raise RuntimeError(

                "Need to initialize default process group using "

                '"init_process_group" before loading ShardedTensor'

            )



        (

            self._local_shards,

            self._metadata,

            pg_state,

            self._sharding_spec,

            self._init_rrefs,

        ) = state



                             

        from torch.distributed._shard.api import _get_current_process_group



        self._process_group = _get_current_process_group()



                                 

        local_rank = distributed_c10d.get_rank(self._process_group)

        if pg_state.local_rank != local_rank:

            raise RuntimeError(

                f"Local rank at save time was {pg_state.local_rank}, but at "

                f"load time was {local_rank}"

            )



        global_rank = distributed_c10d.get_rank()

        if pg_state.global_rank != global_rank:

            raise RuntimeError(

                f"Global rank at save time was {pg_state.global_rank}, but at "

                f"load time was {global_rank}"

            )



        local_world_size = distributed_c10d.get_world_size(self._process_group)

        if pg_state.local_world_size != local_world_size:

            raise RuntimeError(

                f"Local world size at save time was {pg_state.local_world_size}, "

                f"but at load time was {local_world_size}"

            )



        global_world_size = distributed_c10d.get_world_size()

        if pg_state.global_world_size != global_world_size:

            raise RuntimeError(

                f"Global world size at save time was {pg_state.global_world_size}, "

                f"but at load time was {global_world_size}"

            )



        self._post_init()





def _create_tensor_from_params(

    *size, local_device, tensor_properties: TensorProperties

):

    

    dtype = tensor_properties.dtype

    layout = tensor_properties.layout

    requires_grad = tensor_properties.requires_grad

    memory_format = tensor_properties.memory_format

    pin_memory = tensor_properties.pin_memory



    return torch.empty(

        *size,

        dtype=dtype,

        layout=layout,

        device=local_device,

        requires_grad=requires_grad,

        memory_format=memory_format,

        pin_memory=pin_memory,

    )

