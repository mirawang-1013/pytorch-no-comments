                                                                       

 

                                                                 

                                                         



r"""Zero Redundancy Optimizer."""



import collections

import copy

import enum

import inspect

import io

import logging

from itertools import chain

from typing import Any, Callable, Optional, Union



import torch

import torch.distributed as dist

from torch.distributed.algorithms.join import Join, Joinable, JoinHook

from torch.distributed.optim.utils import functional_optim_map

from torch.optim import Optimizer





__all__ = ["ZeroRedundancyOptimizer"]





logger = logging.getLogger(__name__)





                                                     

def _recursive_copy_to_device(

    value: Any,

    non_blocking: bool,

    device: torch.device,

) -> Any:

    

    if isinstance(value, torch.Tensor):

        return value.to(device, non_blocking=non_blocking)



    if isinstance(value, (list, tuple)):

        values = [

            _recursive_copy_to_device(val, non_blocking=non_blocking, device=device)

            for val in value

        ]

        return values if isinstance(value, list) else tuple(values)



    if isinstance(value, collections.abc.Mapping):

        return {

            key: _recursive_copy_to_device(

                val, non_blocking=non_blocking, device=device

            )

            for key, val in value.items()

        }



    return value





def _is_trainable(param: torch.Tensor) -> bool:

    

    return param.requires_grad





def _broadcast_object(

    obj: Any,

    src_rank: int,

    group: object = dist.group.WORLD,

    device: torch.device = torch.device("cpu"),

) -> Any:

    

    if dist.get_rank() == src_rank:

                         

        buffer = io.BytesIO()

        torch.save(obj, buffer)

        data = bytearray(buffer.getbuffer())

        length_tensor = torch.LongTensor([len(data)]).to(device)

        data_send_tensor = torch.ByteTensor(data).to(device)

        dist.broadcast(length_tensor, src=src_rank, group=group, async_op=False)

        dist.broadcast(data_send_tensor, src=src_rank, group=group, async_op=False)

    else:

                            

        length_tensor = torch.LongTensor([0]).to(device)

        dist.broadcast(length_tensor, src=src_rank, group=group, async_op=False)

        data_recv_tensor = torch.empty(

            [int(length_tensor.item())], dtype=torch.uint8, device=device

        )

        dist.broadcast(data_recv_tensor, src=src_rank, group=group, async_op=False)

        buffer = io.BytesIO(data_recv_tensor.cpu().numpy())

        obj = torch.load(buffer, map_location=device, weights_only=False)

    return obj





class _ZeROJoinHook(JoinHook):

    def __init__(self, zero):

        assert isinstance(zero, ZeroRedundancyOptimizer), (

            "ZeRO join hook requires passing in a ZeroRedundancyOptimizer "

            "instance as the state"

        )

        self.zero = zero

        super().__init__()



    def main_hook(self):

        

        self.zero.step()





class _DDPBucketAssignment:

    



    def __init__(

        self,

        bucket_index: int,

        parameters: list[torch.Tensor],

        offset: int,

    ):

        self.bucket_index = bucket_index

        self.parameters = parameters

        self.offset = offset

        if len(self.parameters) == 0:

            raise ValueError("Empty bucket assignment")

                                                                          

        self.device: torch.device = self.parameters[0].device

        self.tensor: Optional[torch.Tensor] = None





class _OverlapStatus(enum.IntEnum):

    



    UNINITIALIZED = 0

    DDP_HAS_REBUILT_BUCKETS = 1

    INITIALIZED = 2





class _OverlapInfo:

    



    def __init__(self, world_size) -> None:

        self.status: _OverlapStatus = _OverlapStatus.UNINITIALIZED

        self.shard_buckets: bool = False



                                            

        self.params_per_bucket: list[list[torch.Tensor]] = []

        self.params_per_rank: list[list[torch.Tensor]] = [[] for _ in range(world_size)]

        self.offsets: dict[int, int] = {}

                     

        self.assigned_ranks_per_bucket: list[set[int]] = []

        self.num_bucket_assignments: int = 0

        self.total_size: Optional[int] = None



                                

        self.broadcast_handles: list[Any] = []

        self.bucket_indices_seen: list[int] = []

                                         

        self.bucket_index_to_future: dict[int, torch.futures.Future] = {}

        self.bucket_index_to_bucket: dict[int, dist.GradBucket] = {}



    def wait_for_broadcasts(self) -> None:

        

        assert len(self.broadcast_handles) == self.num_bucket_assignments, (

            f"Missing at least one broadcast handle on rank {dist.get_rank()}"

        )

        _ = [x.wait() for x in self.broadcast_handles]

        self.broadcast_handles.clear()



    def clear_per_iter_info(self) -> None:

        

        self.bucket_indices_seen.clear()

        self.bucket_index_to_future.clear()

        self.bucket_index_to_bucket.clear()





class ZeroRedundancyOptimizer(Optimizer, Joinable):

    



    def __init__(

        self,

        params,

        optimizer_class: type[Optimizer],

        process_group: Optional[Any] = None,

        parameters_as_bucket_view: bool = False,

        overlap_with_ddp: bool = False,

        **defaults: Any,

    ):

        

                                                                    

        params = self._verify_and_init_params(params)

        self._verify_same_dense_param_type()



                                                                        

                                                                        

                                                                               

                                       

        self.initialized = False



        Optimizer.__init__(self, params, defaults)

        Joinable.__init__(self)

                                                                     

                             



                                                                        

        self._param_to_rank_cache: dict[torch.Tensor, int] = {}

        self._param_to_index_cache: dict[torch.Tensor, int] = {}

        self._partition_parameters_cache: list[list[dict]] = []

        self._index_to_param_cache: list[torch.Tensor] = []

        self._device_to_params_per_rank_cache: dict[

            torch.device, list[list[torch.Tensor]]

        ] = {}

        self._bucket_assignments_per_rank_cache: list[

            dict[int, _DDPBucketAssignment]

        ] = []

        self._is_trainable_mask = self._get_is_trainable_mask()



                                                                 

        self._default_device = self._all_params[0].device



        self.process_group = (

            process_group if process_group is not None else dist.group.WORLD

        )

        self.world_size: int = dist.get_world_size(self.process_group)

        self.rank: int = dist.get_rank(self.process_group)

        self.global_rank: int = dist.distributed_c10d.get_global_rank(

            self.process_group, self.rank

        )



        self._overlap_with_ddp: bool = overlap_with_ddp

        self._optim_defaults = defaults

        self._optim_constructor = self._get_optimizer_constructor(optimizer_class)



                                                                               

                                                                        

        if not overlap_with_ddp:

            self._init_local_optimizer()

        else:

            self._overlap_info: _OverlapInfo = _OverlapInfo(self.world_size)

            if parameters_as_bucket_view:

                logger.warning(

                    "`parameters_as_bucket_view=True` will be ignored since "

                    "`overlap_with_ddp=True`; instead, a different bucketing "

                    "strategy will be used"

                )



                                                                         

                                                                               

        self.parameters_as_bucket_view = parameters_as_bucket_view

        self._buckets: list[list[torch.Tensor]] = []

        self._build_param_buckets()



                                                                            

                                                     

        self._all_state_dicts: list[dict[str, Any]] = []



        self.initialized = True



    def _clear_cache(self) -> None:

        

        self._partition_parameters_cache.clear()

        self._param_to_rank_cache.clear()

        self._index_to_param_cache.clear()

        self._param_to_index_cache.clear()

        self._device_to_params_per_rank_cache.clear()

        self._bucket_assignments_per_rank_cache.clear()



    def add_param_group(self, param_group: dict[str, Any]) -> None:

        

        if self.initialized and self._overlap_with_ddp:

            raise RuntimeError(

                "ZeroRedundancyOptimizer with `overlap_with_ddp=True` only "

                "supports a single parameter group"

            )



        super().add_param_group(param_group)

                                                                            

                                                                           

                                               



        if self.initialized:

                                                       

            self._clear_cache()

            param_groups = self._partition_parameters()[self.rank]

                                                                        

                                                                            

                                      



                                                                             

                                                  

            if len(param_groups) == len(self.optim.param_groups) + 1:

                self.optim.add_param_group(param_groups[-1])



                                                       

            if self.parameters_as_bucket_view:

                self._build_param_buckets()



    def consolidate_state_dict(self, to: int = 0) -> None:

        

        self._check_overlap_initialized()



                                                                              

                                     

        self._sync_param_groups(self.param_groups, self.optim.param_groups)



                                                                            

        empty_messenger = torch.tensor(

            [0], dtype=torch.uint8, device=self._default_device

        )



                                                                            

                                                                             

                                                             

        self._all_state_dicts = []

        for rank in range(self.world_size):

            global_rank = dist.distributed_c10d.get_global_rank(

                self.process_group, rank

            )

            if self.rank == to:

                                                                              

                                        

                if rank == self.rank:

                                                         

                    self._all_state_dicts.append(

                        _recursive_copy_to_device(

                            self.optim.state_dict(),

                            non_blocking=True,

                            device=torch.device("cpu"),

                        )

                    )

                else:

                                                                      

                    local_state_dict = _broadcast_object(

                        empty_messenger,

                        src_rank=global_rank,

                        group=self.process_group,

                        device=self._default_device,

                    )

                    self._all_state_dicts.append(

                        _recursive_copy_to_device(

                            local_state_dict,

                            non_blocking=True,

                            device=torch.device("cpu"),

                        )

                    )

            else:

                if rank == self.rank:

                                                                 

                    _ = _broadcast_object(

                        self.optim.state_dict(),

                        src_rank=self.global_rank,

                        group=self.process_group,

                        device=self._default_device,

                    )

                elif rank != to:

                                                                            

                                           

                    _ = _broadcast_object(

                        empty_messenger,

                        src_rank=global_rank,

                        group=self.process_group,

                        device=self._default_device,

                    )



    def _verify_params_per_rank(

        self,

        params_per_rank: list[list[torch.Tensor]],

    ) -> None:

        

        if len(params_per_rank) != self.world_size:

            raise ValueError(

                "`params_per_rank` must have length equal to the world size"

            )

        all_params_set = set(self._all_params)

        for params in params_per_rank:

            for param in params:

                if param not in all_params_set:

                    raise ValueError(

                        "Passing a new parameter in `params_per_rank` that "

                        "was not passed into the ZeroRedundancyOptimizer "

                        "constructor"

                    )



    def _partition_param_group(

        self, param_group: dict[str, Any], params_per_rank: list[list[torch.Tensor]]

    ) -> None:

        

        for rank, params in enumerate(params_per_rank):

            rank_param_group = copy.copy(param_group)

            rank_param_group["params"] = params

            self._partition_parameters_cache[rank].append(rank_param_group)



    def _partition_parameters(

        self,

        params_per_rank: Optional[list[list[torch.Tensor]]] = None,

    ) -> list[list[dict]]:

        

        if params_per_rank is None:

                                                                

            if len(self._partition_parameters_cache) == 0:

                self._partition_parameters_cache = [[] for _ in range(self.world_size)]

                sizes = [0] * self.world_size

                for param_group in self.param_groups:

                    param_group_params_per_rank: list[list] = [

                        [] for _ in range(self.world_size)

                    ]

                                                                 

                    params_sorted = sorted(

                        param_group["params"], key=lambda t: t.numel(), reverse=True

                    )

                    for param in params_sorted:

                                                                                      

                        rank = self._get_min_index(sizes)

                        param_group_params_per_rank[rank].append(param)

                        sizes[rank] += param.numel()

                                                                            

                    self._partition_param_group(

                        param_group, param_group_params_per_rank

                    )



            return self._partition_parameters_cache



                                                                 

        assert len(self._partition_parameters_cache) == 0, (

            "Specifying `params_per_rank` should only be done when the "

            "parameters have not been partitioned yet"

        )

        if len(self.param_groups) != 1:

            raise RuntimeError(

                "Specifying `params_per_rank` only supports a single parameter group"

            )

        self._verify_params_per_rank(params_per_rank)

        self._partition_parameters_cache = [[] for _ in range(self.world_size)]



                                                              

        param_group = self.param_groups[0]

        self._partition_param_group(param_group, params_per_rank)



        return self._partition_parameters_cache



    @property

    def _param_to_rank(self) -> dict[torch.Tensor, int]:

        

        if len(self._param_to_rank_cache) == 0:

            for rank, param_groups in enumerate(self._partition_parameters()):

                for param_group in param_groups:

                    for param in param_group["params"]:

                        self._param_to_rank_cache[param] = rank

        return self._param_to_rank_cache



    @property

    def _param_to_index(self) -> dict[torch.Tensor, int]:

        

        if len(self._param_to_index_cache) == 0:

            self._param_to_index_cache = {

                p: i

                for i, p in enumerate(

                    chain.from_iterable(g["params"] for g in self.param_groups)

                )

            }

        return self._param_to_index_cache



    @property

    def _index_to_param(self) -> list[torch.Tensor]:

        

        if len(self._index_to_param_cache) == 0:

            self._index_to_param_cache = list(

                chain.from_iterable(g["params"] for g in self.param_groups)

            )

        return self._index_to_param_cache



    def _broadcast_params_from_rank(self, rank: int):

        

        assert not self._overlap_with_ddp, (

            "`_broadcast_params_from_rank()` should not be used if "

            "`overlap_with_ddp=True`; instead, the broadcasting should "

            "happen in the DDP communication hook"

        )

        handles = []

        if self.parameters_as_bucket_view:

            for dev_i_buckets in self._buckets:

                bucket = dev_i_buckets[rank]

                global_rank = dist.distributed_c10d.get_global_rank(

                    self.process_group, rank

                )

                handles.append(

                    dist.broadcast(

                        tensor=bucket,

                        src=global_rank,

                        group=self.process_group,

                        async_op=True,

                    )

                )

        else:

            param_groups = self._partition_parameters()[rank]

            global_rank = dist.distributed_c10d.get_global_rank(

                self.process_group, rank

            )

            for param_group in param_groups:

                handles.extend(

                    dist.broadcast(

                        tensor=param.data,

                        src=global_rank,

                        group=self.process_group,

                        async_op=True,

                    )

                    for param in param_group["params"]

                )

        return handles



    def _sync_params(self):

        

        handles = []

        for rank in range(self.world_size):

            handles.extend(self._broadcast_params_from_rank(rank))

        _ = [x.wait() for x in handles]



    @property

    def _device_to_params_per_rank(

        self,

    ) -> dict[torch.device, list[list[torch.Tensor]]]:

        

        assert self.parameters_as_bucket_view, (

            "`_device_to_params_per_rank` should only be used if "

            "`parameters_as_bucket_view=True`"

        )

        if len(self._device_to_params_per_rank_cache) == 0:

            for rank, param_groups in enumerate(self._partition_parameters()):

                for param_group in param_groups:

                    for param in param_group["params"]:

                        device = param.device

                        if device not in self._device_to_params_per_rank_cache:

                            self._device_to_params_per_rank_cache[device] = [

                                [] for _ in range(self.world_size)

                            ]

                        self._device_to_params_per_rank_cache[device][rank].append(

                            param

                        )

        return self._device_to_params_per_rank_cache



    def _get_min_index(

        self,

        values: list[int],

        disallowed_indices: Optional[set[int]] = None,

    ) -> int:

        

        min_index = -1

        min_value = float("inf")

        for i, value in enumerate(values):

            if disallowed_indices and i in disallowed_indices:

                continue

            if value < min_value:

                min_value = value

                min_index = i

        assert min_index >= 0, "All indices are disallowed"

        return min_index



    def _assign_bucket_subset_to_rank(

        self,

        bucket_index: int,

        bucket_params: list[torch.Tensor],

        bucket_offset: int,

        assigned_rank: int,

        assigned_ranks_per_bucket: list[set[int]],

    ) -> None:

        

        overlap_info = self._overlap_info

        if len(bucket_params) == 0:

            raise ValueError("Empty bucket assignment")

        params_per_rank = overlap_info.params_per_rank

        offsets = overlap_info.offsets



        self._bucket_assignments_per_rank_cache[assigned_rank][bucket_index] = (

            _DDPBucketAssignment(bucket_index, bucket_params, bucket_offset)

        )

        if self.global_rank == assigned_rank:

            offsets[bucket_index] = len(params_per_rank[assigned_rank])

        params_per_rank[assigned_rank].extend(bucket_params)

        assigned_ranks_per_bucket[bucket_index].add(assigned_rank)

        self._overlap_info.num_bucket_assignments += 1



    @property

    def _bucket_assignments_per_rank(self) -> list[dict[int, _DDPBucketAssignment]]:

        

        assert self._overlap_with_ddp, (

            "`_bucket_assignments_per_rank` only be used if `overlap_with_ddp=True`"

        )

        if len(self._bucket_assignments_per_rank_cache) > 0:

            return self._bucket_assignments_per_rank_cache



        overlap_info = self._overlap_info

        assert overlap_info.status == _OverlapStatus.INITIALIZED



        self._bucket_assignments_per_rank_cache = [{} for _ in range(self.world_size)]

        params_per_bucket = overlap_info.params_per_bucket



        if overlap_info.shard_buckets:

                                                                       

            assert overlap_info.total_size is not None, "`total_size` was not computed"

            threshold = overlap_info.total_size / self.world_size                          

            size_per_rank = [0 for _ in range(self.world_size)]



        num_buckets = len(params_per_bucket)

        overlap_info.assigned_ranks_per_bucket = [set() for _ in range(num_buckets)]

        assigned_ranks_per_bucket = overlap_info.assigned_ranks_per_bucket

        if not overlap_info.shard_buckets:

                                                              

            for bucket_index, bucket_params in enumerate(params_per_bucket):

                assert len(bucket_params) > 0, "Empty bucket"

                assigned_rank = self._get_assigned_rank(bucket_index)

                self._assign_bucket_subset_to_rank(

                    bucket_index,

                    bucket_params,

                    0,

                    assigned_rank,

                    assigned_ranks_per_bucket,

                )

        else:

                                                               

                                                                            

                                                                           

                                                                              

                                                                     

                                                                               

                                 

            params_per_bucket_enum = sorted(

                enumerate(params_per_bucket), key=lambda x: sum(p.numel() for p in x[1])

            )

            for bucket_index, bucket_params in params_per_bucket_enum:

                assert len(bucket_params) > 0, "Empty bucket"

                bucket_offset = 0

                assignment_size = 0

                for param_index, param in enumerate(bucket_params):

                    param_numel = param.numel()

                    if (

                        assignment_size + param_numel >= threshold

                        and param_index > bucket_offset

                    ):

                        assigned_rank = self._get_min_index(

                            size_per_rank, assigned_ranks_per_bucket[bucket_index]

                        )

                                                                            

                                                

                        self._assign_bucket_subset_to_rank(

                            bucket_index,

                            bucket_params[bucket_offset:param_index],

                            bucket_offset,

                            assigned_rank,

                            assigned_ranks_per_bucket,

                        )

                        size_per_rank[assigned_rank] += assignment_size

                        bucket_offset = param_index

                        assignment_size = 0

                    assignment_size += param_numel

                                                                          

                                          

                assigned_rank = self._get_min_index(

                    size_per_rank, assigned_ranks_per_bucket[bucket_index]

                )

                self._assign_bucket_subset_to_rank(

                    bucket_index,

                    bucket_params[bucket_offset:],

                    bucket_offset,

                    assigned_rank,

                    assigned_ranks_per_bucket,

                )

                size_per_rank[assigned_rank] += assignment_size



        return self._bucket_assignments_per_rank_cache



    def _local_step(

        self,

        gradients: Optional[list[Optional[torch.Tensor]]] = None,

        closure: Optional[Callable[[], float]] = None,

        **kwargs: Any,

    ) -> Optional[float]:

        

        Join.notify_join_context(self)

                                                     

        is_trainable_mask = self._get_is_trainable_mask()

        if is_trainable_mask != self._is_trainable_mask:

            if self._overlap_with_ddp:

                raise RuntimeError(

                    "ZeroRedundancyOptimizer with `overlap_with_ddp=True` "

                    "does not support changing parameter trainability at run "

                    "time"

                )

            logger.warning(

                "ZeroRedundancyOptimizer detected that the trainable "

                "parameters changed; rebuilding the parameter buckets if "

                "enabled"

            )

            self._build_param_buckets()

            self._is_trainable_mask = is_trainable_mask



                                                                              

                                     

        self._sync_param_groups(self.param_groups, self.optim.param_groups)



                                                   

        if gradients is None:

            loss = (

                self.optim.step(**kwargs)

                if closure is None

                else self.optim.step(closure=closure, **kwargs)

            )

        else:

            assert self._overlap_with_ddp, (

                "Specifying `gradients` should not "

                "be used when `overlap_with_ddp=False`"

            )

            assert closure is None, (

                "`closure` is not supported when using a local functional optimizer"

            )

            loss = self.optim.step(gradients=gradients)



                                                                           

                        

        self._sync_param_groups(self.optim.param_groups, self.param_groups)



        return loss



    def step(

        self,

        closure: Optional[Callable[[], float]] = None,

        **kwargs: Any,

    ) -> Optional[float]:

        

        if self._overlap_with_ddp:

            logger.warning(

                "`step()` should not be included in the training loop when "

                "`overlap_with_ddp=True`"

            )

            return None



                                          

        loss = self._local_step(closure=closure, **kwargs)



                                                                   

        self._sync_params()



        return loss



    def join_hook(self, **kwargs):

        

        return _ZeROJoinHook(self)



    @property

    def join_device(self) -> torch.device:

        

        return self._default_device



    @property

    def join_process_group(self) -> Any:

        

        return self.process_group



    def load_state_dict(self, state_dict: dict[str, Any]) -> None:

        

        self._check_overlap_initialized()



        for index, value in state_dict["state"].items():

            param = self._index_to_param[index]

            if self._param_to_rank[param] != self.rank:

                                                         

                state_dict["state"][index] = None

            else:

                                                                 

                self.optim.state[param] = _recursive_copy_to_device(

                    value, non_blocking=True, device=param.device

                )

                                                                          

                for state_name, state_value in self.optim.state[param].items():

                    if torch.is_tensor(state_value) and state_value.dim() == 0:

                        self.optim.state[param][state_name] = state_value.cpu()



        super().load_state_dict(state_dict)



                                                                          

        self._sync_param_groups(state_dict["param_groups"], self.param_groups)

        self._sync_param_groups(self.param_groups, self.optim.param_groups)



    def state_dict(self) -> dict[str, Any]:

        

        self._check_overlap_initialized()



        if len(self._all_state_dicts) == 0:

            raise RuntimeError(

                "Optimizer state has not been consolidated on this rank. "

                f"Please call `consolidate_state_dict(to={self.rank})` on "

                "all ranks beforehand if you meant to save the global state."

            )



                                                                        

                            

        state_dict = super().state_dict()



                                                                         

                                                                    

        for rank, local_state_dict in enumerate(self._all_state_dicts):

            local_param_groups = local_state_dict["param_groups"]

            global_param_groups = self._partition_parameters()[rank]

            assert len(local_param_groups) == len(global_param_groups), (

                "Mismatch between number of local and global parameter groups"

            )



            for local_param_group, global_param_group in zip(

                local_param_groups, global_param_groups

            ):

                                                                 

                                                                  

                local_param_indices = local_param_group["params"]

                global_params = global_param_group["params"]



                assert len(local_param_indices) == len(global_params), (

                    "Mismatch between number of local and global parameters in parameter group"

                )

                for local_param_index, global_param in zip(

                    local_param_indices, global_params

                ):

                                                               

                    if local_param_index in local_state_dict["state"]:

                        global_param_index = self._param_to_index[global_param]

                        state_dict["state"][global_param_index] = local_state_dict[

                            "state"

                        ][local_param_index]



                                          

        state_dict["state"] = dict(sorted(state_dict["state"].items()))

        return state_dict



    @staticmethod

    def _sync_param_groups(

        src_param_groups: list[dict[Any, Any]],

        dst_param_groups: list[dict[Any, Any]],

    ) -> None:

        

        assert len(src_param_groups) == len(dst_param_groups), (

            "Mismatch between number of source and destination parameter groups"

        )

        for src_param_group, dst_param_group in zip(src_param_groups, dst_param_groups):

                                                       

            for attr in filter(lambda x: x != "params", src_param_group.keys()):

                dst_param_group[attr] = src_param_group[attr]



    def _build_param_buckets(self) -> None:

        

        if not self.parameters_as_bucket_view or self._overlap_with_ddp:

            return



                                                                         

                            

        num_devices = len(self._device_to_params_per_rank)

        self._buckets = [[] for _ in range(num_devices)]                            



        for dev_i, (device, params_per_rank) in enumerate(

            self._device_to_params_per_rank.items()

        ):

            for params in params_per_rank:

                bucket_size = 0

                dtype = None

                trainable_params = []

                for param in params:

                    if not _is_trainable(param):

                                                                            

                                                                         

                        param.data = param.data.detach().clone()

                    else:

                        bucket_size += param.numel()

                        trainable_params.append(param)

                    dtype = param.dtype                          



                if bucket_size == 0:

                                                                      

                    bucket = torch.zeros(1, device=device)

                else:

                                                                              

                    bucket = torch.empty(bucket_size, dtype=dtype, device=device)

                    offset = 0

                    for param in trainable_params:

                        offset_next = offset + param.numel()

                        bucket[offset:offset_next].copy_(param.data.flatten())

                        param.data = bucket[offset:offset_next].view_as(param.data)

                        offset = offset_next

                self._buckets[dev_i].append(bucket)                          



    def _build_ddp_param_buckets(self) -> None:

        

        for bucket_assignments in self._bucket_assignments_per_rank:

            for bucket_assignment in bucket_assignments.values():

                params = bucket_assignment.parameters

                bucket_size = 0

                dtype = None

                for param in params:

                    assert _is_trainable(param), (

                        "Model parameter "

                        "corresponding to a gradient in a DDP bucket should "

                        "require a gradient"

                    )

                    bucket_size += param.numel()

                    dtype = param.dtype                          

                assert bucket_size > 0, "Empty bucket"



                                                                                 

                tensor = torch.empty(

                    bucket_size, dtype=dtype, device=bucket_assignment.device

                )

                offset = 0

                for param in params:

                    offset_next = offset + param.numel()

                    tensor[offset:offset_next].copy_(param.data.flatten())

                    param.data = tensor[offset:offset_next].view_as(param.data)

                    offset = offset_next

                bucket_assignment.tensor = tensor



    def _verify_and_init_params(

        self,

        params: Any,

    ) -> Union[list[torch.Tensor], list[dict]]:

        

        if isinstance(params, torch.Tensor):

            raise TypeError(

                "`params` argument should be an iterable of "

                f"Tensors, but got {torch.typename(params)}"

            )

        try:

            all_params = list(params)

        except TypeError as e:

            raise TypeError(

                "`params` argument should be an iterable of Tensors"

                f" or dicts, but got {torch.typename(params)}"

            ) from e

        if len(all_params) == 0:

            raise ValueError("ZeroRedundancyOptimizer got an empty parameter list")

        all_tensors = True

        all_dicts = True

        for param in all_params:

            all_tensors &= isinstance(param, torch.Tensor)

            all_dicts &= isinstance(param, dict)

        if not all_tensors and not all_dicts:

            raise TypeError(

                "`params` argument should be an iterable of Tensors or dicts"

            )

                                                                          

        if all_tensors:

            self._all_params = all_params

        elif all_dicts:

            self._all_params = []

                                                                     

            for param_group in all_params:

                if "params" not in param_group:

                    raise ValueError(

                        "Each parameter group passed-in via `params` must "

                        "have a 'params' key mapping to the parameters in "

                        "the group"

                    )

                self._all_params.extend(param_group["params"])

        return all_params



    def _verify_same_dense_param_type(self) -> None:

        

        typename = torch.typename(self._all_params[0])

        if self._all_params[0].is_sparse:

            raise ValueError(

                "ZeroRedundancyOptimizer only supports using "

                "the same dense type for all parameters but got "

                f"{typename}"

            )

        for param in self._all_params[1:]:

            other_typename = torch.typename(param)

            if other_typename != typename:

                raise ValueError(

                    "ZeroRedundancyOptimizer only supports "

                    "using the same dense type for all "

                    f"parameters but got both {typename} and "

                    f"{other_typename}"

                )



    def _get_is_trainable_mask(self) -> list[bool]:

        

        return list(map(_is_trainable, self._all_params))



    def _init_local_optimizer(self) -> None:

        

        assert self._optim_constructor is not None, (

            "The local optimizer class has not been set"

        )



        param_groups = self._partition_parameters()[self.rank]

                                                                       

        if self._overlap_with_ddp:

                                                                             

                                                         

            assert len(param_groups) == 1, (

                "Initializing the local "

                "functional optimizer with more than one parameter group"

            )

            params = param_groups[0]["params"]

                                                                          

            if (

                "_allow_empty_param_list"

                in inspect.signature(self._optim_constructor).parameters

            ):

                self.optim: Any = self._optim_constructor(

                    params, **self._optim_defaults, _allow_empty_param_list=True

                )

            else:

                logger.warning(

                    "%s does not support the argument "

                    "`_allow_empty_param_list`; ZeroRedundancyOptimizer may "

                    "error due to an empty parameter list",

                    self._optim_constructor,

                )

                self.optim: Any = self._optim_constructor(

                    params, **self._optim_defaults

                )                          



                                                              

            if dist.get_debug_level() != dist.DebugLevel.OFF:

                local_numel = sum(p.numel() for p in params)

                num_assigned_buckets = len(

                    self._bucket_assignments_per_rank[self.global_rank]

                )

                logger.info(

                    "rank %s with %s parameters across %s buckets",

                    self.global_rank,

                    local_numel,

                    num_assigned_buckets,

                )

                if self.global_rank == 0:

                    logger.info(

                        "%s DDP buckets and %s bucket assignments",

                        len(self._overlap_info.params_per_bucket),

                        self._overlap_info.num_bucket_assignments,

                    )

        else:

                                                                               

                                                     

            self.optim: Optimizer = self._optim_constructor(

                param_groups, **self._optim_defaults

            )                          



                                                                      

                                                                          

                                   

        if self._overlap_with_ddp and not hasattr(self.optim, "param_groups"):

            assert hasattr(self.optim, "param_group"), (

                "The functional optimizer should set at least one of the "

                "attributes `param_group` or `param_groups`"

            )

            self.optim.param_groups = [self.optim.param_group]                              



        self._sync_param_groups(self.optim.param_groups, self.param_groups)



    def _init_zero_for_overlap(self) -> None:

        

        assert self._overlap_with_ddp, (

            "`_init_zero_for_overlap()` should only be called when "

            "`overlap_with_ddp=True`"

        )

        self._overlap_info.status = _OverlapStatus.INITIALIZED

        self._clear_cache()

        self._partition_parameters(self._overlap_info.params_per_rank)

        self._build_ddp_param_buckets()

        self._init_local_optimizer()



    def _get_assigned_rank(self, bucket_index: int) -> int:

        

        assert not self._overlap_info.shard_buckets, (

            "The bucket assignment requires global bucket information and "

            "will be computed later; there should be no need to use this "

            "method"

        )

        return bucket_index % self.world_size



    def _check_overlap_initialized(self):

        

        if (

            self._overlap_with_ddp

            and self._overlap_info.status != _OverlapStatus.INITIALIZED

        ):

            raise RuntimeError(

                "This method should not be called until this "

                "ZeroRedundancyOptimizer instance has been fully "

                "initialized"

            )



    def _get_optimizer_constructor(self, optimizer_class: Any) -> Any:

        

        functional_optims = functional_optim_map.values()

        if not self._overlap_with_ddp:

            if optimizer_class in functional_optims:

                                                                     

                                         

                raise ValueError(

                    f"Passing in a functional optimizer {optimizer_class} "

                    "when `overlap_with_ddp=False`"

                )

            else:

                return optimizer_class

        else:

            if optimizer_class in functional_optims:

                                                

                return optimizer_class

            elif optimizer_class in functional_optim_map:

                                                                           

                                                       

                optim_constructor = functional_optim_map[optimizer_class]

                logger.info(

                    "Using the functional optimizer %s "

                    "instead of %s since "

                    "`overlap_with_ddp=True`",

                    optim_constructor,

                    optimizer_class,

                )

                return optim_constructor

            else:

                raise ValueError(

                    "Using `ddp_with_overlap=True` requires using a "

                    "functional optimizer, but there is no supported functional "

                    f"optimizer equivalent for {optimizer_class}"

                )

