                          

import weakref

from typing import Any, Callable, Optional



import torch

import torch.distributed as dist

from torch.distributed.optim import ZeroRedundancyOptimizer

from torch.distributed.optim.zero_redundancy_optimizer import _OverlapStatus

from torch.nn.parallel.distributed import DistributedDataParallel





__all__ = ["hook_with_zero_step", "hook_with_zero_step_interleaved"]



                                                                             

                                                                      

                                                                           

                                           

_NO_PARAM_UPDATE: None = None





def _perform_local_step(

    bucket: dist.GradBucket,

    zero: ZeroRedundancyOptimizer,

    rank: int,

):

    

    overlap_info = zero._overlap_info

    bucket_index = bucket.index()

    assert len(zero.optim.param_groups) == 1, (

        "Overlapping DDP with ZeRO only supports a single parameter group"

    )



                                                                         

                                                                          

                                     

    num_local_optim_params = len(zero.optim.param_groups[0]["params"])

    gradients: list[Optional[torch.Tensor]] = [

        _NO_PARAM_UPDATE for _ in range(num_local_optim_params)

    ]

    assert bucket_index in overlap_info.offsets, (

        f"Bucket index {bucket_index} was not assigned to rank {rank}"

    )

    gradients_offset = overlap_info.offsets[bucket_index]

    bucket_assignment = zero._bucket_assignments_per_rank[rank][bucket_index]

    bucket_offset = bucket_assignment.offset

    length = len(bucket_assignment.parameters)

    bucket_gradients = bucket.gradients()[bucket_offset : bucket_offset + length]

    for i, grad in enumerate(bucket_gradients):

        gradients[gradients_offset + i] = grad



    zero._local_step(gradients)





def _broadcast_bucket(

    bucket_index: int,

    zero: ZeroRedundancyOptimizer,

):

    

    overlap_info = zero._overlap_info

    assert len(overlap_info.assigned_ranks_per_bucket) > bucket_index, (

        "`assigned_ranks_per_bucket` is not fully constructed"

    )

                                                   

    assigned_ranks = sorted(overlap_info.assigned_ranks_per_bucket[bucket_index])

    assert len(assigned_ranks) > 0, (

        f"Bucket {bucket_index} should be assigned to at least one rank"

    )

    for assigned_rank in assigned_ranks:

        bucket_assignments = zero._bucket_assignments_per_rank[assigned_rank]

        if bucket_index in bucket_assignments:

            send_tensor = bucket_assignments[bucket_index].tensor

            assert send_tensor is not None

            overlap_info.broadcast_handles.append(

                dist.broadcast(

                    send_tensor,

                    src=dist.get_global_rank(zero.process_group, assigned_rank),

                    group=zero.process_group,

                    async_op=True,

                )

            )





def _save_ddp_bucket_info(

    bucket: dist.GradBucket,

    zero: ZeroRedundancyOptimizer,

):

    

    overlap_info = zero._overlap_info

    bucket_params = bucket.parameters()

    assert len(bucket_params) > 0, "Empty bucket"



                                       

    overlap_info.params_per_bucket.append(bucket_params)

    if overlap_info.shard_buckets:

                                                                               

        bucket_size = 0

        for param in bucket_params:

            bucket_size += param.numel()

        assert overlap_info.total_size is not None

        overlap_info.total_size += bucket_size





def _hook_with_zero_step_setup(

    ddp_ref: weakref.ReferenceType,

    zero: ZeroRedundancyOptimizer,

    bucket: dist.GradBucket,

):

    

                                                               

    if not ddp_ref()._has_rebuilt_buckets:                            

        assert zero._overlap_info.status == _OverlapStatus.UNINITIALIZED

        return



    bucket_index = bucket.index()

    overlap_info = zero._overlap_info

    if overlap_info.status == _OverlapStatus.UNINITIALIZED:

        overlap_info.status = _OverlapStatus.DDP_HAS_REBUILT_BUCKETS



    if overlap_info.status == _OverlapStatus.DDP_HAS_REBUILT_BUCKETS:

        if bucket_index == 0 and len(overlap_info.params_per_bucket) > 0:

                                                                       

                                                                     

                                                         

            zero._init_zero_for_overlap()

        else:

                                                                      

                                                                   

            _save_ddp_bucket_info(bucket, zero)





def hook_with_zero_step(

    hook: Callable[[Any, dist.GradBucket], torch.futures.Future],

    ddp: DistributedDataParallel,

    zero: ZeroRedundancyOptimizer,

    shard_buckets: bool = False,

) -> Callable[[Any, dist.GradBucket], torch.futures.Future[torch.Tensor]]:

    

    if not zero._overlap_with_ddp:

        raise ValueError(

            "ZeroRedundancyOptimizer must be constructed with "

            "`overlap_with_ddp=True` to use this hook properly"

        )

    ddp_ref = weakref.ref(ddp)



                                                                                                             

    pg = dist.get_backend(ddp_ref().process_group)                            

    if pg == dist.Backend.GLOO:

        raise RuntimeError(

            "Gloo backend using Overlapping DDP with ZeRO may meet hangs"

        )



    if shard_buckets:

        zero._overlap_info.shard_buckets = True

        zero._overlap_info.total_size = 0



    def hook_with_zero_fn(

        state: Any,

        bucket: dist.GradBucket,

    ) -> torch.futures.Future[torch.Tensor]:

        

        fut = hook(state, bucket)

        _hook_with_zero_step_setup(ddp_ref, zero, bucket)

        if zero._overlap_info.status != _OverlapStatus.INITIALIZED:

            return fut



        overlap_info = zero._overlap_info

        bucket_index = bucket.index()

        rank = zero.global_rank



        assert overlap_info.status == _OverlapStatus.INITIALIZED

        assert len(overlap_info.assigned_ranks_per_bucket) > bucket_index, (

            "`assigned_ranks_per_bucket` is not fully constructed"

        )

        assigned_to_bucket = (

            rank in overlap_info.assigned_ranks_per_bucket[bucket_index]

        )



                                                                              

        if assigned_to_bucket:

            overlap_info.bucket_index_to_bucket[bucket_index] = bucket

            overlap_info.bucket_index_to_future[bucket_index] = fut



                                                                             

                                              

        if len(overlap_info.bucket_indices_seen) > 0:

            assert overlap_info.bucket_indices_seen[-1] == bucket_index - 1, (

                "Bucket indices are not in incremental order"

            )

        else:

            assert bucket_index == 0, "Bucket indices do not start from 0"

        overlap_info.bucket_indices_seen.append(bucket_index)



                                                                              

                                

        num_buckets = len(overlap_info.params_per_bucket)

        is_last_bucket = bucket_index == num_buckets - 1

        if not is_last_bucket:

            return fut



                                                                       

                                  

                                                                             

                                                                            

                                                                    

        for bucket_index in range(num_buckets):

            assigned_ranks = overlap_info.assigned_ranks_per_bucket[bucket_index]

            if rank in assigned_ranks:

                                                                          

                           

                assert bucket_index in overlap_info.bucket_index_to_future, (

                    f"All-reduce future for bucket {bucket_index} not saved "

                    f"on rank {rank}"

                )

                allreduce_future = overlap_info.bucket_index_to_future[bucket_index]

                allreduce_future.wait()



                                                    

                curr_bucket = overlap_info.bucket_index_to_bucket[bucket_index]

                _perform_local_step(curr_bucket, zero, rank)



            _broadcast_bucket(bucket_index, zero)



                                                                   

                           

        overlap_info.wait_for_broadcasts()

        overlap_info.clear_per_iter_info()



        return fut



    return hook_with_zero_fn





def hook_with_zero_step_interleaved(

    hook: Callable[[Any, dist.GradBucket], torch.futures.Future],

    ddp: DistributedDataParallel,

    zero: ZeroRedundancyOptimizer,

    shard_buckets: bool = False,

) -> Callable[[Any, dist.GradBucket], torch.futures.Future[torch.Tensor]]:

    

    if not zero._overlap_with_ddp:

        raise ValueError(

            "ZeroRedundancyOptimizer must be constructed with "

            "`overlap_with_ddp=True` to use this hook properly"

        )

    ddp_ref = weakref.ref(ddp)



                                                                                                             

    pg = dist.get_backend(ddp_ref().process_group)                            

    if pg == dist.Backend.GLOO:

        raise RuntimeError(

            "Gloo backend using Overlapping DDP with ZeRO may meet hangs"

        )



    if shard_buckets:

        zero._overlap_info.shard_buckets = True

        zero._overlap_info.total_size = 0



    def hook_with_zero_interleaved_fn(

        state,

        bucket: dist.GradBucket,

    ) -> torch.futures.Future[torch.Tensor]:

        

        fut = hook(state, bucket)

        _hook_with_zero_step_setup(ddp_ref, zero, bucket)

        if zero._overlap_info.status != _OverlapStatus.INITIALIZED:

            return fut



        def zero_step(fut: torch.futures.Future) -> torch.Tensor:

            

            overlap_info = zero._overlap_info

            bucket_index = bucket.index()

            rank = zero.global_rank



            assigned_ranks = overlap_info.assigned_ranks_per_bucket[bucket_index]

            overlap_info.bucket_indices_seen.append(bucket_index)

            if rank in assigned_ranks:

                _perform_local_step(bucket, zero, rank)



            _broadcast_bucket(bucket_index, zero)



            num_buckets = len(overlap_info.params_per_bucket)

            if len(overlap_info.bucket_indices_seen) == num_buckets:

                                                                           

                                   

                overlap_info.wait_for_broadcasts()

                overlap_info.clear_per_iter_info()



            return bucket.buffer()



        return fut.then(zero_step)



    return hook_with_zero_interleaved_fn

