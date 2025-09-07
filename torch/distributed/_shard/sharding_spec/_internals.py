                          

import math

from typing import Optional



from torch.distributed._shard.metadata import ShardMetadata





def _check_shard_metadata_pair_overlap(shard1: ShardMetadata, shard2: ShardMetadata):

    



                                                                         

                                                                          

                                                                       

                  

    ndims = len(shard1.shard_offsets)

    for i in range(ndims):

        if shard1.shard_offsets[i] >= shard2.shard_offsets[i] + shard2.shard_sizes[i]:

            return False

        if shard2.shard_offsets[i] >= shard1.shard_offsets[i] + shard1.shard_sizes[i]:

            return False



    return True





def _find_nd_overlapping_shards(

    shards: list[ShardMetadata], sharded_dims: list[int]

) -> Optional[tuple[int, int]]:

                                                                      

                                                      

    shard_intervals = [

        [

            (s.shard_offsets[dim], s.shard_offsets[dim] + s.shard_sizes[dim] - 1)

            for dim in sharded_dims

        ]

        for s in shards

    ]



    for i in range(len(shards)):

        shard_i = shard_intervals[i]

        for j in range(i + 1, len(shards)):

            shard_j = shard_intervals[j]

                                                                                 

                                                                                  

                                                                               

                          

            overlap = True

            for interval_i, interval_j in zip(shard_i, shard_j):

                if interval_i[0] > interval_j[1] or interval_j[0] > interval_i[1]:

                    overlap = False

                    break

            if overlap:

                return (i, j)

    return None





def _find_1d_overlapping_shards(

    shards: list[ShardMetadata], dim: int

) -> Optional[tuple[int, int]]:

                                                                 

    intervals = [

        (s.shard_offsets[dim], s.shard_offsets[dim] + s.shard_sizes[dim] - 1, i)

        for i, s in enumerate(shards)

    ]

    intervals.sort()

    for i in range(len(shards) - 1):

        if intervals[i][1] >= intervals[i + 1][0]:

            return (intervals[i][2], intervals[i + 1][2])

    return None





def validate_non_overlapping_shards_metadata(shards: list[ShardMetadata]):

    

    if not shards or len(shards) == 1:

        return



    sharded_dims: list[int] = []

    for dim in range(len(shards[0].shard_offsets)):

        for i in range(1, len(shards)):

            if (

                shards[i].shard_offsets[dim] != shards[0].shard_offsets[dim]

                or shards[i].shard_sizes[dim] != shards[0].shard_sizes[dim]

            ):

                sharded_dims.append(dim)

                break



    pair: Optional[tuple[int, int]] = None

    if len(sharded_dims) == 0:

                                                           

        all_zeros: bool = all(

                                                          

                                     

            shard.shard_offsets == [0] * len(shards[0].shard_offsets)

            and math.prod(shard.shard_sizes) == 0                      

            for shard in shards

        )

        if all_zeros:

            return

                                                                              

        pair = (0, 1)

    elif len(sharded_dims) == 1:

                                                                              

                                                          

        pair = _find_1d_overlapping_shards(shards, sharded_dims[0])

    else:

                                                                           

                                                                             

                                                                               

                                        

        pair = _find_nd_overlapping_shards(shards, sharded_dims)



    if pair:

        raise ValueError(f"Shards {shards[pair[0]]} and {shards[pair[1]]} overlap")





def check_tensor(shards_metadata, tensor_dims) -> None:

    



                                                                       

                                                                       

                                                                       

                                       

    tensor_rank = len(tensor_dims)

    shards_rank = len(shards_metadata[0].shard_offsets)

    if tensor_rank != shards_rank:

        raise ValueError(

            f"Rank of tensor is {tensor_rank}, but shards rank is {shards_rank}"

        )



    total_shard_volume = 0

    for shard in shards_metadata:

        shard_volume = 1

        for i, shard_length in enumerate(shard.shard_sizes):

            shard_volume *= shard_length

            if shard.shard_offsets[i] + shard.shard_sizes[i] > tensor_dims[i]:

                raise ValueError(

                    f"Shard offset {shard.shard_offsets[i]} and length "

                    f"{shard.shard_sizes[i]} exceeds tensor dim: {tensor_dims[i]} for shard {shard}"

                )

        total_shard_volume += shard_volume



    tensor_volume = 1

    for size in tensor_dims:

        tensor_volume *= size



    if total_shard_volume != tensor_volume:

                                                                        

        raise ValueError(

            f"Total volume of shards: {total_shard_volume} "

            f"does not match tensor volume: {tensor_volume}, in other words "

            f"all the individual shards do not cover the entire tensor"

        )





def get_split_size(dim_size, chunks):

    

    return (dim_size + chunks - 1) // chunks





def get_chunked_dim_size(dim_size, split_size, idx):

    

    return max(min(dim_size, split_size * (idx + 1)) - split_size * idx, 0)





def get_chunk_sharding_params(sharding_dim_size, world_size, spec, rank):

    

    split_size = get_split_size(sharding_dim_size, world_size)

    current_offsets = 0

    start_pos = current_offsets

    for idx, placement in enumerate(spec.placements):

        chunk_size = get_chunked_dim_size(sharding_dim_size, split_size, idx)

        if rank == placement.rank():

            start_pos = current_offsets

            break

        current_offsets += chunk_size

    return start_pos, chunk_size                                    

