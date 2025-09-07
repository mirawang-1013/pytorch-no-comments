                          



import torch

import torch.distributed as dist

from torch.distributed._shard.sharded_tensor import ShardedTensor

from torch.distributed._shard.sharding_spec import ChunkShardingSpec

from torch.distributed._shard.sharding_spec.api import custom_sharding_spec_op

from torch.distributed.nn.functional import all_gather, reduce_scatter



from ._common import (

    _all_gather_base_input,

    _handle_col_wise_sharding_base,

    _handle_max_norm_col_wise,

    _handle_row_wise_mask,

)





@custom_sharding_spec_op(ChunkShardingSpec, torch.nn.functional.embedding)

def sharded_embedding(types, args, kwargs, pg):

    

                           

    _validate_embedding_param(args, kwargs)



    input = args[0]

    weight = args[1]

    max_norm = kwargs.get("max_norm")

    norm_type = kwargs.get("norm_type")

    padding_idx = kwargs.get("padding_idx")



    local_shard = weight.local_tensor().contiguous()

    sharding_dim = weight._sharding_spec.dim

    world_size = dist.get_world_size(pg)

    rank = dist.get_rank(pg)



    if sharding_dim == 1:

        output, local_shard = _handle_col_wise_sharding(

            input, world_size, weight, local_shard, max_norm, norm_type, padding_idx, pg

        )

        weight.local_shards()[0].tensor = local_shard

        return output

    elif sharding_dim == 0:

        return _handle_row_wise_sharding(

            input,

            world_size,

            weight,

            local_shard,

            max_norm,

            norm_type,

            padding_idx,

            rank,

            pg,

        )

    else:

        raise RuntimeError(

            f"nn.Embedding weight sharded on dim {sharding_dim} not supported!"

        )





def _validate_embedding_param(args, kwargs):

    



    input = args[0]

    weight = args[1]

    max_norm = kwargs.get("max_norm")

    scale_grad_by_freq = kwargs.get("scale_grad_by_freq")

    sparse = kwargs.get("sparse")



                    

    if not isinstance(input, torch.Tensor):

        raise TypeError("input need to be torch.Tensor")

    if not isinstance(weight, ShardedTensor):

        raise TypeError("weight needs to be ShardedTensor")

    weight_size = weight.size()

    if len(weight_size) != 2:

        raise ValueError("Weight needs to have exactly 2 dims")

    if int(torch.min(input).item()) < 0:

        raise ValueError(

            "Index out of range in Input %d %d",

            int(torch.min(input).item()),

            weight_size[1],

        )

    if int(torch.max(input).item()) >= weight_size[0]:

        raise ValueError(

            "Index out of range in Input %d %d",

            int(torch.max(input).item()),

            weight_size[1],

        )

    if scale_grad_by_freq:

        raise RuntimeError(

            'nn.Embedding weight sharded with flag on "scale_grad_by_freq" not supported!'

        )

    if sparse:

        raise RuntimeError(

            'nn.Embedding weight sharded with flag on "sparse" not supported!'

        )

    if max_norm and max_norm <= 0.0:

        raise ValueError('"max_norm" must be larger than zero!')



    if not isinstance(weight._sharding_spec, ChunkShardingSpec):

        raise ValueError("Only ChunkShardingSpec supported for ShardedTensor ops!")

    if len(weight.local_shards()) != 1:

        raise ValueError("Only one local shard supported!")





def _handle_col_wise_sharding(

    input, world_size, weight, local_shard, max_norm, norm_type, padding_idx, pg

):

    

                                                           

    gathered_inputs = all_gather(input, group=pg)



    if max_norm is not None:

                                              

        local_shard = _handle_max_norm_col_wise(

            max_norm, norm_type, local_shard, input, world_size, gathered_inputs, pg

        )



    output = _handle_col_wise_sharding_base(

        torch.nn.functional.embedding,

        len(input.size()),

        input,

        world_size,

        weight,

        local_shard,

        pg,

        gathered_inputs,

        padding_idx=padding_idx,

    )

    return (output, local_shard)





def _handle_row_wise_sharding(

    input, world_size, weight, local_shard, max_norm, norm_type, padding_idx, rank, pg

):

    

                                                           

    gather_inp = _all_gather_base_input(input, pg)



                                                

    lookup_input, padding_idx, padding_row = _handle_row_wise_mask(

        gather_inp, padding_idx, weight, world_size, rank

    )



                                                                   

                                                     

    if max_norm is not None:

        torch.nn.functional.embedding(

            torch.unique(lookup_input)[:-1],

            local_shard,

            padding_idx=padding_idx,

            max_norm=max_norm,

            norm_type=norm_type,

        )

        max_norm = None



    local_input_embeddings = torch.nn.functional.embedding(

        lookup_input,

        torch.cat([local_shard, padding_row]),

        padding_idx=padding_idx,

        max_norm=max_norm,

        norm_type=norm_type,

    )



                                            

    local_shards = local_input_embeddings.chunk(pg.size())

    return reduce_scatter(

        torch.empty_like(local_shards[0]),

        list(local_shards),

        group=pg,

    )

