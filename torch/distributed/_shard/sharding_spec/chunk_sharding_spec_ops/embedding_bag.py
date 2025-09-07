                          



from typing import cast



import torch

import torch.distributed as dist

from torch._C._distributed_c10d import ReduceOp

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





@custom_sharding_spec_op(ChunkShardingSpec, torch.nn.functional.embedding_bag)

def sharded_embedding_bag(types, args, kwargs, pg):

    

                           

    _validate_embedding_bag_param(args, kwargs)



    input = args[0]

    weight = args[1]

    offsets = kwargs.get("offsets")

    per_sample_weights = kwargs.get("per_sample_weights")

    mode = kwargs.get("mode")

    max_norm = kwargs.get("max_norm")

    norm_type = kwargs.get("norm_type")

    include_last_offset = kwargs.get("include_last_offset")

    padding_idx = kwargs.get("padding_idx")



    local_shard = weight.local_tensor().contiguous()

    sharding_dim = weight._sharding_spec.dim

    world_size = dist.get_world_size(pg)

    rank = dist.get_rank(pg)

    if include_last_offset:

        offsets = offsets[:-1]



    if sharding_dim == 1:

        output, local_shard = _handle_col_wise_sharding(

            input,

            world_size,

            weight,

            local_shard,

            offsets,

            per_sample_weights,

            mode,

            max_norm,

            norm_type,

            padding_idx,

            pg,

        )

        weight.local_shards()[0].tensor = local_shard

        return output

    elif sharding_dim == 0:

        return _handle_row_wise_sharding(

            input,

            world_size,

            weight,

            local_shard,

            offsets,

            per_sample_weights,

            mode,

            max_norm,

            norm_type,

            padding_idx,

            rank,

            pg,

        )

    else:

        raise RuntimeError(

            f"nn.EmbeddingBag weight sharded on dim {sharding_dim} not supported!"

        )





def _validate_embedding_bag_param(args, kwargs):

    



    input = args[0]

    weight = args[1]

    offsets = kwargs.get("offsets")

    per_sample_weights = kwargs.get("per_sample_weights")

    mode = kwargs.get("mode")

    max_norm = kwargs.get("max_norm")

    scale_grad_by_freq = kwargs.get("scale_grad_by_freq")

    sparse = kwargs.get("sparse")

    include_last_offset = kwargs.get("include_last_offset")



                    

    if not isinstance(input, torch.Tensor):

        raise TypeError("input need to be torch.Tensor")

    if offsets is not None and not isinstance(offsets, torch.Tensor):

        raise TypeError("offsets need to be torch.Tensor")

    if per_sample_weights is not None and not isinstance(

        per_sample_weights, torch.Tensor

    ):

        raise TypeError("per_sample_weights need to be torch.Tensor")

    if not isinstance(weight, ShardedTensor):

        raise TypeError("weight needs to be ShardedTensor")

    if len(input.size()) > 2:

        raise ValueError("Input more than 2 dims not supported")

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

    if offsets is not None and len(input.size()) != 1:

        raise ValueError("Input dimension needs to be exactly 1 dim")

    if len(input.size()) == 1 and offsets is None:

        raise ValueError("offsets is required for 1D input")

    if per_sample_weights is not None and per_sample_weights.size() != input.size():

        raise ValueError(

            f"per_sample_weights size {per_sample_weights.size()} not equal to input size {input.size()}"

        )

    if mode is None:

        mode = "mean"

    if mode not in ["sum", "mean", "max"]:

        raise ValueError(f"mode '{mode}' is not supported")

    if scale_grad_by_freq:

        raise RuntimeError(

            'nn.Embedding weight sharded with flag on "scale_grad_by_freq" not supported!'

        )

    if sparse:

        raise RuntimeError(

            'nn.Embedding weight sharded with flag on "sparse" not supported!'

        )

    if include_last_offset and offsets is None:

        raise ValueError('offsets is required for flag "include_last_offset"!')

    if include_last_offset and cast(list[int], offsets)[-1] != input.size(0):

        raise ValueError(

            'offsets need to have the input size in the end when the flag "include_last_offset" is on!'

        )



    if max_norm and max_norm <= 0.0:

        raise ValueError('"max_norm" must be larger than zero!')



    if not isinstance(weight._sharding_spec, ChunkShardingSpec):

        raise ValueError("Only ChunkShardingSpec supported for ShardedTensor ops!")

    if len(weight.local_shards()) != 1:

        raise ValueError("Only one local shard supported!")





def _handle_col_wise_sharding(

    input,

    world_size,

    weight,

    local_shard,

    offsets,

    per_sample_weights,

    mode,

    max_norm,

    norm_type,

    padding_idx,

    pg,

):

    

                                                         

    (

        gathered_inputs,

        gathered_per_sample_weights,

        gathered_offsets,

    ) = _all_gather_embedding_bag_input(input, per_sample_weights, offsets, pg)



    if max_norm is not None:

                                              

        local_shard = _handle_max_norm_col_wise(

            max_norm, norm_type, local_shard, input, world_size, gathered_inputs, pg

        )



    output = _handle_col_wise_sharding_base(

        torch.nn.functional.embedding_bag,

        1,

        input,

        world_size,

        weight,

        local_shard,

        pg,

        gathered_inputs,

        mode=mode,

        gathered_per_sample_weights=gathered_per_sample_weights,

        gathered_offsets=gathered_offsets,

        padding_idx=padding_idx,

    )

    return (output, local_shard)





def _handle_row_wise_sharding(

    input,

    world_size,

    weight,

    local_shard,

    offsets,

    per_sample_weights,

    mode,

    max_norm,

    norm_type,

    padding_idx,

    rank,

    pg,

):

    

    if input.dim() > 1 and per_sample_weights is None:

                                                               

        gather_inp = _all_gather_base_input(input, pg)

    else:

        (

            gathered_inputs,

            gathered_per_sample_weights,

            gathered_offsets,

        ) = _all_gather_embedding_bag_input(input, per_sample_weights, offsets, pg)

        cat_dim = 0 if input.dim() != 1 else -1

        gather_inp = torch.cat(gathered_inputs, dim=cat_dim)

        if per_sample_weights is not None:

            per_sample_weights = torch.cat(gathered_per_sample_weights, dim=cat_dim)

        offset_add = 0 if input.dim() > 1 else input.size(0)

        if offsets is not None:

            offsets_list = torch.cat(

                [gathered_offsets[i] + (offset_add * i) for i in range(pg.size())],

                dim=cat_dim,

            )



                                                

    lookup_input, padding_local, padding_row = _handle_row_wise_mask(

        gather_inp, padding_idx, weight, world_size, rank

    )

    if mode == "max":

        padding_row[:] = -float("Inf")



                                                                   

                                                      

    if max_norm is not None:

        torch.nn.functional.embedding_bag(

            torch.unique(lookup_input)[:-1],

            local_shard,

            offsets=torch.tensor([0], device=local_shard.device, dtype=torch.long),

            mode=mode,

            per_sample_weights=None,

            max_norm=max_norm,

            norm_type=norm_type,

            padding_idx=padding_local,

        )

        max_norm = None

    result = torch.nn.functional.embedding_bag(

        lookup_input,

        torch.cat([local_shard, padding_row]),

        offsets=offsets_list if offsets is not None else offsets,                                    

        mode=mode if mode != "mean" else "sum",

        per_sample_weights=per_sample_weights,

        max_norm=max_norm,

        norm_type=norm_type,

        padding_idx=padding_local,

    )



    op = ReduceOp.SUM if mode != "max" else ReduceOp.MAX

                                                                           

    local_shards = result.chunk(pg.size())

    result = reduce_scatter(

        torch.empty_like(local_shards[0]),

        list(local_shards),

        op=op,

        group=pg,

    )



                                                                                 

                                                          

    if mode == "mean":

        if input.dim() > 1:

            padding_idx = padding_idx if padding_idx is not None else -1

            split_sizes = torch.sum(

                torch.ne(input, padding_idx), dim=-1, dtype=local_shard.dtype

            )

        else:

            split_sizes = torch.cat(

                (

                    offsets[1 : offsets.size(0)] - offsets[0:-1],

                    (input.size(0) - offsets[-1]).unsqueeze(0),

                ),

                dim=-1,

            )

        return torch.div(result, split_sizes.unsqueeze(1))



                                          

    return result





def _all_gather_embedding_bag_input(input, per_sample_weights, offsets, pg):

    

    input_to_gather = [input]

    if per_sample_weights is not None:

        input_to_gather.append(per_sample_weights)

    if offsets is not None:

        input_to_gather.append(offsets.clone().resize_(input.size()))

    gathered_inputs = all_gather(torch.stack(input_to_gather), group=pg)



    gathered_per_sample_weights = None

    if per_sample_weights is not None:

        gathered_per_sample_weights = [t[1] for t in gathered_inputs]

    gathered_offsets = None

    if offsets is not None:

        idx = 2 if per_sample_weights is not None else 1

        gathered_offsets = [

            t[idx].resize_(offsets.size()).to(offsets.dtype) for t in gathered_inputs

        ]

    gathered_inputs = [t[0].to(input.dtype) for t in gathered_inputs]

    return gathered_inputs, gathered_per_sample_weights, gathered_offsets

