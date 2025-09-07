                          



import torch

import torch.distributed as dist

from torch.distributed._shard.sharded_tensor import ShardedTensor

from torch.distributed._shard.sharded_tensor._ops._common import _sharded_op_common

from torch.distributed._shard.sharding_spec import ChunkShardingSpec

from torch.distributed._shard.sharding_spec._internals import (

    get_chunk_sharding_params,

    get_chunked_dim_size,

    get_split_size,

)

from torch.distributed._shard.sharding_spec.api import custom_sharding_spec_op

from torch.distributed.nn.functional import (

    _all_gather_base,

    all_reduce,

    all_to_all_single,

)





def _chunk_sharding_spec_check(spec, op):

    

    if not isinstance(spec, ChunkShardingSpec):

        raise NotImplementedError(

            f"Only ChunkShardingSpec supported for '{op.__name__}'."

        )





def _register_sharded_op_on_local_tensor(

    op, early_stop_func=None, extra_check=None, customized_func=None

):

    



    @custom_sharding_spec_op(ChunkShardingSpec, op)

    @_sharded_op_common(op, early_stop_func, extra_check)

    def sharded_tensor_op_on_local_tensor(types, args=(), kwargs=None, pg=None):

        st = args[0]

        sharding_spec = st.sharding_spec()

        if len(st.local_shards()) != 1:

            raise TypeError(

                f"torch function '{op.__name__}', with args: {args} and "

                f"kwargs: {kwargs} only supported for single local tensor!"

            )

        st_size = st.size()

        if customized_func:

            local_tensor, sharding_spec, st_size = customized_func(args, kwargs, pg)

        else:

            args = (st.local_tensor(), *args[1:])

            local_tensor = op(*args, **kwargs)

        return ShardedTensor._init_from_local_tensor(

            local_tensor.contiguous(),

            sharding_spec,

            st_size,                          

            process_group=pg,

            init_rrefs=st._init_rrefs,

        )





def _handle_col_wise_sharding_base(

    op_func,

    col_dim,

    input,

    world_size,

    weight,

    local_shard,

    pg,

    gathered_inputs,

    mode=None,

    gathered_per_sample_weights=None,

    gathered_offsets=None,

    padding_idx=None,

):

    

                                                     

    results = []

    for i, inp in enumerate(gathered_inputs):

        if op_func == torch.nn.functional.embedding_bag:

            result = op_func(

                inp,

                local_shard,

                offsets=gathered_offsets[i] if gathered_offsets is not None else None,

                mode=mode,

                per_sample_weights=gathered_per_sample_weights[i]

                if gathered_per_sample_weights is not None

                else None,

                padding_idx=padding_idx,

            )

        elif op_func == torch.nn.functional.embedding:

            result = op_func(

                inp,

                local_shard,

                padding_idx=padding_idx,

            )

        else:

            result = op_func(inp, local_shard)

        results.append(torch.transpose(result, 0, col_dim))



                                                             

    output = _result_distribute_with_col_rearrange(

        results, input, world_size, weight, pg

    )



                                             

    return torch.transpose(output, 0, col_dim)





def _result_distribute_with_col_rearrange(results, input, world_size, weight, pg):

    

                                              

    sharding_dim = weight._sharding_spec.dim

    sharding_dim_size = weight.size(sharding_dim)

    dims = list(results[0].size())

    dims[0] = sharding_dim_size

    combined_results = torch.cat(results)

    output = torch.empty(

        *dims, device=combined_results.device, dtype=combined_results.dtype

    )



                           

    split_size = get_split_size(sharding_dim_size, world_size)

    output_split_sizes = [0] * world_size

    for idx, placement in enumerate(weight._sharding_spec.placements):

        output_split_sizes[placement.rank()] = get_chunked_dim_size(

            sharding_dim_size, split_size, idx

        )



                                           

    output = all_to_all_single(

        output, combined_results, output_split_sizes=output_split_sizes, group=pg

    )



                                                                     

    rearrange_columns = any(

        idx != placement.rank()

        for idx, placement in enumerate(weight._sharding_spec.placements)

    )

    if not rearrange_columns:

        return output



    indices = []

    for placement in weight._sharding_spec.placements:

        dim_size = output_split_sizes[placement.rank()]

        start = sum(

            split_size if i < placement.rank() else 0

            for i, split_size in enumerate(output_split_sizes)

        )

        indices += list(range(start, start + dim_size))



    return output.index_select(0, torch.tensor(indices, device=output.device))





def _handle_max_norm_col_wise(

    max_norm,

    norm_type,

    local_shard,

    input,

    world_size,

    gathered_inputs,

    pg,

):

    

    norm_type = norm_type if norm_type is not None else 2.0

    unique_inp = torch.unique(torch.cat(gathered_inputs))

    local_shard_sum = torch.sum(

        torch.pow(torch.abs(local_shard), norm_type), dim=1, dtype=local_shard.dtype

    )

                                                                       

                                                       

    local_shard_sum = all_reduce(local_shard_sum, group=pg)

    local_shard_norm = torch.pow(local_shard_sum, 1.0 / norm_type)

    max_norm_tensor = torch.full(

        (local_shard.size(0),),

        float("inf"),

        dtype=local_shard.dtype,

        device=input.device,

    )

    max_norm_tensor[unique_inp] = max_norm

    local_shard_t = local_shard.t().contiguous()

    normalized_tensor = torch.where(

        local_shard_norm > max_norm_tensor, max_norm_tensor, local_shard_norm

    )

                                    

    local_shard_norm[local_shard_norm == 0.0] = 1.0

    local_shard_norm_renormed = (

        torch.div(torch.mul(local_shard_t, normalized_tensor), local_shard_norm)

        .t()

        .contiguous()

    )

    return local_shard_norm_renormed





def _all_gather_base_input(input, pg):

    

                                 

    gather_inp_size = list(input.size())

    gather_inp_size[0] = input.size(0) * dist.get_world_size(pg)

    gather_inp = torch.empty(gather_inp_size, device=input.device, dtype=input.dtype)

    return _all_gather_base(gather_inp, input, group=pg)





def _handle_row_wise_mask(gather_inp, padding_idx, weight, world_size, rank):

    

    (start_pos, chunk_size) = get_chunk_sharding_params(

        weight.size(0), world_size, weight._sharding_spec, rank

    )

    mask = (gather_inp < start_pos) | (gather_inp >= start_pos + chunk_size)

    lookup_input = gather_inp.clone() - start_pos

    lookup_input[mask] = chunk_size

    if (

        padding_idx is not None

        and padding_idx >= start_pos

        and padding_idx < (start_pos + chunk_size)

    ):

        padding_idx = padding_idx - start_pos

    else:

        padding_idx = None



                                                                         

    padding_row = torch.zeros(

        1, weight.size(1), device=gather_inp.device, dtype=weight.dtype

    )

    return lookup_input, padding_idx, padding_row

