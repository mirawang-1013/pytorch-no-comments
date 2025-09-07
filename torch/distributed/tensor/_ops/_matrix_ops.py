                                                   

                                                     





from typing import Optional



import torch

from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from torch.distributed.tensor._op_schema import (

    OpSchema,

    OpSpec,

    OpStrategy,

    PlacementList,

    RuntimeSchemaInfo,

)

from torch.distributed.tensor._ops._einsum_strategy import gen_einsum_strategies

from torch.distributed.tensor._ops.utils import (

    expand_to_full_mesh_op_strategy,

    generate_redistribute_costs,

    infer_broadcast_dims_map,

    is_tensor_shardable,

    map_placements_after_broadcast,

    prod,

    register_op_strategy,

)

from torch.distributed.tensor._utils import (

    compute_local_shape_and_global_offset,

    compute_local_stride,

)

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





aten = torch.ops.aten





@register_op_strategy(aten.t.default)

def transpose_strategy(op_schema: OpSchema) -> OpStrategy:

    self_strategy = op_schema.args_schema[0]

    assert isinstance(self_strategy, OpStrategy)



    transpose_strategies = []

    for input_strategy in self_strategy.strategies:

        input_spec = input_strategy.output_spec

                                                                  

        output_placements = [

            Shard(1 - p.dim) if isinstance(p, Shard) else p

            for p in input_spec.placements

        ]

        transpose_strategy = OpSpec(

            output_specs=DTensorSpec(

                mesh=input_strategy.mesh,

                placements=tuple(output_placements),

            ),

            input_specs=(input_strategy.output_spec,),

        )

        transpose_strategies.append(transpose_strategy)



    return OpStrategy(strategies=transpose_strategies)





def _mm_like_strategy(

    mm_equation: str, mesh: DeviceMesh, op_schema: OpSchema

) -> OpStrategy:

    self_strategy, mat2_strategy = op_schema.args_schema

    assert isinstance(self_strategy, OpStrategy)

    assert isinstance(mat2_strategy, OpStrategy)

                                             

    mm_strategy = gen_einsum_strategies(mm_equation, mesh)

                                                       

    strategies = mm_strategy.strategies

    filtered_strategies = []

    for strtg in strategies:

        assert strtg.input_specs is not None

        self_spec = strtg.input_specs[0]

        mat2_spec = strtg.input_specs[1]

        if is_tensor_shardable(self_strategy.shape, self_spec) and is_tensor_shardable(

            mat2_strategy.shape, mat2_spec

        ):

            redistribute_cost = [

                generate_redistribute_costs(self_strategy, self_spec),

                generate_redistribute_costs(mat2_strategy, mat2_spec),

            ]

            strtg.redistribute_cost = redistribute_cost

            filtered_strategies.append(strtg)



    mm_strategy.strategies = filtered_strategies



    return mm_strategy





def _addmm_like_strategy(

    mm_equation: str, mesh: DeviceMesh, op_schema: OpSchema

) -> OpStrategy:

    self_strategy, mat1_strategy, mat2_strategy = op_schema.args_schema

    assert isinstance(self_strategy, OpStrategy)

    assert isinstance(mat1_strategy, OpStrategy)

    assert isinstance(mat2_strategy, OpStrategy)

    self_shape = self_strategy.shape

    mm_out_shape = torch.Size(

        [

            mat2_strategy.shape[-1] if i == len(mat1_strategy.shape) - 1 else dim_size

            for i, dim_size in enumerate(mat1_strategy.shape)

        ]

    )

                                             

    mm_strategy = gen_einsum_strategies(mm_equation, mesh)

                                                       

    strategies = mm_strategy.strategies

    filtered_strategies = []

    for strtg in strategies:

                                                         

        assert strtg.input_specs is not None

        mat1_spec = strtg.input_specs[0]

        mat2_spec = strtg.input_specs[1]

        out_spec = strtg.output_spec



                                                                  

                                                

        broadcast_dims_map = infer_broadcast_dims_map(mm_out_shape, self_shape)

        self_placements = map_placements_after_broadcast(

            out_spec.placements, mm_out_shape, broadcast_dims_map

        )

        self_spec = DTensorSpec(mesh=mesh, placements=self_placements)



        if is_tensor_shardable(mat1_strategy.shape, mat1_spec) and is_tensor_shardable(

            mat2_strategy.shape, mat2_spec

        ):

                                                   

            strtg.input_specs = (self_spec, mat1_spec, mat2_spec)



                             

            redistribute_cost = [

                generate_redistribute_costs(self_strategy, self_spec),

                generate_redistribute_costs(mat1_strategy, mat1_spec),

                generate_redistribute_costs(mat2_strategy, mat2_spec),

            ]

            strtg.redistribute_cost = redistribute_cost

            filtered_strategies.append(strtg)



    mm_strategy.strategies = filtered_strategies



    return mm_strategy





def _scaled_mm_like_strategy(

    mm_equation: str, mesh: DeviceMesh, op_schema: OpSchema

) -> OpStrategy:

    (

        self_strategy,

        mat2_strategy,

        scale_self_strategy,

        scale_mat2_strategy,

        bias_strategy,

        scale_result_strategy,

        *_,

    ) = op_schema.args_schema

    assert isinstance(self_strategy, OpStrategy)

    assert isinstance(mat2_strategy, OpStrategy)

    assert isinstance(scale_self_strategy, OpStrategy)

    assert isinstance(scale_mat2_strategy, OpStrategy)

                                       

    assert bias_strategy is None, "_scaled_mm on DTensors doesn't support bias"

    assert scale_result_strategy is None, (

        "_scaled_mm on DTensors doesn't support scale_result"

    )

                                             

    mm_strategy = gen_einsum_strategies(mm_equation, mesh)

                                                       

    strategies = mm_strategy.strategies

    filtered_strategies = []

    for strtg in strategies:

        assert strtg.input_specs is not None

        self_spec = strtg.input_specs[0]

        mat2_spec = strtg.input_specs[1]

                                                                               

                                                                                

                                                                               

        scale_self_spec = (

            DTensorSpec(self_spec.mesh, (Replicate(),))

            if prod(scale_self_strategy.shape) == 1

            else self_spec

        )

        scale_mat2_spec = (

            DTensorSpec(mat2_spec.mesh, (Replicate(),))

            if prod(scale_mat2_strategy.shape) == 1

            else mat2_spec

        )

        strtg.input_specs = list(strtg.input_specs) + [scale_self_spec, scale_mat2_spec]

        if (

            is_tensor_shardable(self_strategy.shape, self_spec)

            and is_tensor_shardable(mat2_strategy.shape, mat2_spec)

            and is_tensor_shardable(scale_self_strategy.shape, scale_self_spec)

            and is_tensor_shardable(scale_mat2_strategy.shape, scale_mat2_spec)

        ):

            redistribute_cost = [

                generate_redistribute_costs(self_strategy, self_spec),

                generate_redistribute_costs(mat2_strategy, mat2_spec),

                generate_redistribute_costs(scale_self_strategy, scale_self_spec),

                generate_redistribute_costs(scale_mat2_strategy, scale_mat2_spec),

            ]

            strtg.redistribute_cost = redistribute_cost

            filtered_strategies.append(strtg)



    mm_strategy.strategies = filtered_strategies



    return mm_strategy





@register_op_strategy(aten.dot.default)

def dot_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()

    return _mm_like_strategy("i,i->", mesh, op_schema)





@register_op_strategy(aten.mm.default)

def mm_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()

    return _mm_like_strategy("mk,kn->mn", mesh, op_schema)





@register_op_strategy(aten.addmm.default)

def addmm_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()

    return _addmm_like_strategy("mk,kn->mn", mesh, op_schema)





@register_op_strategy(aten.bmm.default)

def bmm_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()

    return _mm_like_strategy("bmk,bkn->bmn", mesh, op_schema)





@register_op_strategy(aten.baddbmm.default)

def baddmm_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()

    return _addmm_like_strategy("bmk,bkn->bmn", mesh, op_schema)





@register_op_strategy(aten._scaled_mm.default)

def scaled_mm_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()

    return _scaled_mm_like_strategy("mk,kn->mn", mesh, op_schema)





@register_op_strategy(

    aten._scaled_dot_product_flash_attention.default, schema_info=RuntimeSchemaInfo(5)

)

def scaled_dot_product_flash_attention_strategy(op_schema: OpSchema) -> OpStrategy:

                                                                                          

                                                                                            

                                                                



    mesh = op_schema.get_mesh_from_args()



    return_debug_mask = len(op_schema.args_schema) >= 6 and op_schema.args_schema[5]

    q_input_strategy = op_schema.args_schema[0]

    assert isinstance(q_input_strategy, OpStrategy)

                                        



    single_mesh_dim_strategies = []



                                                           

                                                                          

                                                                             

    all_replicate: PlacementList = [

        Replicate(),

        Replicate(),

        None,             

        None,             

        None,         

        None,         

        Replicate(),             

        None,          

        Replicate(),

        Replicate(),

        Replicate(),

        Replicate(),

    ]

    single_mesh_dim_strategies.append(all_replicate)



                                                                            

                                  

    qkv_sharding = Shard(1)                

    output_sharding = Shard(1)                

    logsumexp_sharding = Shard(1)                

    if return_debug_mask:

        debug_attn_mask_sharding: Placement = Shard(1)                

    else:

                                      

        debug_attn_mask_sharding = Replicate()



    num_heads_dim_sharding: PlacementList = [

        output_sharding,

        logsumexp_sharding,

        None,             

        None,             

        None,         

        None,         

        Replicate(),             

        None,          

        debug_attn_mask_sharding,

        qkv_sharding,

        qkv_sharding,

        qkv_sharding,

    ]

    single_mesh_dim_strategies.append(num_heads_dim_sharding)



                                  

    debug_attn_mask_sharding = Shard(0) if return_debug_mask else Replicate()

    single_mesh_dim_strategies.append(

        [

            Shard(0),          

            Shard(0),             

            None,             

            None,             

            None,         

            None,         

            Replicate(),             

            None,          

            debug_attn_mask_sharding,             

            Shard(0),     

            Shard(0),     

            Shard(0),     

        ]

    )



                                                     

    debug_attn_mask_sharding = Shard(2) if return_debug_mask else Replicate()

    single_mesh_dim_strategies.append(

        [

            Shard(2),          

            Shard(2),             

            None,             

            None,             

            None,         

            None,         

            Replicate(),             

            None,          

            debug_attn_mask_sharding,             

            Shard(2),     

            Shard(2),     

            Shard(2),     

        ]

    )

    return expand_to_full_mesh_op_strategy(

        mesh, op_schema, single_mesh_dim_strategies, input_index=9

    )





@register_op_strategy(aten._scaled_dot_product_flash_attention_backward.default)

def scaled_dot_product_flash_attention_backward_strategy(

    op_schema: OpSchema,

) -> OpStrategy:

                                                                                         

    mesh = op_schema.get_mesh_from_args(validate=False)



    q_input_strategy = op_schema.args_schema[1]

    assert isinstance(q_input_strategy, OpStrategy)

                                        



    tensor_input_indices = [

        i

        for i, arg_spec in enumerate(op_schema.args_schema)

        if isinstance(arg_spec, OpStrategy)

    ]

    num_tensor_inputs = len(tensor_input_indices)



    single_mesh_dim_strategies = []



                                                           

                                                                                   

                                                                             

    all_replicate: PlacementList = [Replicate()] * (3 + num_tensor_inputs)



    single_mesh_dim_strategies.append(all_replicate)



                                                                            

                                  

    grad_output_sharding = Shard(1)                

    qkv_sharding = Shard(1)                

    output_sharding = Shard(1)                

    logsumexp_sharding = Shard(1)                

    grad_qkv_sharding = Shard(1)                



    num_heads_dim_sharding: PlacementList = [

        grad_qkv_sharding,

        grad_qkv_sharding,

        grad_qkv_sharding,

        grad_output_sharding,

        qkv_sharding,

        qkv_sharding,

        qkv_sharding,

        output_sharding,

        logsumexp_sharding,

    ]

                                                             

                                                      

                                           

    num_heads_dim_sharding.extend([Replicate()] * (num_tensor_inputs - 6))

    single_mesh_dim_strategies.append(num_heads_dim_sharding)



                    

    batch_dim_sharding: PlacementList = [

        Shard(0),          

        Shard(0),          

        Shard(0),          

        Shard(0),               

        Shard(0),     

        Shard(0),     

        Shard(0),     

        Shard(0),          

        Shard(0),             

    ]

                                                             

                                                      

                                           

    batch_dim_sharding.extend([Replicate()] * (num_tensor_inputs - 6))

    single_mesh_dim_strategies.append(batch_dim_sharding)



                                                     

    seq_dim_sharding: PlacementList = [

        Shard(2),          

        Shard(2),          

        Shard(2),          

        Shard(2),               

        Shard(2),     

        Shard(2),     

        Shard(2),     

        Shard(2),          

        Shard(2),             

    ]

                                                             

                                                      

                                           

    seq_dim_sharding.extend([Replicate()] * (num_tensor_inputs - 6))

    single_mesh_dim_strategies.append(seq_dim_sharding)



    return expand_to_full_mesh_op_strategy(

        mesh, op_schema, single_mesh_dim_strategies, input_index=3

    )





@register_op_strategy(aten.constant_pad_nd.default)

def constant_pad_nd_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args(validate=False)



                                                                        

    return OpStrategy(

        [

            OpSpec(

                output_specs=DTensorSpec(mesh, (Replicate(),)),

                input_specs=(

                    DTensorSpec(mesh, (Replicate(),)),

                    DTensorSpec(mesh, (Replicate(),)),

                ),

                redistribute_cost=[[1]],

            )

        ]

    )





@register_op_strategy(

    aten._scaled_dot_product_efficient_attention.default,

    schema_info=RuntimeSchemaInfo(4),

)

def scaled_dot_product_efficient_attention_strategy(op_schema: OpSchema) -> OpStrategy:

                                                                                          

    mesh = op_schema.get_mesh_from_args()

    q_input_strategy = op_schema.args_schema[0]

    assert isinstance(q_input_strategy, OpStrategy)

                                        



    has_attn_bias = op_schema.args_schema[3] is not None

    compute_log_sumexp = op_schema.args_schema[4]



    single_mesh_dim_strategies: list[PlacementList] = []



                                                           

                                                                               

                                                                             

    all_replicate: PlacementList = [

        Replicate(),

        Replicate(),

        None,

        None,

        Replicate(),

        Replicate(),

        Replicate(),

    ]

    if has_attn_bias:

        all_replicate.append(Replicate())             



                                                     

    single_mesh_dim_strategies.append(

        [

            Shard(2),          

            Shard(2),             

            None,               

            None,                 

            Shard(2),     

            Shard(2),     

            Shard(2),     

        ]

    )



    single_mesh_dim_strategies.append(all_replicate)



                                                                            

                                  

    qkv_sharding = Shard(1)

    output_sharding = Shard(1)

    if compute_log_sumexp:

        logsumexp_sharding: Placement = Shard(1)

    else:

                                     

        logsumexp_sharding = Replicate()



    num_heads_dim_sharding = [

        output_sharding,

        logsumexp_sharding,

        None,

        None,

        qkv_sharding,

        qkv_sharding,

        qkv_sharding,

    ]

    if has_attn_bias:

        num_heads_dim_sharding.append(Shard(1))

    single_mesh_dim_strategies.append(num_heads_dim_sharding)



                    

    if compute_log_sumexp:

        logsumexp_sharding_dp: Placement = Shard(0)

    else:

                                     

        logsumexp_sharding_dp = Replicate()

    batch_sharding = [

        Shard(0),          

        logsumexp_sharding_dp,             

        None,               

        None,                 

        Shard(0),     

        Shard(0),     

        Shard(0),     

    ]

    if has_attn_bias:

        batch_sharding.append(Shard(0))



    single_mesh_dim_strategies.append(batch_sharding)



    return expand_to_full_mesh_op_strategy(

        mesh,

        op_schema,

        single_mesh_dim_strategies,

        input_index=4,

    )





@register_op_strategy(aten._scaled_dot_product_efficient_attention_backward.default)

def scaled_dot_product_efficient_attention_backward_strategy(

    op_schema: OpSchema,

) -> OpStrategy:

                                                                                         

    mesh = op_schema.get_mesh_from_args(validate=False)



    q_input_strategy = op_schema.args_schema[1]

    assert isinstance(q_input_strategy, OpStrategy)

                                        

    has_attn_bias = op_schema.args_schema[4] is not None



    single_mesh_dim_strategies = []



                                                           

                                                                                  

                                                                              

                                                                                  

                                                                             

    all_replicate: PlacementList = [Replicate()] * (12 + has_attn_bias)



    if not has_attn_bias:

        all_replicate[3] = None                                                 



    single_mesh_dim_strategies.append(all_replicate)



                                                                            

                                  

    grad_output_sharding = Shard(1)

    qkv_sharding = Shard(1)

    output_sharding = Shard(1)

    logsumexp_sharding = Shard(1)

    grad_qkv_sharding = Shard(1)

    grad_bias_sharding = Shard(1) if has_attn_bias else None



    num_heads_dim_sharding: PlacementList = [

        grad_qkv_sharding,

        grad_qkv_sharding,

        grad_qkv_sharding,

        grad_bias_sharding,

        grad_output_sharding,

        qkv_sharding,

        qkv_sharding,

        qkv_sharding,

                                                 

        output_sharding,

        logsumexp_sharding,

    ]

                                                         

    if has_attn_bias:

        num_heads_dim_sharding.insert(8, Shard(1))

                                                       

                                          

    num_heads_dim_sharding.extend([Replicate(), Replicate()])

    single_mesh_dim_strategies.append(num_heads_dim_sharding)



                         

    batch_dim_sharding: PlacementList = [

        Shard(0),          

        Shard(0),          

        Shard(0),          

        Shard(0) if has_attn_bias else None,             

        Shard(0),               

        Shard(0),     

        Shard(0),     

        Shard(0),     

        Shard(0),          

        Shard(0),             

    ]

                                                             

                                                      

                                           

    if has_attn_bias:

        batch_dim_sharding.insert(8, Shard(0))

    batch_dim_sharding.extend([Replicate(), Replicate()])

    single_mesh_dim_strategies.append(batch_dim_sharding)



                                                     

    seq_dim_sharding: PlacementList = [

        Shard(2),          

        Shard(2),          

        Shard(2),          

        Shard(1) if has_attn_bias else None,             

        Shard(2),               

        Shard(2),     

        Shard(2),     

        Shard(2),     

        Shard(2),          

        Shard(2),             

    ]

                                                             

                                                      

                                           

    if has_attn_bias:

        num_heads_dim_sharding.insert(8, Shard(1))

    seq_dim_sharding.extend([Replicate(), Replicate()])

    single_mesh_dim_strategies.append(seq_dim_sharding)



    return expand_to_full_mesh_op_strategy(

        mesh,

        op_schema,

        single_mesh_dim_strategies,

        input_index=4,

    )





@register_op_strategy(

    aten._scaled_dot_product_cudnn_attention.default,

    schema_info=RuntimeSchemaInfo(4),

)

def scaled_dot_product_cudnn_attention_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()



    (

        query_strategy,         

        _,       

        _,         

        attn_bias_strategy,

        compute_log_sumexp,                      

        *rest_args,                                                                 

    ) = op_schema.args_schema

    return_debug_mask = len(op_schema.args_schema) >= 8 and rest_args[2]

    has_attn_bias = attn_bias_strategy is not None

    debug_attn_mask_sharding: Optional[Placement] = (

        Replicate() if return_debug_mask else None

    )



    assert isinstance(query_strategy, OpStrategy)

                                        



    single_mesh_dim_strategies = []



                                                           

                                                                          

                                                                             

    all_replicate: PlacementList = [

        Replicate(),          

        Replicate(),             

        None,             

        None,             

        None,         

        None,         

        None,               

        None,                 

                                                                                         

                                                                                                                                                        

        debug_attn_mask_sharding,                   

        Replicate(),     

        Replicate(),     

        Replicate(),     

    ]

    if has_attn_bias:

        all_replicate.append(Replicate())             



    single_mesh_dim_strategies.append(all_replicate)



                                                                            

                                  

    tp_sharding = Shard(1)                

    qkv_sharding = tp_sharding

    output_sharding = tp_sharding

    logsumexp_sharding = tp_sharding if compute_log_sumexp else Replicate()

    debug_attn_mask_sharding = tp_sharding if return_debug_mask else None



    num_heads_dim_sharding: PlacementList = [

        output_sharding,

        logsumexp_sharding,

        None,             

        None,             

        None,         

        None,         

        None,               

        None,                 

        debug_attn_mask_sharding,

        qkv_sharding,

        qkv_sharding,

        qkv_sharding,

    ]

    single_mesh_dim_strategies.append(num_heads_dim_sharding)



                       

    logsumexp_sharding = Shard(0) if compute_log_sumexp else Replicate()

    debug_attn_mask_sharding = Shard(0) if return_debug_mask else None

    batch_dim_sharding: PlacementList = [

        Shard(0),          

        logsumexp_sharding,

        None,             

        None,             

        None,         

        None,         

        None,               

        None,                 

        debug_attn_mask_sharding,

        Shard(0),     

        Shard(0),     

        Shard(0),     

    ]

    single_mesh_dim_strategies.append(batch_dim_sharding)



                                                     

    cp_sharding = Shard(2)           

    logsumexp_sharding = cp_sharding if compute_log_sumexp else Replicate()

    debug_attn_mask_sharding = cp_sharding if return_debug_mask else None



    single_mesh_dim_strategies.append(

        [

            cp_sharding,          

            logsumexp_sharding,             

            None,             

            None,             

            None,         

            None,         

            None,               

            None,                 

            debug_attn_mask_sharding,                   

            cp_sharding,     

            cp_sharding,     

            cp_sharding,     

        ]

    )

    return expand_to_full_mesh_op_strategy(

        mesh, op_schema, single_mesh_dim_strategies, input_index=9

    )





@register_op_strategy(aten._scaled_dot_product_cudnn_attention_backward.default)

def scaled_scaled_dot_product_cudnn_attention_backward_strategy(

    op_schema: OpSchema,

) -> OpStrategy:

                                                                                         

    mesh = op_schema.get_mesh_from_args(validate=False)



    assert len(op_schema.args_schema) >= 15

    has_attn_bias = op_schema.args_schema[8] is not None

    has_scale = len(op_schema.args_schema) >= 16 and False



    query_strategy = op_schema.args_schema[1]

    assert isinstance(query_strategy, OpStrategy)

                                        



    single_mesh_dim_strategies = []



                                                           

                                                      

                     

                        

                     

                   

                     

                   

                         

                           

                             

                         

                         

                         

                     

                     

                        

                       

                   

       



                                                                               

    all_replicate_out: PlacementList = [

        Replicate(),      

        Replicate(),      

        Replicate(),      

    ]

    all_replicate_inp: PlacementList = [Replicate()] * 6

    all_replicate_inp += [

        Replicate()

    ] * 2                                                                  

    all_replicate_inp += [Replicate() if has_attn_bias else None]

    all_replicate_inp += [None] * 6

    if has_scale:

        all_replicate_inp.append(None)



    all_replicate: PlacementList = all_replicate_out + all_replicate_inp

    single_mesh_dim_strategies.append(all_replicate)



                                                                             

                                     

    qkv_sharding = Shard(1)                

    output_sharding = Shard(1)                

    logsumexp_sharding = Shard(1)                



    num_heads_dim_sharding_out: PlacementList = [qkv_sharding] * 3

    num_heads_dim_sharding_inp: PlacementList = [qkv_sharding] * 4

    num_heads_dim_sharding_inp += [output_sharding]

    num_heads_dim_sharding_inp += [logsumexp_sharding]

    num_heads_dim_sharding_inp += [

        Replicate()

    ] * 2                                                                  

    num_heads_dim_sharding_inp += [Shard(1) if has_attn_bias else None]

    num_heads_dim_sharding_inp += [None] * 6

    if has_scale:

        num_heads_dim_sharding_inp.append(None)



    num_heads_dim_sharding = num_heads_dim_sharding_out + num_heads_dim_sharding_inp

    single_mesh_dim_strategies.append(num_heads_dim_sharding)



                                                                  

    context_parallel_sharding_out: PlacementList = [Shard(2)] * 3

    context_parallel_sharding_inp: PlacementList = [Shard(2)] * 6

    context_parallel_sharding_inp += [

        Replicate()

    ] * 2                                                                  

    context_parallel_sharding_inp += [Shard(2) if has_attn_bias else None]

    context_parallel_sharding_inp += [None] * 6

    if has_scale:

        context_parallel_sharding_inp.append(None)



    context_parallel_sharding = (

        context_parallel_sharding_out + context_parallel_sharding_inp

    )

    single_mesh_dim_strategies.append(context_parallel_sharding)



                                                                            

                                     

    qkv_sharding = Shard(0)

    output_sharding = Shard(0)

    logsumexp_sharding = Shard(0)



    batch_dim_sharding_out: PlacementList = [qkv_sharding] * 3

    batch_dim_sharding_inp: PlacementList = [qkv_sharding] * 4

    batch_dim_sharding_inp += [output_sharding]

    batch_dim_sharding_inp += [logsumexp_sharding]

    batch_dim_sharding_inp += [

        Replicate()

    ] * 2                                                                  

    batch_dim_sharding_inp += [Shard(0) if has_attn_bias else None]

    batch_dim_sharding_inp += [None] * 6

    if has_scale:

        batch_dim_sharding_inp.append(None)



    batch_dim_sharding = batch_dim_sharding_out + batch_dim_sharding_inp

    single_mesh_dim_strategies.append(batch_dim_sharding)



    return expand_to_full_mesh_op_strategy(

        mesh, op_schema, single_mesh_dim_strategies, input_index=3

    )





@register_op_strategy(aten._grouped_mm.default)

def grouped_mm_strategy(op_schema: OpSchema) -> OpStrategy:

    mesh = op_schema.get_mesh_from_args()



    mat1_strategy = op_schema.args_schema[0]

    assert isinstance(mat1_strategy, OpStrategy)

    mat2_strategy = op_schema.args_schema[1]

    assert isinstance(mat2_strategy, OpStrategy)

    if len(op_schema.args_schema) > 3:

        bias_strategy = op_schema.args_schema[3]

        assert bias_strategy is None, "grouped_mm doesn't support bias yet"



    single_mesh_dim_strategies = []



    offs_placement = None

    if len(op_schema.args_schema) > 2 and op_schema.args_schema[2] is not None:

        offs_placement = Replicate()                                    



    all_replicate: PlacementList = [

        Replicate(),

        Replicate(),        

        Replicate(),        

        offs_placement,        

        None,        

    ]

    partial_replicate: PlacementList = [

        Partial(),

        Partial(),        

        Replicate(),        

        offs_placement,        

        None,        

    ]

    replicate_partial: PlacementList = [

        Partial(),

        Replicate(),        

        Partial(),        

        offs_placement,        

        None,        

    ]

    single_mesh_dim_strategies = [all_replicate, partial_replicate, replicate_partial]



    if mat1_strategy.ndim == 2 and mat2_strategy.ndim == 3:

                                                   

        replicate_colwise_2x3: PlacementList = [

            Shard(1),

            Replicate(),        

            Shard(2),        

            offs_placement,        

            None,        

        ]

        colwise_rowwise_2x3: PlacementList = [

            Partial(),

            Shard(1),        

            Shard(1),        

            offs_placement,        

            None,        

        ]

        single_mesh_dim_strategies.extend([replicate_colwise_2x3, colwise_rowwise_2x3])



    if mat1_strategy.ndim == 3 and mat2_strategy.ndim == 2:

                                                   

        colwise_rowwise_3x2: PlacementList = [

            Partial(),

            Shard(2),        

            Shard(0),        

            offs_placement,        

            None,        

        ]

        rowwise_replicate_3x2: PlacementList = [

            Shard(0),

            Shard(1),        

            Replicate(),        

            offs_placement,        

            None,        

        ]

        single_mesh_dim_strategies.extend([colwise_rowwise_3x2, rowwise_replicate_3x2])



    if mat1_strategy.ndim == 2 and mat2_strategy.ndim == 2:

                                                 

        replicate_colwise_2x2: PlacementList = [

            Shard(2),

            Replicate(),        

            Shard(1),        

            offs_placement,        

            None,        

        ]

        rowwise_replicate_2x2: PlacementList = [

            Shard(1),

            Shard(0),        

            Replicate(),        

            offs_placement,        

            None,        

        ]

        single_mesh_dim_strategies.extend(

            [replicate_colwise_2x2, rowwise_replicate_2x2]

        )



    if mat1_strategy.ndim == 3 and mat2_strategy.ndim == 3:

        replicate_colwise_3x3: PlacementList = [

            Shard(2),

            Replicate(),        

            Shard(2),        

            offs_placement,        

            None,        

        ]

        rowwise_replicate_3x3: PlacementList = [

            Shard(1),

            Shard(1),        

            Replicate(),        

            offs_placement,        

            None,        

        ]

        colwise_rowwise_3x3: PlacementList = [

            Partial(),

            Shard(2),        

            Shard(1),        

            offs_placement,        

            None,        

        ]

        batch_dim_sharding: PlacementList = [

            Shard(0),

            Shard(0),        

            Shard(0),        

            offs_placement,        

            None,        

        ]

        single_mesh_dim_strategies.extend(

            [

                replicate_colwise_3x3,

                rowwise_replicate_3x3,

                colwise_rowwise_3x3,

                batch_dim_sharding,

            ]

        )



    def valid_grouped_mm_strides(

        input_specs: list[DTensorSpec], output_specs: tuple[Optional[DTensorSpec], ...]

    ) -> bool:

                                                                                

                                                             

                                                                                                   

        def local_meta(spec: OpSpec, placements: tuple[Placement, ...]) -> TensorMeta:

            assert isinstance(spec.output_specs, DTensorSpec)

            assert isinstance(spec.output_specs.tensor_meta, TensorMeta)

            meta: TensorMeta = spec.output_specs.tensor_meta

            local_stride = compute_local_stride(meta.stride, mesh, placements)

            local_shape, _ = compute_local_shape_and_global_offset(

                meta.shape, mesh, placements

            )

            return TensorMeta(torch.Size(local_shape), local_stride, meta.dtype)



        mat1_meta = local_meta(mat1_strategy.strategies[0], input_specs[0].placements)

        mat2_meta = local_meta(mat2_strategy.strategies[0], input_specs[1].placements)



        def check_valid_strides(meta: TensorMeta) -> bool:

                                                                            

            end_dim = len(meta.shape) - 1

            alignment = 16 // meta.dtype.itemsize

            if meta.stride[end_dim - 1] == 1 and meta.stride[end_dim] >= max(

                1, meta.shape[end_dim - 1]

            ):

                if not meta.stride[end_dim] % alignment == 0:

                    return False

            elif meta.stride[end_dim] == 1 and meta.stride[end_dim - 1] >= max(

                1, meta.shape[end_dim]

            ):

                if not meta.stride[end_dim - 1] % alignment == 0:

                    return False

            else:

                return False

            return True



        mat1_valid = check_valid_strides(mat1_meta)

        mat2_valid = check_valid_strides(mat2_meta)

        return mat1_valid and mat2_valid



    return expand_to_full_mesh_op_strategy(

        mesh,

        op_schema,

        single_mesh_dim_strategies,

        input_index=1,

        is_valid_strategy_cb=valid_grouped_mm_strides,

    )

