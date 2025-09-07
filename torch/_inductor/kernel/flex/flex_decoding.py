                          

"""Triton Implementation of the flex_attention Kernel for short query length (FlexDecoding)"""



from typing import Any



import sympy



import torch

from torch._inductor.virtualized import V



from ... import ir

from ...ir import FixedLayout, FlexibleLayout

from ...lowering import empty, empty_strided, lowerings

from ...runtime.runtime_utils import is_power_of_2, next_power_of_2

from ...select_algorithm import (

    autotune_select_algorithm,

    SymbolicGridFn,

    TritonTemplate,

)

from .common import (

    create_indices_fake,

    create_num_blocks_fake_generator,

    get_fwd_subgraph_outputs,

    load_template,

    maybe_realize,

    set_head_dim_values,

)





aten = torch.ops.aten

prims = torch.ops.prims





def _use_flex_decoding(query, kv_indices, value, kernel_options, enable_gqa) -> bool:

    

    force_flex = kernel_options.get("FORCE_USE_FLEX_ATTENTION", False)

    short_query_length = V.graph.sizevars.evaluate_expr(

        sympy.Lt(query.get_size()[-2], 128)

    )

    non_zero_length = V.graph.sizevars.evaluate_expr(sympy.Gt(query.get_size()[-2], 0))

    static_batch = isinstance(query.get_size()[0], (int, sympy.Integer))

    static_num_heads = isinstance(query.get_size()[1], (int, sympy.Integer))

    if enable_gqa:

                                                                                 

                                                                                       

                                                                                         

                                                                      

        valid_block_mask_num_heads = V.graph.sizevars.evaluate_expr(

            sympy.Eq(kv_indices.get_size()[1], 1)

        )

    else:

        valid_block_mask_num_heads = V.graph.sizevars.evaluate_expr(

            sympy.Or(

                sympy.Eq(kv_indices.get_size()[1], 1),

                sympy.Eq(kv_indices.get_size()[1], query.get_size()[1]),

            )

        )



    Hq = query.get_size()[1]

    Hkv = value.get_size()[1]

    ratio = Hq // Hkv



    pw_of_two = V.graph.sizevars.guard_or_false(

        sympy.And(sympy.Gt(ratio, 0), sympy.Eq(ratio & (ratio - 1), 0))

    )



    return (

        not force_flex

        and short_query_length

        and static_batch

        and static_num_heads

        and non_zero_length

        and valid_block_mask_num_heads

        and pw_of_two

    )





@SymbolicGridFn

def flex_decoding_grid(batch_size, kv_heads, gqa_group_size, n_keys, d_model, meta):

    



    return (batch_size * kv_heads, meta["SPLIT_KV"], 1)





flex_decoding_template = TritonTemplate(

    name="flex_decoding",

    grid=flex_decoding_grid,

    source=load_template("flex_decode")

    + load_template("utilities")

    + load_template("common"),

)





def get_split_k(B: int, H: int, Mk: int) -> int:

    if torch.xpu.is_available():

        num_SM = torch.xpu.get_device_properties("xpu").gpu_subslice_count

    else:

        num_SM = torch.cuda.get_device_properties("cuda").multi_processor_count

    bh = max(B * H, 1)                           

    assert isinstance(bh, (int, sympy.Integer)), "B and H must be concrete integers"

    split_k = num_SM // bh * 2                                          

                                                                    

                                                                      

    split_k = max(split_k, 1)



    return split_k





def create_flex_decoding_kernel(*args, **kwargs):

    

    (

        query,

        key,

        value,

        block_mask,

        scale,

        kernel_options,

        score_mod_subgraph,

        mask_mod_subgraph,

        score_mod_other_buffers,

        mask_mod_other_buffers,

    ) = args

    (

        _,            

        _,             

        kv_num_blocks,

        kv_indices,

        full_kv_num_blocks,                       

        full_kv_indices,                    

        _,                

        _,             

        _,                      

        _,                   

        _,                        

        SPARSE_KV_BLOCK_SIZE,

        _,

    ) = block_mask



    Bq, Hq, seq_len_q, qk_head_dim = query.get_size()

    Bkv, Hkv, seq_len_kv, v_head_dim = value.get_size()



    assert V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv) | sympy.Eq(Bkv, 1)), (

        f"Bq and Bkv must broadcastable. Got Bq={Bq} and Bkv={Bkv}"

    )



    B = Bq

    kernel_options = dict(kernel_options)

                                                                            

    kernel_options = {

        k: V.graph.sizevars.guard_int(v) if isinstance(v, sympy.Symbol) else v

        for k, v in kernel_options.items()

    }



    seq_q_divisible = V.graph.sizevars.statically_known_true(seq_len_q % 128 == 0)

    seq_kv_divisible = V.graph.sizevars.statically_known_true(seq_len_kv % 128 == 0)

    if seq_q_divisible and seq_kv_divisible:

        kernel_options.setdefault("IS_DIVISIBLE", True)

    else:

        kernel_options.setdefault("IS_DIVISIBLE", False)



                                

    gqa_shared_heads = Hq // Hkv

    if not is_power_of_2(gqa_shared_heads):

        raise ValueError(

            "Number of shared query heads sharing the same KV head must be power of 2. "

        )

    kernel_options.setdefault("GQA_SHARED_HEADS", gqa_shared_heads)



                                                                                                       

    has_full_blocks = full_kv_num_blocks is not None

    kernel_options.setdefault("HAS_FULL_BLOCKS", has_full_blocks)

    if not has_full_blocks:

                                                                   

        full_kv_num_blocks, full_kv_indices = (

            empty(0, device=query.get_device()) for _ in range(2)

        )



    (

        query,

        key,

        value,

        kv_num_blocks,

        kv_indices,

        full_kv_num_blocks,

        full_kv_indices,

    ) = maybe_realize(

        [

            query,

            key,

            value,

            kv_num_blocks,

            kv_indices,

            full_kv_num_blocks,

            full_kv_indices,

        ]

    )

    score_mod_other_buffers = maybe_realize(score_mod_other_buffers)

    mask_mod_other_buffers = maybe_realize(mask_mod_other_buffers)



    choices: list[Any] = []

    dtype = key.get_dtype()

    head_dim = V.graph.sizevars.guard_int(key.get_size()[-1])

    configs = V.choices.get_flex_decode_configs(

        head_dim, dtype, query.get_device().type

    )



                           



    kernel_options.setdefault("SM_SCALE", scale)

    kernel_options.setdefault("SPLIT_KV", get_split_k(B, Hkv, seq_len_kv))

    MAX_SPLIT_KV = kernel_options["SPLIT_KV"]



                                                  

    buf_ACC_shape = [B, MAX_SPLIT_KV, Hq, seq_len_q, v_head_dim]

    buf_ML_shape = buf_ACC_shape[:-1]

    buf_M = empty_strided(

        buf_ML_shape,

        None,

        dtype=torch.float32,                                                                     

        device=query.get_device(),

    )

    buf_L = empty_strided(

        buf_ML_shape,

        None,

        dtype=torch.float32,                                                                                  

        device=query.get_device(),

    )



    layout_acc = FixedLayout(

        query.get_device(),

        torch.float32,

        buf_ACC_shape,

        FlexibleLayout.contiguous_strides(buf_ACC_shape),

    )



    set_head_dim_values(kernel_options, qk_head_dim, v_head_dim, V.graph.sizevars)



    kernel_options.setdefault(

        "BLOCK_M",

        (

               

                                                                                  

                                                                                                                           

            max(

                next_power_of_2(

                    V.graph.sizevars.size_hint(

                        seq_len_q,

                        fallback=torch._inductor.config.unbacked_symint_fallback,                          

                    )

                    * gqa_shared_heads

                ),

                1 if torch.xpu.is_available() else 16,

            )

        ),

    )



    query = ir.ExternKernel.realize_input(query)

    stride_b, stride_hq, stride_seq_len_q, stride_qk_head_dim = query.get_stride()



                                                                 

    gqa_query_shape = (B, Hkv, gqa_shared_heads, seq_len_q, qk_head_dim)

    gqa_query_stride = (

        stride_b,

        stride_hq * gqa_shared_heads,

        stride_hq,

        stride_seq_len_q,

        stride_qk_head_dim,

    )

    query = lowerings[aten.as_strided](query, gqa_query_shape, gqa_query_stride)



    V.graph.sizevars.check_leq(

        seq_len_q * gqa_shared_heads, sympy.Integer(kernel_options["BLOCK_M"])

    )



    kernel_options.setdefault(

        "SAFE_M_BOUNDARY",

        ((seq_len_q * gqa_shared_heads) % kernel_options["BLOCK_M"]) == 0,

    )

                              

    kernel_options.setdefault("SAFE_N_BOUNDARY", True)

                                                                

    SPARSE_KV_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_KV_BLOCK_SIZE)



    original_kernel_options = kernel_options.copy()

                                                                    

                                                                

                                                                



                                            

    num_consumer_groups, num_buffers_warp_spec = 0, 0



    for conf in configs:

        if SPARSE_KV_BLOCK_SIZE % conf.block_n != 0:

            continue



        cur_kernel_options = original_kernel_options.copy()

                                                                                       

        for k in list(cur_kernel_options.keys()):

            if k.startswith("fwd_"):

                v = cur_kernel_options.pop(k)

                cur_kernel_options[k[4:]] = v

            if k.startswith("bwd_"):

                cur_kernel_options.pop(k)

                            

        cur_kernel_options.setdefault("BLOCK_N", conf.block_n)

        cur_kernel_options.setdefault("SPARSE_KV_BLOCK_SIZE", SPARSE_KV_BLOCK_SIZE)

        cur_kernel_options.setdefault("num_warps", conf.num_warps)

        cur_kernel_options.setdefault("num_stages", conf.num_stages)



        if cur_kernel_options.get("num_consumer_groups", False):

            cur_kernel_options.setdefault("num_consumer_groups", num_consumer_groups)

            cur_kernel_options.setdefault(

                "num_buffers_warp_spec", num_buffers_warp_spec

            )



                              

        cur_kernel_options.setdefault("USE_TMA", False)



                                                                  

        for attrib in ["kpack", "matrix_instr_nonkdim", "waves_per_eu"]:

            if hasattr(conf, attrib):

                cur_kernel_options[attrib] = getattr(conf, attrib)



        flex_decoding_template.maybe_append_choice(

            choices=choices,

            input_nodes=[

                query,

                key,

                value,

                buf_M,

                buf_L,

                kv_num_blocks,

                kv_indices,

                full_kv_num_blocks,

                full_kv_indices,

            ],

            layout=layout_acc,

            subgraphs=[

                score_mod_subgraph,

                mask_mod_subgraph,

            ],

            mutated_inputs=[buf_M, buf_L],

            call_sizes=query.get_size(),

            **cur_kernel_options,

        )



    filtered_score_mod_buffers = [

        buf for buf in score_mod_other_buffers if not isinstance(buf, sympy.Symbol)

    ]

    filtered_mask_mod_buffers = [

        buf for buf in mask_mod_other_buffers if not isinstance(buf, sympy.Symbol)

    ]



    inputs_for_flex_decoding = (

        [

            query,

            key,

            value,

            buf_M,

            buf_L,

            kv_num_blocks,

            kv_indices,

            full_kv_num_blocks,

            full_kv_indices,

        ]

        + filtered_score_mod_buffers

        + filtered_mask_mod_buffers

    )



    input_gen_fns = {

        5: create_num_blocks_fake_generator(kv_indices),

        6: create_indices_fake,

        7: create_num_blocks_fake_generator(full_kv_indices),

        8: create_indices_fake,

    }



    buf_ACC = autotune_select_algorithm(

        "flex_decoding",

        choices,

        inputs_for_flex_decoding,

        layout_acc,

        input_gen_fns=input_gen_fns,

    )



                                                                                    

    buf_ACC.data.data.subgraph_inps = list(score_mod_other_buffers) + list(

        mask_mod_other_buffers

    )

    buf_ACC.data.data.subgraph_outs = get_fwd_subgraph_outputs(

        score_mod_subgraph, mask_mod_subgraph

    )



               



    g_M = lowerings[aten.max](buf_M, dim=1, keepdim=True)[0]

                                              

                                                  

    masked_rows = lowerings[aten.eq](g_M, -float("inf"))

    adj_M = lowerings[aten.sub](buf_M, g_M)

    adj_M = lowerings[aten.where](masked_rows, 0, adj_M)

    alpha = lowerings[aten.exp2](adj_M)



    buf_L = lowerings[aten.mul](buf_L, alpha)

    g_L = lowerings[aten.sum](buf_L, axis=1)

    masked_rows_squeezed = lowerings[aten.squeeze](masked_rows, dim=1)

    g_L = lowerings[aten.where](masked_rows_squeezed, 1.0, g_L)

    logsumexp = lowerings[aten.log2](g_L)

    logsumexp = lowerings[aten.add](logsumexp, lowerings[aten.squeeze](g_M, dim=1))



    alpha_unseq = lowerings[aten.unsqueeze](alpha, 4)

    buf_ACC = lowerings[aten.mul](buf_ACC, alpha_unseq)

    output = lowerings[aten.sum](buf_ACC, axis=1)

    L_unseq = lowerings[aten.unsqueeze](g_L, 3)

    output = lowerings[aten.div](output, L_unseq)

    output = lowerings[prims.convert_element_type](output, query.get_dtype())



    return (

        output,

        logsumexp,

    )

