

                                                                                                                             

                           

                    



from __future__ import annotations



from typing import Optional, TYPE_CHECKING



from onnxscript.onnx_opset import (                              

    opset20 as op20,

    opset21 as op21,

    opset23 as op23,

)



import torch

from torch.onnx._internal._lazy_import import onnxscript_ir as ir

from torch.onnx._internal.exporter._torchlib._tensor_typing import TFloat, TReal

from torch.onnx._internal.exporter._torchlib._torchlib_registry import onnx_impl





if TYPE_CHECKING:

    from onnxscript.values import Opset



aten = torch.ops.aten



_INT64_MAX = 9223372036854775807

_INT64_MIN = -9223372036854775808





@onnx_impl(aten.gelu.default, trace_only=True, opset_introduced=20)

def aten_gelu_opset20(

    self: TReal,

    approximate: str = "none",

) -> TReal:

    

    return op20.Gelu(self, approximate=approximate)





@onnx_impl(aten.group_norm.default, trace_only=True, opset_introduced=21)

def aten_group_norm(

    input: TFloat,

    num_groups: int,

    weight: Optional[TFloat] = None,

    bias: Optional[TFloat] = None,

    eps: float = 1e-05,

    cudnn_enabled: bool = True,

) -> TFloat:

    



    c = op21.Shape(input, start=1, end=2)

    if weight is None:

        weight = op21.ConstantOfShape(c, value=ir.tensor(1.0, dtype=input.dtype))

    if bias is None:

        bias = op21.ConstantOfShape(c, value=ir.tensor(0.0, dtype=input.dtype))

    return op21.GroupNormalization(

        input, weight, bias, epsilon=eps, num_groups=num_groups

    )





@onnx_impl(aten.rms_norm.default, trace_only=True, opset_introduced=23)

def aten_rms_norm(

    input: TFloat,

    normalized_shape: list[int],

    weight: Optional[TFloat] = None,

    eps: Optional[float] = None,

) -> TFloat:

    



                                       

    if eps is None:

        eps = torch.finfo(torch.float).eps                        



                                                       

                                                                              

                                                                                              

                                                                         

    normalized_dims = len(normalized_shape)

    axis = -normalized_dims



                                          

    if weight is None:

        weight = op23.Constant(value=ir.tensor(1.0, dtype=input.dtype))



    return op23.RMSNormalization(input, weight, axis=axis, epsilon=eps)





@onnx_impl(

    aten.scaled_dot_product_attention.default, trace_only=True, opset_introduced=23

)

def aten_scaled_dot_product_attention_23(

    query: TFloat,

    key: TFloat,

    value: TFloat,

    attn_mask: Optional[TFloat] = None,

    dropout_p: float = 0.0,

    is_causal: bool = False,

    scale: Optional[float] = None,

    enable_gqa: bool = False,

) -> TFloat:

    

    assert (not is_causal) or (is_causal and attn_mask is None), (

        "is_causal and attn_mask cannot be set at the same time"

    )

    assert len(query.shape) == 4 and len(key.shape) == 4 and len(value.shape) == 4, (

        "only 4D query, key, and value are supported"

    )



                                                                                         

    if dropout_p == 0:

        if enable_gqa:

            assert (

                query.shape[1] > key.shape[1] == value.shape[1]

                and query.shape[1] % key.shape[1] == 0

            ), (

                "SDPA (GQA or MQA) requires q_num_heads > kv_num_heads & q_num_heads % kv_num_heads == 0"

            )

        else:

            assert query.shape[1] == key.shape[1] == value.shape[1], (

                "SDPA (MHA) requires q_num_heads = kv_num_heads"

            )



                                                                                               

                                                                                                          

                                                                       

                                                                                                     

                                                                  

                                                           



        Y, _, _, _ = op23.Attention(

            query,

            key,

            value,

            attn_mask=attn_mask,

            scale=scale,

            is_causal=is_causal,

        )

        return Y



    if scale is None:

        scale = _attention_scale(query, op23)

    scale = op23.CastLike(scale, query)



    if is_causal:

        attn_mask = _causal_attention_mask(query, key, op23)



    if attn_mask is None:

        return _aten_scaled_dot_product_attention_no_mask_onnx(

            query, key, value, scale, dropout_p, op23

        )



    return _aten_scaled_dot_product_attention_float_mask_onnx(

        query, key, value, attn_mask, scale, dropout_p, op23

    )





def _attention_scale(query: TFloat, op: Opset) -> TFloat:

    

    q_shape = op.Shape(query)

    q_last_dim = op.Gather(q_shape, op.Constant(value_ints=[-1]))

    embedding_size = op.CastLike(q_last_dim, query)

    one = op.Constant(value_float=1.0)

    cast_one = op.CastLike(one, query)

    scale = op.Div(cast_one, op.Sqrt(embedding_size))

    return scale





def _causal_attention_mask(query: TFloat, key: TFloat, op: Opset) -> TFloat:

    

    q_shape = op.Shape(query)

    k_shape = op.Shape(key)



    target_length = op.Slice(

        q_shape, op.Constant(value_ints=[-2]), op.Constant(value_ints=[-1])

    )

    source_length = op.Slice(

        k_shape, op.Constant(value_ints=[-2]), op.Constant(value_ints=[-1])

    )

                                       

    size = op.Concat(target_length, source_length, axis=0)

    attn_mask = op.Expand(op.Constant(value_float=1.0), size)

       

    attn_mask = op.Trilu(attn_mask, upper=0)

                                                                                  

    attn_mask = op.Where(

        op.Equal(attn_mask, op.Constant(value_float=0.0)),

        op.Constant(value_float=-float("inf")),

        op.Constant(value_float=0.0),

    )

    attn_mask = op.CastLike(attn_mask, query)

    return attn_mask





def _aten_scaled_dot_product_attention_no_mask_onnx(

    query: TFloat,

    key: TFloat,

    value: TFloat,

    scale: TFloat,

    dropout_p: float,

    op: Opset,

) -> TFloat:

                                   

    key_last_dim = op.Shape(key, start=-1)

    key_second_last_dim = op.Shape(key, start=-2, end=-1)

    key_first_dims = op.Shape(key, end=-2)

                                                                           

                                

    key_squeezed_shape = op.Concat(

        op.Constant(value_ints=[-1]), key_second_last_dim, key_last_dim, axis=0

    )

    key_squeezed = op.Reshape(key, key_squeezed_shape)

    key_squeezed_transposed = op.Transpose(key_squeezed, perm=[0, 2, 1])

    key_transposed_shape = op.Concat(

        key_first_dims, key_last_dim, key_second_last_dim, axis=0

    )

    key_transposed = op.Reshape(key_squeezed_transposed, key_transposed_shape)



                                                                                                                                           

                                                                                      

    query_scaled = op.Mul(query, op.Sqrt(scale))

    key_transposed_scaled = op.Mul(

        key_transposed, op.CastLike(op.Sqrt(scale), key_transposed)

    )

    attn_weight = op.Softmax(

        op.MatMul(query_scaled, key_transposed_scaled),

        axis=-1,

    )

    attn_weight, _ = op.Dropout(attn_weight, dropout_p)

    return op.MatMul(attn_weight, value)





def _aten_scaled_dot_product_attention_float_mask_onnx(

    query: TFloat,

    key: TFloat,

    value: TFloat,

    attn_mask: TFloat,

    scale: TFloat,

    dropout_p: float,

    op: Opset,

) -> TFloat:

                                   

    key_last_dim = op.Shape(key, start=-1)

    key_second_last_dim = op.Shape(key, start=-2, end=-1)

    key_first_dims = op.Shape(key, end=-2)

                                                                           

                                

    key_squeezed_shape = op.Concat(

        op.Constant(value_ints=[-1]), key_second_last_dim, key_last_dim, axis=0

    )

    key_squeezed = op.Reshape(key, key_squeezed_shape)

    key_squeezed_transposed = op.Transpose(key_squeezed, perm=[0, 2, 1])

    key_transposed_shape = op.Concat(

        key_first_dims, key_last_dim, key_second_last_dim, axis=0

    )

    key_transposed = op.Reshape(key_squeezed_transposed, key_transposed_shape)



                                                                                                                                           

                                                                                      

    query_scaled = op.Mul(query, op.Sqrt(scale))

    key_transposed_scaled = op.Mul(key_transposed, op.Sqrt(scale))

    attn_weight = op.Softmax(

        op.Add(op.MatMul(query_scaled, key_transposed_scaled), attn_mask),

        axis=-1,

    )

    attn_weight, _ = op.Dropout(attn_weight, dropout_p)

    return op.MatMul(attn_weight, value)

