                    

import math

import typing

from typing import Callable, Optional



import torch

from torch.onnx.ops import _dtype_mappings





_T = typing.TypeVar("_T", bound=Callable)



                           

ONNX_ATEN_DECOMP_TABLE: dict[torch._ops.OpOverload, Callable] = {}

_ATTENTION_23_ALLOWED_INTERMEDIATE_PRECISIONS = frozenset(

    {

        1,         

        10,           

        11,          

        16,            

    }

)





def _onnx_op(op_type: str, opset_version: int) -> Callable[[_T], _T]:

    



    def decorator(func: _T) -> _T:

        overload = f"opset{opset_version}"

        torch_op = torch.library.custom_op(

            f"onnx::{op_type}.{overload}", mutates_args=()

        )(func)

        ONNX_ATEN_DECOMP_TABLE[getattr(getattr(torch.ops.onnx, op_type), overload)] = (

            func                            

        )

                                                                 

                                                                             

        torch_op.register_fake(func)

        return torch_op                              



    return decorator





@_onnx_op("RotaryEmbedding", 23)

def rotary_embedding_23(

    x: torch.Tensor,

    cos_cache: torch.Tensor,

    sin_cache: torch.Tensor,

    position_ids: Optional[torch.Tensor] = None,

    *,

    interleaved: bool = False,

    num_heads: int = 0,

    rotary_embedding_dim: int = 0,

) -> torch.Tensor:

    

                                                                          

    batch_size = x.shape[0]

    sequence_length = x.shape[1]

    if len(x.shape) == 3:

        hidden_size = x.shape[2]

        torch._check(

            num_heads != 0,

            lambda: f"num_heads must be provided for 3D inputs. Received input tensor with shape {x.shape}",

        )

        head_size = hidden_size // num_heads

        new_shape = [batch_size, sequence_length, num_heads, head_size]

        x = torch.reshape(x, new_shape)

    torch._check(len(x.shape) == 4, lambda: "x should be a 4D tensor by now")

    head_size = x.shape[3]



                                                                                      

    if rotary_embedding_dim == 0:

                                                                                        

        rotary_embedding_dim = head_size

    x_rotate = x[:, :, :, :rotary_embedding_dim]

    x_not_rotate = x[:, :, :, rotary_embedding_dim:]

    rotary_embedding_dim_half = rotary_embedding_dim // 2



                                                    

    if position_ids is not None:

        cos = cos_cache[

            position_ids

        ]                                                     

        sin = sin_cache[

            position_ids

        ]                                                     

    else:

        cos = cos_cache

        sin = sin_cache

    cos = cos[

        :, :, :rotary_embedding_dim_half

    ]                                                                

    sin = sin[

        :, :, :rotary_embedding_dim_half

    ]                                                                

    cos = torch.unsqueeze(

        cos, 2

    )                                                                   

    sin = torch.unsqueeze(

        sin, 2

    )                                                                   



                                                                                  

    if interleaved:

        x1 = x_rotate[:, :, :, 0::2]

        x2 = x_rotate[:, :, :, 1::2]

    else:

        x1, x2 = torch.chunk(x_rotate, 2, dim=-1)



                                         

    real = cos * x1 - sin * x2

    imag = sin * x1 + cos * x2



                                                        

    if interleaved:

                                        

                                        

        real = torch.unsqueeze(real, -1)

        imag = torch.unsqueeze(imag, -1)

        x_rotate_concat = torch.cat((real, imag), dim=-1)

        x_rotate = torch.reshape(x_rotate_concat, x_rotate.shape)

    else:

        x_rotate = torch.cat((real, imag), dim=-1)

    output = torch.cat((x_rotate, x_not_rotate), dim=-1)

    if len(x.shape) == 3:

        output = torch.reshape(output, x.shape)

    return output





def _get_scale_factor(scale: Optional[float], head_size: int) -> float:

    

    return scale if scale is not None else (1.0 / math.sqrt(head_size))





def _reshape_3d_to_4d(

    tensor: torch.Tensor, batch_size: int, num_heads: int

) -> torch.Tensor:

    

    sequence_length, hidden_size = tensor.shape[1], tensor.shape[2]

    head_size = hidden_size // num_heads

    return (

        tensor.view(batch_size, sequence_length, num_heads, head_size)

        .transpose(1, 2)

        .contiguous()

    )





def _get_qk_output_for_aten_spda(

    Q: torch.Tensor,

    K: torch.Tensor,

    current_q_num_heads: int,

    current_kv_num_heads: int,

    scale: Optional[float],

    qk_matmul_output_mode: int,

) -> torch.Tensor:

    

    if qk_matmul_output_mode == 0:

        return _compute_qk_output_for_mode_0(

            Q, K, current_q_num_heads, current_kv_num_heads, scale

        )

    else:

                                                                  

        return torch.zeros_like(torch.matmul(Q, K.transpose(-2, -1)))





def _validate_gqa_configuration(

    current_q_num_heads: int, current_kv_num_heads: int

) -> None:

    

    torch._check(

        current_q_num_heads % current_kv_num_heads == 0,

        lambda: f"q_num_heads ({current_q_num_heads}) must be divisible by kv_num_heads ({current_kv_num_heads}) for GQA",

    )





def _compute_qk_output_for_mode_0(

    Q: torch.Tensor,

    K: torch.Tensor,

    current_q_num_heads: int,

    current_kv_num_heads: int,

    scale: Optional[float],

) -> torch.Tensor:

    

                                       

    K_for_qk = K

    if current_q_num_heads != current_kv_num_heads:

        repeat_factor = current_q_num_heads // current_kv_num_heads

        K_for_qk = K.repeat_interleave(repeat_factor, dim=1)



    scale_factor = _get_scale_factor(scale, Q.shape[3])

                                                                      

    sqrt_scale = math.sqrt(scale_factor)

    Q_scaled = Q * sqrt_scale

    K_scaled = K_for_qk * sqrt_scale

    return torch.matmul(Q_scaled, K_scaled.transpose(-2, -1))





@_onnx_op("Attention", 23)

def attention_23(

    Q: torch.Tensor,

    K: torch.Tensor,

    V: torch.Tensor,

    attn_mask: Optional[torch.Tensor] = None,

    past_key: Optional[torch.Tensor] = None,

    past_value: Optional[torch.Tensor] = None,

    *,

    is_causal: bool = False,

    kv_num_heads: int = 0,

    q_num_heads: int = 0,

    qk_matmul_output_mode: int = 0,

    scale: Optional[float] = None,

    softcap: float = 0.0,

    softmax_precision: Optional[int] = None,

) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    



    num_head_dim, sequence_dim, head_dim = 1, 2, 3



                                                          

    input_shape_len = len(Q.shape)

    batch_size = Q.shape[0]



                                    

    if len(Q.shape) == 3:

        torch._check(

            q_num_heads != 0 and kv_num_heads != 0,

            lambda: "q_num_heads and kv_num_heads must be provided for 3D inputs",

        )

        q_sequence_length = Q.shape[1]

        Q = _reshape_3d_to_4d(Q, batch_size, q_num_heads)

        K = _reshape_3d_to_4d(K, batch_size, kv_num_heads)

        V = _reshape_3d_to_4d(V, batch_size, kv_num_heads)



    torch._check(

        len(Q.shape) == 4 and len(K.shape) == 4 and len(V.shape) == 4,

        lambda: "Q, K, and V should be 4D tensors by now",

    )



                                            

    q_head_size = Q.shape[head_dim]

    scale = _get_scale_factor(scale, q_head_size)



                                  

    present_key = (

        torch.cat([past_key, K], dim=sequence_dim)

        if past_key is not None

        else K.clone()

    )

    present_value = (

        torch.cat([past_value, V], dim=sequence_dim)

        if past_value is not None

        else V.clone()

    )



                                           

    K, V = present_key, present_value



                            

    current_q_num_heads = Q.shape[num_head_dim]

    current_kv_num_heads = K.shape[num_head_dim]

    q_sequence_length = Q.shape[sequence_dim]

    kv_sequence_length = K.shape[sequence_dim]



                                                                                     

    can_use_sdpa = (

        softcap == 0.0              

        and qk_matmul_output_mode == 0                          

        and softmax_precision is None                               

        and (attn_mask is None or attn_mask.dtype == torch.bool)

    )



    _validate_gqa_configuration(current_q_num_heads, current_kv_num_heads)



    if can_use_sdpa:

                                                              



                                         

        sdpa_attn_mask = None

        if attn_mask is not None:

                                                                                         

            sdpa_attn_mask = ~attn_mask if attn_mask.dtype == torch.bool else attn_mask



        output = torch.nn.functional.scaled_dot_product_attention(

            Q,

            K,

            V,

            attn_mask=sdpa_attn_mask,

            dropout_p=0.0,

            is_causal=is_causal,

            scale=scale,

            enable_gqa=bool(

                current_q_num_heads != current_kv_num_heads

            ),                                    

        )



        qk_output = _get_qk_output_for_aten_spda(

            Q,

            K,

            current_q_num_heads,

            current_kv_num_heads,

            scale,

            qk_matmul_output_mode,

        )

    else:

                                                             



                                                                            

        if current_q_num_heads != current_kv_num_heads:

            repeat_factor = current_q_num_heads // current_kv_num_heads

            K = K.repeat_interleave(repeat_factor, dim=num_head_dim)

            V = V.repeat_interleave(repeat_factor, dim=num_head_dim)



                               

        attn_bias = torch.zeros(

            q_sequence_length, kv_sequence_length, dtype=Q.dtype, device=Q.device

        )



                              

        if is_causal:

            torch._check(

                attn_mask is None, lambda: "Cannot use both is_causal and attn_mask"

            )

            causal_mask = torch.tril(

                torch.ones(

                    q_sequence_length,

                    kv_sequence_length,

                    dtype=torch.bool,

                    device=Q.device,

                )

            )

            attn_bias = attn_bias.masked_fill(~causal_mask, float("-inf"))



                              

        if attn_mask is not None:

            if attn_mask.dtype == torch.bool:

                                                                   

                attn_bias = attn_bias.masked_fill(~attn_mask, float("-inf"))

            else:

                                                       

                attn_bias = attn_bias + attn_mask



                              

        scale_factor = _get_scale_factor(scale, Q.shape[3])



                                                                          

        sqrt_scale = math.sqrt(scale_factor)

        Q_scaled = Q * sqrt_scale

        K_scaled = K * sqrt_scale



                         

        qk_matmul_output = torch.matmul(Q_scaled, K_scaled.transpose(-2, -1))



                                            

        qk_output = qk_matmul_output                           



                            

        qk_with_bias = qk_matmul_output + attn_bias



        if qk_matmul_output_mode == 1:

            qk_output = qk_with_bias



                                   

        if softcap > 0.0:

            qk_with_bias = softcap * torch.tanh(qk_with_bias / softcap)



        if qk_matmul_output_mode == 2:

            qk_output = qk_with_bias



                                                       

        if softmax_precision is not None:

                                               

            if softmax_precision in _ATTENTION_23_ALLOWED_INTERMEDIATE_PRECISIONS:

                original_dtype = qk_with_bias.dtype

                qk_with_bias = qk_with_bias.to(

                    _dtype_mappings.ONNX_DTYPE_TO_TORCH_DTYPE[softmax_precision]

                )

                qk_softmax = torch.softmax(qk_with_bias, dim=-1)

                qk_softmax = qk_softmax.to(original_dtype)

            else:

                qk_softmax = torch.softmax(qk_with_bias, dim=-1)

        else:

            qk_softmax = torch.softmax(qk_with_bias, dim=-1)



        if qk_matmul_output_mode == 3:

            qk_output = qk_softmax



                                  

        output = torch.matmul(qk_softmax, V)



                                               

    if input_shape_len == 3:

                                                                                                                           

        output = (

            output.transpose(1, 2).contiguous().view(batch_size, q_sequence_length, -1)

        )



    return output, present_key, present_value, qk_output

