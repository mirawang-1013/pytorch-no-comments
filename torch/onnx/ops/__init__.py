



                    

from __future__ import annotations





__all__ = [

    "aten_decompositions",

    "symbolic",

    "symbolic_multi_out",

    "rotary_embedding",

    "attention",

]





from typing import Callable, TYPE_CHECKING



import torch

from torch.onnx.ops import _impl, _symbolic_impl





if TYPE_CHECKING:

    from collections.abc import Sequence





                                                                                                 

_TORCH_DTYPE_TO_ONNX_DTYPE = {

    torch.float32: 1,         

    torch.uint8: 2,         

    torch.int8: 3,        

    torch.uint16: 4,          

    torch.int16: 5,         

    torch.int32: 6,         

    torch.int64: 7,         

    str: 8,          

    torch.bool: 9,        

    torch.float16: 10,           

    torch.double: 11,          

    torch.uint32: 12,          

    torch.uint64: 13,          

    torch.complex64: 14,             

    torch.complex128: 15,              

    torch.bfloat16: 16,            

    torch.float8_e4m3fn: 17,                

    torch.float8_e4m3fnuz: 18,                  

    torch.float8_e5m2: 19,              

    torch.float8_e5m2fnuz: 20,                  

                

               

    torch.float4_e2m1fn_x2: 23,              

}





def aten_decompositions() -> dict[torch._ops.OpOverload, Callable]:

    

    return _impl.ONNX_ATEN_DECOMP_TABLE





def _parse_domain_op_type(domain_op: str) -> tuple[str, str]:

    split = domain_op.split("::", 1)

    if len(split) == 1:

        domain = ""

        op_type = split[0]

    else:

        domain = split[0]

        op_type = split[1]

    return domain, op_type





def symbolic(

    domain_op: str,

    /,

    inputs: Sequence[torch.Tensor | None],

    attrs: dict[

        str,

        int

        | float

        | str

        | bool

        | Sequence[int]

        | Sequence[float]

        | Sequence[str]

        | Sequence[bool],

    ]

    | None = None,

    *,

    dtype: torch.dtype | int,

    shape: Sequence[int | torch.SymInt],

    version: int | None = None,

    metadata_props: dict[str, str] | None = None,

) -> torch.Tensor:

    

    if not isinstance(dtype, int):

        torch._check(

            dtype in _TORCH_DTYPE_TO_ONNX_DTYPE, lambda: f"Unsupported dtype: {dtype}"

        )

        dtype = _TORCH_DTYPE_TO_ONNX_DTYPE[dtype]

    domain, op_type = _parse_domain_op_type(domain_op)

    if attrs is None:

        attrs = {}

    encoded_attrs = _symbolic_impl.EncodedAttrs.from_dict(attrs)

                        

    return _symbolic_impl._symbolic(

        inputs,

        op_type,

        dtype,

        shape=shape,

        attr_keys=encoded_attrs.attr_keys,

        attr_types=encoded_attrs.attr_types,

        attr_pos=encoded_attrs.attr_pos,

        attr_ints=encoded_attrs.attr_ints,

        attr_floats=encoded_attrs.attr_floats,

        attr_strs=encoded_attrs.attr_strs,

        metadata_props_keys=metadata_props.keys() if metadata_props else [],

        metadata_props_values=metadata_props.values() if metadata_props else [],

        domain=domain,

        version=version,

    )





def symbolic_multi_out(

    domain_op: str,

    /,

    inputs: Sequence[torch.Tensor | None],

    attrs: dict[

        str,

        int

        | float

        | str

        | bool

        | Sequence[int]

        | Sequence[float]

        | Sequence[str]

        | Sequence[bool],

    ]

    | None = None,

    *,

    dtypes: Sequence[torch.dtype | int],

    shapes: Sequence[Sequence[int | torch.SymInt]],

    version: int | None = None,

    metadata_props: dict[str, str] | None = None,

) -> Sequence[torch.Tensor]:

    

    torch._check(

        len(shapes) == len(dtypes),

        lambda: f"Number of shapes ({len(shapes)}) must match number of dtypes ({len(dtypes)})",

    )

    onnx_dtypes = []

    for dtype in dtypes:

        if not isinstance(dtype, int):

            torch._check(

                dtype in _TORCH_DTYPE_TO_ONNX_DTYPE,

                lambda: f"Unsupported dtype: {dtype}",

            )

            onnx_dtypes.append(_TORCH_DTYPE_TO_ONNX_DTYPE[dtype])

        else:

            onnx_dtypes.append(dtype)

    domain, op_type = _parse_domain_op_type(domain_op)

    if attrs is None:

        attrs = {}

    encoded_attrs = _symbolic_impl.EncodedAttrs.from_dict(attrs)

                                                               

    return _symbolic_impl._symbolic_multi_out(

        inputs,

        op_type,

        onnx_dtypes,

        shapes=shapes,

        attr_keys=encoded_attrs.attr_keys,

        attr_types=encoded_attrs.attr_types,

        attr_pos=encoded_attrs.attr_pos,

        attr_ints=encoded_attrs.attr_ints,

        attr_floats=encoded_attrs.attr_floats,

        attr_strs=encoded_attrs.attr_strs,

        metadata_props_keys=metadata_props.keys() if metadata_props else [],

        metadata_props_values=metadata_props.values() if metadata_props else [],

        domain=domain,

        version=version,

    )





def rotary_embedding(

    X: torch.Tensor,

    cos_cache: torch.Tensor,

    sin_cache: torch.Tensor,

    position_ids: torch.Tensor | None = None,

    *,

    interleaved: bool = False,

    num_heads: int = 0,

    rotary_embedding_dim: int = 0,

) -> torch.Tensor:

    

    return _impl.rotary_embedding_23(

        X,

        cos_cache,

        sin_cache,

        position_ids=position_ids,

        interleaved=interleaved,

        num_heads=num_heads,

        rotary_embedding_dim=rotary_embedding_dim,

    )





def attention(

    Q: torch.Tensor,

    K: torch.Tensor,

    V: torch.Tensor,

    attn_mask: torch.Tensor | None = None,

    past_key: torch.Tensor | None = None,

    past_value: torch.Tensor | None = None,

    *,

    is_causal: bool = False,

    kv_num_heads: int = 0,

    q_num_heads: int = 0,

    qk_matmul_output_mode: int = 0,

    scale: float | None = None,

    softcap: float = 0.0,

    softmax_precision: int | None = None,

) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    

    return _impl.attention_23(

        Q,

        K,

        V,

        attn_mask=attn_mask,

        past_key=past_key,

        past_value=past_value,

        is_causal=is_causal,

        kv_num_heads=kv_num_heads,

        q_num_heads=q_num_heads,

        qk_matmul_output_mode=qk_matmul_output_mode,

        scale=scale,

        softcap=softcap,

        softmax_precision=softmax_precision,

    )

