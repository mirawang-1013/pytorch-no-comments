                          

"""Defines bias subclasses that work with scaled_dot_product_attention"""



from enum import auto, IntEnum

from typing import Optional

from warnings import warn



import torch

import torch.nn.functional as F

from torch.backends.cuda import (

    can_use_efficient_attention,

    can_use_flash_attention,

    is_flash_attention_available,

    SDPAParams,

)

from torch.nn.attention import _raise_kernel_warnings

from torch.nn.attention._utils import (

    _calculate_scale,

    _input_requires_grad,

    _postprocess_flash_output,

    _validate_sdpa_input,

)





__all__ = ["causal_upper_left", "causal_lower_right", "CausalVariant", "CausalBias"]





torch._dynamo.allow_in_graph(is_flash_attention_available)

torch._dynamo.allow_in_graph(can_use_flash_attention)

torch._dynamo.allow_in_graph(can_use_efficient_attention)

torch._dynamo.allow_in_graph(SDPAParams)





class CausalVariant(IntEnum):

    



    UPPER_LEFT = auto()

    LOWER_RIGHT = auto()





class CausalBias(torch.Tensor):

    



    def __init__(self, variant: CausalVariant, seq_len_q: int, seq_len_kv: int):

        

        assert isinstance(variant, CausalVariant)

        self.variant = variant

        self.seq_len_q = seq_len_q

        self.seq_len_kv = seq_len_kv

        if seq_len_q > seq_len_kv and variant == CausalVariant.LOWER_RIGHT:

            warn(

                "Lower right causal bias will produce NaNs in the output when seq_len_q > seq_len_kv!"

            )



    def _upper_left(self, device: torch.device) -> torch.Tensor:

        

        return torch.tril(

            torch.ones(self.seq_len_q, self.seq_len_kv, device=device, dtype=torch.bool)

        )



    def _lower_right(self, device: torch.device) -> torch.Tensor:

        

        diagonal_offset = self.seq_len_kv - self.seq_len_q

        return torch.tril(

            torch.ones(

                self.seq_len_q, self.seq_len_kv, device=device, dtype=torch.bool

            ),

            diagonal=diagonal_offset,

        )



    def _materialize(self, device: Optional[torch.device] = None) -> torch.Tensor:

        

        if device is None:

            device = torch.device("cpu")

        if self.variant == CausalVariant.UPPER_LEFT:

            return self._upper_left(device)

        elif self.variant == CausalVariant.LOWER_RIGHT:

            return self._lower_right(device)



    @staticmethod

    def _dispatch(

        query: torch.Tensor,

        key: torch.Tensor,

        value: torch.Tensor,

        attn_mask: "CausalBias",

        dropout_p: float = 0.0,

        is_causal: bool = False,

        scale: Optional[float] = None,

        enable_gqa: bool = False,

    ) -> torch.Tensor:

        

        if is_causal:

            raise ValueError("CausalBias should not be used with causal=True")



        if (

            attn_mask.seq_len_q == attn_mask.seq_len_kv

            or attn_mask.variant == CausalVariant.UPPER_LEFT

        ):

            return F.scaled_dot_product_attention(

                query,

                key,

                value,

                attn_mask=None,

                dropout_p=dropout_p,

                is_causal=True,

                scale=scale,

                enable_gqa=enable_gqa,

            )

        elif attn_mask.variant == CausalVariant.LOWER_RIGHT:

            _validate_sdpa_input(query, key, value, None, dropout_p, is_causal, scale)

            sdpa_params = SDPAParams(

                query, key, value, None, dropout_p, is_causal, enable_gqa

            )

            if can_use_flash_attention(sdpa_params):

                needs_padding = query.size(-1) % 8 != 0

                og_head_size = query.size(-1)

                og_scale = _calculate_scale(og_head_size, scale)

                if needs_padding:

                    query = torch.nn.functional.pad(query, (0, 8 - query.size(-1) % 8))

                    key = torch.nn.functional.pad(key, (0, 8 - key.size(-1) % 8))

                    value = torch.nn.functional.pad(value, (0, 8 - value.size(-1) % 8))

                out = torch.ops.aten._scaled_dot_product_flash_attention(

                    query,

                    key,

                    value,

                    dropout_p,

                    is_causal=True,                                                                                     

                    return_debug_mask=False,

                    scale=og_scale,

                )[0]

                return _postprocess_flash_output(out, og_head_size)

            if can_use_efficient_attention(sdpa_params):

                compute_log_sumexp = False

                if _input_requires_grad(query, key, value):

                    compute_log_sumexp = True

                return torch.ops.aten._efficient_attention_forward(

                    query.transpose(1, 2),

                    key.transpose(1, 2),

                    value.transpose(1, 2),

                    bias=None,

                    cu_seqlens_q=None,

                    cu_seqlens_k=None,

                    max_seqlen_q=None,

                    max_seqlen_k=None,

                    dropout_p=dropout_p,

                    custom_mask_type=int(attn_mask.variant),

                    compute_log_sumexp=compute_log_sumexp,

                    scale=scale,

                    seqlen_k=None,

                )[0].transpose(1, 2)

            else:

                _raise_kernel_warnings(sdpa_params)

                                                                                                          

                return F.scaled_dot_product_attention(

                    query,

                    key,

                    value,

                    attn_mask=attn_mask._materialize(query.device),

                    dropout_p=dropout_p,

                    is_causal=False,

                    scale=scale,

                    enable_gqa=enable_gqa,

                )

        else:

            raise ValueError(

                f"CausalBias.variant must be a CausalVariant type, but found: {attn_mask.variant}"

            )



    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        

        if kwargs is None:

            kwargs = {}

        if func is torch.nn.functional.scaled_dot_product_attention:

            return cls._dispatch(*args, **kwargs)

        return super().__torch_function__(func, types, args, kwargs)



    def __repr__(self):                         

        return self._materialize().__repr__()





def causal_upper_left(*size) -> CausalBias:

    

    assert len(size) == 2, "causal_upper_left only supports 2D tensors"

    seq_len_q, seq_len_kv = size

    return CausalBias(CausalVariant.UPPER_LEFT, seq_len_q, seq_len_kv)





def causal_lower_right(*size) -> CausalBias:

    

    assert len(size) == 2, "causal_lower_right only supports 2D tensors"

    seq_len_q, seq_len_kv = size

    return CausalBias(CausalVariant.LOWER_RIGHT, seq_len_q, seq_len_kv)

