from typing import Any, Optional



import torch

import torch.nn as nn

import torch.nn.functional as F



from .utils import ReferenceQuantizedModule





__all__ = ["Linear"]





class Linear(nn.Linear, ReferenceQuantizedModule):

    



    _IS_REFERENCE = True



    def __init__(

        self,

        in_features: int,

        out_features: int,

        bias_: bool = True,

        device: Optional[torch.device] = None,

        dtype: Optional[torch.dtype] = None,

        weight_qparams: Optional[dict[str, Any]] = None,

    ) -> None:

        super().__init__(in_features, out_features, bias_, device, dtype)

        self._init_weight_qparams(weight_qparams, device)



    def _get_name(self) -> str:

        return "QuantizedLinear(Reference)"



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        

        weight_quant_dequant = self.get_weight()

        result = F.linear(x, weight_quant_dequant, self.bias)

        return result



    @classmethod

    def from_float(

        cls, float_linear: nn.Linear, weight_qparams: dict[str, Any]

    ) -> "Linear":

        qref_linear = Linear(

            float_linear.in_features,

            float_linear.out_features,

            float_linear.bias is not None,

            device=float_linear.weight.device,

            dtype=float_linear.weight.dtype,

            weight_qparams=weight_qparams,

        )

        qref_linear.weight = torch.nn.Parameter(float_linear.weight.detach())

        if float_linear.bias is not None:

            qref_linear.bias = torch.nn.Parameter(float_linear.bias.detach())

        return qref_linear

