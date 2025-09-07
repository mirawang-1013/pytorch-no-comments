import torch

from torch import Tensor

from torch.ao.quantization.experimental.quantizer import dequantize_APoT, quantize_APoT





class fake_quantize_function(torch.autograd.Function):

    @staticmethod

    def forward(                          

        ctx: torch.autograd.function.FunctionCtx,

        x: Tensor,

        alpha: Tensor,

        gamma: Tensor,

        quantization_levels: Tensor,

        level_indices: Tensor,

    ) -> Tensor:

        quantized_result = quantize_APoT(

            x, alpha, gamma, quantization_levels, level_indices

        )



                               

        mask = x.detach().apply_(lambda x: (x <= alpha and x >= -alpha))



        result = dequantize_APoT(quantized_result)



        ctx.save_for_backward(mask)



        return result



    @staticmethod

    def backward(                          

        ctx: torch.autograd.function.FunctionCtx,

        grad_output: Tensor,

    ) -> Tensor:

        mask = ctx.saved_tensors                              

        return grad_output * mask

