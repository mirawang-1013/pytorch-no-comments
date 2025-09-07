                          

r"""Functional interface (quantized)."""



import warnings

from typing import Optional



import torch

from torch import Tensor

from torch.jit.annotations import BroadcastingList2

from torch.nn.modules.utils import _pair, _triple



from .modules.utils import _pair_from_first





                                                                               

                                               



__all__ = [

    "avg_pool2d",

    "avg_pool3d",

    "adaptive_avg_pool2d",

    "adaptive_avg_pool3d",

    "conv1d",

    "conv2d",

    "conv3d",

    "interpolate",

    "linear",

    "max_pool1d",

    "max_pool2d",

    "celu",

    "leaky_relu",

    "hardtanh",

    "hardswish",

    "threshold",

    "elu",

    "hardsigmoid",

    "clamp",

    "upsample",

    "upsample_bilinear",

    "upsample_nearest",

]





def avg_pool2d(

    input,

    kernel_size,

    stride=None,

    padding=0,

    ceil_mode=False,

    count_include_pad=True,

    divisor_override=None,

):

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.avg_pool2d' must be quantized!")

    return torch.nn.functional.avg_pool2d(

        input,

        kernel_size,

        stride,

        padding,

        ceil_mode,

        count_include_pad,

        divisor_override,

    )





def avg_pool3d(

    input,

    kernel_size,

    stride=None,

    padding=0,

    ceil_mode=False,

    count_include_pad=True,

    divisor_override=None,

):

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.avg_pool3d' must be quantized!")

    return torch.nn.functional.avg_pool3d(

        input,

        kernel_size,

        stride,

        padding,

        ceil_mode,

        count_include_pad,

        divisor_override,

    )





def adaptive_avg_pool2d(input: Tensor, output_size: BroadcastingList2[int]) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError(

            "Input to 'quantized.functional.adaptive_avg_pool2d' must be quantized!"

        )

    return torch.nn.functional.adaptive_avg_pool2d(input, output_size)





def adaptive_avg_pool3d(input: Tensor, output_size: BroadcastingList2[int]) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError(

            "Input to 'quantized.functional.adaptive_avg_pool3d' must be quantized!"

        )

    return torch.nn.functional.adaptive_avg_pool3d(input, output_size)





def conv1d(

    input,

    weight,

    bias,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

    padding_mode="zeros",

    scale=1.0,

    zero_point=0,

    dtype=torch.quint8,

):

                  

    if padding_mode != "zeros":

        raise NotImplementedError("Only zero-padding is supported!")

    if input.dtype != torch.quint8:

        raise NotImplementedError(

            "Only torch.quint8 is supported for activation tensor!"

        )

    if weight.dtype != torch.qint8:

        raise NotImplementedError("Only torch.qint8 is supported for weight tensor!")

    if input.ndim != 3:

        raise ValueError("Input shape must be `(N, C, L)`!")

    stride = _pair_from_first(stride)

    padding = _pair_from_first(padding)

    dilation = _pair_from_first(dilation)



    packed_params = torch.ops.quantized.conv1d_prepack(

        weight, bias, stride, padding, dilation, groups

    )

    return torch.ops.quantized.conv1d(input, packed_params, scale, zero_point)





def conv2d(

    input,

    weight,

    bias,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

    padding_mode="zeros",

    scale=1.0,

    zero_point=0,

    dtype=torch.quint8,

):

                  

    if padding_mode != "zeros":

        raise NotImplementedError("Only zero-padding is supported!")

    if input.dtype != torch.quint8:

        raise NotImplementedError(

            "Only torch.quint8 is supported for activation tensor!"

        )

    if weight.dtype != torch.qint8:

        raise NotImplementedError("Only torch.qint8 is supported for weight tensor!")

    if input.ndim != 4:

        raise ValueError("Input shape must be `(N, C, H, W)`!")

    stride = _pair(stride)

    padding = _pair(padding)

    dilation = _pair(dilation)



    packed_params = torch.ops.quantized.conv2d_prepack(

        weight, bias, stride, padding, dilation, groups

    )

    return torch.ops.quantized.conv2d(input, packed_params, scale, zero_point)





def conv3d(

    input,

    weight,

    bias,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

    padding_mode="zeros",

    scale=1.0,

    zero_point=0,

    dtype=torch.quint8,

):

                  

    if padding_mode != "zeros":

        raise NotImplementedError("Only zero-padding is supported!")

    if input.dtype != torch.quint8:

        raise NotImplementedError(

            "Only torch.quint8 is supported for activation tensor!"

        )

    if weight.dtype != torch.qint8:

        raise NotImplementedError("Only torch.qint8 is supported for weight tensor!")

    if input.ndim != 5:

        raise ValueError("Input shape must be `(N, C, D, H, W)`!")

    stride = _triple(stride)

    padding = _triple(padding)

    dilation = _triple(dilation)



    packed_params = torch.ops.quantized.conv3d_prepack(

        weight, bias, stride, padding, dilation, groups

    )

    return torch.ops.quantized.conv3d(input, packed_params, scale, zero_point)





def interpolate(

    input, size=None, scale_factor=None, mode="nearest", align_corners=None

):

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.interpolate' must be quantized!")

    return torch.nn.functional.interpolate(

        input, size, scale_factor, mode, align_corners

    )





def linear(

    input: Tensor,

    weight: Tensor,

    bias: Optional[Tensor] = None,

    scale: Optional[float] = None,

    zero_point: Optional[int] = None,

) -> Tensor:

    

    if scale is None:

        scale = input.q_scale()

    if zero_point is None:

        zero_point = input.q_zero_point()

    _packed_params = torch.ops.quantized.linear_prepack(weight, bias)

    return torch.ops.quantized.linear(input, _packed_params, scale, zero_point)





def max_pool1d(

    input,

    kernel_size,

    stride=None,

    padding=0,

    dilation=1,

    ceil_mode=False,

    return_indices=False,

):

    

    if return_indices:

        raise NotImplementedError("return_indices is not yet implemented!")

    if stride is None:

        stride = torch.jit.annotate(list[int], [])

    return torch.nn.functional.max_pool1d(

        input,

        kernel_size,

        stride,

        padding,

        dilation,

        ceil_mode=ceil_mode,

        return_indices=return_indices,

    )





def max_pool2d(

    input,

    kernel_size,

    stride=None,

    padding=0,

    dilation=1,

    ceil_mode=False,

    return_indices=False,

):

    

    if return_indices:

        raise NotImplementedError("return_indices is not yet implemented!")

    if stride is None:

        stride = torch.jit.annotate(list[int], [])

    return torch.nn.functional.max_pool2d(

        input,

        kernel_size,

        stride,

        padding,

        dilation,

        ceil_mode=ceil_mode,

        return_indices=return_indices,

    )





def celu(input: Tensor, scale: float, zero_point: int, alpha: float = 1.0) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.celu' must be quantized!")

    return torch.ops.quantized.celu(input, scale, zero_point, alpha)





def leaky_relu(

    input: Tensor,

    negative_slope: float = 0.01,

    inplace: bool = False,

    scale: Optional[float] = None,

    zero_point: Optional[int] = None,

):

    

    if scale is not None and zero_point is not None:

        assert not inplace, "Cannot rescale with `inplace`"

        output = torch._empty_affine_quantized(

            input.shape, scale=scale, zero_point=int(zero_point), dtype=input.dtype

        )

        torch._C._nn.leaky_relu(input, negative_slope, out=output)

        return output

    if inplace:

        result = torch._C._nn.leaky_relu_(input, negative_slope)

    else:

        result = torch._C._nn.leaky_relu(input, negative_slope)

    return result





def hardtanh(

    input: Tensor, min_val: float = -1.0, max_val: float = 1.0, inplace: bool = False

) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.hardtanh' must be quantized!")

    if inplace:

        return torch._C._nn.hardtanh_(input, min_val, max_val)

    return torch._C._nn.hardtanh(input, min_val, max_val)





def hardswish(input: Tensor, scale: float, zero_point: int) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.hardswish' must be quantized!")

    return torch._ops.ops.quantized.hardswish(input, scale, zero_point)





def threshold(input: Tensor, threshold: float, value: float) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.threshold' must be quantized!")

    if threshold is None:

        raise ValueError("Input to 'threshold' must be specified!")

    if value is None:

        raise ValueError("Input to 'value' must be specified!")

    return torch._ops.ops.quantized.threshold(input, threshold, value)





def elu(input: Tensor, scale: float, zero_point: int, alpha: float = 1.0) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.elu' must be quantized!")

    return torch.ops.quantized.elu(input, scale, zero_point, alpha)





def hardsigmoid(input: Tensor, inplace: bool = False) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.hardsigmoid' must be quantized!")

    if inplace:

        return torch._C._nn.hardsigmoid_(input)                              

    return torch._C._nn.hardsigmoid(input)





def clamp(input: Tensor, min_: float, max_: float) -> Tensor:

    

    if not input.is_quantized:

        raise ValueError("Input to 'quantized.clamp' must be quantized!")

    return torch.clamp(input, min_, max_)





def upsample(input, size=None, scale_factor=None, mode="nearest", align_corners=None):

    

    warnings.warn(

        "nn.quantized.functional.upsample is deprecated. Use nn.quantized.functional.interpolate instead."

    )

    return interpolate(input, size, scale_factor, mode, align_corners)





def upsample_bilinear(input, size=None, scale_factor=None):

    

                                              

    warnings.warn(

        "nn.quantized.functional.upsample_bilinear is deprecated. Use nn.quantized.functional.interpolate instead."

    )

    return interpolate(input, size, scale_factor, mode="bilinear", align_corners=True)





def upsample_nearest(input, size=None, scale_factor=None):

    

                                              

    warnings.warn(

        "nn.quantized.functional.upsample_nearest is deprecated. Use nn.quantized.functional.interpolate instead."

    )

    return interpolate(input, size, scale_factor, mode="nearest")

