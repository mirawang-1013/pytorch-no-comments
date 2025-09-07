                          

r"""Dynamically quantized convolution modules."""



import warnings

from typing import ClassVar, Literal, Optional



import torch

import torch.ao.nn.quantized as nnq

import torch.nn as nn

import torch.nn.functional as F

from torch import Tensor

from torch._ops import ops

from torch.ao.nn.quantized.modules.conv import _reverse_repeat_padding

from torch.nn.common_types import _size_1_t

from torch.nn.modules.utils import _pair, _single, _triple





__all__ = [

    "Conv1d",

    "Conv2d",

    "Conv3d",

    "ConvTranspose1d",

    "ConvTranspose2d",

    "ConvTranspose3d",

]





class Conv1d(nnq.Conv1d):

    



    _FLOAT_MODULE: ClassVar[type[nn.Conv1d]] = nn.Conv1d

    _NNIQAT_CONV_BN_MODULE: ClassVar[Optional[type[nn.Module]]] = None

    _NNI_CONV_RELU_MODULE: ClassVar[Optional[type[nn.Module]]] = None



    def __init__(

        self,

        in_channels: int,

        out_channels: int,

        kernel_size: _size_1_t,

        stride: _size_1_t = 1,

        padding: _size_1_t = 0,

        dilation: _size_1_t = 1,

        groups: int = 1,

        bias: bool = True,

        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",

        device=None,

        dtype=None,

        reduce_range=True,

    ):

        warnings.warn(

            f"The current implementation of the {self._get_name()} module has poor numerical accuracy and its use is not recommended"              

        )

        factory_kwargs = {"device": device, "dtype": dtype}

        kernel_size = _single(kernel_size)

        stride = _single(stride)

        padding = padding if isinstance(padding, str) else _single(padding)

        dilation = _single(dilation)



        super().__init__(

            in_channels,

            out_channels,

            kernel_size,

            stride,

            padding,

            dilation,

            groups,

            bias,

            padding_mode,

            **factory_kwargs,

        )



    def _get_name(self):

        return "DynamicQuantizedConv1d"



    def forward(self, input: Tensor, reduce_range: bool = True) -> Tensor:

                                                                       

                                                         

        if len(input.shape) != 3:

            raise ValueError("Input shape must be `(N, C, L)`!")

        if self.padding_mode != "zeros":

                                                                     

            _reversed_padding_repeated_twice = _reverse_repeat_padding(self.padding[:1])

            input = F.pad(

                input, _reversed_padding_repeated_twice, mode=self.padding_mode

            )

        return ops.quantized.conv1d_dynamic(input, self._packed_params, reduce_range)





class Conv2d(nnq.Conv2d):

    



    _FLOAT_MODULE: ClassVar[type[nn.Conv2d]] = nn.Conv2d

    _NNIQAT_CONV_BN_MODULE: ClassVar[Optional[type[nn.Module]]] = None

    _NNI_CONV_RELU_MODULE: ClassVar[Optional[type[nn.Module]]] = None



    def __init__(

        self,

        in_channels,

        out_channels,

        kernel_size,

        stride=1,

        padding=0,

        dilation=1,

        groups=1,

        bias=True,

        padding_mode="zeros",

        device=None,

        dtype=None,

    ):

        warnings.warn(

            f"The current implementation of the {self._get_name()} module "

            "has poor numerical accuracy and its use is not recommended"

        )

        factory_kwargs = {"device": device, "dtype": dtype}

        kernel_size = _pair(kernel_size)

        stride = _pair(stride)

        padding = _pair(padding)

        dilation = _pair(dilation)



        super().__init__(

            in_channels,

            out_channels,

            kernel_size,

            stride,

            padding,

            dilation,

            groups,

            bias,

            padding_mode,

            **factory_kwargs,

        )



    def _get_name(self):

        return "DynamicQuantizedConv2d"



    def forward(self, input: Tensor, reduce_range: bool = True) -> Tensor:

                                                                       

                                                         

        if len(input.shape) != 4:

            raise ValueError("Input shape must be `(N, C, H, W)`!")

        if self.padding_mode != "zeros":

            _reversed_padding_repeated_twice = _reverse_repeat_padding(self.padding)

            input = F.pad(

                input, _reversed_padding_repeated_twice, mode=self.padding_mode

            )

        return ops.quantized.conv2d_dynamic(input, self._packed_params, reduce_range)





class Conv3d(nnq.Conv3d):

    



    _FLOAT_MODULE: ClassVar[type[nn.Conv3d]] = nn.Conv3d

    _NNIQAT_CONV_BN_MODULE: ClassVar[Optional[type[nn.Module]]] = None

    _NNI_CONV_RELU_MODULE: ClassVar[Optional[type[nn.Module]]] = None



    def __init__(

        self,

        in_channels,

        out_channels,

        kernel_size,

        stride=1,

        padding=0,

        dilation=1,

        groups=1,

        bias=True,

        padding_mode="zeros",

        device=None,

        dtype=None,

    ):

        warnings.warn(

            f"The current implementation of the {self._get_name()} module has poor numerical accuracy and its use is not recommended"              

        )

        assert padding_mode != "reflect", "Conv3d does not support reflection padding"

        factory_kwargs = {"device": device, "dtype": dtype}

        kernel_size = _triple(kernel_size)

        stride = _triple(stride)

        padding = _triple(padding)

        dilation = _triple(dilation)

        super()._init(

            in_channels,

            out_channels,

            kernel_size,

            stride,

            padding,

            dilation,

            False,

            _triple(0),

            groups,

            bias,

            padding_mode,

            **factory_kwargs,

        )



    def _get_name(self):

        return "DynamicQuantizedConv3d"



    def forward(self, input: Tensor, reduce_range: bool = True) -> Tensor:

                                                                       

                                                         

        if len(input.shape) != 5:

            raise ValueError("Input shape must be `(N, C, D, H, W)`!")

        if self.padding_mode != "zeros":

            _reversed_padding_repeated_twice = _reverse_repeat_padding(self.padding)

            input = F.pad(

                input, _reversed_padding_repeated_twice, mode=self.padding_mode

            )

        return ops.quantized.conv3d_dynamic(input, self._packed_params, reduce_range)





class ConvTranspose1d(nnq.ConvTranspose1d):

    



    _FLOAT_MODULE: ClassVar[type[nn.ConvTranspose1d]] = nn.ConvTranspose1d



    def __init__(

        self,

        in_channels,

        out_channels,

        kernel_size,

        stride=1,

        padding=0,

        output_padding=0,

        groups=1,

        bias=True,

        dilation=1,

        padding_mode="zeros",

        device=None,

        dtype=None,

    ):

        warnings.warn(

            f"The current implementation of the {self._get_name()} module has poor numerical accuracy and its use is not recommended"              

        )

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(

            in_channels,

            out_channels,

            kernel_size,

            stride,

            padding,

            output_padding,

            groups,

            bias,

            dilation,

            padding_mode,

            **factory_kwargs,

        )



    def _get_name(self):

        return "DynamicQuantizedConvTranspose1d"



    def forward(self, input: Tensor, reduce_range: bool = True) -> Tensor:

                                                                       

                                                         

        if len(input.shape) != 3:

            raise ValueError("Input shape must be `(N, C, L)`!")

        return torch.ops.quantized.conv_transpose1d_dynamic(

            input, self._packed_params, reduce_range

        )





class ConvTranspose2d(nnq.ConvTranspose2d):

    



    _FLOAT_MODULE: ClassVar[type[nn.ConvTranspose2d]] = nn.ConvTranspose2d



    def __init__(

        self,

        in_channels,

        out_channels,

        kernel_size,

        stride=1,

        padding=0,

        output_padding=0,

        groups=1,

        bias=True,

        dilation=1,

        padding_mode="zeros",

        device=None,

        dtype=None,

    ):

        warnings.warn(

            f"The current implementation of the {self._get_name()} module has poor numerical accuracy and its use is not recommended"              

        )

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(

            in_channels,

            out_channels,

            kernel_size,

            stride,

            padding,

            output_padding,

            groups,

            bias,

            dilation,

            padding_mode,

            **factory_kwargs,

        )



    def _get_name(self):

        return "DynamicQuantizedConvTranspose2d"



    def forward(self, input: Tensor, reduce_range: bool = True) -> Tensor:

                                                                       

                                                         

        if len(input.shape) != 4:

            raise ValueError("Input shape must be `(N, C, H, W)`!")

        return ops.quantized.conv_transpose2d_dynamic(

            input, self._packed_params, reduce_range

        )





class ConvTranspose3d(nnq.ConvTranspose3d):

    



    _FLOAT_MODULE: ClassVar[type[nn.ConvTranspose3d]] = nn.ConvTranspose3d



    def __init__(

        self,

        in_channels,

        out_channels,

        kernel_size,

        stride=1,

        padding=0,

        output_padding=0,

        groups=1,

        bias=True,

        dilation=1,

        padding_mode="zeros",

        device=None,

        dtype=None,

    ):

        warnings.warn(

            f"The current implementation of the {self._get_name()} module has poor numerical accuracy and its use is not recommended"              

        )

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(

            in_channels,

            out_channels,

            kernel_size,

            stride,

            padding,

            output_padding,

            groups,

            bias,

            dilation,

            padding_mode,

            **factory_kwargs,

        )



    def _get_name(self):

        return "DynamicQuantizedConvTranspose3d"



    def forward(self, input: Tensor, reduce_range: bool = True) -> Tensor:

                                                                       

                                                         

        if len(input.shape) != 5:

            raise ValueError("Input shape must be `(N, C, T, H, W)`!")

        return ops.quantized.conv_transpose3d_dynamic(

            input, self._packed_params, reduce_range

        )

