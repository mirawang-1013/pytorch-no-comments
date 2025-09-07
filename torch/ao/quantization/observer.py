                                

                          

                                                              

                                                              

           

"""
This module implements observers which are used to collect statistics about
the values observed during calibration (PTQ) or training (QAT).
"""



import operator

import re

import warnings

from abc import ABCMeta, abstractmethod

from collections import OrderedDict

from functools import partial

from typing import Any, Optional



import torch

import torch.nn as nn

from torch.ao.quantization.utils import (

    calculate_qmin_qmax,

    check_min_max_valid,

    is_per_channel,

    is_per_tensor,

    validate_qmin_qmax,

)

from torch.fx import Node





__all__ = [

    "default_affine_fixed_qparams_observer",

    "default_debug_observer",

    "default_dynamic_quant_observer",

    "default_fixed_qparams_range_0to1_observer",

    "default_fixed_qparams_range_neg1to1_observer",

    "default_float_qparams_observer",

    "default_float_qparams_observer_4bit",

    "default_histogram_observer",

    "default_observer",

    "default_per_channel_weight_observer",

    "default_placeholder_observer",

    "default_reuse_input_observer",

    "default_symmetric_fixed_qparams_observer",

    "default_weight_observer",

    "get_observer_state_dict",

    "load_observer_state_dict",

    "per_channel_weight_observer_range_neg_127_to_127",

    "weight_observer_range_neg_127_to_127",

    "FixedQParamsObserver",

    "HistogramObserver",

    "MinMaxObserver",

    "MovingAverageMinMaxObserver",

    "MovingAveragePerChannelMinMaxObserver",

    "NoopObserver",

    "ObserverBase",

    "PerChannelMinMaxObserver",

    "PlaceholderObserver",

    "RecordingObserver",

    "ReuseInputObserver",

    "UniformQuantizationObserverBase",

    "AffineQuantizedObserverBase",

    "Granularity",

    "MappingType",

    "PerAxis",

    "PerBlock",

    "PerGroup",

    "PerRow",

    "PerTensor",

    "PerToken",

    "TorchAODType",

    "ZeroPointDomain",

    "get_block_size",

]





class _PartialWrapper:

    def __init__(self, p):

        self.p = p

        self.callable_args = {}



    def __call__(self, *args, **keywords):

                                                                                     

                                                                   

        for arg_name in self.callable_args:

            if arg_name not in keywords:

                keywords = {**keywords, arg_name: self.callable_args[arg_name]()}

        return self.p(*args, **keywords)



    def __repr__(self):

        return self.p.__repr__() + self.callable_args.__repr__()



    def with_args(self, **kwargs):

        return _with_args(self, **kwargs)



    def with_callable_args(self, **kwargs):

        result = _PartialWrapper(p=self.p)

        result.callable_args = {**self.callable_args, **kwargs}

        return result





def _with_args(cls_or_self, **kwargs):

    

    r = _PartialWrapper(partial(cls_or_self, **kwargs))

    return r





def _with_callable_args(cls_or_self, **kwargs):

    

    r = _PartialWrapper(partial(cls_or_self))

    return r.with_callable_args(**kwargs)





ABC: Any = ABCMeta("ABC", (object,), {})                                     





class ObserverBase(ABC, nn.Module):

    



    def __init__(self, dtype, is_dynamic: bool = False):

        super().__init__()

        self.dtype = dtype

        self.is_dynamic = is_dynamic



    @abstractmethod

    def forward(self, x):

        pass



    @abstractmethod

    def calculate_qparams(self, **kwargs):

        pass



    with_args = classmethod(_with_args)

    with_callable_args = classmethod(_with_callable_args)





class UniformQuantizationObserverBase(ObserverBase):

    



                                                       

     

                    

            

     

                                                                       

            

                         

     

               

                                                                      

                                                                          

                                                                              

                                                

    _version = 3



    eps: torch.Tensor



    def __init__(

        self,

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        reduce_range=False,

        quant_min=None,

        quant_max=None,

        factory_kwargs=None,

        eps=torch.finfo(torch.float32).eps,

        is_dynamic=False,

        **kwargs,

    ) -> None:

        factory_kwargs = torch.nn.factory_kwargs(factory_kwargs)

        super().__init__(dtype=dtype, is_dynamic=is_dynamic, **kwargs)

        self.qscheme = qscheme

        if reduce_range:

            warnings.warn(

                "Please use quant_min and quant_max to specify the range for observers. \
                    reduce_range will be deprecated in a future release of PyTorch."

            )

        self.reduce_range = reduce_range

        self.register_buffer("eps", torch.tensor([eps], **factory_kwargs))

        assert self.qscheme in (

            torch.per_tensor_affine,

            torch.per_tensor_symmetric,

            torch.per_channel_affine,

            torch.per_channel_symmetric,

            torch.per_channel_affine_float_qparams,

        ), (

            "Default Observer only works for per_tensor_affine, \
                per_tensor_symmetric, per_channel_affine, \
                per_channel_symmetric and per_channel_float_qparams quantization scheme"

        )



        _ALLOWED_DTYPES = (

            torch.qint8,

            torch.quint8,

            torch.quint4x2,

            torch.qint32,

            torch.int8,

            torch.uint8,

            torch.int16,

            torch.int32,

            torch.float8_e5m2,

            torch.float8_e4m3fn,

            torch.uint16,

        )



        assert self.dtype in _ALLOWED_DTYPES, (

            f"Default Observer only works for {_ALLOWED_DTYPES} data type"

        )

        self.has_customized_qrange = (quant_min is not None) and (quant_max is not None)

        if self.has_customized_qrange:

            validate_qmin_qmax(quant_min, quant_max)

        self.quant_min, self.quant_max = calculate_qmin_qmax(

            quant_min,

            quant_max,

            self.has_customized_qrange,

            self.dtype,

            self.reduce_range,

        )



    def _load_from_state_dict(

        self,

        state_dict,

        prefix,

        local_metadata,

        strict,

        missing_keys,

        unexpected_keys,

        error_msgs,

    ):

        version = local_metadata.get("version", None)



        if version is None or version == 1:

                                                    

            eps = torch.tensor([torch.finfo(torch.float32).eps])

            state_dict[prefix + "eps"] = eps



        super()._load_from_state_dict(

            state_dict,

            prefix,

            local_metadata,

            strict,

            missing_keys,

            unexpected_keys,

            error_msgs,

        )



    @torch.jit.export

    def _validate_qmin_qmax(self, quant_min: int, quant_max: int) -> None:

        

                                                                                                               

                                                                                                                 

        assert quant_min <= 0 <= quant_max, (

            "Used-specified quantization range must include 0."

        )

        assert quant_min < quant_max, (

            "qmin must be strictly less than qmax for user-specified quantization range."

        )



    @torch.jit.export

    def _calculate_qparams(

        self, min_val: torch.Tensor, max_val: torch.Tensor

    ) -> tuple[torch.Tensor, torch.Tensor]:

        

                                                                                                                           

                                                                                                                                

                                                                                                             

                                                                                                                          

                                    

        if not check_min_max_valid(min_val, max_val):

            return torch.tensor([1.0], device=min_val.device.type), torch.tensor(

                [0], device=min_val.device.type

            )



        quant_min, quant_max = self.quant_min, self.quant_max

        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))

        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))



        device = min_val_neg.device

        scale = torch.ones(min_val_neg.size(), dtype=torch.float32, device=device)

        zero_point = torch.zeros(min_val_neg.size(), dtype=torch.int64, device=device)



        if (

            self.qscheme == torch.per_tensor_symmetric

            or self.qscheme == torch.per_channel_symmetric

        ):

            max_val_pos = torch.max(-min_val_neg, max_val_pos)

            scale = max_val_pos / (float(quant_max - quant_min) / 2)

            scale = torch.max(scale, self.eps)

            if self.dtype in [torch.quint8, torch.uint8]:

                if self.has_customized_qrange:

                                                                                                               

                    zero_point = zero_point.new_full(

                        zero_point.size(), (quant_min + quant_max) // 2

                    )

                else:

                    zero_point = zero_point.new_full(zero_point.size(), 128)

            elif self.dtype in [torch.uint16]:

                zero_point = zero_point.new_full(zero_point.size(), 2**15)

        elif self.qscheme == torch.per_channel_affine_float_qparams:

            scale = (max_val - min_val) / float(quant_max - quant_min)

            scale = torch.where(scale > self.eps, scale, torch.ones_like(scale))

                                          

                                                      

                                                                

                                                

            zero_point = -1 * min_val / scale

        else:

            scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)

            scale = torch.max(scale, self.eps)

            zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int)

            zero_point = torch.clamp(zero_point, quant_min, quant_max)



                                                                             

                                                         

        if len(scale.shape) == 0:

                                                                   

            scale = torch.tensor([float(scale)], dtype=scale.dtype, device=device)

        if len(zero_point.shape) == 0:

                                                                        

            zero_point = torch.tensor(

                [int(zero_point)], dtype=zero_point.dtype, device=device

            )

            if self.qscheme == torch.per_channel_affine_float_qparams:

                zero_point = torch.tensor(

                    [float(zero_point)], dtype=zero_point.dtype, device=device

                )



        return scale, zero_point



    @torch.jit.export

    def reset_min_max_vals(self):

        raise NotImplementedError("Cannot reset min/max values in the given observer.")





                                                                                 

                              

                                

_ObserverBase = UniformQuantizationObserverBase





class MinMaxObserver(UniformQuantizationObserverBase):

    



    min_val: torch.Tensor

    max_val: torch.Tensor



    def __init__(

        self,

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        reduce_range=False,

        quant_min=None,

        quant_max=None,

        factory_kwargs=None,

        eps=torch.finfo(torch.float32).eps,

        is_dynamic=False,

        **kwargs,

    ) -> None:

        if not is_per_tensor(qscheme):

            raise NotImplementedError(

                "MinMaxObserver's qscheme only support torch.per_tensor_symmetric \
                    and torch.per_tensor_affine."

            )

                                                                                  

                                                                                     

                                                                                  



                                                                          

                                                                                

                                                                             

                                                                           

                                                                              

                                       

        super().__init__(

            dtype=dtype,

            qscheme=qscheme,

            reduce_range=reduce_range,

            quant_min=quant_min,

            quant_max=quant_max,

            factory_kwargs=factory_kwargs,

            eps=eps,

            is_dynamic=is_dynamic,

            **kwargs,

        )

        factory_kwargs = torch.nn.factory_kwargs(factory_kwargs)

        self.register_buffer("min_val", torch.tensor(float("inf"), **factory_kwargs))

        self.register_buffer("max_val", torch.tensor(float("-inf"), **factory_kwargs))

        if (

            self.qscheme == torch.per_tensor_symmetric

            and self.reduce_range

            and self.dtype == torch.quint8

        ):

            raise NotImplementedError(

                "Cannot reduce range for symmetric \
                                       quantization for quint8"

            )



    def forward(self, x_orig):

        

        if x_orig.numel() == 0:

            return x_orig

        x = x_orig.detach()                               

        x = x.to(self.min_val.dtype)

        min_val_cur, max_val_cur = torch.aminmax(x)

        min_val = torch.min(min_val_cur, self.min_val)

        max_val = torch.max(max_val_cur, self.max_val)

        self.min_val.copy_(min_val)

        self.max_val.copy_(max_val)

        return x_orig



    @torch.jit.export

    def calculate_qparams(self):                          

        

        return self._calculate_qparams(self.min_val, self.max_val)



    @torch.jit.export

    def extra_repr(self):

        return f"min_val={self.min_val}, max_val={self.max_val}"



    @torch.jit.export

    def reset_min_max_vals(self):

        

        self.min_val.copy_(torch.tensor(float("inf")))

        self.max_val.copy_(torch.tensor(float("-inf")))





class MovingAverageMinMaxObserver(MinMaxObserver):

    



    def __init__(

        self,

        averaging_constant=0.01,

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        reduce_range=False,

        quant_min=None,

        quant_max=None,

        eps=torch.finfo(torch.float32).eps,

        is_dynamic=False,

        **kwargs,

    ) -> None:

        if not is_per_tensor(qscheme):

            raise NotImplementedError(

                f"MovingAverageMinMaxObserver's qscheme only support \
                torch.per_tensor_symmetric and torch.per_tensor_affine. \
                but got: {qscheme}"

            )

        self.averaging_constant = averaging_constant

        if is_dynamic and self.averaging_constant != 1:

            raise NotImplementedError(

                "MovingAverageMinMaxObserver doesn't support dynamic quantization for "

                f"averaging constant of {self.averaging_constant}"

            )

        super().__init__(

            dtype=dtype,

            qscheme=qscheme,

            reduce_range=reduce_range,

            quant_min=quant_min,

            quant_max=quant_max,

            eps=eps,

            is_dynamic=is_dynamic,

            **kwargs,

        )



    def forward(self, x_orig):

        if x_orig.numel() == 0:

            return x_orig

        x = x_orig.detach()                               

        x = x.to(self.min_val.dtype)

        min_val = self.min_val

        max_val = self.max_val

        if min_val == float("inf") and max_val == float("-inf"):

            min_val, max_val = torch.aminmax(x)

        else:

            min_val_cur, max_val_cur = torch.aminmax(x)

            min_val = min_val + self.averaging_constant * (min_val_cur - min_val)

            max_val = max_val + self.averaging_constant * (max_val_cur - max_val)

        self.min_val.copy_(min_val)

        self.max_val.copy_(max_val)

        return x_orig





class PerChannelMinMaxObserver(UniformQuantizationObserverBase):

    



    min_val: torch.Tensor

    max_val: torch.Tensor



    def __init__(

        self,

        ch_axis=0,

        dtype=torch.quint8,

        qscheme=torch.per_channel_affine,

        reduce_range=False,

        quant_min=None,

        quant_max=None,

        factory_kwargs=None,

        eps=torch.finfo(torch.float32).eps,

        is_dynamic=False,

        **kwargs,

    ) -> None:

        if not is_per_channel(qscheme):

            raise NotImplementedError(

                "PerChannelMinMaxObserver's qscheme only support \
                    torch.per_channel_symmetric, torch.per_channel_affine and torch.per_channel_affine_float_qparams."

            )

        if is_dynamic:

            raise NotImplementedError(

                "PerChannelMinMaxObserver doesn't support dynamic quantization"

            )

        super().__init__(

            dtype=dtype,

            qscheme=qscheme,

            reduce_range=reduce_range,

            quant_min=quant_min,

            quant_max=quant_max,

            factory_kwargs=factory_kwargs,

            eps=eps,

            is_dynamic=is_dynamic,

            **kwargs,

        )

        factory_kwargs = torch.nn.factory_kwargs(factory_kwargs)

        self.ch_axis = ch_axis

        self.register_buffer("min_val", torch.tensor([], **factory_kwargs))

        self.register_buffer("max_val", torch.tensor([], **factory_kwargs))

        if (

            self.qscheme == torch.per_channel_symmetric

            and self.reduce_range

            and self.dtype == torch.quint8

        ):

            raise NotImplementedError(

                "Cannot reduce range for symmetric quantization for quint8"

            )



    def forward(self, x_orig):

        return self._forward(x_orig)



    def _forward(self, x_orig):

        if x_orig.numel() == 0:

            return x_orig

        x = x_orig.detach()                               

        min_val = self.min_val

        max_val = self.max_val

        x_dim = x.size()



        new_axis_list = [i for i in range(len(x_dim))]              

        new_axis_list[self.ch_axis] = 0

        new_axis_list[0] = self.ch_axis

        y = x.permute(new_axis_list)

                                                                       

                                                                   

        y = y.to(self.min_val.dtype)

        y = torch.flatten(y, start_dim=1)

        if min_val.numel() == 0 or max_val.numel() == 0:

            min_val, max_val = torch.aminmax(y, dim=1)

        else:

            min_val_cur, max_val_cur = torch.aminmax(y, dim=1)

            min_val = torch.min(min_val_cur, min_val)

            max_val = torch.max(max_val_cur, max_val)

        self.min_val.resize_(min_val.shape)

        self.max_val.resize_(max_val.shape)

        self.min_val.copy_(min_val)

        self.max_val.copy_(max_val)

        return x_orig



    @torch.jit.export

    def calculate_qparams(self):                          

        return self._calculate_qparams(self.min_val, self.max_val)



    def extra_repr(self):

        return f"min_val={self.min_val}, max_val={self.max_val}"



    def _load_from_state_dict(

        self,

        state_dict: dict[str, Any],

        prefix: str,

        local_metadata: dict[str, torch.Tensor],

        strict: bool,

        missing_keys: list[str],

        unexpected_keys: list[str],

        error_msgs: list[str],

    ):

        version = local_metadata.get("version", None)

        if version is not None and version < 3:

            local_state = ["min_vals", "max_vals"]

            expected_min_name = "min_vals"

            expected_max_name = "max_vals"

        else:

            local_state = ["min_val", "max_val"]

            expected_min_name = "min_val"

            expected_max_name = "max_val"

        for name in local_state:

            key = prefix + name

            if key in state_dict:

                val = state_dict[key]

                                                                     

                                                                     

                                                                        

                                                                    

                if name == expected_min_name:

                    self.min_val.resize_(val.shape)

                elif name == expected_max_name:

                    self.max_val.resize_(val.shape)

                else:

                    warnings.warn(

                        f"Observer load_from_state_dict got unexpected name {name}"

                    )

                                                                                              

                                                                             

                if torch.jit.is_scripting():

                    if name == expected_min_name:

                        self.min_val.copy_(val)

                    elif name == expected_max_name:

                        self.max_val.copy_(val)

                    else:

                        warnings.warn(

                            f"Observer load_from_state_dict got unexpected name {name}"

                        )

            elif strict:

                missing_keys.append(key)



        if not torch.jit.is_scripting():

            super()._load_from_state_dict(

                state_dict,

                prefix,

                local_metadata,

                False,

                missing_keys,

                unexpected_keys,

                error_msgs,

            )



    def _load_from_state_dict_script(

        self,

        state_dict: dict[str, Any],

        prefix: str,

        local_metadata: dict[str, torch.Tensor],

        strict: bool,

        missing_keys: list[str],

        unexpected_keys: list[str],

        error_msgs: list[str],

    ):

        self._load_from_state_dict(

            state_dict,

            prefix,

            local_metadata,

            strict,

            missing_keys,

            unexpected_keys,

            error_msgs,

        )



    @torch.jit.export

    def reset_min_max_vals(self):

        

                                                                   

                                                                           

                                                                          

        self.min_val = torch.rand(

            0,

        )

        self.max_val = torch.rand(

            0,

        )





class MovingAveragePerChannelMinMaxObserver(PerChannelMinMaxObserver):

    



    def __init__(

        self,

        averaging_constant=0.01,

        ch_axis=0,

        dtype=torch.quint8,

        qscheme=torch.per_channel_affine,

        reduce_range=False,

        quant_min=None,

        quant_max=None,

        eps=torch.finfo(torch.float32).eps,

        is_dynamic=False,

        **kwargs,

    ) -> None:

        if not is_per_channel(qscheme):

            raise NotImplementedError(

                "MovingAveragePerChannelMinMaxObserver's qscheme only support \
                    torch.per_channel_symmetric, torch.per_channel_affine and torch.per_channel_affine_float_qparams."

            )

        if is_dynamic:

            raise NotImplementedError(

                "MovingAveragePerChannelMinMaxObserver doesn't support dynamic quantization"

            )

        super().__init__(

            ch_axis=ch_axis,

            dtype=dtype,

            qscheme=qscheme,

            reduce_range=reduce_range,

            quant_min=quant_min,

            quant_max=quant_max,

            eps=eps,

            is_dynamic=is_dynamic,

            **kwargs,

        )

        self.averaging_constant = averaging_constant



    def forward(self, x_orig):

        if x_orig.numel() == 0:

            return x_orig

        x = x_orig.detach()                               

        x = x.to(self.min_val.dtype)

        min_val = self.min_val

        max_val = self.max_val

        x_dim = x.size()



        new_axis_list = [i for i in range(len(x_dim))]              

        new_axis_list[self.ch_axis] = 0

        new_axis_list[0] = self.ch_axis

        y = x.permute(new_axis_list)

        y = torch.flatten(y, start_dim=1)

        if min_val.numel() == 0 or max_val.numel() == 0:

            min_val, max_val = torch.aminmax(y, dim=1)

        else:

            min_val_cur, max_val_cur = torch.aminmax(y, dim=1)

            min_val = min_val + self.averaging_constant * (min_val_cur - min_val)

            max_val = max_val + self.averaging_constant * (max_val_cur - max_val)

        self.min_val.resize_(min_val.shape)

        self.max_val.resize_(max_val.shape)

        self.min_val.copy_(min_val)

        self.max_val.copy_(max_val)

        return x_orig





class HistogramObserver(UniformQuantizationObserverBase):

    



    histogram: torch.Tensor

    min_val: torch.Tensor

    max_val: torch.Tensor



    def __init__(

        self,

        bins: int = 2048,

        dtype: torch.dtype = torch.quint8,

        qscheme=torch.per_tensor_affine,

        reduce_range=False,

        quant_min=None,

        quant_max=None,

        factory_kwargs=None,

        eps=torch.finfo(torch.float32).eps,

        is_dynamic=False,

        **kwargs,

    ) -> None:

        if not is_per_tensor(qscheme):

            raise NotImplementedError(

                "HistogramObserver's qscheme only support torch.per_tensor_symmetric \
                    and torch.per_tensor_affine."

            )

        if is_dynamic:

            raise NotImplementedError(

                "HistogramObserver doesn't support dynamic quantization"

            )

                                                                  

        super().__init__(

            dtype=dtype,

            qscheme=qscheme,

            reduce_range=reduce_range,

            quant_min=quant_min,

            quant_max=quant_max,

            factory_kwargs=factory_kwargs,

            eps=eps,

            is_dynamic=is_dynamic,

            **kwargs,

        )

        factory_kwargs = torch.nn.factory_kwargs(factory_kwargs)

        self.bins = bins

        self.register_buffer("histogram", torch.zeros(self.bins, **factory_kwargs))

        self.register_buffer("min_val", torch.tensor(float("inf"), **factory_kwargs))

        self.register_buffer("max_val", torch.tensor(float("-inf"), **factory_kwargs))

        self.dst_nbins = 2 ** torch.iinfo(self.dtype).bits

        self.upsample_rate = (

            16                                                               

        )



    def _get_norm(

        self, delta_begin: torch.Tensor, delta_end: torch.Tensor, density: torch.Tensor

    ) -> torch.Tensor:

        

        norm = (

            delta_end * delta_end * delta_end - delta_begin * delta_begin * delta_begin

        ) / 3

        return density * norm



    def _compute_quantization_error(self, next_start_bin: int, next_end_bin: int):

        

        bin_width = (self.max_val.item() - self.min_val.item()) / self.bins



        dst_bin_width = bin_width * (next_end_bin - next_start_bin + 1) / self.dst_nbins

        if dst_bin_width == 0.0:

            return 0.0



        src_bin = torch.arange(self.bins, device=self.histogram.device)

                                                                            

                        

        src_bin_begin = (src_bin - next_start_bin) * bin_width

        src_bin_end = src_bin_begin + bin_width



                                                                    

        dst_bin_of_begin = torch.clamp(

            torch.div(src_bin_begin, dst_bin_width, rounding_mode="floor"),

            0,

            self.dst_nbins - 1,

        )

        dst_bin_of_begin_center = (dst_bin_of_begin + 0.5) * dst_bin_width



        dst_bin_of_end = torch.clamp(

            torch.div(src_bin_end, dst_bin_width, rounding_mode="floor"),

            0,

            self.dst_nbins - 1,

        )

        density = self.histogram / bin_width



        norm = torch.zeros(self.bins, device=self.histogram.device)



        delta_begin = src_bin_begin - dst_bin_of_begin_center

        delta_end = dst_bin_width / 2

        norm += self._get_norm(

            delta_begin,

            torch.ones(self.bins, device=self.histogram.device) * delta_end,

            density,

        )



        norm += (dst_bin_of_end - dst_bin_of_begin - 1) * self._get_norm(

            torch.tensor(-dst_bin_width / 2), torch.tensor(dst_bin_width / 2), density

        )



        dst_bin_of_end_center = dst_bin_of_end * dst_bin_width + dst_bin_width / 2



        delta_begin = -dst_bin_width / 2

        delta_end = src_bin_end - dst_bin_of_end_center

        norm += self._get_norm(torch.tensor(delta_begin), delta_end, density)



        return norm.sum().item()



    def _non_linear_param_search(self) -> tuple[torch.Tensor, torch.Tensor]:

        

        assert self.histogram.size()[0] == self.bins, "bins mismatch"

        bin_width = (self.max_val - self.min_val) / self.bins



                        

        total = torch.sum(self.histogram).item()

        cSum = torch.cumsum(self.histogram, dim=0)



        stepsize = 1e-5               

        alpha = 0.0               

        beta = 1.0               

        start_bin = 0

        end_bin = self.bins - 1

        norm_min = float("inf")



        while alpha < beta:

                                

            next_alpha = alpha + stepsize

            next_beta = beta - stepsize



                                                                      

            l = start_bin

            r = end_bin

            while l < end_bin and cSum[l] < next_alpha * total:

                l = l + 1

            while r > start_bin and cSum[r] > next_beta * total:

                r = r - 1



                                  

            next_start_bin = start_bin

            next_end_bin = end_bin

            if (l - start_bin) > (end_bin - r):

                                    

                next_start_bin = l

                alpha = next_alpha

            else:

                                  

                next_end_bin = r

                beta = next_beta



            if next_start_bin == start_bin and next_end_bin == end_bin:

                continue



                                                                                    

            norm = self._compute_quantization_error(next_start_bin, next_end_bin)



            if norm > norm_min:

                break

            norm_min = norm

            start_bin = next_start_bin

            end_bin = next_end_bin



        new_min = self.min_val + bin_width * start_bin

        new_max = self.min_val + bin_width * (end_bin + 1)

        return new_min, new_max



    def _upscale_histogram(

        self,

        histogram: torch.Tensor,

        orig_min: torch.Tensor,

        orig_max: torch.Tensor,

        update_min: torch.Tensor,

        update_max: torch.Tensor,

    ):

                                                                               

                                 

        histogram = histogram.repeat_interleave(self.upsample_rate) / self.upsample_rate

        bin_size = (orig_max - orig_min) / (self.bins * self.upsample_rate)

        mid_points_histogram = (

            torch.linspace(

                orig_min,

                orig_max,

                self.bins * self.upsample_rate + 1,

                device=orig_min.device,

            )[:-1].to(histogram.device)

            + 0.5 * bin_size

        )

        boundaries_new_histogram = torch.linspace(

            update_min, update_max, self.bins + 1, device=update_min.device

        ).to(histogram.device)

                                                                               

        bucket_assignments = (

            torch.bucketize(mid_points_histogram, boundaries_new_histogram, right=True)

            - 1

        )

                                                                                                               

                                                                     



                                                                                               

        bucket_assignments[bucket_assignments >= self.bins] = self.bins - 1

        bucket_assignments[bucket_assignments < 0] = 0



        update_histogram = torch.bincount(

            bucket_assignments, weights=histogram, minlength=self.bins

        )

        return update_histogram



    def _combine_histograms(

        self,

        orig_hist: torch.Tensor,

        orig_min: torch.Tensor,

        orig_max: torch.Tensor,

        update_hist: torch.Tensor,

        update_min: torch.Tensor,

        update_max: torch.Tensor,

    ) -> torch.Tensor:

                                                                         

                                                                     

        if update_min == orig_min and update_max == orig_max:

            return orig_hist + update_hist



                                                                                  

                                               

        if orig_min == orig_max:

            bin_value = torch.sum(orig_hist)

            transformed_orig_hist = (

                torch.histc(orig_min, bins=self.bins, min=update_min, max=update_max)                          

                * bin_value

            )

            return transformed_orig_hist + update_hist



                                                                                                  

        assert update_min <= orig_min

        assert update_max >= orig_max



                                                                                    

        transformed_orig_hist = self._upscale_histogram(

            orig_hist,

            orig_min,

            orig_max,

            update_min,

            update_max,

        )



        return update_hist + transformed_orig_hist



    def reset_histogram(

        self, x: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor

    ) -> None:

        self.min_val.resize_(min_val.shape)

        self.min_val.copy_(min_val)

        self.max_val.resize_(max_val.shape)

        self.max_val.copy_(max_val)

        assert min_val.numel() == 1 and max_val.numel() == 1, (

            "histogram min/max values must be scalar."

        )

        new_histogram = torch.histc(x, self.bins, min=min_val, max=max_val)                          

        self.histogram.detach_().resize_(new_histogram.shape)

        self.histogram.copy_(new_histogram)



    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:                   

        if x_orig.numel() == 0:

            return x_orig

        x = x_orig.detach()

        x_min, x_max = torch.aminmax(x)

                                                          

                                                      

                                                      

        if x_min == -torch.inf or x_max == torch.inf:

            warnings.warn("torch.inf detected in input tensor, ignoring input")

            x = x[x.abs() != torch.inf]

            if x.numel() == 0:

                return x_orig

            x_min, x_max = torch.aminmax(x)



        current_min = self.min_val

        current_max = self.max_val



        is_uninitialized = self.min_val == float("inf") or self.max_val == float("-inf")

        if is_uninitialized:

            self.reset_histogram(x, x_min, x_max)

        else:

            update_min, update_max = x_min, x_max

            new_min = torch.min(current_min, update_min)

            new_max = torch.max(current_max, update_max)



                                                                                     

                                                                                

            new_min, new_max = new_min.detach(), new_max.detach()

            update_histogram = torch.histc(

                x,

                self.bins,

                min=new_min,                          

                max=new_max,                          

            ).to(self.histogram.device)

            if new_min == current_min and new_max == current_max:

                combined_histogram = self.histogram + update_histogram

                self.histogram.detach_().resize_(combined_histogram.shape)

                self.histogram.copy_(combined_histogram)

            else:

                combined_histogram = self._combine_histograms(

                    self.histogram,

                    current_min,

                    current_max,

                    update_histogram,

                    new_min,

                    new_max,

                )

                self.histogram.detach_().resize_(combined_histogram.shape)

                self.histogram.copy_(combined_histogram)

                self.min_val.detach_().resize_(new_min.shape)

                self.min_val.copy_(new_min)

                self.max_val.detach_().resize_(new_max.shape)

                self.max_val.copy_(new_max)



        return x_orig



    @torch.jit.export

    def calculate_qparams(self):                          

        is_uninitialized = self.min_val == float("inf") and self.max_val == float(

            "-inf"

        )

        if is_uninitialized:

            warnings.warn(

                "must run observer before calling calculate_qparams.\
                                    Returning default scale and zero point "

            )

            return torch.tensor([1.0], device=self.min_val.device.type), torch.tensor(

                [0], device=self.min_val.device.type

            )

        assert self.bins == len(self.histogram), (

            "The number of bins in histogram should be equal to the number of bins "

            "supplied while making this observer"

        )



        new_min, new_max = self._non_linear_param_search()



        return self._calculate_qparams(new_min, new_max)



    def _save_to_state_dict(self, destination, prefix, keep_vars):

        super()._save_to_state_dict(destination, prefix, keep_vars)

        destination[prefix + "min_val"] = self.min_val

        destination[prefix + "max_val"] = self.max_val



    def _load_from_state_dict(

        self,

        state_dict,

        prefix,

        local_metadata,

        strict,

        missing_keys,

        unexpected_keys,

        error_msgs,

    ):

        version = local_metadata.get("version", None)



        if version is None or version < 3:

                                                                            

                                                              

            min_val_name, max_val_name = prefix + "min_val", prefix + "max_val"

            if min_val_name in state_dict:

                if state_dict[min_val_name].shape == torch.Size([0]):

                    state_dict[min_val_name] = torch.tensor(float("inf"))

            if max_val_name in state_dict:

                if state_dict[max_val_name].shape == torch.Size([0]):

                    state_dict[max_val_name] = torch.tensor(float("-inf"))



        local_state = ["min_val", "max_val"]

        for name in local_state:

            key = prefix + name

            if key in state_dict:

                val = state_dict[key]

                setattr(self, name, val)

            elif strict:

                missing_keys.append(key)

        super()._load_from_state_dict(

            state_dict,

            prefix,

            local_metadata,

            strict,

            missing_keys,

            unexpected_keys,

            error_msgs,

        )



    def extra_repr(self):

        return f"min_val={self.min_val}, max_val={self.max_val}"





class FixedQParamsObserver(ObserverBase):

    



    scale: torch.Tensor

    zero_point: torch.Tensor



    def __init__(

        self,

        scale,

        zero_point,

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        quant_min=0,

        quant_max=255,

        is_dynamic=False,

        **kwargs,

    ):

        if is_dynamic:

            raise NotImplementedError(

                "FixedQParamsObserver doesn't support dynamic quantization"

            )

        super().__init__(dtype=dtype, is_dynamic=is_dynamic, **kwargs)

        self.quant_min = quant_min

        self.quant_max = quant_max

        self.register_buffer("scale", torch.tensor([scale], dtype=torch.float))

        self.register_buffer("zero_point", torch.tensor([zero_point], dtype=torch.int))

        self.dtype = dtype

        self.qscheme = qscheme



    def forward(self, X):

        return X



    @torch.jit.export

    def calculate_qparams(self):                          

        return self.scale, self.zero_point





class PlaceholderObserver(ObserverBase):

    



    def __init__(

        self,

        dtype=torch.float32,

        custom_op_name="",

        compute_dtype=None,

        quant_min=None,

        quant_max=None,

        qscheme=None,

        eps=None,

        is_dynamic=False,

    ) -> None:

        super().__init__(dtype=dtype, is_dynamic=is_dynamic)

        if qscheme is None:

            qscheme = torch.per_tensor_affine

        if eps is None:

            eps = torch.finfo(torch.float32).eps



                                                                              

                                        

        self.dtype = dtype

        self.qscheme = qscheme

        self.quant_min = quant_min

        self.quant_max = quant_max

        self.eps = eps

        self.custom_op = custom_op_name

                                                                             

        if compute_dtype:

            is_dynamic = True

            warnings.warn(

                "Please use `is_dynamic` instead of `compute_dtype`. \
                    `compute_dtype` will be deprecated in a future release \
                    of PyTorch."

            )



    def forward(self, x):

        return x



    @torch.jit.export

    def extra_repr(self):

        return f"dtype={self.dtype}, is_dynamic={self.is_dynamic}"



    @torch.jit.export

    def calculate_qparams(self):                          

        raise Exception(                

            "calculate_qparams should not be called for PlaceholderObserver"

        )





class RecordingObserver(ObserverBase):

    



    __annotations__ = {"tensor_val": list[Optional[torch.Tensor]]}



    def __init__(self, dtype=torch.quint8):

        super().__init__(dtype=dtype, is_dynamic=False)

        self.tensor_val = []



    def forward(self, x):

        self.tensor_val.append(x.clone())

        return x



    @torch.jit.export

    def calculate_qparams(self):                          

        raise Exception(                

            "calculate_qparams should not be called for RecordingObserver"

        )



    @torch.jit.export

    def get_tensor_value(self):

        return self.tensor_val





class NoopObserver(ObserverBase):

    



    def __init__(self, dtype=torch.float16, custom_op_name="") -> None:

        super().__init__(dtype=dtype, is_dynamic=False)

        self.dtype = dtype

        self.custom_op = custom_op_name



    def forward(self, x):

        return x



    @torch.jit.export

    def calculate_qparams(self):                          

        raise Exception(                

            "calculate_qparams should not be called for NoopObserver"

        )





class ReuseInputObserver(ObserverBase):

    



    def __init__(self) -> None:

        super().__init__(torch.quint8, is_dynamic=False)



    def forward(self, x):

        return x



    @torch.jit.export

    def calculate_qparams(self):                          

        raise Exception(                

            "calculate_qparams should not be called for ReuseInputObserver"

        )





"""
# Experimental Affine Quantization Feature START
We plan to merge the following with torchao repo after we move pt2e flow to torchao
copied from https://github.com/pytorch/ao/blob/main/torchao/quantization/observer.py
"""

from dataclasses import dataclass

from enum import auto, Enum





class MappingType(Enum):

    



    SYMMETRIC = auto()

    SYMMETRIC_NO_CLIPPING_ERR = auto()

    ASYMMETRIC = auto()





class ZeroPointDomain(Enum):

    



    INT = auto()

    FLOAT = auto()

    NONE = auto()





class TorchAODType(Enum):

    



                                                           

                                                               

    INT1 = auto()

    INT2 = auto()

    INT3 = auto()

    INT4 = auto()

    INT5 = auto()

    INT6 = auto()

    INT7 = auto()





@dataclass(frozen=True)

class Granularity:

    





@dataclass(frozen=True)

class PerBlock(Granularity):

    



    block_size: tuple[int, ...]





@dataclass(frozen=True)

class PerTensor(Granularity):

    





@dataclass(frozen=True)

class PerAxis(Granularity):

    



    axis: int





@dataclass(frozen=True)

class PerGroup(Granularity):

    



    group_size: int





class PerRow(Granularity):

    





class PerToken(Granularity):

    





def get_block_size(

    input_shape: tuple[int, ...], granularity: Granularity

) -> tuple[int, ...]:

    

    assert isinstance(granularity, Granularity), (

        "Please provide an instance of Granularity, not subclass of it"

    )

    if isinstance(granularity, PerTensor):

        return input_shape

    elif isinstance(granularity, PerAxis):

        block_size = list(input_shape)

        block_size[granularity.axis] = 1

        return tuple(block_size)

    elif isinstance(granularity, PerRow):

        return (1,) * (len(input_shape) - 1) + (input_shape[-1],)

    elif isinstance(granularity, PerGroup):

        assert len(input_shape) == 2, (

            f"Expecting input shape dim to be 2 for per group quantization, gotinput shape: {input_shape}"

        )

        return (1, granularity.group_size)

    elif isinstance(granularity, PerToken):

        block_size = [1] * len(input_shape)

        block_size[-1] = input_shape[-1]

        return tuple(block_size)

    raise ValueError(f"Unsupported Granularity: {granularity}")





class AffineQuantizedObserverBase(ABC, torch.nn.Module):

    



    with_args = classmethod(_with_args)



    def __init__(

        self,

        mapping_type: MappingType,

        target_dtype: torch.dtype,

        granularity: Granularity,

        quant_min: Optional[int] = None,

        quant_max: Optional[int] = None,

        eps: Optional[float] = None,

        scale_dtype: Optional[torch.dtype] = None,

        zero_point_dtype: Optional[torch.dtype] = None,

        preserve_zero: bool = True,

        zero_point_domain: Optional[ZeroPointDomain] = ZeroPointDomain.INT,

                                                       

        **kwargs,

    ):

        super().__init__()

        assert granularity is not None, "granularity is None"



        self.mapping_type = mapping_type

        self.target_dtype = target_dtype

        self.granularity = granularity

        self.quant_min = quant_min

        self.quant_max = quant_max

        self.eps = eps

        self.scale_dtype = scale_dtype

        self.zero_point_dtype = zero_point_dtype

        self.preserve_zero = preserve_zero

        self.zero_point_domain = zero_point_domain

                                 

        self.block_size = None

        self.original_dtype = None



    @abstractmethod

    def forward(self, input: torch.Tensor) -> torch.Tensor:

        



    @abstractmethod

    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:

        



    def convert(self, model: torch.fx.GraphModule, observer_node: Node):

        

        from torch.ao.quantization.fx.utils import create_getattr_from_value



        with model.graph.inserting_before(observer_node):

            assert self.block_size is not None, "Expecting block_size to be populated"

            assert self.original_dtype is not None, (

                "Expecting original_dtype to be populated"

            )

            if hasattr(self, "is_dynamic") and self.is_dynamic:

                choose_qparams_affine = model.graph.call_function(

                    torch.ops.pt2e_quant.choose_qparams_affine,

                    (

                        observer_node.args[0],

                        self.mapping_type.name,

                        self.block_size,

                        self.target_dtype,

                        self.quant_min,

                        self.quant_max,

                        self.eps,

                        self.scale_dtype,

                        self.zero_point_dtype,

                        self.preserve_zero,

                        self.zero_point_domain.name,

                    ),

                )

                scale_node = model.graph.call_function(

                    operator.getitem, (choose_qparams_affine, 0)

                )

                zero_point_node = model.graph.call_function(

                    operator.getitem, (choose_qparams_affine, 1)

                )

            else:

                scale, zero_point = self.calculate_qparams()

                scale_node = create_getattr_from_value(

                    model, model.graph, "_scale", scale

                )

                zero_point_node = create_getattr_from_value(

                    model, model.graph, "_zero_point", zero_point

                )



            q_node = model.graph.call_function(

                torch.ops.pt2e_quant.quantize_affine,

                (

                    observer_node.args[0],

                    self.block_size,

                    scale_node,

                    zero_point_node,

                    self.target_dtype,

                    self.quant_min,

                    self.quant_max,

                    self.zero_point_domain.name,

                ),

                {},

            )

            dq_node = model.graph.call_function(

                torch.ops.pt2e_quant.dequantize_affine,

                (

                    q_node,

                    self.block_size,

                    scale_node,

                    zero_point_node,

                    self.target_dtype,

                    self.quant_min,

                    self.quant_max,

                    self.zero_point_domain.name,

                ),

                {"output_dtype": self.original_dtype},

            )

            observer_node.replace_all_uses_with(dq_node)

            model.graph.erase_node(observer_node)





def _is_observer_script_module(mod, obs_type_name):

    

    if isinstance(mod, torch.jit.RecursiveScriptModule):

                                                                                                               

        suffix = mod._c.qualified_name.split(".", 1)[1]

        name = re.sub(r"\.___torch_mangle_\d+", "", suffix)

        return obs_type_name in name

    return False





                                              





def _is_activation_post_process(module):

    return isinstance(

        module,

        (

            torch.ao.quantization.ObserverBase,

            torch.ao.quantization.FakeQuantizeBase,

            AffineQuantizedObserverBase,

        ),

    ) or _is_observer_script_module(module, "quantization.observer")





def _is_per_channel_script_obs_instance(module):

    if isinstance(module, torch.jit.RecursiveScriptModule):

        return _is_observer_script_module(

            module, "quantization.observer.PerChannelMinMaxObserver"

        ) or _is_observer_script_module(

            module, "quantization.observer.MovingAveragePerChannelMinMaxObserver"

        )

    return False





def get_observer_state_dict(mod):

    

    od = OrderedDict()

    if isinstance(mod, torch.jit.RecursiveScriptModule):

        for k, v in mod.state_dict().items():

            if "observer" in k:

                od[k] = v

    else:

                                                         

        for k, v in mod.state_dict().items():

            if "activation_post_process" in k:

                od[k] = v

    od._metadata = mod.state_dict()._metadata                              

    return od





def load_observer_state_dict(mod, obs_dict):

    

    missing_keys: list[str] = []

    unexpected_keys: list[str] = []

    for name, module in mod.named_modules():

        prefix = name + "."

        if _is_activation_post_process(module):

            if _is_per_channel_script_obs_instance(module):

                                                                                                               

                                                                                                                           

                module._load_from_state_dict_script(

                    obs_dict, prefix, {}, True, missing_keys, unexpected_keys, []

                )

            else:

                module._load_from_state_dict(

                    obs_dict, prefix, {}, False, missing_keys, unexpected_keys, []

                )

    for k in missing_keys:

        if "observer" in k or "activation_post_process" in k:

            raise Exception(                

                f"Missing keys for observer {k} in state_dict"

            )

    for k in unexpected_keys:

        if "observer" in k or "activation_post_process" in k:

            raise Exception(                

                f"Unexpected keys for observer {k} in state_dict"

            )





                                                 

default_observer = MinMaxObserver.with_args(quant_min=0, quant_max=127)

"""
Default observer for static quantization, usually used for debugging.
"""



default_placeholder_observer = PlaceholderObserver

"""
Default placeholder observer, usually used for quantization to torch.float16.
"""



default_debug_observer = RecordingObserver

"""
Default debug-only observer.
"""



default_weight_observer = MinMaxObserver.with_args(

    dtype=torch.qint8, qscheme=torch.per_tensor_symmetric

)

"""
Default weight observer.
"""



weight_observer_range_neg_127_to_127 = MinMaxObserver.with_args(

    dtype=torch.qint8,

    qscheme=torch.per_tensor_symmetric,

    quant_min=-127,

    quant_max=127,

    eps=2**-12,

)

"""
Symmetric weight observer with the 8-bit values restricted to [-127, +127], excluding -128.
"""



default_histogram_observer = HistogramObserver.with_args(quant_min=0, quant_max=127)

"""
Default histogram observer, usually used for PTQ.
"""



default_per_channel_weight_observer = PerChannelMinMaxObserver.with_args(

    dtype=torch.qint8, qscheme=torch.per_channel_symmetric

)

"""
Default per-channel weight observer, usually used on backends where per-channel
weight quantization is supported, such as `fbgemm`.
"""



per_channel_weight_observer_range_neg_127_to_127 = PerChannelMinMaxObserver.with_args(

    dtype=torch.qint8,

    qscheme=torch.per_channel_symmetric,

    quant_min=-127,

    quant_max=127,

    eps=2**-12,

)

"""
Per-channel, symmetric weight observer with the 8-bit values restricted to [-127, +127], excluding -128.
"""



default_dynamic_quant_observer = PlaceholderObserver.with_args(

    dtype=torch.quint8,

    quant_min=0,

    quant_max=255,

    is_dynamic=True,

)

"""
Default observer for dynamic quantization.
"""



default_float_qparams_observer = PerChannelMinMaxObserver.with_args(

    dtype=torch.quint8, qscheme=torch.per_channel_affine_float_qparams, ch_axis=0

)

"""
Default observer for a floating point zero-point.
"""



default_float_qparams_observer_4bit = PerChannelMinMaxObserver.with_args(

    dtype=torch.quint4x2, qscheme=torch.per_channel_affine_float_qparams, ch_axis=0

)

"""
Default observer for a floating point zero-point and 4 bit activations.
"""



                                                                         

                                          

default_fixed_qparams_range_neg1to1_observer = FixedQParamsObserver.with_args(

    scale=2.0 / 256.0, zero_point=128, dtype=torch.quint8, quant_min=0, quant_max=255

)

default_fixed_qparams_range_0to1_observer = FixedQParamsObserver.with_args(

    scale=1.0 / 256.0, zero_point=0, dtype=torch.quint8, quant_min=0, quant_max=255

)

                                                                                                   

default_symmetric_fixed_qparams_observer = default_fixed_qparams_range_neg1to1_observer

default_affine_fixed_qparams_observer = default_fixed_qparams_range_0to1_observer



"""
Default observers for fixed qparams operations.
"""



default_reuse_input_observer = ReuseInputObserver

"""
Default observer for operators like reshape that reuses the observer of input to
the operator
"""

