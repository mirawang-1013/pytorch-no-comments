                                

                          

"""Implements modules  used to perform fake quantization."""



import re

from abc import ABC, abstractmethod

from typing import Any



import torch

from torch.ao.quantization.observer import (

    _with_args,

    default_fixed_qparams_range_0to1_observer,

    default_fixed_qparams_range_neg1to1_observer,

    FixedQParamsObserver,

    HistogramObserver,

    MovingAverageMinMaxObserver,

    MovingAveragePerChannelMinMaxObserver,

)

from torch.nn import Module





__all__ = [

    "FakeQuantizeBase",

    "FakeQuantize",

    "FixedQParamsFakeQuantize",

    "FusedMovingAvgObsFakeQuantize",

    "disable_fake_quant",

    "disable_observer",

    "enable_fake_quant",

    "enable_observer",

    "default_fake_quant",

    "default_weight_fake_quant",

    "default_dynamic_fake_quant",

    "default_fixed_qparams_range_neg1to1_fake_quant",

    "default_fixed_qparams_range_0to1_fake_quant",

    "default_symmetric_fixed_qparams_fake_quant",

    "default_affine_fixed_qparams_fake_quant",

    "default_per_channel_weight_fake_quant",

    "default_embedding_fake_quant",

    "default_embedding_fake_quant_4bit",

    "default_histogram_fake_quant",

    "default_fused_act_fake_quant",

    "default_fused_wt_fake_quant",

    "default_fused_per_channel_wt_fake_quant",

    "fused_wt_fake_quant_range_neg_127_to_127",

    "fused_per_channel_wt_fake_quant_range_neg_127_to_127",

]





def _is_per_channel(qscheme: "torch.qscheme") -> bool:

    return qscheme in [

        torch.per_channel_symmetric,

        torch.per_channel_affine,

        torch.per_channel_affine_float_qparams,

    ]





def _is_per_tensor(qscheme: "torch.qscheme") -> bool:

    return qscheme in [torch.per_tensor_symmetric, torch.per_tensor_affine]





def _is_symmetric_quant(qscheme: "torch.qscheme") -> bool:

    return qscheme in [torch.per_tensor_symmetric, torch.per_channel_symmetric]





def _is_float_qparams(qscheme: "torch.qscheme") -> bool:

    return qscheme in [

        torch.per_channel_affine_float_qparams,

    ]





class FakeQuantizeBase(ABC, Module):

    



    fake_quant_enabled: torch.Tensor

    observer_enabled: torch.Tensor



    def __init__(self) -> None:

        

        super().__init__()

                                                                              

                                                                              

                       

        self.register_buffer("fake_quant_enabled", torch.tensor([1], dtype=torch.uint8))

        self.register_buffer("observer_enabled", torch.tensor([1], dtype=torch.uint8))



    @abstractmethod

    def forward(self, x):

        pass



    @abstractmethod

    def calculate_qparams(self, **kwargs):

        pass



    @torch.jit.export

    def enable_fake_quant(self, enabled: bool = True) -> None:

        self.fake_quant_enabled[0] = 1 if enabled else 0



    @torch.jit.export

    def disable_fake_quant(self):

        self.enable_fake_quant(False)



    @torch.jit.export

    def enable_observer(self, enabled: bool = True) -> None:

        self.observer_enabled[0] = 1 if enabled else 0



    @torch.jit.export

    def disable_observer(self):

        self.enable_observer(False)



    @classmethod

    def with_args(cls, **kwargs):

        fake_quant_constructor = _with_args(cls, **kwargs)

                                                            

                                                               

        fake_quant_constructor.__module__ = "torch.ao.quantization.fake_quantize"

        return fake_quant_constructor





class FakeQuantize(FakeQuantizeBase):

    



    scale: torch.Tensor

    zero_point: torch.Tensor



    def __init__(

        self,

        observer=MovingAverageMinMaxObserver,

        quant_min=None,

        quant_max=None,

        is_dynamic=False,

        **observer_kwargs,

    ):

        super().__init__()

                                                                  

        if quant_min is not None and quant_max is not None:

            assert quant_min <= quant_max, (

                "quant_min must be less than or equal to quant_max"

            )

            dtype = observer_kwargs.get("dtype", torch.quint8)

            if hasattr(observer, "p"):

                                                                             

                                              

                dtype = getattr(getattr(observer, "p", {}), "keywords", {}).get(

                    "dtype", dtype

                )

            assert torch.iinfo(dtype).min <= quant_min, "quant_min out of bound"

            assert quant_max <= torch.iinfo(dtype).max, "quant_max out of bound"

            observer_kwargs.update({"quant_min": quant_min, "quant_max": quant_max})

        observer_kwargs["is_dynamic"] = is_dynamic

        self.activation_post_process = observer(**observer_kwargs)

                                                                                 

                                                                 

        self.quant_min = self.activation_post_process.quant_min

        self.quant_max = self.activation_post_process.quant_max

        self.is_dynamic = self.activation_post_process.is_dynamic

        if _is_float_qparams(self.activation_post_process.qscheme):

            zero_point_dtype = torch.float

        else:

            zero_point_dtype = torch.int

        self.register_buffer("scale", torch.tensor([1.0], dtype=torch.float))

        self.register_buffer("zero_point", torch.tensor([0], dtype=zero_point_dtype))

        self.dtype = self.activation_post_process.dtype

        self.qscheme = self.activation_post_process.qscheme

        self.ch_axis = (

            self.activation_post_process.ch_axis

            if hasattr(self.activation_post_process, "ch_axis")

            else -1

        )

        assert _is_per_channel(self.qscheme) or _is_per_tensor(self.qscheme), (

            "Only per channel and per tensor quantization are supported in fake quantize"

            + " got qscheme: "

            + str(self.qscheme)

        )

        self.is_per_channel = _is_per_channel(self.qscheme)



    @torch.jit.export

    def calculate_qparams(self):                          

        return self.activation_post_process.calculate_qparams()



    def forward(self, X):

        if self.observer_enabled[0] == 1:

            self.activation_post_process(X.detach())

            _scale, _zero_point = self.calculate_qparams()

            _scale, _zero_point = (

                _scale.to(self.scale.device),

                _zero_point.to(self.zero_point.device),

            )

            if self.scale.shape != _scale.shape:

                self.scale.resize_(_scale.shape)

                self.zero_point.resize_(_zero_point.shape)

            self.scale.copy_(_scale)

            self.zero_point.copy_(_zero_point)



        if self.fake_quant_enabled[0] == 1:

            if self.is_per_channel:

                X = torch.fake_quantize_per_channel_affine(

                    X,

                    self.scale,

                    self.zero_point,

                    self.ch_axis,

                    self.activation_post_process.quant_min,

                    self.activation_post_process.quant_max,

                )

            else:

                X = torch.fake_quantize_per_tensor_affine(

                    X,

                    self.scale,

                    self.zero_point,

                    self.activation_post_process.quant_min,

                    self.activation_post_process.quant_max,

                )

        return X



    @torch.jit.export

    def extra_repr(self):

        return (

            f"fake_quant_enabled={self.fake_quant_enabled}, observer_enabled={self.observer_enabled}, "

            f"quant_min={self.activation_post_process.quant_min}, quant_max={self.activation_post_process.quant_max}, "

            f"dtype={self.dtype}, qscheme={self.qscheme}, ch_axis={self.ch_axis}, "

            f"scale={self.scale}, zero_point={self.zero_point}"

        )



    def _save_to_state_dict(self, destination, prefix, keep_vars):

                                                                                    

                                     

        super()._save_to_state_dict(destination, prefix, keep_vars)

        destination[prefix + "scale"] = self.scale

        destination[prefix + "zero_point"] = self.zero_point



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

                                                                                                                    

                                                                                                                

        local_state = ["scale", "zero_point"]

        for name in local_state:

            key = prefix + name

            if key in state_dict:

                val = state_dict[key]

                                                                       

                                                                     

                                                                        

                                                                    

                if name == "scale":

                    self.scale.resize_(val.shape)

                else:

                    assert name == "zero_point"

                    self.zero_point.resize_(val.shape)

                                                                                              

                                                                             

                if torch.jit.is_scripting():

                    if name == "scale":

                        self.scale.copy_(val)

                    else:

                        assert name == "zero_point"

                        self.zero_point.copy_(val)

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





class FixedQParamsFakeQuantize(FakeQuantize):

    



                                           

    def __init__(self, observer):

        super().__init__(observer=observer)

        assert type(self.activation_post_process) == FixedQParamsObserver, (

            f"{self.__class__.__name__}'s observer must be a {FixedQParamsObserver.__name__}"

        )

        self._observer_ctr = observer

        self.scale = self.activation_post_process.scale

        self.zero_point = self.activation_post_process.zero_point

        assert _is_per_tensor(self.qscheme), (

            "Only per tensor quantization is supported"

            + " FixedQParamsFakeQuantize module, got qscheme:"

            + str(self.qscheme)

        )



    @torch.jit.export

    def calculate_qparams(self):                          

        return self.scale, self.zero_point



    @torch.jit.export

    def extra_repr(self):

        

        return (

            f"fake_quant_enabled={self.fake_quant_enabled}, observer_enabled={self.observer_enabled}, "

            f"scale={self.scale}, zero_point={self.zero_point}, "

            f"dtype={self.dtype}, quant_min={self.activation_post_process.quant_min}, "

            f"quant_max={self.activation_post_process.quant_max}, qscheme={self.qscheme}"

        )





class FusedMovingAvgObsFakeQuantize(FakeQuantize):

    



    def __init__(

        self,

        observer: Any = MovingAverageMinMaxObserver,

        quant_min: int = 0,

        quant_max: int = 255,

        **observer_kwargs: Any,

    ) -> None:

        super().__init__(observer, quant_min, quant_max, **observer_kwargs)

        assert isinstance(

            self.activation_post_process,

            (MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver),

        ), (

            "Fused observer+fake_quant module only works with MovingAverageMinMaxObserver"

        )

        self.register_buffer("fake_quant_enabled", torch.tensor([1], dtype=torch.long))

        self.register_buffer("observer_enabled", torch.tensor([1], dtype=torch.long))

        self.is_symmetric_quant = _is_symmetric_quant(

            self.activation_post_process.qscheme

        )



    @torch.jit.export

    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:                          

        return self.activation_post_process.calculate_qparams()



    @torch.jit.export

    def extra_repr(self) -> str:

        return (

            f"fake_quant_enabled={self.fake_quant_enabled}, observer_enabled={self.observer_enabled}, "

            f"scale={self.scale}, zero_point={self.zero_point}, dtype={self.dtype}, "

            f"quant_min={self.activation_post_process.quant_min}, quant_max={self.activation_post_process.quant_max}, "

            f"qscheme={self.qscheme}, reduce_range={self.activation_post_process.reduce_range}"

        )



    def forward(self, X: torch.Tensor) -> torch.Tensor:

        return torch.fused_moving_avg_obs_fake_quant(

            X,

            self.observer_enabled,

            self.fake_quant_enabled,

            self.activation_post_process.min_val,

            self.activation_post_process.max_val,

            self.scale,

            self.zero_point,

            self.activation_post_process.averaging_constant,

            self.activation_post_process.quant_min,

            self.activation_post_process.quant_max,

            self.ch_axis,

            self.is_per_channel,

            self.is_symmetric_quant,

        )





default_fake_quant = FakeQuantize.with_args(

    observer=MovingAverageMinMaxObserver,

    quant_min=0,

    quant_max=255,

    dtype=torch.quint8,

    qscheme=torch.per_tensor_affine,

    reduce_range=True,

)

"""
Default fake_quant for activations.
"""



default_weight_fake_quant = FakeQuantize.with_args(

    observer=MovingAverageMinMaxObserver,

    quant_min=-128,

    quant_max=127,

    dtype=torch.qint8,

    qscheme=torch.per_tensor_symmetric,

    reduce_range=False,

)

"""
Default fake_quant for weights.
Observer is memoryless since averaging_constant is 1.
"""



default_dynamic_fake_quant = FakeQuantize.with_args(

    observer=MovingAverageMinMaxObserver,

    quant_min=0,

    quant_max=255,

    is_dynamic=True,

    dtype=torch.quint8,

    averaging_constant=1,

)

"""
Default dynamic fake_quant for activations.
"""



default_fixed_qparams_range_neg1to1_fake_quant = FixedQParamsFakeQuantize.with_args(

    observer=default_fixed_qparams_range_neg1to1_observer

)

default_fixed_qparams_range_0to1_fake_quant = FixedQParamsFakeQuantize.with_args(

    observer=default_fixed_qparams_range_0to1_observer

)

                                                                                                   

default_symmetric_fixed_qparams_fake_quant = (

    default_fixed_qparams_range_neg1to1_fake_quant

)

default_affine_fixed_qparams_fake_quant = default_fixed_qparams_range_0to1_fake_quant



default_per_channel_weight_fake_quant = FakeQuantize.with_args(

    observer=MovingAveragePerChannelMinMaxObserver,

    quant_min=-128,

    quant_max=127,

    dtype=torch.qint8,

    qscheme=torch.per_channel_symmetric,

    reduce_range=False,

    ch_axis=0,

)

"""
Default fake_quant for per-channel weights.
Observer is memoryless since averaging_constant is 1.
"""

default_embedding_fake_quant = FakeQuantize.with_args(

    observer=MovingAveragePerChannelMinMaxObserver,

    qscheme=torch.per_channel_affine_float_qparams,

    dtype=torch.quint8,

    quant_min=0,

    quant_max=255,

    ch_axis=0,

    averaging_constant=1,

)

"""
Default fake_quant for embeddings.
Observer is memoryless since averaging_constant is 1.
"""



default_embedding_fake_quant_4bit = FakeQuantize.with_args(

    observer=MovingAveragePerChannelMinMaxObserver,

    qscheme=torch.per_channel_affine_float_qparams,

    ch_axis=0,

    dtype=torch.quint4x2,

    averaging_constant=1,

)



default_histogram_fake_quant = FakeQuantize.with_args(

    observer=HistogramObserver,

    quant_min=0,

    quant_max=255,

    dtype=torch.quint8,

    qscheme=torch.per_tensor_affine,

    reduce_range=True,

)

"""
Fake_quant for activations using a histogram..
"""





default_fused_act_fake_quant = FusedMovingAvgObsFakeQuantize.with_args(

    observer=MovingAverageMinMaxObserver,

    quant_min=0,

    quant_max=255,

    dtype=torch.quint8,

)



"""
Fused version of `default_fake_quant`, with improved performance.
"""





default_fused_wt_fake_quant = FusedMovingAvgObsFakeQuantize.with_args(

    observer=MovingAverageMinMaxObserver,

    quant_min=-128,

    quant_max=127,

    dtype=torch.qint8,

    qscheme=torch.per_tensor_symmetric,

)

"""
Fused version of `default_weight_fake_quant`, with improved performance.
"""



default_fused_per_channel_wt_fake_quant = FusedMovingAvgObsFakeQuantize.with_args(

    observer=MovingAveragePerChannelMinMaxObserver,

    quant_min=-128,

    quant_max=127,

    dtype=torch.qint8,

    qscheme=torch.per_channel_symmetric,

)

"""
Fused version of `default_per_channel_weight_fake_quant`, with improved performance.
"""



fused_wt_fake_quant_range_neg_127_to_127 = FusedMovingAvgObsFakeQuantize.with_args(

    observer=MovingAverageMinMaxObserver,

    quant_min=-127,

    quant_max=127,

    dtype=torch.qint8,

    qscheme=torch.per_tensor_symmetric,

    eps=2**-12,

)

"""
Fused version of `default_weight_fake_quant`, with the 8-bit values restricted to [-127, +127], excluding -128.
"""



fused_per_channel_wt_fake_quant_range_neg_127_to_127 = (

    FusedMovingAvgObsFakeQuantize.with_args(

        observer=MovingAveragePerChannelMinMaxObserver,

        quant_min=-127,

        quant_max=127,

        dtype=torch.qint8,

        qscheme=torch.per_channel_symmetric,

        eps=2**-12,

    )

)



"""
Fused version of `default_per_channel_weight_fake_quant`, with the 8-bit values restricted to [-127, +127], excluding -128.
"""





def _is_fake_quant_script_module(mod):

    

    if isinstance(mod, torch.jit.RecursiveScriptModule):

                                                                                                                  

        suffix = mod._c.qualified_name.split(".", 1)[1]

        name = re.sub(r"\.___torch_mangle_\d+", "", suffix)

        return (

            name == "torch.ao.quantization.fake_quantize.FakeQuantize"

            or name

            == "torch.ao.quantization.fake_quantize.FusedMovingAvgObsFakeQuantize"

        )

    return False





def disable_fake_quant(mod):

    

    if isinstance(mod, FakeQuantizeBase) or _is_fake_quant_script_module(mod):

        mod.disable_fake_quant()





def enable_fake_quant(mod):

    

    if isinstance(mod, FakeQuantizeBase) or _is_fake_quant_script_module(mod):

        mod.enable_fake_quant()





def disable_observer(mod):

    

    if isinstance(mod, FakeQuantizeBase) or _is_fake_quant_script_module(mod):

        mod.disable_observer()





def enable_observer(mod):

    

    if isinstance(mod, FakeQuantizeBase) or _is_fake_quant_script_module(mod):

        mod.enable_observer()

