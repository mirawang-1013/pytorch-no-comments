                          

import torch

import torch.ao.nn.intrinsic as nni

import torch.ao.nn.quantized as nnq

from torch.ao.nn.quantized.modules.utils import _quantize_weight





__all__ = [

    "Linear",

]





class Linear(nnq.Linear):

    



                                                                              

    _version = 4



    def __init__(self, in_features, out_features, bias_=True, dtype=torch.qint8):

        super().__init__(in_features, out_features, bias_, dtype=dtype)

                                                                          

                                                                               

                                                                                  

                                 

        self.version = 4



    def forward(self, x):

                                                         

        if self._packed_params.dtype == torch.qint8:

            if self.version is None or self.version < 4:

                Y = torch.ops.quantized.linear_dynamic(

                    x, self._packed_params._packed_params

                )

            else:

                Y = torch.ops.quantized.linear_dynamic(

                    x, self._packed_params._packed_params, reduce_range=True

                )

        elif self._packed_params.dtype == torch.float16:

            Y = torch.ops.quantized.linear_dynamic_fp16(

                x, self._packed_params._packed_params

            )

        else:

            raise RuntimeError("Unsupported dtype on dynamic quantized linear!")

        return Y.to(x.dtype)



    def _get_name(self):

        return "DynamicQuantizedLinear"



    def extra_repr(self):

        extra_repr_str = f"in_features={self.in_features}, out_features={self.out_features}, dtype={self._packed_params.dtype}"

        if self._packed_params.dtype == torch.qint8:

            extra_repr_str += f", qscheme={self.weight().qscheme()}"

        return extra_repr_str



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

        self.version = version

        super()._load_from_state_dict(

            state_dict,

            prefix,

            local_metadata,

            False,

            missing_keys,

            unexpected_keys,

            error_msgs,

        )



    @classmethod

    def from_float(cls, mod, use_precomputed_fake_quant=False):

        

        float_modules = [

            torch.nn.Linear,

            torch.nn.modules.linear.NonDynamicallyQuantizableLinear,

            torch.ao.nn.intrinsic.modules.fused.LinearReLU,

            torch.ao.nn.qat.dynamic.Linear,

        ]



        assert type(mod) in float_modules, (

            "nn.quantized.dynamic.Linear.from_float only works for one of"

            + str([float_mod.__name__ for float_mod in float_modules])

        )

        assert hasattr(mod, "qconfig"), "Input float module must have qconfig defined"

        if type(mod) == nni.LinearReLU:

            mod = mod[0]

        if mod.qconfig is not None and mod.qconfig.weight is not None:

            weight_observer = mod.qconfig.weight()

        else:

                                                                                                        

                                                                                                      

                                      

            from torch.ao.quantization.qconfig import default_dynamic_qconfig



            weight_observer = default_dynamic_qconfig.weight()

        dtype = weight_observer.dtype

        assert dtype in [torch.qint8, torch.float16], (

            "The only supported dtypes for "

            f"dynamic quantized linear are qint8 and float16 got: {dtype}"

        )

        weight_observer(mod.weight)

        if dtype == torch.qint8:

            qweight = _quantize_weight(mod.weight.float(), weight_observer)

        elif dtype == torch.float16:

            qweight = mod.weight.float()

        else:

            raise RuntimeError(

                "Unsupported dtype specified for dynamic quantized Linear!"

            )

        qlinear = cls(mod.in_features, mod.out_features, dtype=dtype)

        qlinear.set_weight_bias(qweight, mod.bias)

        return qlinear



    @classmethod

    def from_reference(cls, ref_qlinear):                          

        

        qlinear = cls(

            ref_qlinear.in_features,

            ref_qlinear.out_features,

            dtype=ref_qlinear.weight_dtype,

        )

        qweight = ref_qlinear.get_quantized_weight()

        bias = ref_qlinear.bias

        qlinear.set_weight_bias(qweight, bias)

        return qlinear

