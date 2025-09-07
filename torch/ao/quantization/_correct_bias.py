                          

import torch

import torch.ao.nn.quantized as nnq

import torch.ao.ns._numeric_suite as ns

import torch.ao.quantization

import torch.nn as nn





__all__ = [

    "get_module",

    "parent_child_names",

    "get_param",

    "MeanShadowLogger",

    "bias_correction",

]



_supported_modules = {nn.Linear, nn.Conv2d}

_supported_modules_quantized = {nnq.Linear, nnq.Conv2d}





def get_module(model, name):

    

    return dict(model.named_modules())[name]





def parent_child_names(name):

    

    split_name = name.rsplit(".", 1)

    if len(split_name) == 1:

        return "", split_name[0]

    else:

        return split_name[0], split_name[1]





def get_param(module, attr):

    

    param = getattr(module, attr, None)

    if callable(param):

        return param()

    else:

        return param





class MeanShadowLogger(ns.Logger):

    



    def __init__(self):

        

        super().__init__()

        self.stats["float"] = None

        self.stats["quantized"] = None

        self.count = 0

        self.float_sum = None

        self.quant_sum = None



    def forward(self, x, y):                          

        

        if x.is_quantized:

            x = x.dequantize()



        self.count += 1

        if self.stats["quantized"] is None:

            self.stats["quantized"] = x

            self.quant_sum = x

        else:

            self.quant_sum += x

            self.stats["quantized"] = self.quant_sum / self.count



        if self.stats["float"] is None:

            self.stats["float"] = y

            self.float_sum = y

        else:

            self.float_sum += y

            self.stats["float"] = self.float_sum / self.count



    def clear(self):

        self.stats["float"] = None

        self.stats["quantized"] = None

        self.count = 0

        self.float_sum = None

        self.quant_sum = None





def bias_correction(

    float_model,

    quantized_model,

    img_data,

    target_modules=_supported_modules_quantized,

    neval_batches=None,

):

    

    ns.prepare_model_with_stubs(

        float_model, quantized_model, _supported_modules, MeanShadowLogger

    )



    uncorrected_modules = {

        name: submodule

        for name, submodule in quantized_model.named_modules()

        if type(submodule) in target_modules

    }



    for uncorrected_module in uncorrected_modules:

        quantized_submodule = get_module(quantized_model, uncorrected_module)

        bias = get_param(quantized_submodule, "bias")

        if bias is not None:

            for count, data in enumerate(img_data, start=1):

                quantized_model(data[0])

                if count == neval_batches:

                    break

            ob_dict = ns.get_logger_dict(quantized_model)

            parent_name, _ = parent_child_names(uncorrected_module)



            float_data = ob_dict[parent_name + ".stats"]["float"]

            quant_data = ob_dict[parent_name + ".stats"]["quantized"]



                                     

            quantization_error = quant_data - float_data

            dims = list(range(quantization_error.dim()))

                                                                                    

            dims.remove(1)

            expected_error = torch.mean(quantization_error, dims)



            updated_bias = bias.data - expected_error



            bias.data = updated_bias



                                                      

            for name, submodule in quantized_model.named_modules():

                if isinstance(submodule, MeanShadowLogger):

                    submodule.clear()

