                          

import copy

from collections import OrderedDict

from typing import Any



from torch.ao.quantization.fake_quantize import FixedQParamsFakeQuantize

from torch.ao.quantization.observer import ObserverBase

from torch.ao.quantization.utils import Pattern





__all__ = [

    "get_default_fusion_patterns",

    "get_default_quant_patterns",

    "get_default_output_activation_post_process_map",

]



                                                                                      

QuantizeHandler = Any



                            

_DEFAULT_FUSION_PATTERNS: dict[Pattern, QuantizeHandler] = OrderedDict()





def _register_fusion_pattern(pattern):

    def insert(fn):

        _DEFAULT_FUSION_PATTERNS[pattern] = fn

        return fn



    return insert





def get_default_fusion_patterns() -> dict[Pattern, QuantizeHandler]:

    return copy.copy(_DEFAULT_FUSION_PATTERNS)





_DEFAULT_QUANTIZATION_PATTERNS: dict[Pattern, QuantizeHandler] = OrderedDict()



                                                                                                        

                              

                                                                                  

_DEFAULT_OUTPUT_FAKE_QUANTIZE_MAP: dict[Pattern, QuantizeHandler] = {}

_DEFAULT_OUTPUT_OBSERVER_MAP: dict[Pattern, QuantizeHandler] = {}





                                                       

def _register_quant_pattern(pattern, fixed_qparams_observer=None):

    def insert(fn):

        _DEFAULT_QUANTIZATION_PATTERNS[pattern] = fn

        if fixed_qparams_observer is not None:

            _DEFAULT_OUTPUT_FAKE_QUANTIZE_MAP[pattern] = (

                FixedQParamsFakeQuantize.with_args(observer=fixed_qparams_observer)

            )

            _DEFAULT_OUTPUT_OBSERVER_MAP[pattern] = fixed_qparams_observer

        return fn



    return insert





                                                   

def get_default_quant_patterns() -> dict[Pattern, QuantizeHandler]:

    return copy.copy(_DEFAULT_QUANTIZATION_PATTERNS)





                                                                  

                                                              

def get_default_output_activation_post_process_map(

    is_training,

) -> dict[Pattern, ObserverBase]:

    if is_training:

        return copy.copy(_DEFAULT_OUTPUT_FAKE_QUANTIZE_MAP)

    else:

        return copy.copy(_DEFAULT_OUTPUT_OBSERVER_MAP)





                                           

                                                                                    

                                   

                        

             

 





def _sorted_patterns_dict(

    patterns_dict: dict[Pattern, QuantizeHandler],

) -> dict[Pattern, QuantizeHandler]:

    



    def get_len(pattern):

        

        len = 0

        if isinstance(pattern, tuple):

            for item in pattern:

                len += get_len(item)

        else:

            len += 1

        return len



    return OrderedDict(

        sorted(

            patterns_dict.items(),

            key=lambda kv: -get_len(kv[0]) if isinstance(kv[0], tuple) else 1,

        )

    )

