                          

from typing import Any, Callable, Union



import torch

import torch.nn as nn

import torch.nn.functional as F

from torch.ao.quantization.fuser_method_mappings import _reverse2, _reverse3

from torch.ao.quantization.utils import Pattern



from .backend_config import BackendConfig, BackendPatternConfig, DTypeConfig





__all__ = [

    "get_pattern_to_dtype_configs",

    "get_qat_module_classes",

    "get_fused_module_classes",

    "get_pattern_to_input_type_to_index",

    "get_root_module_to_quantized_reference_module",

    "get_fuser_method_mapping",

    "get_module_to_qat_module",

    "get_fusion_pattern_to_root_node_getter",

    "get_fusion_pattern_to_extra_inputs_getter",

    "remove_boolean_dispatch_from_name",

    "pattern_to_human_readable",

    "entry_to_pretty_str",

]





def get_pattern_to_dtype_configs(

    backend_config: BackendConfig,

) -> dict[Pattern, list[DTypeConfig]]:

    pattern_to_dtype_configs: dict[Pattern, list[DTypeConfig]] = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        pattern_to_dtype_configs[pattern] = config.dtype_configs

    return pattern_to_dtype_configs





def get_qat_module_classes(backend_config: BackendConfig) -> tuple[type, ...]:

    qat_module_classes = [

        config.qat_module

        for config in backend_config.configs

        if config.qat_module is not None

    ]

    return tuple(set(qat_module_classes))





def get_fused_module_classes(backend_config: BackendConfig) -> tuple[type, ...]:

    fused_module_classes = [

        config.fused_module

        for config in backend_config.configs

        if config.fused_module is not None

    ]

    return tuple(set(fused_module_classes))





def get_pattern_to_input_type_to_index(

    backend_config: BackendConfig,

) -> dict[Pattern, dict[str, int]]:

    pattern_to_input_type_to_index: dict[Pattern, dict[str, int]] = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        pattern_to_input_type_to_index[pattern] = config._input_type_to_index

    return pattern_to_input_type_to_index





def get_root_module_to_quantized_reference_module(

    backend_config: BackendConfig,

) -> dict[type[torch.nn.Module], type[torch.nn.Module]]:

    mapping: dict[type[torch.nn.Module], type[torch.nn.Module]] = {}

    for config in backend_config.configs:

        if (

            config.root_module is not None

            and config.reference_quantized_module is not None

        ):

            mapping[config.root_module] = config.reference_quantized_module

    return mapping





def get_fuser_method_mapping(

    backend_config: BackendConfig,

) -> dict[Pattern, Union[nn.Sequential, Callable]]:

    fuser_method_mapping: dict[Pattern, Union[nn.Sequential, Callable]] = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        if config.fuser_method is not None:

                                                                                               

                                                                                                  

                                                                       

            fuser_method = _get_fuser_method_in_reversed_nested_tuple_format(config)

            fuser_method_mapping[pattern] = fuser_method

    return fuser_method_mapping





def get_module_to_qat_module(

    backend_config: BackendConfig,

) -> dict[Pattern, type[torch.nn.Module]]:

    module_to_qat_module: dict[Pattern, type[torch.nn.Module]] = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        if config.qat_module is not None:

            module_to_qat_module[pattern] = config.qat_module

    return module_to_qat_module





def get_fusion_pattern_to_root_node_getter(

    backend_config: BackendConfig,

) -> dict[Pattern, Callable]:

    

    root_node_getter_mapping: dict[Pattern, Callable] = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        if config._root_node_getter is not None:

            root_node_getter_mapping[pattern] = config._root_node_getter

    return root_node_getter_mapping





def get_fusion_pattern_to_extra_inputs_getter(

    backend_config: BackendConfig,

) -> dict[Pattern, Callable]:

    

    extra_inputs_getter_mapping: dict[Pattern, Callable] = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        if config._extra_inputs_getter is not None:

            extra_inputs_getter_mapping[pattern] = config._extra_inputs_getter

    return extra_inputs_getter_mapping





def remove_boolean_dispatch_from_name(p) -> Any:

    

    if p is F.fractional_max_pool2d:

        return "torch.nn.functional.fractional_max_pool2d"

    elif p is F.fractional_max_pool3d:

        return "torch.nn.functional.fractional_max_pool3d"

    elif p is F.max_pool1d:

        return "torch.nn.functional.max_pool1d"

    elif p is F.max_pool2d:

        return "torch.nn.functional.max_pool2d"

    elif p is F.max_pool3d:

        return "torch.nn.functional.max_pool3d"

    elif p is F.adaptive_max_pool1d:

        return "torch.nn.functional.adaptive_max_pool1d"

    elif p is F.adaptive_max_pool2d:

        return "torch.nn.functional.adaptive_max_pool2d"

    elif p is F.adaptive_max_pool3d:

        return "torch.nn.functional.adaptive_max_pool3d"

    assert "boolean_dispatch" not in str(p), (

        f"{p} does not have a human readable representation in "

        + "quantization documentation"

    )

    return p





def pattern_to_human_readable(p) -> Any:

    if isinstance(p, tuple):

                                  

        return tuple(pattern_to_human_readable(inner_p) for inner_p in p)

    elif isinstance(p, str):

                                                 

        return p

    else:

        p = remove_boolean_dispatch_from_name(p)

        return p





                                                                                   

                                    

def entry_to_pretty_str(entry) -> str:

    

    s = "{\n"



                                     

    if "pattern" in entry:

        pattern_str = pattern_to_human_readable(entry["pattern"])



        s += f"  'pattern': {pattern_str},\n"



                                                          

    if "dtype_configs" in entry:

        s += "  'dtype_configs': [\n"

        for dtype_config in entry["dtype_configs"]:

            s += "    {\n"

            for k, v in dtype_config.items():

                s += f"      '{k}': {v},\n"

            s += "    },\n"

        s += "  ],\n"



                                                                                

    if "num_tensor_args_to_observation_type" in entry:

        s += "  'num_tensor_args_to_observation_type': {\n"

        for k, v in entry["num_tensor_args_to_observation_type"].items():

            s += f"    {k}: {v},\n"

        s += "  },\n"



                                 

    custom_handled_fields = [

        "pattern",

        "dtype_configs",

        "num_tensor_args_to_observation_type",

    ]

    for field_name in entry:

        if field_name in custom_handled_fields:

            continue

        s += f"  '{field_name}': {entry[field_name]},\n"



    s += "}"

    return s





def _get_pattern_in_reversed_nested_tuple_format(

    config: BackendPatternConfig,

) -> Pattern:

    

    if config._pattern_complex_format is not None:

        return config._pattern_complex_format

    if config.pattern is None:

        raise ValueError(

            "Either 'pattern' or 'pattern_complex_format' must be specified"

        )

    if not isinstance(config.pattern, tuple):

        return config.pattern



                                                                      

    if len(config.pattern) == 2:

        (a, b) = config.pattern

        return (b, a)

    elif len(config.pattern) == 3:

        (a, b, c) = config.pattern

        return (c, (b, a))

    else:

        raise ValueError("Expected a tuple with 2 or 3 elements, got: ", config.pattern)





def _get_fuser_method_in_reversed_nested_tuple_format(

    config: BackendPatternConfig,

) -> Callable:

    

    assert config.fuser_method is not None

    if config._pattern_complex_format is not None:

        return config.fuser_method

    if not isinstance(config.pattern, tuple):

        raise ValueError("Expected pattern to be a tuple, got: ", config.pattern)



                                                                      

    if len(config.pattern) == 2:

        return _reverse2(config.fuser_method)

    elif len(config.pattern) == 3:

        return _reverse3(config.fuser_method)

    else:

        raise ValueError("Expected a tuple with 2 or 3 elements, got: ", config.pattern)

