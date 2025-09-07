import copy

import typing_extensions

import warnings

from typing import Any, Optional, Union



import torch

from torch.fx import GraphModule

from torch.fx.graph_module import _USER_PRESERVED_ATTRIBUTES_KEY



from .backend_config import BackendConfig, get_tensorrt_backend_config              

from .fx.convert import convert

from .fx.custom_config import ConvertCustomConfig, FuseCustomConfig, PrepareCustomConfig

from .fx.fuse import fuse              

from .fx.graph_module import ObservedGraphModule              

from .fx.prepare import prepare              

from .fx.tracer import QuantizationTracer, Scope, ScopeContextManager              

from .fx.utils import (              

    get_custom_module_class_keys,

    get_skipped_module_name_and_classes,

)

from .qconfig_mapping import QConfigMapping

from .utils import DEPRECATION_WARNING





def attach_preserved_attrs_to_model(

    model: Union[GraphModule, torch.nn.Module],

    preserved_attrs: dict[str, Any],

) -> None:

    

    model.meta[_USER_PRESERVED_ATTRIBUTES_KEY] = copy.copy(preserved_attrs)                                             

                                                                     

                                                                     

    for attr_name, attr in model.meta[_USER_PRESERVED_ATTRIBUTES_KEY].items():                                   

        setattr(model, attr_name, attr)





def _check_is_graph_module(model: torch.nn.Module) -> None:

    if not isinstance(model, GraphModule):

        raise ValueError(

            "input model must be a GraphModule, "

            + "Got type:"

            + str(type(model))

            + " Please make "

            + "sure to follow the tutorials."

        )





def _attach_meta_to_node_if_not_exist(model: GraphModule) -> None:

    

    for node in model.graph.nodes:

        if not hasattr(node, "meta"):

            node.meta = {}





def _swap_ff_with_fxff(model: torch.nn.Module) -> None:

    

    modules_to_swap = []

    for name, module in model.named_children():

        if isinstance(module, torch.ao.nn.quantized.FloatFunctional):

            modules_to_swap.append(name)

        else:

            _swap_ff_with_fxff(module)



    for name in modules_to_swap:

        del model._modules[name]

        model._modules[name] = torch.ao.nn.quantized.FXFloatFunctional()





def _fuse_fx(

    model: GraphModule,

    is_qat: bool,

    fuse_custom_config: Union[FuseCustomConfig, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    _check_is_graph_module(model)

    return fuse(model, is_qat, fuse_custom_config, backend_config)                          





def _prepare_fx(

    model: torch.nn.Module,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any]],

    is_qat: bool,

    example_inputs: tuple[Any, ...],

    prepare_custom_config: Union[PrepareCustomConfig, dict[str, Any], None] = None,

    _equalization_config: Optional[Union[QConfigMapping, dict[str, Any]]] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

    is_standalone_module: bool = False,

) -> GraphModule:

    

    if prepare_custom_config is None:

        prepare_custom_config = PrepareCustomConfig()

    if _equalization_config is None:

        _equalization_config = QConfigMapping()



    if isinstance(prepare_custom_config, dict):

        warnings.warn(

            "Passing a prepare_custom_config_dict to prepare is deprecated and will not be supported "

            "in a future version. Please pass in a PrepareCustomConfig instead.",

            FutureWarning,

            stacklevel=3,

        )

        prepare_custom_config = PrepareCustomConfig.from_dict(prepare_custom_config)



                                                 

    _swap_ff_with_fxff(model)



    skipped_module_names, skipped_module_classes = get_skipped_module_name_and_classes(

        prepare_custom_config, is_standalone_module

    )

    preserved_attr_names = prepare_custom_config.preserved_attributes

    preserved_attrs = {

        attr: getattr(model, attr)

        for attr in preserved_attr_names

        if hasattr(model, attr)

    }

                                  

    tracer = QuantizationTracer(skipped_module_names, skipped_module_classes)                          

    graph_module = GraphModule(model, tracer.trace(model))

    _attach_meta_to_node_if_not_exist(graph_module)



    fuse_custom_config = FuseCustomConfig().set_preserved_attributes(

        prepare_custom_config.preserved_attributes

    )

    graph_module = _fuse_fx(graph_module, is_qat, fuse_custom_config, backend_config)

    prepared = prepare(

        graph_module,

        qconfig_mapping,

        is_qat,

        tracer.node_name_to_scope,

        example_inputs=example_inputs,

        prepare_custom_config=prepare_custom_config,

        _equalization_config=_equalization_config,

        backend_config=backend_config,

        is_standalone_module=is_standalone_module,

    )                          



    attach_preserved_attrs_to_model(prepared, preserved_attrs)

    return prepared





def _prepare_standalone_module_fx(

    model: torch.nn.Module,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any]],

    is_qat: bool,

    example_inputs: tuple[Any, ...],

    prepare_custom_config: Union[PrepareCustomConfig, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    return _prepare_fx(

        model,

        qconfig_mapping,

        is_qat,

        example_inputs,

        prepare_custom_config,

        backend_config=backend_config,

        is_standalone_module=True,

    )





def fuse_fx(

    model: torch.nn.Module,

    fuse_custom_config: Union[FuseCustomConfig, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    if fuse_custom_config is None:

        fuse_custom_config = FuseCustomConfig()



    if isinstance(fuse_custom_config, dict):

        warnings.warn(

            "Passing a fuse_custom_config_dict to fuse is deprecated and will not be supported "

            "in a future version. Please pass in a FuseCustomConfig instead.",

            FutureWarning,

            stacklevel=2,

        )

        fuse_custom_config = FuseCustomConfig.from_dict(fuse_custom_config)



    torch._C._log_api_usage_once("quantization_api.quantize_fx.fuse_fx")

    preserved_attr_names = fuse_custom_config.preserved_attributes

    preserved_attrs = {

        attr: getattr(model, attr)

        for attr in preserved_attr_names

        if hasattr(model, attr)

    }



    graph_module = torch.fx.symbolic_trace(model)

    _attach_meta_to_node_if_not_exist(graph_module)

    graph_module = _fuse_fx(graph_module, False, fuse_custom_config, backend_config)



    attach_preserved_attrs_to_model(graph_module, preserved_attrs)

    return graph_module





@typing_extensions.deprecated(DEPRECATION_WARNING)

def prepare_fx(

    model: torch.nn.Module,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any]],

    example_inputs: tuple[Any, ...],

    prepare_custom_config: Union[PrepareCustomConfig, dict[str, Any], None] = None,

    _equalization_config: Optional[Union[QConfigMapping, dict[str, Any]]] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_fx.prepare_fx")

    return _prepare_fx(

        model,

        qconfig_mapping,

        False,          

        example_inputs,

        prepare_custom_config,

        _equalization_config,

        backend_config,

    )





@typing_extensions.deprecated(DEPRECATION_WARNING)

def prepare_qat_fx(

    model: torch.nn.Module,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any]],

    example_inputs: tuple[Any, ...],

    prepare_custom_config: Union[PrepareCustomConfig, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_fx.prepare_qat_fx")

    return _prepare_fx(

        model,

        qconfig_mapping,

        True,          

        example_inputs,

        prepare_custom_config,

        backend_config=backend_config,

    )





def _convert_fx(

    graph_module: GraphModule,

    is_reference: bool,

    convert_custom_config: Union[ConvertCustomConfig, dict[str, Any], None] = None,

    is_standalone_module: bool = False,

    _remove_qconfig: bool = True,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

    is_decomposed: bool = False,

    keep_original_weights: bool = False,

) -> GraphModule:

    

    if convert_custom_config is None:

        convert_custom_config = ConvertCustomConfig()



    if isinstance(convert_custom_config, dict):

        warnings.warn(

            "Passing a convert_custom_config_dict to convert is deprecated and will not be supported "

            "in a future version. Please pass in a ConvertCustomConfig instead.",

            FutureWarning,

            stacklevel=3,

        )

        convert_custom_config = ConvertCustomConfig.from_dict(convert_custom_config)



    _check_is_graph_module(graph_module)

    preserved_attr_names = convert_custom_config.preserved_attributes

    preserved_attrs = {

        attr: getattr(graph_module, attr)

        for attr in preserved_attr_names

        if hasattr(graph_module, attr)

    }



    quantized = convert(

        graph_module,

        is_reference,

        convert_custom_config,

        is_standalone_module,

        _remove_qconfig_flag=_remove_qconfig,

        qconfig_mapping=qconfig_mapping,

        backend_config=backend_config,

        is_decomposed=is_decomposed,

        keep_original_weights=keep_original_weights,

    )



    attach_preserved_attrs_to_model(quantized, preserved_attrs)

    return quantized





@typing_extensions.deprecated(DEPRECATION_WARNING)

def convert_fx(

    graph_module: GraphModule,

    convert_custom_config: Union[ConvertCustomConfig, dict[str, Any], None] = None,

    _remove_qconfig: bool = True,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

    keep_original_weights: bool = False,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_fx.convert_fx")

    return _convert_fx(

        graph_module,

        is_reference=False,

        convert_custom_config=convert_custom_config,

        _remove_qconfig=_remove_qconfig,

        qconfig_mapping=qconfig_mapping,

        backend_config=backend_config,

        keep_original_weights=keep_original_weights,

    )





def convert_to_reference_fx(

    graph_module: GraphModule,

    convert_custom_config: Union[ConvertCustomConfig, dict[str, Any], None] = None,

    _remove_qconfig: bool = True,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_fx.convert_to_reference_fx")

    return _convert_fx(

        graph_module,

        is_reference=True,

        convert_custom_config=convert_custom_config,

        _remove_qconfig=_remove_qconfig,

        qconfig_mapping=qconfig_mapping,

        backend_config=backend_config,

    )





def _convert_to_reference_decomposed_fx(

    graph_module: GraphModule,

    convert_custom_config: Union[ConvertCustomConfig, dict[str, Any], None] = None,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    torch._C._log_api_usage_once(

        "quantization_api.quantize_fx._convert_to_reference_decomposed_fx"

    )

    return _convert_fx(

        graph_module,

        is_reference=True,

        convert_custom_config=convert_custom_config,

        _remove_qconfig=False,

        qconfig_mapping=qconfig_mapping,

        backend_config=backend_config,

        is_decomposed=True,

    )





def _convert_standalone_module_fx(

    graph_module: GraphModule,

    is_reference: bool = False,

    convert_custom_config: Union[ConvertCustomConfig, dict[str, Any], None] = None,

) -> GraphModule:

    

    return _convert_fx(

        graph_module,

        is_reference,

        convert_custom_config,

        is_standalone_module=True,

    )

