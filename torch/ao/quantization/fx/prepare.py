                          

import copy

import warnings

from dataclasses import asdict

from typing import Any, Optional, Union



import torch

from torch._subclasses import FakeTensor

from torch.ao.quantization import (

    _DerivedObserverOrFakeQuantize,

    FixedQParamsFakeQuantize,

    FixedQParamsObserver,

    ObserverBase,

    ObserverOrFakeQuantize,

    PlaceholderObserver,

)

from torch.ao.quantization.backend_config import (

    BackendConfig,

    DTypeConfig,

    get_native_backend_config,

)

from torch.ao.quantization.backend_config.utils import (

    get_fusion_pattern_to_root_node_getter,

    get_module_to_qat_module,

    get_pattern_to_dtype_configs,

)

from torch.ao.quantization.observer import _is_activation_post_process, _PartialWrapper

from torch.ao.quantization.qconfig import _is_reuse_input_qconfig, QConfigAny

from torch.ao.quantization.qconfig_mapping import QConfigMapping

from torch.ao.quantization.quantize import convert, propagate_qconfig_

from torch.ao.quantization.quantizer import (

    DerivedQuantizationSpec,

    EdgeOrNode,

    FixedQParamsQuantizationSpec,

    QuantizationSpec,

    QuantizationSpecBase,

    SharedQuantizationSpec,

)

from torch.ao.quantization.utils import (

    _parent_name,

    get_qconfig_dtypes,

    get_swapped_custom_module_class,

    NodePattern,

    Pattern,

)

from torch.fx import GraphModule

from torch.fx.graph import Graph, Node

from torch.fx.node import Argument



from ._equalize import is_equalization_observer, node_supports_equalization

from .custom_config import PrepareCustomConfig, StandaloneModuleConfigEntry

from .match_utils import _find_matches, _MatchResultWithQConfig

from .pattern_utils import _sorted_patterns_dict

from .qconfig_mapping_utils import (

    _generate_node_name_to_qconfig,

    _get_flattened_qconfig_dict,

    _update_qconfig_for_fusion,

    _update_qconfig_for_qat,

)

from .quantize_handler import (

    _default_root_node_getter,

    _get_pattern_to_quantize_handlers,

    QuantizeHandler,

)

from .utils import (

    _insert_dequant_stubs_for_custom_module_lstm_output,

    _is_custom_module_lstm,

    _maybe_get_custom_module_lstm_from_node_arg,

    _qconfig_satisfies_dtype_config_constraints,

    all_node_args_have_no_tensors,

    assert_and_get_unique_device,

    get_custom_module_class_keys,

    get_new_attr_name_with_prefix,

    get_non_observable_arg_indexes_and_types,

    node_arg_is_bias,

    node_arg_is_weight,

    NON_QUANTIZABLE_WEIGHT_OPS,

    ObservedGraphModuleAttrs,

)





__all__ = [

    "insert_observers_for_model",

    "prepare",

    "propagate_dtypes_for_known_nodes",

]





                                        

_DO_NOT_OBS_DTYPE_LIST = [int, float, torch.bool, None]

_OBS_DTYPE_LIST = [

    torch.quint8,

    torch.qint8,

    torch.qint32,

    torch.float16,

    torch.uint8,

    torch.int8,

    torch.int16,

    torch.int32,

    torch.float8_e5m2,

    torch.float8_e4m3fn,

]



_DEFAULT_FP32_OBS_OR_FQ_CTR = PlaceholderObserver.with_args(dtype=torch.float)



                                                                    

                                                        

_DEFAULT_FP32_QCONFIG_FOR_TARGET_DTYPE_INFO = {

    "input_act_obs_or_fq_ctr": torch.ao.quantization.qconfig._default_fp32_placeholder_qconfig.activation,

    "output_act_obs_or_fq_ctr": torch.ao.quantization.qconfig._default_fp32_placeholder_qconfig.activation,

}



_DEFAULT_QUINT8_QCONFIG_FOR_TARGET_DTYPE_INFO = {

    "input_act_obs_or_fq_ctr": torch.ao.quantization.qconfig._default_quint8_placeholder_qconfig.activation,

    "output_act_obs_or_fq_ctr": torch.ao.quantization.qconfig._default_quint8_placeholder_qconfig.activation,

}





def _get_observer_kwargs(

    quant_spec: Union[QuantizationSpec, FixedQParamsQuantizationSpec],

):

    kwargs_dict = asdict(quant_spec)

    return copy.deepcopy(kwargs_dict)





def _get_qspec_for_arg(

    arg: Node,

    input_qspec_map: dict[Node, QuantizationSpecBase],

    named_modules: dict[str, torch.nn.Module],

) -> Optional[QuantizationSpecBase]:

    while _is_activation_post_process_node(arg, named_modules):

        arg = arg.args[0]                            

    return input_qspec_map.get(arg, None)





def _create_obs_or_fq_from_qspec(

    quantization_spec: Optional[QuantizationSpecBase],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

):

    

    if quantization_spec is None:

        return None

    if isinstance(quantization_spec, SharedQuantizationSpec):

        edge_or_node = quantization_spec.edge_or_node

        assert edge_or_node in obs_or_fq_map, (

            "please make sure only refer to edge or node that has "

            f"observer/fake_quant inserted: '{edge_or_node}' not in\n{obs_or_fq_map.keys()}"

        )

        return obs_or_fq_map[edge_or_node]

    elif isinstance(quantization_spec, DerivedQuantizationSpec):

                                                                   

        kwargs = {

            "dtype": quantization_spec.dtype,

            "derive_qparams_fn": quantization_spec.derive_qparams_fn,

            "quant_min": quantization_spec.quant_min,

            "quant_max": quantization_spec.quant_max,

            "qscheme": quantization_spec.qscheme,

            "ch_axis": quantization_spec.ch_axis,

        }

        edge_or_nodes = quantization_spec.derived_from

        obs_or_fqs = [obs_or_fq_map[k] for k in edge_or_nodes]

        kwargs["obs_or_fqs"] = obs_or_fqs

        return _DerivedObserverOrFakeQuantize.with_args(**kwargs)()

    elif isinstance(quantization_spec, FixedQParamsQuantizationSpec):

        kwargs = _get_observer_kwargs(quantization_spec)

        observer_ctr = FixedQParamsObserver.with_args(**kwargs)

        if is_qat:

            return FixedQParamsFakeQuantize.with_args(observer=observer_ctr)()

        else:

            return observer_ctr()



    assert isinstance(quantization_spec, QuantizationSpec)

    observer_or_fake_quant_ctr = quantization_spec.observer_or_fake_quant_ctr

    kwargs = _get_observer_kwargs(quantization_spec)

    kwargs.pop("observer_or_fake_quant_ctr")

                                                             

                                              

    obs_or_fq_class = observer_or_fake_quant_ctr

    if isinstance(observer_or_fake_quant_ctr, _PartialWrapper):

        obs_or_fq_class = observer_or_fake_quant_ctr.p.func                                        

    if "PerChannel" not in obs_or_fq_class.__name__:                                      

        kwargs.pop("ch_axis")

    return observer_or_fake_quant_ctr.with_args(**kwargs)()





def _needs_obs_or_fq(

    prev_output_dtype: Any,

    prev_output_is_dynamic: bool,

    cur_target_dtype: Any,

    cur_target_is_dynamic: bool,

    reuse_input_obs_or_fq: bool,

    is_zeroth_arg: bool = False,

) -> bool:

    



                                                                                 

                                                               

    if cur_target_is_dynamic:

        assert cur_target_dtype in _OBS_DTYPE_LIST, (

            f"Expected cur_target_dtype to be torch.float, but got: {cur_target_dtype}"

        )

        assert prev_output_dtype not in _DO_NOT_OBS_DTYPE_LIST

        return is_zeroth_arg

    if reuse_input_obs_or_fq:

        return False

                              

    if cur_target_dtype in _OBS_DTYPE_LIST:

        return (

            prev_output_dtype in _OBS_DTYPE_LIST + [torch.float]

            and cur_target_dtype != prev_output_dtype

        )



                                                     

    return False





def _is_activation_post_process_node(

    node: Node, named_modules: dict[str, torch.nn.Module]

) -> bool:

    return (

        isinstance(node, torch.fx.Node)

        and node.op == "call_module"

        and _is_activation_post_process(named_modules[str(node.target)])

    )





def _get_dtype_and_is_dynamic(

    obs_or_fq: Optional[ObserverOrFakeQuantize],

) -> tuple[Optional[torch.dtype], bool]:

    

                                                                                             

    if obs_or_fq is None:

        return None, False

    else:

        return obs_or_fq.dtype, getattr(obs_or_fq, "is_dynamic", False)                              





def _is_input_arg_dtype_supported_by_backend(

    arg: Argument,

    node: Node,

    qconfig: QConfigAny,

    dtype_config: DTypeConfig,

    backend_config: BackendConfig,

) -> bool:

    

    if isinstance(arg, (list, tuple)):

        return all(

            _is_input_arg_dtype_supported_by_backend(

                a, node, qconfig, dtype_config, backend_config

            )

            for a in arg

        )

    if not isinstance(arg, Node):

        return True

                                               

    is_weight = node_arg_is_weight(node, arg)

    is_bias = node_arg_is_bias(node, arg)

    is_activation = not is_weight and not is_bias

    if is_activation:

        input_act_obs_or_fq_ctr = node.meta["target_dtype_info"].get(

            "input_act_obs_or_fq_ctr"

        )

        input_act_obs_or_fq = (

            input_act_obs_or_fq_ctr() if input_act_obs_or_fq_ctr else None

        )

        qconfig_dtype, qconfig_is_dynamic = _get_dtype_and_is_dynamic(

            input_act_obs_or_fq

        )

                                                                       

                                                                          

        return (dtype_config.input_dtype is None) or (

            dtype_config.input_dtype == qconfig_dtype

            and bool(dtype_config.is_dynamic) == bool(qconfig_is_dynamic)

            and _qconfig_satisfies_dtype_config_constraints(

                qconfig, dtype_config.input_dtype_with_constraints

            )

        )

    elif is_weight:

                                                                                           

        weight_obs_or_fq_ctr = node.meta["target_dtype_info"].get(

            "weight_obs_or_fq_ctr", None

        )

        weight_obs_or_fq = weight_obs_or_fq_ctr() if weight_obs_or_fq_ctr else None

        qconfig_weight_dtype, _ = _get_dtype_and_is_dynamic(weight_obs_or_fq)

        backend_config_weight_dtype = dtype_config.weight_dtype

        dtype_matches = qconfig_weight_dtype == backend_config_weight_dtype

        qconfig_satisfies_constraints = _qconfig_satisfies_dtype_config_constraints(

            qconfig, dtype_config.weight_dtype_with_constraints, is_activation=False

        )

        return backend_config_weight_dtype is None or (

            dtype_matches and qconfig_satisfies_constraints

        )

    else:        

                                                                                           

        bias_obs_or_fq_ctr = node.meta["target_dtype_info"].get(

            "bias_obs_or_fq_ctr", None

        )

        bias_obs_or_fq = bias_obs_or_fq_ctr() if bias_obs_or_fq_ctr else None

        qconfig_bias_dtype, _ = _get_dtype_and_is_dynamic(bias_obs_or_fq)

        backend_config_bias_dtype = dtype_config.bias_dtype

        return (

            backend_config_bias_dtype is None

            or qconfig_bias_dtype == backend_config_bias_dtype

        )





def _is_output_dtype_supported_by_backend(

    node: Node,

    qconfig: QConfigAny,

    dtype_config: DTypeConfig,

) -> bool:

    

                                                                                       

    backend_config_output_dtype = dtype_config.output_dtype

                                                                                                           

                                                    

    qconfig_output_dtype = None

    output_act_obs_or_fq_ctr = node.meta["target_dtype_info"].get(

        "output_act_obs_or_fq_ctr", _DEFAULT_FP32_OBS_OR_FQ_CTR

    )

    output_act_obs_or_fq = (

        output_act_obs_or_fq_ctr() if output_act_obs_or_fq_ctr else None

    )

    qconfig_output_dtype, qconfig_output_is_dynamic = _get_dtype_and_is_dynamic(

        output_act_obs_or_fq

    )

                                                                                   

                                                                                    

                                                                                    

                                            

    if qconfig_output_is_dynamic:

        qconfig_output_dtype = torch.float32

    dtype_matches = qconfig_output_dtype == backend_config_output_dtype

    qconfig_satisfies_constraints = _qconfig_satisfies_dtype_config_constraints(

        qconfig, dtype_config.output_dtype_with_constraints

    )

    return backend_config_output_dtype is None or (

        dtype_matches and qconfig_satisfies_constraints

    )





def _is_observer_in_same_graph(

    node: Node,

    named_modules: dict[str, torch.nn.Module],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat,

):

    

    node_output_dtype = _get_arg_target_dtype_as_output(

        node, named_modules, obs_or_fq_map, is_qat

    )

    if len(node.args) > 0 and isinstance(node.args[0], Node):

        if (

            node_output_dtype in [torch.quint8, torch.uint8]

            and node.args[0].op == "placeholder"

        ):

            return False

    return True





def _is_pattern_dtype_config_and_qconfig_supported_by_backend(

    pattern: Optional[Pattern],

    matched_node_pattern: Optional[list[Node]],

    qconfig: QConfigAny,

    backend_config: BackendConfig,

) -> bool:

    

    if backend_config is None or pattern is None:

        return True

    assert matched_node_pattern is not None and len(matched_node_pattern) >= 1

    pattern_to_dtype_configs = get_pattern_to_dtype_configs(backend_config)

    dtype_configs: list[DTypeConfig] = pattern_to_dtype_configs.get(pattern, [])

    pattern_to_root_node_getter = get_fusion_pattern_to_root_node_getter(backend_config)



    root_node_getter = pattern_to_root_node_getter.get(

        pattern, _default_root_node_getter

    )

    root_node = root_node_getter(matched_node_pattern)

    input_node = root_node

    output_node = matched_node_pattern[0]

    for dtype_config in dtype_configs:

                                          

        supported = True

        for arg in list(input_node.args) + list(input_node.kwargs.values()):

            supported = supported and _is_input_arg_dtype_supported_by_backend(

                arg, input_node, qconfig, dtype_config, backend_config

            )

                                            

        supported = supported and _is_output_dtype_supported_by_backend(

            output_node, qconfig, dtype_config

        )

        if supported:

            return True

    return False





def _get_standalone_module_configs(

    node: Node,

    named_modules: dict[str, torch.nn.Module],

    prepare_custom_config: PrepareCustomConfig,

    parent_qconfig: QConfigAny,

    parent_backend_config: Optional[BackendConfig],

) -> tuple[

    QConfigMapping, tuple[Any, ...], PrepareCustomConfig, Optional[BackendConfig]

]:

    

    module_name = str(node.target)

    module_type = type(named_modules[module_name])                       

                                                 

    config_entry = StandaloneModuleConfigEntry(None, (), None, None)

    config_entry = prepare_custom_config.standalone_module_classes.get(

        module_type, config_entry

    )

    config_entry = prepare_custom_config.standalone_module_names.get(

        module_name, config_entry

    )

                                                                                 

    qconfig_mapping = config_entry.qconfig_mapping or QConfigMapping().set_global(

        parent_qconfig

    )

    example_inputs = config_entry.example_inputs

    prepare_custom_config = config_entry.prepare_custom_config or PrepareCustomConfig()

    backend_config = config_entry.backend_config or parent_backend_config

    return (qconfig_mapping, example_inputs, prepare_custom_config, backend_config)





def _qat_swap_modules(

    root: torch.nn.Module, module_to_qat_module: dict[Pattern, type[torch.nn.Module]]

) -> None:

    convert(root, mapping=module_to_qat_module, inplace=True, remove_qconfig=False)





def _add_matched_node_name_to_set(matched_node_pattern: NodePattern, s: set[str]):

    if isinstance(matched_node_pattern, Node):

        s.add(matched_node_pattern.name)

    elif isinstance(matched_node_pattern, (list, tuple)):

        for maybe_node in matched_node_pattern:

            _add_matched_node_name_to_set(maybe_node, s)





def _insert_obs_or_fq(

    node: Node,

    obs_or_fq: ObserverOrFakeQuantize,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

) -> Node:

    

    model_device = assert_and_get_unique_device(model)

    if model_device:

        obs_or_fq.to(model_device)

                                       

    if is_equalization_observer(obs_or_fq):

        prefix = node.name + "_equalization_process_"

    else:

        prefix = "activation_post_process_"

    get_new_obs_or_fq_name = get_new_attr_name_with_prefix(prefix)

    obs_or_fq_name = get_new_obs_or_fq_name(model)

    setattr(model, obs_or_fq_name, obs_or_fq)

    named_modules[obs_or_fq_name] = obs_or_fq

    with graph.inserting_after(node):

        new_obs = graph.create_node("call_module", obs_or_fq_name, (node,), {})

    return new_obs





def _set_target_dtype_info_for_matched_node_pattern(

    matched_node_pattern: NodePattern,

    last_node: Node,

    qconfig: QConfigAny,

    qhandler: Optional[QuantizeHandler],

    backend_config: BackendConfig,

    named_modules: dict[str, torch.nn.Module],

    cache_for_no_tensor_check: dict[Node, bool],

    processed_nodes: set[Node],

) -> None:

    

    if isinstance(matched_node_pattern, (list, tuple)):

        for node_pattern in matched_node_pattern:

            _set_target_dtype_info_for_matched_node_pattern(

                node_pattern,

                last_node,

                qconfig,

                qhandler,

                backend_config,

                named_modules,

                cache_for_no_tensor_check,

                processed_nodes,

            )



                                                             

                                                                          

    elif isinstance(matched_node_pattern, Node):

                  

        assert isinstance(matched_node_pattern, Node)

        node = matched_node_pattern

        if node in processed_nodes:

            return

        processed_nodes.add(node)



        if qconfig is None:

            return

                                                                                    

                                                                                                           

                                                                                                

                                                                  

                                                                                    

                                

        target_dtype_info: dict[str, Any] = _get_target_activation_dtype_for_node(

            node,

            qconfig,

            qhandler,

            named_modules,

            backend_config,

            cache_for_no_tensor_check,

        )

        node.meta["target_dtype_info"] = target_dtype_info





def _get_target_activation_dtype_for_node(

    node: Node,

    qconfig: QConfigAny,

    qhandler: Optional[QuantizeHandler],

    named_modules: dict[str, torch.nn.Module],

    backend_config: BackendConfig,

    cache_for_no_tensor_check: dict[Node, bool],

) -> dict[str, Any]:

    

    args_have_no_tensors = all_node_args_have_no_tensors(

        node, named_modules, cache_for_no_tensor_check

    )

    if args_have_no_tensors:

        return {

            "input_act_obs_or_fq_ctr": None,

            "output_act_obs_or_fq_ctr": None,

        }

                                                              

    if qconfig is not None:

        act_dtype, weight_dtype, input_act_is_dynamic = get_qconfig_dtypes(qconfig)



                                                              

                                                              

                                                               

                                                                

                                                   

                                                             

                                  

        bias_dtype = (

            torch.float16

            if (

                act_dtype == torch.float16

                and weight_dtype == torch.float16

                and (not input_act_is_dynamic)

            )

            else torch.float

        )



        is_general_tensor_value_op = (

            qhandler is not None and qhandler.is_general_tensor_value_op()

        )



        _is_standalone_module = qhandler is not None and qhandler.is_standalone_module()



        weight_index = None

        if (

            isinstance(node, Node)

            and node.op == "call_function"

            and node.target in backend_config._pattern_complex_format_to_config

        ):

            weight_index = backend_config._pattern_complex_format_to_config[

                node.target

            ]._input_type_to_index.get("weight")



        bias_index = None

        if (

            isinstance(node, Node)

            and node.op == "call_function"

            and node.target in backend_config._pattern_complex_format_to_config

        ):

            bias_index = backend_config._pattern_complex_format_to_config[

                node.target

            ]._input_type_to_index.get("bias")



        return {

            "input_act_obs_or_fq_ctr": qconfig.activation,

            "weight_obs_or_fq_ctr": qconfig.weight,

            "bias_obs_or_fq_ctr": PlaceholderObserver.with_args(dtype=bias_dtype),

            "weight_index": weight_index,

            "bias_index": bias_index,

            "output_act_obs_or_fq_ctr": qconfig.activation,

            "reuse_input_obs_or_fq": _is_reuse_input_qconfig(qconfig),

            "input_output_share_observers": is_general_tensor_value_op,

            "_is_standalone_module": _is_standalone_module,

        }

    return copy.copy(_DEFAULT_FP32_QCONFIG_FOR_TARGET_DTYPE_INFO)





def _get_output_act_obs_or_fq(

    arg: Node,

    named_modules: dict[str, torch.nn.Module],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> Optional[ObserverOrFakeQuantize]:

    

    assert isinstance(arg, Node)

    if "quantization_annotation" in arg.meta:

        return _create_obs_or_fq_from_qspec(

            arg.meta["quantization_annotation"].output_qspec, obs_or_fq_map, is_qat

        )



                                                                                              

                                                                                         

                                                                                        

                                                                                               

                                                                                             

    custom_module_lstm_node = _maybe_get_custom_module_lstm_from_node_arg(

        arg, named_modules

    )

    output_act_obs_or_fq_ctr = None

    if custom_module_lstm_node is not None:

        output_act_obs_or_fq_ctr = custom_module_lstm_node.meta["target_dtype_info"][

            "output_act_obs_or_fq_ctr"

        ]

        output_act_obs_or_fq = (

            output_act_obs_or_fq_ctr() if output_act_obs_or_fq_ctr else None

        )

    elif _is_activation_post_process_node(arg, named_modules):

        observed_arg = arg.args[0]

        assert isinstance(observed_arg, Node), (

            "Currently we only support observing Node"

        )

        if "quantization_annotation" in observed_arg.meta:

            output_act_obs_or_fq = _create_obs_or_fq_from_qspec(

                observed_arg.meta["quantization_annotation"].output_qspec,

                obs_or_fq_map,

                is_qat,

            )

        else:

            assert "target_dtype_info" in observed_arg.meta

            output_act_obs_or_fq_ctr = observed_arg.meta["target_dtype_info"][

                "output_act_obs_or_fq_ctr"

            ]

            output_act_obs_or_fq = (

                output_act_obs_or_fq_ctr() if output_act_obs_or_fq_ctr else None

            )

    else:

        if "target_dtype_info" in arg.meta:

            output_act_obs_or_fq_ctr = arg.meta["target_dtype_info"].get(

                "output_act_obs_or_fq_ctr", _DEFAULT_FP32_OBS_OR_FQ_CTR

            )

        else:

            output_act_obs_or_fq_ctr = _DEFAULT_FP32_OBS_OR_FQ_CTR

        output_act_obs_or_fq = (

            output_act_obs_or_fq_ctr() if output_act_obs_or_fq_ctr else None

        )



    return output_act_obs_or_fq





def _get_arg_target_dtype_as_output(

    arg: Node,

    named_modules: dict[str, torch.nn.Module],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> Optional[torch.dtype]:

    arg_as_output_act_obs_or_fq = _get_output_act_obs_or_fq(

        arg, named_modules, obs_or_fq_map, is_qat

    )

    arg_as_output_target_dtype, _ = _get_dtype_and_is_dynamic(

        arg_as_output_act_obs_or_fq

    )

    return arg_as_output_target_dtype





def _get_arg_as_input_act_obs_or_fq(

    arg: Node,

    node: Node,

    named_modules: dict[str, torch.nn.Module],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> Optional[ObserverOrFakeQuantize]:

    

    assert isinstance(arg, Node)

                                                                          

                                                                                             

                              

                         

     

                                                   

                                                                                                                       

     

    if "quantization_annotation" in node.meta:

        input_qspec_map = node.meta["quantization_annotation"].input_qspec_map

        input_arg_qspec = _get_qspec_for_arg(arg, input_qspec_map, named_modules)

        if input_arg_qspec is None:

            input_arg_obs_or_fq = _DEFAULT_FP32_OBS_OR_FQ_CTR()

        else:

            input_arg_obs_or_fq = _create_obs_or_fq_from_qspec(

                input_arg_qspec, obs_or_fq_map, is_qat

            )

        return input_arg_obs_or_fq



                                                                                     

                    

    is_weight = node_arg_is_weight(node, arg)

    is_bias = node_arg_is_bias(node, arg)

    is_activation = not is_weight and not is_bias

    obs_or_fq_ctr = None

    if is_activation:

        obs_or_fq_ctr = node.meta["target_dtype_info"].get(

            "input_act_obs_or_fq_ctr", _DEFAULT_FP32_OBS_OR_FQ_CTR

        )

    elif is_weight:

        if node.target not in NON_QUANTIZABLE_WEIGHT_OPS:

            obs_or_fq_ctr = node.meta["target_dtype_info"].get(

                "weight_obs_or_fq_ctr", _DEFAULT_FP32_OBS_OR_FQ_CTR

            )

    else:

        obs_or_fq_ctr = node.meta["target_dtype_info"].get(

            "bias_obs_or_fq_ctr", _DEFAULT_FP32_OBS_OR_FQ_CTR

        )

    return obs_or_fq_ctr() if obs_or_fq_ctr else None





def _maybe_insert_input_observer_for_arg_or_kwarg(

    node: Union[Node, Any],

    arg: Argument,

    qconfig: QConfigAny,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

    qhandler: Optional[QuantizeHandler],

    prepare_custom_config: PrepareCustomConfig,

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

    backend_config: Optional[BackendConfig] = None,

) -> Argument:

    

                                          

                               

    if isinstance(arg, (list, tuple)):

        new_arg_to_return = []

        for inner_arg in arg:

            new_inner_arg = _maybe_insert_input_observer_for_arg_or_kwarg(

                node,

                inner_arg,

                qconfig,

                model,

                named_modules,

                graph,

                qhandler,

                prepare_custom_config,

                obs_or_fq_map,

                is_qat,

                backend_config,

            )

            new_arg_to_return.append(new_inner_arg)

        return type(arg)(new_arg_to_return)



    if not isinstance(arg, Node):

        return arg

    assert isinstance(arg, Node)

                           

    new_arg = arg



    is_standalone_module = qhandler is not None and qhandler.is_standalone_module()

                                            

    if not is_standalone_module:

                                                                                  

                       

                                                                



        if "quantization_annotation" in node.meta:

            reuse_input_obs_or_fq = node.meta[

                "quantization_annotation"

            ]._reuse_input_obs_or_fq

        else:

            assert "target_dtype_info" in node.meta

                                                                          

                                                           

            target_dtype_info = node.meta["target_dtype_info"]

                                                                             

                                                                                          

            reuse_input_obs_or_fq = target_dtype_info.get(

                "reuse_input_obs_or_fq", False

            )

        arg_as_input_act_obs_or_fq = _get_arg_as_input_act_obs_or_fq(

            arg, node, named_modules, obs_or_fq_map, is_qat

        )

        (

            arg_as_input_target_dtype,

            arg_as_input_target_is_dynamic,

        ) = _get_dtype_and_is_dynamic(arg_as_input_act_obs_or_fq)



        arg_as_output_act_obs_or_fq = _get_output_act_obs_or_fq(

            arg, named_modules, obs_or_fq_map, is_qat

        )

        (

            arg_as_output_target_dtype,

            arg_as_output_target_is_dynamic,

        ) = _get_dtype_and_is_dynamic(arg_as_output_act_obs_or_fq)



        needs_obs_or_fq = _needs_obs_or_fq(

            arg_as_output_target_dtype,

            arg_as_output_target_is_dynamic,

            arg_as_input_target_dtype,

            arg_as_input_target_is_dynamic,

            reuse_input_obs_or_fq,

            is_zeroth_arg=len(node.args) > 0 and arg is node.args[0],

        )



    else:

        assert qconfig is not None

                                            

        _, _, sm_prepare_custom_config, _ = _get_standalone_module_configs(

            node, named_modules, prepare_custom_config, qconfig, backend_config

        )

        sm_input_quantized_idxs = sm_prepare_custom_config.input_quantized_indexes



                                                               

                                          

        cur_input_idx = None

        for arg_idx, arg_to_check in enumerate(node.args):

            if arg_to_check is arg:

                cur_input_idx = arg_idx

                break



        if cur_input_idx is None:

            needs_obs_or_fq = False

        else:

            arg_as_output_target_dtype = _get_arg_target_dtype_as_output(

                arg, named_modules, obs_or_fq_map, is_qat

            )

            arg_as_input_target_dtype = (

                torch.quint8

                if cur_input_idx in sm_input_quantized_idxs

                else torch.float

            )

            needs_obs_or_fq = (

                arg_as_output_target_dtype != arg_as_input_target_dtype

            ) and (arg_as_input_target_dtype != torch.float)



        act_post_process_ctr = qconfig.activation

        arg_as_input_act_obs_or_fq = (

            act_post_process_ctr() if act_post_process_ctr else None

        )



    if needs_obs_or_fq:

        existing_obs_node = None



                                                             

                                                                 

                                                                  

                                 

                                                                        

                               

                                                                               

                                                                                         

        for maybe_obs_node in arg.users.keys():

            if maybe_obs_node.op == "call_module":

                maybe_obs_mod = named_modules[maybe_obs_node.target]                       

                if (

                    type(maybe_obs_mod) == type(arg_as_input_act_obs_or_fq)

                    and maybe_obs_mod.dtype == arg_as_input_target_dtype                                    

                ):

                    arg_as_input_act_obs_or_fq = maybe_obs_mod                            

                    existing_obs_node = maybe_obs_node

                    break



        assert arg_as_input_act_obs_or_fq is not None

        obs_or_fq_map[(arg, node)] = arg_as_input_act_obs_or_fq

        if existing_obs_node is None:

            new_obs_node = _insert_obs_or_fq(

                arg, arg_as_input_act_obs_or_fq, model, named_modules, graph

            )

                                                      

            new_arg = new_obs_node

        else:

            new_arg = existing_obs_node



    return new_arg





def _maybe_insert_input_observers_for_node(

    node: Node,

    qconfig: QConfigAny,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

    qhandler: Optional[QuantizeHandler],

    prepare_custom_config: PrepareCustomConfig,

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

    backend_config: Optional[BackendConfig] = None,

) -> None:

    

                                                                        

                                                                

    new_args = []

    for arg in node.args:

        new_arg = _maybe_insert_input_observer_for_arg_or_kwarg(

            node,

            arg,

            qconfig,

            model,

            named_modules,

            graph,

            qhandler,

            prepare_custom_config,

            obs_or_fq_map,

            is_qat,

            backend_config,

        )

        new_args.append(new_arg)



    new_kwargs = {}

    for k, kwarg in node.kwargs.items():

        new_kwarg = _maybe_insert_input_observer_for_arg_or_kwarg(

            node,

            kwarg,

            qconfig,

            model,

            named_modules,

            graph,

            qhandler,

            prepare_custom_config,

            obs_or_fq_map,

            is_qat,

            backend_config,

        )

        new_kwargs[k] = new_kwarg



                                                         

    node.args = tuple(new_args)

    node.kwargs = new_kwargs





def _maybe_insert_input_equalization_observers_for_node(

    node: Node,

    equalization_qconfig: Any,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

    is_branch: bool,

) -> None:

    

    if equalization_qconfig is None or not node_supports_equalization(

        node, named_modules

    ):

        return



    if is_branch:

        warnings.warn(f"Cannot equalize {node} because it is part of a branch.")

        return



    new_args = []

    for arg in node.args:

        if not isinstance(arg, Node) or node_arg_is_bias(node, arg):

            new_args.append(arg)

            continue



        is_weight = node_arg_is_weight(node, arg)



        act_eq_process_ctr = (

            equalization_qconfig.weight

            if is_weight

            else equalization_qconfig.input_activation

        )



        new_eq_obs_mod = act_eq_process_ctr()

        new_eq_obs_node = _insert_obs_or_fq(

            arg, new_eq_obs_mod, model, named_modules, graph

        )



        new_args.append(new_eq_obs_node)



                                                         

    node.args = tuple(new_args)





def _maybe_insert_output_observer_for_node(

    node: Node,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> Optional[Node]:

    

    assert node.op != "output", "observer insertion for outputs is handled elsewhere"



    is_standalone_module = False

    if "quantization_annotation" in node.meta:

        output_act_obs_or_fq = _create_obs_or_fq_from_qspec(

            node.meta["quantization_annotation"].output_qspec, obs_or_fq_map, is_qat

        )

    else:

        assert "target_dtype_info" in node.meta

        is_standalone_module = node.meta["target_dtype_info"].get(

            "_is_standalone_module", False

        )

        output_act_obs_or_fq_ctr = node.meta["target_dtype_info"].get(

            "output_act_obs_or_fq_ctr"

        )

        output_act_obs_or_fq = (

            output_act_obs_or_fq_ctr() if output_act_obs_or_fq_ctr else None

        )

    target_dtype, target_is_dynamic = _get_dtype_and_is_dynamic(output_act_obs_or_fq)

                                                                                  

                                                                                      

          

                                                                                                

                                                                  

                                                                                       

                                                                   

                                                            

    reuse_input_obs_or_fq = False



                                                                            

                                                                               

                                                                               

                                                

    needs_obs_or_fq = _needs_obs_or_fq(

        torch.float, False, target_dtype, target_is_dynamic, reuse_input_obs_or_fq

    )

                                                                            

                                                                                  

                                                                                  

                                                                                   

     

                                                                               

                                                                        

                                                                            

                                                                                  

                                     

                                                                         

                                                                                      

    if target_is_dynamic:

        needs_obs_or_fq = False



                                                                         

                                                               

    needs_obs_or_fq = needs_obs_or_fq and (not is_standalone_module)



    if needs_obs_or_fq:

        obs_or_fq_map[node] = output_act_obs_or_fq

        return _insert_obs_or_fq(

            node, output_act_obs_or_fq, model, named_modules, graph

        )

    else:

        return None





def _maybe_insert_observers_before_graph_output(

    graph_output_node: Node,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> None:

    



    def _recursive_maybe_replace_node_with_obs(

        maybe_node: Argument,

        model: torch.nn.Module,

        named_modules: dict[str, torch.nn.Module],

        graph: Graph,

    ) -> Argument:

        

        if isinstance(maybe_node, Node):

                                      

            arg_as_output_target_dtype = _get_arg_target_dtype_as_output(

                maybe_node, named_modules, obs_or_fq_map, is_qat

            )

            observer_mod = None

            arg_as_input_target_dtype = torch.float

            if "target_dtype_info" in maybe_node.meta:

                observer_cls = maybe_node.meta["target_dtype_info"].get(

                    "input_act_obs_or_fq_ctr", None

                )

                if observer_cls is not None:

                    observer_mod = observer_cls()

                    arg_as_input_target_dtype = observer_mod.dtype

                                                                 

            need_obs = (

                arg_as_output_target_dtype != arg_as_input_target_dtype

                and arg_as_input_target_dtype != torch.float

            )

            if need_obs:

                assert observer_mod is not None

                                 

                observer_node = _insert_obs_or_fq(

                    maybe_node, observer_mod, model, named_modules, graph

                )

                return observer_node

            else:

                return maybe_node

        elif isinstance(maybe_node, (list, tuple)):

            results = [

                _recursive_maybe_replace_node_with_obs(

                    inner_node, model, named_modules, graph

                )

                for inner_node in maybe_node

            ]

            if isinstance(maybe_node, list):

                return results

            else:

                return tuple(results)

        elif isinstance(maybe_node, dict):

            results_dict = {}

            for k, inner_v in maybe_node.items():

                results_dict[k] = _recursive_maybe_replace_node_with_obs(

                    inner_v, model, named_modules, graph

                )

            return results_dict

        elif maybe_node is None:

            return None

        else:

            raise Exception(                

                "Unhandled type for returned node:", maybe_node

            )



    new_args = [

        _recursive_maybe_replace_node_with_obs(old_arg, model, named_modules, graph)

        for old_arg in graph_output_node.args

    ]



    graph_output_node.args = tuple(new_args)                            





def _maybe_propagate_dtype_for_node(

    node: Node,

    target_dtype: Union[torch.dtype, type],

    node_name_to_match_result_with_qconfig: dict[str, _MatchResultWithQConfig],

) -> None:

    

    node.meta["target_dtype_info"]["input_act_obs_or_fq_ctr"] = None

    node.meta["target_dtype_info"]["output_act_obs_or_fq_ctr"] = None

                                                    

    (

        _root_node,

        _,

        _pattern,

        qhandler,

        _qconfig,

    ) = node_name_to_match_result_with_qconfig.get(

        node.name, (None, None, None, None, None)

    )

                                                                

    if qhandler is not None and qhandler.is_general_tensor_value_op():

        prev_node = node.args[0]

        if isinstance(prev_node, Node):

            _maybe_propagate_dtype_for_node(

                prev_node, target_dtype, node_name_to_match_result_with_qconfig

            )





def propagate_dtypes_for_known_nodes(

    graph: Graph,

    node_name_to_match_result_with_qconfig: dict[str, _MatchResultWithQConfig],

) -> None:

    

    for node in graph.nodes:

        non_observable_arg_dict = get_non_observable_arg_indexes_and_types(node)



        for arg_type in non_observable_arg_dict:

            non_observable_indices = non_observable_arg_dict[arg_type](node)



            for index in non_observable_indices:

                arg = node.args[index]



                                                                                                           

                                                    

                if isinstance(arg, (tuple, list)):

                    arg_list = list(arg)

                else:

                    arg_list = [arg]



                for cur_arg in arg_list:

                                                                                                           

                    if isinstance(cur_arg, torch.fx.node.Node):

                        _maybe_propagate_dtype_for_node(

                            cur_arg, arg_type, node_name_to_match_result_with_qconfig

                        )





def _maybe_make_input_output_share_observers(

    node: Node,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

) -> bool:

    

    first_arg = None

                                   

    for i in range(len(node.args)):

        if isinstance(node.args[i], (Node, list, tuple)):

            first_arg = node.args[i]

            break



                                                    

    if first_arg is None:

        return False



    if isinstance(first_arg, (list, tuple)):

        first_arg_arg = first_arg[0]

    elif isinstance(first_arg, Node):

        first_arg_arg = first_arg

    else:

        return False



                                

                                                 

                                                  

    iteration_guard = 0

    while not _is_activation_post_process_node(first_arg_arg, named_modules):

        if not isinstance(first_arg_arg, Node):

            return False

                                                            

        if first_arg_arg.op == "placeholder":

            return False

                                                                  

        trace_back_node = None

        for i in range(len(first_arg_arg.args)):

            trace_back_node = first_arg_arg.args[i]

            if isinstance(trace_back_node, Node):

                break

        if trace_back_node is None:

            return False

        first_arg_arg = trace_back_node



        iteration_guard += 1

        if iteration_guard > 10000:

            raise AssertionError("Unable to find observer of previous node")



    assert isinstance(first_arg_arg, Node)

    target_to_use = first_arg_arg.target

    assert isinstance(target_to_use, str)

    obs_mod_to_use = named_modules[target_to_use]



    if isinstance(first_arg, (list, tuple)):

                                                               

        for input_idx, input_arg in enumerate(first_arg):

            if input_idx == 0:

                continue

            iteration_guard = 0

            while not _is_activation_post_process_node(input_arg, named_modules):

                                                                              

                if len(input_arg.args) < 1:

                    return False

                input_arg = input_arg.args[0]

                iteration_guard += 1

                if iteration_guard > 10000:

                    raise AssertionError("Unable to find observer of previous node")



            parent_name, name = _parent_name(input_arg.target)

            setattr(named_modules[parent_name], name, obs_mod_to_use)



                                                     

    for output_obs_node in node.users.keys():

        assert _is_activation_post_process_node(output_obs_node, named_modules)

        parent_name, name = _parent_name(output_obs_node.target)

        setattr(named_modules[parent_name], name, obs_mod_to_use)



                                                           

    return True





def _remove_output_observer(

    node: Node, model: torch.nn.Module, named_modules: dict[str, torch.nn.Module]

):

    items = list(node.users.items())

    for output_obs_node, _ in items:

        assert _is_activation_post_process_node(output_obs_node, named_modules)

        output_obs_node.replace_all_uses_with(node)

        model.graph.erase_node(output_obs_node)                                      





def _swap_custom_module_to_observed(

    node: Node,

    qconfig: QConfigAny,

    named_modules: dict[str, torch.nn.Module],

    prepare_custom_config: PrepareCustomConfig,

):

    custom_module = named_modules[node.target]                       

    custom_module_class_mapping = prepare_custom_config.float_to_observed_mapping

    observed_custom_module_class = get_swapped_custom_module_class(

        custom_module, custom_module_class_mapping, qconfig

    )

    observed_custom_module = observed_custom_module_class.from_float(custom_module)

    parent_name, name = _parent_name(node.target)

    setattr(named_modules[parent_name], name, observed_custom_module)





def insert_observers_for_model(

    model: GraphModule,

    node_name_to_match_result_with_qconfig: dict[str, _MatchResultWithQConfig],

    node_name_to_qconfig: dict[str, QConfigAny],

    prepare_custom_config: PrepareCustomConfig,

    equalization_config_map: dict[str, Any],

    backend_config: BackendConfig,

    observed_node_names: set[str],

    is_qat: bool,

) -> Optional[Node]:

    



                                                                        

                                                                       

                                      

                                                   

                                                   

                        

                                        

                                          

                                                    

       

                       

                                                                  

                                              

                                          

                                                     

                                               

                                                                                 

                                                       

       

     

    cache_for_no_tensor_check: dict[Node, bool] = {}



                                                                      

                   

                                                                 

                                                          

    named_modules = dict(model.named_modules(remove_duplicate=False))



    input_quantized_idxs: list[int] = prepare_custom_config.input_quantized_indexes

    output_quantized_idxs: list[int] = prepare_custom_config.output_quantized_indexes

    processed_nodes: set[Node] = set()

                                  

    for node in model.graph.nodes:

        node.meta["target_dtype_info"] = copy.copy(

            _DEFAULT_FP32_QCONFIG_FOR_TARGET_DTYPE_INFO

        )



    inputs_seen_counter = 0

    outputs_seen_counter = 0

    placeholder_node_to_input_index: dict[Node, int] = {}

                                                                               

                      

    output_node_to_output_index: dict[Node, int] = {}

    for node in model.graph.nodes:

        if node.op == "placeholder":

            placeholder_node_to_input_index[node] = inputs_seen_counter

            inputs_seen_counter += 1

        if node.op == "output":

            output_node_to_output_index[node] = outputs_seen_counter

            outputs_seen_counter += 1



                                                                                       

                          



    for match_res_with_qconfig in node_name_to_match_result_with_qconfig.values():

        (

            last_node,

            matched_node_pattern,

            pattern,

            qhandler,

            qconfig,

        ) = match_res_with_qconfig

        assert qhandler is not None

        _set_target_dtype_info_for_matched_node_pattern(

            matched_node_pattern,

            last_node,

            qconfig,

            qhandler,

            backend_config,

            named_modules,

            cache_for_no_tensor_check,

            processed_nodes,

        )



                                                                               

                                                                    



                                                                                     

             

    for node in model.graph.nodes:

        if (

            node.op == "placeholder"

            and placeholder_node_to_input_index[node] in input_quantized_idxs

        ):

                                                                                          

                                                                                         

                                                                                     

                                             

            node.meta["target_dtype_info"] = copy.copy(

                _DEFAULT_QUINT8_QCONFIG_FOR_TARGET_DTYPE_INFO

            )

        elif node.op in ("call_module", "call_method", "call_function"):

            args_have_no_tensors = all_node_args_have_no_tensors(

                node, named_modules, cache_for_no_tensor_check

            )

            if args_have_no_tensors:

                node.meta["target_dtype_info"] = {

                    "input_act_obs_or_fq_ctr": None,

                    "output_act_obs_or_fq_ctr": None,

                }

        elif (

            node.op == "output"

            and output_node_to_output_index[node] in output_quantized_idxs

        ):

                                                                            

                                                                             

                                                                            

                                               



                                                                                 

            node.meta["target_dtype_info"] = copy.copy(

                _DEFAULT_QUINT8_QCONFIG_FOR_TARGET_DTYPE_INFO

            )



                                                                                

                                                    

                                    

                                                    

    propagate_dtypes_for_known_nodes(

        model.graph, node_name_to_match_result_with_qconfig

    )



                                                                                     

                                                                                



                                                   

    processed_nodes: set[Node] = set()

    for match_res_with_qconfig in node_name_to_match_result_with_qconfig.values():

        (

            last_node,

            matched_node_pattern,

            pattern,

            qhandler,

            qconfig,

        ) = match_res_with_qconfig

        is_supported_by_backend = (

            _is_pattern_dtype_config_and_qconfig_supported_by_backend(

                pattern, matched_node_pattern, qconfig, backend_config

            )

        )

        assert qhandler is not None



                                                                                  

                                                                                  

                                                             

        output_act_or_fq_ctr = node.meta["target_dtype_info"][

            "output_act_obs_or_fq_ctr"

        ]

        output_act_or_fq = output_act_or_fq_ctr() if output_act_or_fq_ctr else None

        output_act_dtype, _ = _get_dtype_and_is_dynamic(output_act_or_fq)

        if not is_supported_by_backend and output_act_dtype not in [

            None,

            int,

            float,

            torch.bool,

        ]:

                                                                                    

            _set_target_dtype_info_for_matched_node_pattern(

                matched_node_pattern,

                last_node,

                torch.ao.quantization.qconfig._default_fp32_placeholder_qconfig,

                None,

                backend_config,

                named_modules,

                cache_for_no_tensor_check,

                processed_nodes,

            )



                                                                 

                                                                            

                                                                         

                                



                                                                            

                                                                    

    nodes_before_observation = list(model.graph.nodes)



                                                                               

    custom_module_names_already_swapped: set[str] = set()



                                                                                 

                                   

    inputs_seen_counter = 0

    outputs_seen_counter = 0

    results_node = None

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize] = {}



                                                                      

    for node in nodes_before_observation:

        if node.op == "placeholder":

                                                                       

                                                                            

                                                                             

            pass



        elif node.op in ("call_module", "call_method", "call_function", "output"):

                               

            (

                last_node,

                matched_node_pattern,

                pattern,

                qhandler,

                qconfig,

            ) = node_name_to_match_result_with_qconfig.get(                            

                node.name, (None, None, None, None, None)

            )

            equalization_qconfig = equalization_config_map.get(node.name, None)



            this_node_dtype_info = node.meta["target_dtype_info"]

            if "val" in node.meta:

                output_is_a_tensor = this_node_dtype_info is not None and isinstance(

                    node.meta["val"], FakeTensor

                )

            else:

                output_is_a_tensor = this_node_dtype_info is not None



            skip_inserting_observers = (

                (qconfig is None) or not output_is_a_tensor

            ) and (not node.op == "output")



                                                                         

                                                                                 

                                                                                 

                     

            is_supported_by_backend = (

                _is_pattern_dtype_config_and_qconfig_supported_by_backend(

                    pattern, matched_node_pattern, qconfig, backend_config

                )

            )



            if not skip_inserting_observers and is_supported_by_backend:

                named_modules = dict(model.named_modules(remove_duplicate=False))

                if node.op != "output":

                    assert matched_node_pattern is not None

                                                                     

                    _add_matched_node_name_to_set(

                        matched_node_pattern, observed_node_names

                    )



                                                                   

                                                                                

                                                            

                     

                                     

                               

                                     

                     

                                                                                

                                         

                    is_quantized_branch = False

                    if (

                        len(node.args) > 0

                        and isinstance(node.args[0], Node)

                        and len(node.args[0].users) > 1

                    ):

                        for user in node.args[0].users:

                                                                                 

                            is_user_quantized = node_name_to_qconfig.get(

                                user.name, None

                            ) is not None or (

                                user.op == "call_module"

                                and isinstance(

                                    named_modules[str(user.target)], ObserverBase

                                )

                            )

                            if user != node and is_user_quantized:

                                is_quantized_branch = True



                    pattern_to_root_node_getter = (

                        get_fusion_pattern_to_root_node_getter(backend_config)

                    )

                    root_node_getter = pattern_to_root_node_getter.get(

                        pattern, _default_root_node_getter

                    )

                    root_node = root_node_getter(matched_node_pattern)

                    is_input_node_of_the_pattern = node is root_node

                    if is_input_node_of_the_pattern:

                                                    

                        _maybe_insert_input_observers_for_node(

                            node,

                            qconfig,

                            model,

                            named_modules,

                            model.graph,

                            qhandler,

                            prepare_custom_config,

                            obs_or_fq_map,

                            is_qat,

                            backend_config,

                        )



                                                                       

                        _maybe_insert_input_equalization_observers_for_node(

                            node,

                            equalization_qconfig,

                            model,

                            named_modules,

                            model.graph,

                            is_quantized_branch,

                        )



                    is_last_node_of_pattern = node is last_node

                    input_output_share_observers = node.meta["target_dtype_info"].get(

                        "input_output_share_observers", False

                    )

                    reuse_input_obs_or_fq = node.meta["target_dtype_info"].get(

                        "reuse_input_obs_or_fq", False

                    )



                    if is_last_node_of_pattern:

                        if _is_custom_module_lstm(

                            node, named_modules, qconfig, qhandler

                        ):

                                                                                                  

                                                                                                    

                                                                                                      

                                                                                                   



                                                                                                      

                                                                                                     

                                                                                                           

                                                                                                    

                                                                                                        

                                                         

                            _insert_dequant_stubs_for_custom_module_lstm_output(

                                node, model, named_modules, model.graph

                            )

                            if node.target not in custom_module_names_already_swapped:

                                custom_module_names_already_swapped.add(node.target)

                                _swap_custom_module_to_observed(

                                    node, qconfig, named_modules, prepare_custom_config

                                )

                        else:

                                                                                 

                            maybe_output_obs_node = (

                                _maybe_insert_output_observer_for_node(

                                    node,

                                    model,

                                    named_modules,

                                    model.graph,

                                    obs_or_fq_map,

                                    is_qat,

                                )

                            )



                            if maybe_output_obs_node is not None:

                                                                                          

                                                              

                                 

                                                     

                                            

                                                   

                                 

                                    

                                 

                                                           

                                                   

                                                   

                                 

                                                                                         

                                                                                 

                                orig_users = list(node.users.keys())

                                for user_node in orig_users:

                                    if user_node is maybe_output_obs_node:

                                        continue

                                    user_node.replace_input_with(

                                        node, maybe_output_obs_node

                                    )



                                _is_observer_in_same_graph_ = (

                                    _is_observer_in_same_graph(

                                        node, named_modules, obs_or_fq_map, is_qat

                                    )

                                )



                                                                                                          

                                                                                      

                                             

                                if (

                                    input_output_share_observers

                                    and _is_observer_in_same_graph_

                                ) or reuse_input_obs_or_fq:

                                    if not _maybe_make_input_output_share_observers(

                                        node, model, named_modules

                                    ):

                                        _remove_output_observer(

                                            node, model, named_modules

                                        )



                                if qhandler is not None and qhandler.is_custom_module():

                                    if (

                                        node.target

                                        not in custom_module_names_already_swapped

                                    ):

                                        custom_module_names_already_swapped.add(

                                            node.target

                                        )

                                        _swap_custom_module_to_observed(

                                            node,

                                            qconfig,

                                            named_modules,

                                            prepare_custom_config,

                                        )



                else:          

                    _maybe_insert_observers_before_graph_output(

                        node, model, named_modules, model.graph, obs_or_fq_map, is_qat

                    )



         

                                                                           

                                            

         



                                                                           

                        

        if node.op == "placeholder":

            inputs_seen_counter += 1

        elif node.op == "output":

            outputs_seen_counter += 1

            results_node = node



    return results_node





def _run_prepare_fx_on_standalone_modules(

    model: torch.nn.Module,

    is_qat: bool,

    named_modules: dict[str, torch.nn.Module],

    node_name_to_match_result_with_qconfig: Any,

    prepare_custom_config: PrepareCustomConfig,

    backend_config: BackendConfig,

) -> None:

    

    for (

        root_node,

        _,

        _pattern,

        qhandler,

        qconfig,

    ) in node_name_to_match_result_with_qconfig.values():

        if qhandler is None:

            continue

        elif not qhandler.is_standalone_module():

            continue



        (

            sm_qconfig_mapping,

            sm_example_inputs,

            sm_prepare_custom_config,

            sm_backend_config,

        ) = _get_standalone_module_configs(

            root_node, named_modules, prepare_custom_config, qconfig, backend_config

        )



        standalone_module = named_modules[root_node.target]

        prepare = torch.ao.quantization.quantize_fx._prepare_standalone_module_fx                              

        observed_standalone_module = prepare(

            standalone_module,

            sm_qconfig_mapping,

            is_qat,

            example_inputs=sm_example_inputs,

            prepare_custom_config=sm_prepare_custom_config,

            backend_config=sm_backend_config,

        )

        parent_name, name = _parent_name(root_node.target)

        setattr(named_modules[parent_name], name, observed_standalone_module)

        named_modules[root_node.target] = observed_standalone_module





def _save_state(

    observed: GraphModule,

    node_name_to_qconfig: dict[str, QConfigAny],

    node_name_to_scope: dict[str, tuple[str, type]],

    prepare_custom_config: PrepareCustomConfig,

    equalization_node_name_to_qconfig: dict[str, Any],

    qconfig_mapping: QConfigMapping,

    is_qat: bool,

    observed_node_names: set[str],

) -> None:

    observed.meta["_observed_graph_module_attrs"] = ObservedGraphModuleAttrs(

        node_name_to_qconfig=node_name_to_qconfig,

        node_name_to_scope=node_name_to_scope,

        prepare_custom_config=prepare_custom_config,

        equalization_node_name_to_qconfig=equalization_node_name_to_qconfig,

        qconfig_mapping=qconfig_mapping,

        is_qat=is_qat,

        observed_node_names=observed_node_names,

    )





def prepare(

    model: GraphModule,

    qconfig_mapping: Union[QConfigMapping, dict[str, Any]],

    is_qat: bool,

    node_name_to_scope: dict[str, tuple[str, type]],

    example_inputs: tuple[Any, ...],

    prepare_custom_config: Union[PrepareCustomConfig, dict[str, Any], None] = None,

    _equalization_config: Union[QConfigMapping, dict[str, Any], None] = None,

    backend_config: Union[BackendConfig, dict[str, Any], None] = None,

    is_standalone_module: bool = False,

) -> GraphModule:

    

    if prepare_custom_config is None:

        prepare_custom_config = PrepareCustomConfig()

    if _equalization_config is None:

        _equalization_config = QConfigMapping()



    if isinstance(qconfig_mapping, dict):

        warnings.warn(

            "Passing a QConfig dictionary to prepare is deprecated and will not be supported "

            "in a future version. Please pass in a QConfigMapping instead.",

            FutureWarning,

            stacklevel=2,

        )

        qconfig_mapping = QConfigMapping.from_dict(qconfig_mapping)



    if isinstance(_equalization_config, dict):

        warnings.warn(

            "Passing a QConfig dictionary to prepare for equalization is deprecated and will not "

            "be supported in a future version. Please pass in a QConfigMapping instead.",

            FutureWarning,

            stacklevel=2,

        )

        _equalization_config = QConfigMapping.from_dict(_equalization_config)



    if isinstance(prepare_custom_config, dict):

        warnings.warn(

            "Passing a prepare_custom_config_dict to prepare is deprecated and will not be supported "

            "in a future version. Please pass in a PrepareCustomConfig instead.",

            FutureWarning,

            stacklevel=2,

        )

        prepare_custom_config = PrepareCustomConfig.from_dict(prepare_custom_config)



    if isinstance(backend_config, dict):

        warnings.warn(

            "Passing a backend_config_dict to prepare is deprecated and will not be supported "

            "in a future version. Please pass in a BackendConfig instead.",

            FutureWarning,

            stacklevel=2,

        )

        backend_config = BackendConfig.from_dict(backend_config)



    assert isinstance(qconfig_mapping, QConfigMapping)

    assert isinstance(_equalization_config, QConfigMapping)

    qconfig_mapping = copy.deepcopy(qconfig_mapping)

    _equalization_config = copy.deepcopy(_equalization_config)



                                                                     

                                              

       

                             

                                                

                                                                

                                               

                                                                      

                                                           

       



    pattern_to_quantize_handler: dict[Pattern, QuantizeHandler] = {}

    if backend_config is None:

        backend_config = get_native_backend_config()

    pattern_to_quantize_handler = _get_pattern_to_quantize_handlers(backend_config)

    pattern_to_quantize_handler = _sorted_patterns_dict(pattern_to_quantize_handler)



    root_node_getter_mapping = get_fusion_pattern_to_root_node_getter(backend_config)



    _update_qconfig_for_fusion(model, qconfig_mapping)

    _update_qconfig_for_fusion(model, _equalization_config)

    flattened_qconfig_dict = _get_flattened_qconfig_dict(qconfig_mapping)

                                 

    propagate_qconfig_(model, flattened_qconfig_dict, prepare_custom_config.to_dict())



    if is_qat:

        module_to_qat_module = get_module_to_qat_module(backend_config)

        _qat_swap_modules(model, module_to_qat_module)

        _update_qconfig_for_qat(qconfig_mapping, backend_config)



                                                                 

                  

       

                       

                              

                                                                  

       

    named_modules = dict(model.named_modules(remove_duplicate=False))



                                                                                       

    equalization_node_name_to_qconfig = _generate_node_name_to_qconfig(

        model, named_modules, model.graph, _equalization_config, node_name_to_scope

    )

    node_name_to_qconfig = _generate_node_name_to_qconfig(

        model, named_modules, model.graph, qconfig_mapping, node_name_to_scope

    )



                                                

    standalone_module_names = list(prepare_custom_config.standalone_module_names.keys())

    standalone_module_classes = list(

        prepare_custom_config.standalone_module_classes.keys()

    )



    custom_module_classes = get_custom_module_class_keys(

        prepare_custom_config.float_to_observed_mapping

    )

    matches_without_qconfig = _find_matches(

        model.graph,

        named_modules,

        pattern_to_quantize_handler,

        root_node_getter_mapping,

        standalone_module_names,

        standalone_module_classes,

        custom_module_classes,

    )



                                      

    node_name_to_match_result_with_qconfig = {}

    for node_name, match_without_qconfig in matches_without_qconfig.items():

        match_with_qconfig = (*match_without_qconfig, node_name_to_qconfig[node_name])

        node_name_to_match_result_with_qconfig[node_name] = match_with_qconfig



    _run_prepare_fx_on_standalone_modules(

        model,

        is_qat,

        named_modules,

        node_name_to_match_result_with_qconfig,

        prepare_custom_config,

        backend_config,

    )



                                                                        

                                                                             

                             

    observed_node_names: set[str] = set()



    result_node = insert_observers_for_model(

        model,

        node_name_to_match_result_with_qconfig,

        node_name_to_qconfig,

        prepare_custom_config,

        equalization_node_name_to_qconfig,

        backend_config,

        observed_node_names,

        is_qat,

    )

    model = GraphModule(model, model.graph)



    _save_state(

        model,

        node_name_to_qconfig,

        node_name_to_scope,

        prepare_custom_config,

        equalization_node_name_to_qconfig,

        qconfig_mapping,

        is_qat,

        observed_node_names,

    )



    if is_standalone_module:

        assert result_node is not None

        assert isinstance(result_node.args[0], Node), (

            "standalone module only supports returning simple value currently"

            "(not tuple, dict etc.)"

        )

                                             

                                                                  

                               

        input_quantized_idxs: list[int] = prepare_custom_config.input_quantized_indexes

        output_quantized_idxs: list[int] = (

            prepare_custom_config.output_quantized_indexes

        )

        observed_graph_module_attrs = model.meta["_observed_graph_module_attrs"]

                              

        observed_graph_module_attrs.is_observed_standalone_module = True

        observed_graph_module_attrs.standalone_module_input_quantized_idxs = (

            input_quantized_idxs

        )

        observed_graph_module_attrs.standalone_module_output_quantized_idxs = (

            output_quantized_idxs

        )

    return model

