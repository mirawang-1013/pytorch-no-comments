                          

import operator

from typing import Any, Callable, Optional, Union



import torch

import torch.ao.nn.intrinsic as nni

import torch.ao.nn.intrinsic.quantized as nniq

import torch.ao.nn.intrinsic.quantized.dynamic as nniqd

import torch.ao.nn.quantized as nnq

import torch.ao.nn.quantized.dynamic as nnqd

import torch.ao.nn.quantized.reference as nnqr

import torch.nn as nn

import torch.nn.functional as F

from torch.ao.nn.quantized.modules.utils import WeightedQuantizedModule

from torch.ao.quantization.qconfig import QConfigAny

from torch.ao.quantization.quantization_mappings import get_quantized_operator

from torch.ao.quantization.utils import _parent_name

from torch.fx import GraphModule, map_arg, Node

from torch.fx.graph import Graph



from .utils import (

    collect_producer_nodes,

    create_node_from_old_node_preserve_meta,

    get_linear_prepack_op_for_dtype,

    get_new_attr_name_with_prefix,

    get_qconv_prepack_op,

    graph_module_from_producer_nodes,

)





QOP_TO_ARG_NAMES_TO_SKIP: dict[Callable[..., Any], list[str]] = {

    torch._ops.ops.quantized.hardswish: ["inplace"],

    torch._ops.ops.quantized.elu: ["inplace"],

    torch._ops.ops.quantized.dropout: ["inplace"],

    torch._ops.ops.quantized.instance_norm: [

        "running_mean",

        "running_var",

        "use_input_stats",

        "momentum",

    ],

}





def _is_node_in_list(node, modules, func_list, method_list, module_type_list):

    is_call_function = node.op == "call_function" and node.target in func_list

    is_call_method = node.op == "call_method" and node.target in method_list

    is_call_module = (

        node.op == "call_module" and type(modules[str(node.target)]) in module_type_list

    )

    return is_call_function, is_call_method, is_call_module





def is_fixed_qparams_node(node, modules):

    func_list = [

        torch.nn.functional.hardsigmoid,

        torch.nn.functional.sigmoid,

        torch.sigmoid,

        torch.tanh,

    ]

    method_list = [

        "hardsigmoid",

        "hardsigmoid_",

        "sigmoid",

        "sigmoid_",

        "tanh",

        "tanh_",

    ]

    module_type_list = [

        torch.nn.Hardsigmoid,

        torch.nn.Sigmoid,

        torch.nn.Tanh,

        torch.nn.Softmax,

    ]

    return _is_node_in_list(node, modules, func_list, method_list, module_type_list)





def is_default_node(node, modules):

    func_list = [

        torch.nn.functional.elu,

        torch.nn.functional.hardswish,

        torch.nn.functional.instance_norm,

        torch.nn.functional.layer_norm,

        torch.nn.functional.leaky_relu,

        torch.nn.functional.dropout,

    ]

    method_list: list[Any] = []

    module_type_list = [

        nnqr.ConvTranspose1d,

        nnqr.ConvTranspose2d,

        nnqr.ConvTranspose3d,

        torch.nn.ELU,

        torch.nn.LeakyReLU,

        torch.nn.Hardswish,

        torch.nn.InstanceNorm1d,

        torch.nn.InstanceNorm2d,

        torch.nn.InstanceNorm3d,

        torch.nn.LayerNorm,

        torch.nn.Dropout,

        torch.nn.PReLU,

        torch.nn.BatchNorm2d,

        torch.nn.BatchNorm3d,

        torch.ao.nn.intrinsic.BNReLU2d,

        torch.ao.nn.intrinsic.BNReLU3d,

    ]

    return _is_node_in_list(node, modules, func_list, method_list, module_type_list)





def is_copy_node(node, modules):

    func_list = [

        torch.adaptive_avg_pool1d,

        torch.nn.functional.adaptive_avg_pool2d,

        torch.nn.functional.adaptive_avg_pool3d,

        torch.nn.functional.hardtanh,

        torch.nn.functional.hardtanh_,

        torch.nn.functional.interpolate,

        torch.nn.functional.max_pool1d,

        torch.nn.functional.max_pool2d,

        torch.nn.functional.max_pool3d,

        torch.nn.functional.relu,

        torch.nn.functional.relu6,

        torch.avg_pool1d,

        torch._C._nn.avg_pool2d,

        torch._C._nn.avg_pool3d,

        torch.clamp,

        torch.flatten,

        torch.mean,

        operator.floordiv,

                                                                                    

                                                 

        torch.channel_shuffle,

    ]

    method_list = [

        "clamp",

        "mean",

        "relu",

        "relu_",

    ]

    module_type_list = [

        torch.nn.AdaptiveAvgPool1d,

        torch.nn.AdaptiveAvgPool2d,

        torch.nn.AdaptiveAvgPool3d,

        torch.nn.AvgPool1d,

        torch.nn.AvgPool2d,

        torch.nn.AvgPool3d,

        torch.nn.Hardtanh,

        torch.nn.MaxPool1d,

        torch.nn.MaxPool2d,

        torch.nn.MaxPool3d,

        torch.nn.ReLU,

        torch.nn.ReLU6,

        torch.nn.ChannelShuffle,

    ]

    return _is_node_in_list(node, modules, func_list, method_list, module_type_list)





def is_general_tensor_shape_node(node, modules):

    func_list = [

        torch.narrow,

        torch.transpose,

        torch.repeat_interleave,

        torch.squeeze,

        torch.stack,

        torch.unsqueeze,

        torch.nn.functional.pixel_shuffle,

        torch.nn.functional.pixel_unshuffle,

    ]

    method_list = [

        "contiguous",

        "detach",

        "detach_",

        "permute",

        "repeat",

        "repeat_interleave",

        "reshape",

        "resize_",

        "shape",

        "size",

        "squeeze",

        "squeeze_",

        "transpose",

        "unsqueeze",

        "unsqueeze_",

        "view",

    ]

    module_type_list = [

        torch.nn.Identity,

        torch.nn.PixelShuffle,

        torch.nn.PixelUnshuffle,

    ]

    return _is_node_in_list(node, modules, func_list, method_list, module_type_list)





def is_other_node(node, modules):

    func_list = [

        torch.cat,

    ]

    method_list: list[Any] = []

    module_type_list: list[Any] = []

    return _is_node_in_list(node, modules, func_list, method_list, module_type_list)





def is_special_pattern_node(node, modules):

    res_function, res_method, res_module = False, False, False

    for checker in [

        is_fixed_qparams_node,

        is_default_node,

        is_copy_node,

        is_general_tensor_shape_node,

        is_other_node,

    ]:

        is_call_function, is_call_method, is_call_module = checker(node, modules)

        res_function = res_function or is_call_function

        res_method = res_method or is_call_method

        res_module = res_module or is_call_module

    return res_function, res_method, res_module





def is_dequantize_node(node):

    return (

        isinstance(node, Node)

        and node.op == "call_method"

        and node.target == "dequantize"

    )





def is_getattr_tensor_metadata_node(node):

    return (

        node.op == "call_function"

        and node.target == getattr

        and node.args[1] in ["shape"]

    )





def is_get_tensor_info_node(node):

    return node.op == "call_method" and node.target in ["shape", "size"]





def should_skip_lowering(op: torch.fx.node.Node, qconfig_map: dict[str, QConfigAny]):

    

    return op.name in qconfig_map and qconfig_map[op.name] is None





                                                                                                   

STATIC_LOWER_MODULE_MAP: dict[type[nn.Module], type[WeightedQuantizedModule]] = {

    nnqr.Linear: nnq.Linear,

    nnqr.Conv1d: nnq.Conv1d,

    nnqr.Conv2d: nnq.Conv2d,

    nnqr.Conv3d: nnq.Conv3d,

}



                                                                                                    

DYNAMIC_LOWER_MODULE_MAP: dict[type[nn.Module], type[nn.Module]] = {

    nnqr.Linear: nnqd.Linear,

    nnqr.GRUCell: nnqd.GRUCell,

    nnqr.LSTMCell: nnqd.LSTMCell,

    nnqr.RNNCell: nnqd.RNNCell,

    nnqr.LSTM: nnqd.LSTM,

    nnqr.GRU: nnqd.GRU,

}



                                                                                                        

                                               

WEIGHT_ONLY_LOWER_MODULE_MAP: dict[type[nn.Module], type[nn.Module]] = {

    nnqr.Embedding: nnq.Embedding,

    nnqr.EmbeddingBag: nnq.EmbeddingBag,

}



                                                         

                                                                   

SPECIAL_PATTERN_LOWER_MODULE_MAP = {

    nn.BatchNorm2d: nnq.BatchNorm2d,

    nn.BatchNorm3d: nnq.BatchNorm3d,

    nnqr.ConvTranspose1d: nnq.ConvTranspose1d,

    nnqr.ConvTranspose2d: nnq.ConvTranspose2d,

    nnqr.ConvTranspose3d: nnq.ConvTranspose3d,

    nn.ELU: nnq.ELU,

    nn.LeakyReLU: nnq.LeakyReLU,

    nn.Hardswish: nnq.Hardswish,

    nn.InstanceNorm1d: nnq.InstanceNorm1d,

    nn.InstanceNorm2d: nnq.InstanceNorm2d,

    nn.InstanceNorm3d: nnq.InstanceNorm3d,

    nn.LayerNorm: nnq.LayerNorm,

    nn.Dropout: nnq.Dropout,

    nn.Softmax: nnq.Softmax,

    nn.PReLU: nnq.PReLU,

    nni.BNReLU2d: nniq.BNReLU2d,

    nni.BNReLU3d: nniq.BNReLU3d,

}



                                                  

                                       

                                                                 

STATIC_LOWER_FUSED_MODULE_MAP: dict[

    type[nn.Module], tuple[type[nn.Module], type[WeightedQuantizedModule]]

] = {

    nni.LinearReLU: (nnqr.Linear, nniq.LinearReLU),

                                                                            

                                                                         

                                                                               

    nni.LinearLeakyReLU: (nnqr.Linear, nniq.LinearLeakyReLU),

    nni.LinearTanh: (nnqr.Linear, nniq.LinearTanh),

    nni.ConvReLU1d: (nnqr.Conv1d, nniq.ConvReLU1d),

    nni.ConvReLU2d: (nnqr.Conv2d, nniq.ConvReLU2d),

    nni.ConvReLU3d: (nnqr.Conv3d, nniq.ConvReLU3d),

}



                                                                                                    

                                                                              

                                                  

                                       

                                                                 

STATIC_LOWER_FUSED_MODULE_TWO_INPUTS_MAP: dict[

    type[nn.Module], tuple[type[nn.Module], type[WeightedQuantizedModule]]

] = {

    nni.ConvAdd2d: (nnqr.Conv2d, nniq.ConvAdd2d),

    nni.ConvAddReLU2d: (nnqr.Conv2d, nniq.ConvAddReLU2d),

}



                                                  

                                       

                                                                  

DYNAMIC_LOWER_FUSED_MODULE_MAP: dict[

    type[nn.Module], tuple[type[nn.Module], type[nn.Module]]

] = {

    nni.LinearReLU: (nnqr.Linear, nniqd.LinearReLU),

}



                                                    

                                      

                                                                               

STATIC_LOWER_FUNCTIONAL_MAP: dict[Callable, tuple[Callable, Optional[Callable]]] = {

    F.linear: (torch.ops.quantized.linear, torch.ops.quantized.linear_relu),

    F.conv1d: (torch.ops.quantized.conv1d, torch.ops.quantized.conv1d_relu),

    F.conv2d: (torch.ops.quantized.conv2d, torch.ops.quantized.conv2d_relu),

    F.conv3d: (torch.ops.quantized.conv3d, torch.ops.quantized.conv3d_relu),

    F.conv_transpose1d: (torch.ops.quantized.conv_transpose1d, None),

    F.conv_transpose2d: (torch.ops.quantized.conv_transpose2d, None),

    F.conv_transpose3d: (torch.ops.quantized.conv_transpose3d, None),

}



WEIGHT_PREPACK_OPS: set[Callable] = {

    torch._ops.ops.quantized.linear_prepack,

    torch._ops.ops.quantized.linear_prepack_fp16,

    torch._ops.ops.quantized.conv1d_prepack,

    torch._ops.ops.quantized.conv2d_prepack,

    torch._ops.ops.quantized.conv3d_prepack,

    torch.ops.quantized.conv_transpose1d_prepack,

    torch.ops.quantized.conv_transpose2d_prepack,

    torch.ops.quantized.conv_transpose3d_prepack,

}



                                                                          

                                                                      

                                                  

                                                                                           

DYNAMIC_LOWER_FUNCTIONAL_MAP: dict[

    Callable, dict[tuple[torch.dtype, torch.dtype], tuple[Callable, Optional[Callable]]]

] = {

    F.linear: {

        (torch.quint8, torch.qint8): (

            torch.ops.quantized.linear_dynamic,

            torch.ops.quantized.linear_relu_dynamic,

        ),

        (torch.float16, torch.float16): (

            torch.ops.quantized.linear_dynamic_fp16,

            torch.ops.quantized.linear_relu_dynamic_fp16,

        ),

    },

                                              

    F.conv1d: {

        (torch.quint8, torch.qint8): (torch.ops.quantized.conv1d_dynamic, None),

    },

    F.conv2d: {

        (torch.quint8, torch.qint8): (torch.ops.quantized.conv2d_dynamic, None),

    },

    F.conv3d: {

        (torch.quint8, torch.qint8): (torch.ops.quantized.conv3d_dynamic, None),

    },

}



CONV_FUNCTIONAL_OPS: set[Callable] = {

    F.conv1d,

    F.conv2d,

    F.conv3d,

}



CONV_TRANSPOSE_FUNCTIONAL_OPS: set[Callable] = {

    F.conv_transpose1d,

    F.conv_transpose2d,

    F.conv_transpose3d,

}



                                        

QBIN_OP_MAPPING: dict[Union[Callable, str], Callable] = {

    operator.add: torch.ops.quantized.add,

    torch.add: torch.ops.quantized.add,

    operator.mul: torch.ops.quantized.mul,

    operator.matmul: torch.ops.quantized.matmul,

    torch.mul: torch.ops.quantized.mul,

    torch.matmul: torch.ops.quantized.matmul,

}

QBIN_RELU_OP_MAPPING: dict[Union[Callable, str], Callable] = {

    operator.add: torch.ops.quantized.add_relu,

    torch.add: torch.ops.quantized.add_relu,

    operator.mul: torch.ops.quantized.mul_relu,

    torch.mul: torch.ops.quantized.mul_relu,

}



ORIGINAL_WEIGHTS_LOOKUP = "original_weights_lookup"





def _save_packed_weight(self, destination, prefix, keep_vars):

    for attr_name in dir(self):

        if "_packed_weight" in attr_name and isinstance(

            getattr(self, attr_name), torch._C.ScriptObject

        ):                              

            packed_weight = getattr(self, attr_name)

            destination[prefix + attr_name] = packed_weight





def _load_packed_weight(

    self,

    state_dict,

    prefix,

    local_metadata,

    strict,

    missing_keys,

    unexpected_keys,

    error_msgs,

):

    attrs_to_pop = []

    for attr_name in state_dict:

        if attr_name.startswith("_packed_weight") and isinstance(

            state_dict[attr_name], torch._C.ScriptObject

        ):                                           

            setattr(self, attr_name, state_dict[attr_name])

            attrs_to_pop.append(attr_name)



                                      

    for attr_name in attrs_to_pop:

        state_dict.pop(attr_name)





def fold_weight(

    quantized_model: GraphModule,

    node_name_to_scope: dict[str, tuple[str, type]],

    keep_original_weights: bool = False,

) -> GraphModule:

    

    packed_weights = {}

                                                            

    folded_nodes = {}

    original_weights_lookup: dict[str, list] = {}

    lookup_counter = 0

                        

    for node in quantized_model.graph.nodes:

        if node.op == "call_function" and node.target in WEIGHT_PREPACK_OPS:

            nodes_to_fold = collect_producer_nodes(node)

            if nodes_to_fold is not None:

                for node_to_fold in nodes_to_fold:

                    folded_nodes[node_to_fold.name] = node



                prepacking_module = graph_module_from_producer_nodes(

                    quantized_model, nodes_to_fold

                )

                packed_weight = prepacking_module()

                packed_weights[node.name] = packed_weight

                if keep_original_weights:

                    original_weights = list(prepacking_module.state_dict().values())

                    original_weights_lookup[str(lookup_counter)] = sorted(

                        original_weights, key=lambda x: x.numel(), reverse=True

                    )

                    if len(original_weights_lookup[str(lookup_counter)]) == 1:

                                      

                        original_weights_lookup[str(lookup_counter)].append(None)

                    lookup_counter += 1

    lookup_counter = 0



                                                                      

    folded_graph = Graph()

    env: dict[Any, Any] = {}



    def load_arg(a):

        return map_arg(a, lambda node: env[node.name])



    for node in quantized_model.graph.nodes:

        prepack_node = folded_nodes.get(node.name, None)

        if prepack_node is node:

            packed_weight = packed_weights[node.name]

                                               

            op_node = next(iter(prepack_node.users))

            module_path, _ = node_name_to_scope[op_node.name]

            get_new_packed_weight_name = get_new_attr_name_with_prefix(

                module_path + "_packed_weight_"

            )

            packed_weight_name = get_new_packed_weight_name(quantized_model)

            setattr(quantized_model, packed_weight_name, packed_weight)

                                                      

            env[node.name] = folded_graph.create_node(

                "get_attr", packed_weight_name, (), {}

            )

            if keep_original_weights:

                key_name = (

                    packed_weight_name.replace(":", "_")

                    .replace("/", "_")

                    .replace("|", "_")

                    .replace(" ", "")

                    .lower()

                )

                original_weights_lookup[key_name] = original_weights_lookup[

                    str(lookup_counter)

                ]

                del original_weights_lookup[str(lookup_counter)]

                lookup_counter += 1

        elif prepack_node is not None:

                                   

            continue

        else:

                              

            env[node.name] = folded_graph.node_copy(node, load_arg)



    quantized_model = GraphModule(quantized_model, folded_graph)

    quantized_model._register_state_dict_hook(_save_packed_weight)

    quantized_model.register_load_state_dict_pre_hook(_load_packed_weight)



    if keep_original_weights:

        setattr(              

            quantized_model, ORIGINAL_WEIGHTS_LOOKUP, original_weights_lookup

        )



    return quantized_model





def _get_module(node: Node, modules: dict[str, nn.Module]) -> Optional[nn.Module]:

    

    if node.op == "call_module" and str(node.target) in modules:

        return modules[str(node.target)]

    else:

        return None





def _match_static_pattern(

    node: Node,

    modules: dict[str, nn.Module],

    qconfig_map: dict[str, QConfigAny],

    matching_modules_or_ops: list[Callable],

    dequantize_node_arg_indices: list[int],

) -> Union[tuple[Node, Node, Node], tuple[None, None, None]]:

    

    SKIP_LOWERING_VALUE = (None, None, None)



                         

    if node.op != "call_function" or node.target != torch.quantize_per_tensor:

        return SKIP_LOWERING_VALUE

    q_node = node

    ref_node = q_node.args[0]

    assert isinstance(ref_node, Node)



                                                      

    if (ref_node.op == "call_function" and ref_node.target in (F.relu, torch.relu)) or (

        ref_node.op == "call_module" and type(_get_module(ref_node, modules)) == nn.ReLU

    ):

        relu_node = ref_node

        ref_node = relu_node.args[0]

        assert isinstance(ref_node, Node)

    else:

        relu_node = None

    if should_skip_lowering(ref_node, qconfig_map):

        return SKIP_LOWERING_VALUE



                                          

    if isinstance(matching_modules_or_ops[0], type) and issubclass(

        matching_modules_or_ops[0], nn.Module

    ):

        expected_op = "call_module"

        match_key = type(_get_module(ref_node, modules))

    else:

        expected_op = "call_function"

        match_key = ref_node.target                            

    if ref_node.op != expected_op or match_key not in matching_modules_or_ops:

        return SKIP_LOWERING_VALUE



                                                                           

                                                                                

                                                    

    matched_dequantize = False

    for i in dequantize_node_arg_indices:

        assert i < len(ref_node.args), (

            f"Dequantize index {i} exceeded reference node's arg length {len(ref_node.args)}"

        )

        arg = ref_node.args[i]

        if is_dequantize_node(arg):

            matched_dequantize = True

        elif isinstance(arg, Node):

            return SKIP_LOWERING_VALUE

    if not matched_dequantize:

        return SKIP_LOWERING_VALUE



    return (q_node, relu_node, ref_node)                              





def _match_static_pattern_with_two_inputs(

    node: Node,

    modules: dict[str, nn.Module],

    qconfig_map: dict[str, QConfigAny],

    matching_modules_or_ops: list[Callable],

) -> Union[tuple[Node, Node], tuple[None, None]]:

    

    SKIP_LOWERING_VALUE = (None, None)



                         

    if node.op != "call_function" or node.target != torch.quantize_per_tensor:

        return SKIP_LOWERING_VALUE

    q_node = node

    ref_node = q_node.args[0]

    assert isinstance(ref_node, Node)



    if should_skip_lowering(ref_node, qconfig_map):

        return SKIP_LOWERING_VALUE



                                          

    if isinstance(matching_modules_or_ops[0], type) and issubclass(

        matching_modules_or_ops[0], nn.Module

    ):

        expected_op = "call_module"

        match_key = type(_get_module(ref_node, modules))

    else:

                                                    

        return SKIP_LOWERING_VALUE



    if ref_node.op != expected_op or match_key not in matching_modules_or_ops:

        return SKIP_LOWERING_VALUE



                                                         

    if len(ref_node.args) != 2:

        return SKIP_LOWERING_VALUE

    for i in range(len(ref_node.args)):

        arg = ref_node.args[i]

        if not is_dequantize_node(arg):

            return SKIP_LOWERING_VALUE



    return (q_node, ref_node)





def _lower_static_weighted_ref_module(

    model: GraphModule, qconfig_map: dict[str, QConfigAny]

):

    

    modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

                                                                                         

        matching_modules = list(STATIC_LOWER_MODULE_MAP.keys()) + list(

            STATIC_LOWER_FUSED_MODULE_MAP.keys()

        )

        q_node, _relu_node, ref_node = _match_static_pattern(

            n,

            modules,

            qconfig_map,

            matching_modules,                          

            dequantize_node_arg_indices=[0],

        )

        if q_node is None:

            continue

        assert ref_node is not None

        (_, scale_node, zero_point_node, _) = q_node.args

        ref_module = _get_module(ref_node, modules)

        ref_class = type(ref_module)

        assert isinstance(scale_node, Node)

        assert isinstance(zero_point_node, Node)

        assert issubclass(ref_class, nn.Module)



                                                                               

                                                                                         

                                                                                           

        if ref_class in STATIC_LOWER_FUSED_MODULE_MAP:

            inner_ref_class, q_class = STATIC_LOWER_FUSED_MODULE_MAP[ref_class]

            if type(ref_module[0]) != inner_ref_class:                       

                continue

        else:

            q_class = STATIC_LOWER_MODULE_MAP[ref_class]

        output_scale = getattr(model, scale_node.target)                          

        output_zero_point = getattr(model, zero_point_node.target)                          

        q_module = q_class.from_reference(ref_module, output_scale, output_zero_point)

                                                        

        parent_name, module_name = _parent_name(ref_node.target)

        setattr(modules[parent_name], module_name, q_module)



                                                                        

        assert len(ref_node.args) == 1

        dq_node = ref_node.args[0]

        assert isinstance(dq_node, Node)

        ref_node.replace_input_with(dq_node, dq_node.args[0])                          

        q_node.replace_all_uses_with(ref_node)

        model.graph.erase_node(q_node)

        model.graph.erase_node(scale_node)

        model.graph.erase_node(zero_point_node)





def _lower_static_weighted_ref_module_with_two_inputs(

    model: GraphModule, qconfig_map: dict[str, QConfigAny]

):

    

    modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

                                                                  

                                                                                         

        matching_modules = list(STATIC_LOWER_FUSED_MODULE_TWO_INPUTS_MAP.keys())

        (q_node, ref_node) = _match_static_pattern_with_two_inputs(

            n,

            modules,

            qconfig_map,

            matching_modules,                          

        )

        if q_node is None:

            continue

        assert ref_node is not None

        (_, scale_node, zero_point_node, _) = q_node.args

        ref_module = _get_module(ref_node, modules)

        ref_class = type(ref_module)

        assert isinstance(scale_node, Node)

        assert isinstance(zero_point_node, Node)

        assert issubclass(ref_class, nn.Module)



                                                                               

                                                                                         

                                                                                           

        if ref_class in STATIC_LOWER_FUSED_MODULE_TWO_INPUTS_MAP:

            inner_ref_class, q_class = STATIC_LOWER_FUSED_MODULE_TWO_INPUTS_MAP[

                ref_class

            ]

            if type(ref_module[0]) != inner_ref_class:                       

                continue

        else:

            continue

        output_scale = getattr(model, scale_node.target)                          

        output_zero_point = getattr(model, zero_point_node.target)                          

        q_module = q_class.from_reference(ref_module, output_scale, output_zero_point)

                                                        

        parent_name, module_name = _parent_name(ref_node.target)

        setattr(modules[parent_name], module_name, q_module)



                                                                        

        assert len(ref_node.args) == 2

        for arg in ref_node.args:

            if not is_dequantize_node(arg):

                continue

            dq_node = arg

            assert isinstance(dq_node, Node)

            ref_node.replace_input_with(dq_node, dq_node.args[0])                          



        q_node.replace_all_uses_with(ref_node)

        model.graph.erase_node(q_node)

        model.graph.erase_node(scale_node)

        model.graph.erase_node(zero_point_node)





def _lower_dynamic_weighted_ref_module(model: GraphModule):

    

    named_modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

        if n.op != "call_module" or type(named_modules[str(n.target)]) not in set(

            DYNAMIC_LOWER_MODULE_MAP.keys()

        ).union(set(DYNAMIC_LOWER_FUSED_MODULE_MAP.keys())):

            continue

        ref_node = n

        dq_node = ref_node.args[0]

        if dq_node.op != "call_method" or dq_node.target != "dequantize":

            continue



        input_dynamic_q_node = dq_node.args[0]



        if (

            input_dynamic_q_node.op != "call_function"

            or input_dynamic_q_node.target != torch.quantize_per_tensor_dynamic

        ):

            continue



        activation_dtype = input_dynamic_q_node.args[1]

        is_fp16 = activation_dtype == torch.float16

        is_int8 = activation_dtype in [torch.quint8, torch.qint8]

        if not is_int8 and not is_fp16:

            continue



        ref_module = named_modules[str(ref_node.target)]

        ref_class = type(ref_module)

        if ref_class in DYNAMIC_LOWER_FUSED_MODULE_MAP:

            inner_ref_class, q_class = DYNAMIC_LOWER_FUSED_MODULE_MAP[ref_class]

            if type(ref_module[0]) != inner_ref_class:

                continue

        else:

            q_class = DYNAMIC_LOWER_MODULE_MAP.get(ref_class)                            

                                                                 

        q_module = q_class.from_reference(ref_module)                              



                                                                    

        parent_name, module_name = _parent_name(ref_node.target)

        setattr(named_modules[parent_name], module_name, q_module)

        ref_node.replace_input_with(dq_node, input_dynamic_q_node.args[0])





def _lower_weight_only_weighted_ref_module(model: GraphModule):

    

    named_modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

        if n.op != "call_module" or type(named_modules[str(n.target)]) not in set(

            WEIGHT_ONLY_LOWER_MODULE_MAP.keys()

        ):

            continue

        ref_node = n

        ref_module = named_modules[str(ref_node.target)]

        ref_class = type(ref_module)

        q_class = WEIGHT_ONLY_LOWER_MODULE_MAP.get(ref_class)

                                                                               

                                                                                

                                    

                                                                

        q_module = q_class.from_reference(ref_module)                            



                                                                    

        parent_name, module_name = _parent_name(ref_node.target)

        setattr(named_modules[parent_name], module_name, q_module)





def _lower_static_weighted_ref_functional(

    model: GraphModule, qconfig_map: dict[str, QConfigAny]

):

    

    modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

                                                                                            

        matching_ops = list(STATIC_LOWER_FUNCTIONAL_MAP.keys())

        (q_node, relu_node, func_node) = _match_static_pattern(

            n, modules, qconfig_map, matching_ops, dequantize_node_arg_indices=[0, 1]

        )

        if q_node is None:

            continue

        assert func_node is not None

        (_, output_scale_node, output_zp_node, _) = q_node.args

        (input_dq_node, weight_dq_node, *remaining_func_args) = func_node.args

        assert isinstance(output_zp_node, Node)

        assert isinstance(input_dq_node, Node)

        assert isinstance(weight_dq_node, Node)

        quantized_weight = weight_dq_node.args[0]

        assert isinstance(quantized_weight, Node)

        if quantized_weight.op != "call_function" or quantized_weight.target not in (

            torch.quantize_per_tensor,

            torch.quantize_per_channel,

        ):

            continue



                                                                                           

                                                                     

                                                          

                                                                                           

        prepack_args = [quantized_weight] + remaining_func_args

        if func_node.target == F.linear:

            weight_dtype = quantized_weight.args[-1]

            prepack_op = get_linear_prepack_op_for_dtype(weight_dtype)

        elif func_node.target in CONV_FUNCTIONAL_OPS:

            prepack_op = get_qconv_prepack_op(func_node.target)                          

                                                                             

                                                             

            if func_node.target == F.conv1d:

                for i in [2, 3, 4]:

                    if len(prepack_args) > i and isinstance(prepack_args[i], int):

                        prepack_args[i] = (prepack_args[i],)

        elif func_node.target in CONV_TRANSPOSE_FUNCTIONAL_OPS:

            prepack_op = get_qconv_prepack_op(func_node.target)                          

                                                                                       

                                                             

            if func_node.target == F.conv_transpose1d:

                                                 

                for i in [2, 3, 4, 6]:

                    if len(prepack_args) > i and isinstance(prepack_args[i], int):

                        prepack_args[i] = (prepack_args[i],)

                                      

                                                                                                 

                                                                                                            

            if len(prepack_args) > 6:

                prepack_args[5], prepack_args[6] = prepack_args[6], prepack_args[5]

        else:

            raise ValueError(f"Lowering is not supported for op '{func_node.target}'")

        with model.graph.inserting_before(output_scale_node):                          

                                                                                                 

                                                                          

            kwargs = func_node.kwargs

                                                                                       

            if func_node.target == F.linear and "bias" in kwargs:

                kwargs = kwargs.copy()

                kwargs["B"] = kwargs["bias"]

                del kwargs["bias"]

            packed_weight = model.graph.create_node(

                "call_function", prepack_op, tuple(prepack_args), kwargs

            )



                                                                               

        (q_func, q_relu_func) = STATIC_LOWER_FUNCTIONAL_MAP[func_node.target]                       

                                                                                                 

        if q_relu_func is not None:

            func_node.target = q_relu_func if relu_node is not None else q_func

        else:

            func_node.target = q_func

        func_node.args = (

            input_dq_node.args[0],

            packed_weight,

            output_scale_node,

            output_zp_node,

        )

                                                                      

        func_node.kwargs = {}

        q_node.replace_all_uses_with(func_node)

                                                          

        output_zp_node.append(func_node)



                                                                        

        model.graph.erase_node(q_node)

        if relu_node is not None and q_relu_func is not None:

            model.graph.erase_node(relu_node)





def _lower_dynamic_weighted_ref_functional(

    model: GraphModule, qconfig_map: dict[str, QConfigAny]

):

    

    modules = dict(model.named_modules(remove_duplicate=False))

                                                                                        

                                                        

    for n in reversed(model.graph.nodes):

                                                    

                                                                               

                                                                              

                                                      

        func_node = n

                                                                   

        if (

            func_node.op == "call_function"

            and func_node.target == F.relu

            or func_node.op == "call_module"

            and type(modules[str(func_node.target)]) == torch.nn.ReLU

        ):

            relu_node = func_node

            func_node = relu_node.args[0]

        else:

            relu_node = None

        if should_skip_lowering(func_node, qconfig_map):

            continue

                                                                        

                                                                                                         

        if (

            func_node.op != "call_function"

            or func_node.target not in DYNAMIC_LOWER_FUNCTIONAL_MAP

        ):

            continue

        (input_dq_node, weight_dq_node, *remaining_func_args) = func_node.args

        if (

            input_dq_node.op != "call_method"

            or input_dq_node.target != "dequantize"

            or weight_dq_node.op != "call_method"

            or weight_dq_node.target != "dequantize"

        ):

            continue



        input_dynamic_q_node = input_dq_node.args[0]



        if (

            input_dynamic_q_node.op != "call_function"

            or input_dynamic_q_node.target != torch.quantize_per_tensor_dynamic

        ):

            continue



        reduce_range_node = None

        (pattern_input, activation_dtype, reduce_range_node) = input_dynamic_q_node.args

        is_fp16 = activation_dtype == torch.float16

        is_int8 = activation_dtype in [torch.quint8, torch.qint8]

        if not is_int8 and not is_fp16:

            continue



        quantized_weight = weight_dq_node.args[0]

        weight_dtype = quantized_weight.args[-1]



                                                                                     

        dynamic_quant_dtype_key = (activation_dtype, weight_dtype)

        if (

            dynamic_quant_dtype_key

            not in DYNAMIC_LOWER_FUNCTIONAL_MAP[func_node.target]

        ):

            print(

                f"Didn't find dtype combination {dynamic_quant_dtype_key} during "

                f"dynamic quantized op lowering for {func_node.target}"

            )

            continue

        (q_func, q_relu_func) = DYNAMIC_LOWER_FUNCTIONAL_MAP[func_node.target][

            dynamic_quant_dtype_key

        ]



        if q_func is None or q_relu_func is None:

            print(

                "Didn't find corresponding quantized function or quantized relu function "

                f"for {func_node.target}, {dynamic_quant_dtype_key}"

            )

            continue



                                                                                           

                                                                     

                                                          

                                                                                           

        prepack_args = [quantized_weight] + remaining_func_args

        prepack_kwargs = {}

        if func_node.target == F.linear:

            prepack_op = get_linear_prepack_op_for_dtype(weight_dtype)

            kwargs = func_node.kwargs.copy()

            if "bias" in kwargs:

                prepack_kwargs["B"] = kwargs["bias"]

                del kwargs["bias"]

                func_node.kwargs = kwargs

        elif func_node.target in CONV_FUNCTIONAL_OPS:

            prepack_op = get_qconv_prepack_op(func_node.target)

                                                                             

                                                             

            if func_node.target == F.conv1d:

                for i in [2, 3, 4]:

                    if len(prepack_args) > i and isinstance(prepack_args[i], int):

                        prepack_args[i] = (prepack_args[i],)

        else:

            raise ValueError(f"Lowering is not supported for op '{func_node.target}'")

        with model.graph.inserting_before(func_node):

            packed_weight = model.graph.create_node(

                "call_function", prepack_op, tuple(prepack_args), prepack_kwargs

            )



                                                                               

        func_node.target = q_relu_func if relu_node is not None else q_func

        if is_int8:

            func_node.args = (pattern_input, packed_weight, reduce_range_node)

        else:

            func_node.args = (pattern_input, packed_weight)



        if relu_node is not None:

            relu_node.replace_all_uses_with(func_node)



                                                   

        if relu_node is not None:

            model.graph.erase_node(relu_node)





def _lower_quantized_binary_op(model: GraphModule, qconfig_map: dict[str, QConfigAny]):

    binary_ops_to_lower: list[Callable] = [

        operator.add,

        torch.add,

        operator.mul,

        torch.mul,

        torch.matmul,

    ]

    modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

                                                                                         

        (q_node, relu_node, bop_node) = _match_static_pattern(

            n,

            modules,

            qconfig_map,

            binary_ops_to_lower,

            dequantize_node_arg_indices=[0, 1],

        )

        if q_node is None:

            continue

        assert bop_node is not None

        (_, scale_node, zero_point_node, _) = q_node.args



                                      

        num_dq_nodes = 0

        for arg in bop_node.args:

            if not is_dequantize_node(arg):

                continue

            dq_node = arg

            assert isinstance(dq_node, Node)

            dn_input = dq_node.args[0]

            bop_node.replace_input_with(dq_node, dn_input)                          

            num_dq_nodes += 1

        assert num_dq_nodes > 0



                                                       

        assert bop_node.target in QBIN_OP_MAPPING

        binop_to_qbinop = QBIN_OP_MAPPING if relu_node is None else QBIN_RELU_OP_MAPPING

        qbin_op = binop_to_qbinop[bop_node.target]

                                                  

                

        qop_node_args = list(bop_node.args)

                                   

                                                                          

        if num_dq_nodes == 2:

            qop_node_args.extend([scale_node, zero_point_node])

                                                                                

        with model.graph.inserting_after(q_node):

            qop_node = create_node_from_old_node_preserve_meta(

                model.graph,

                ("call_function", qbin_op, tuple(qop_node_args), {}),

                bop_node,

            )

            q_node.replace_all_uses_with(qop_node)



                                                                            

        model.graph.erase_node(q_node)

        if relu_node is not None:

            model.graph.erase_node(relu_node)

        model.graph.erase_node(bop_node)





def special_pattern_replacement(model: GraphModule):

    modules = dict(model.named_modules(remove_duplicate=False))

    for n in model.graph.nodes:

        q_node = n

        is_quantize = q_node.target == torch.quantize_per_tensor

        is_to_fp16 = (

            q_node.op == "call_method"

            and q_node.target == "to"

            and len(q_node.args) == 2

            and q_node.args[1] == torch.float16

        )

        if not (is_quantize or is_to_fp16):

            continue

        ref_node = q_node.args[0]

                                                                  

                                                                    

                                                                                         

        is_call_function, is_call_method, is_call_module = is_fixed_qparams_node(

            ref_node, modules

        )

        if is_to_fp16 and (is_call_function or is_call_method or is_call_module):

                                                                               

                            

                                                                                                  

                                                       

            continue



        is_call_function, is_call_method, is_call_module = is_default_node(

            ref_node, modules

        )

        if is_to_fp16 and (is_call_function or is_call_method or is_call_module):

                                                                               

            continue



                                               

        is_call_function, is_call_method, is_call_module = is_special_pattern_node(

            ref_node, modules

        )

        if not (is_call_module or is_call_function or is_call_method):

            continue

        assert len(ref_node.args) > 0 or len(ref_node.kwargs) > 0

        dq_node_or_nodes = (

            ref_node.args[0]

            if len(ref_node.args) > 0

            else next(iter(ref_node.kwargs.values()))

        )

        assert isinstance(dq_node_or_nodes, (Node, tuple, list))

        is_dequantize = False

        if isinstance(dq_node_or_nodes, Node):

            is_dequantize = (

                dq_node_or_nodes.op == "call_method"

                and dq_node_or_nodes.target == "dequantize"

            )

        elif isinstance(dq_node_or_nodes, (tuple, list)):

            is_dequantize = all(

                x.op == "call_method" and x.target == "dequantize"

                for x in dq_node_or_nodes

            )



        if not is_dequantize:

            continue



                                                                      

        if is_call_module:

            ref_module = modules[ref_node.target]

            if type(ref_module) in SPECIAL_PATTERN_LOWER_MODULE_MAP and is_quantize:

                qmodule_cls = SPECIAL_PATTERN_LOWER_MODULE_MAP.get(type(ref_module))

                scale_node = q_node.args[1]

                zero_point_node = q_node.args[2]

                output_scale = getattr(model, scale_node.target)

                output_zero_point = getattr(model, zero_point_node.target)



                qmodule = qmodule_cls.from_reference(                           

                    ref_module, output_scale, output_zero_point

                )

                                                                

                parent_name, module_name = _parent_name(ref_node.target)

                setattr(modules[parent_name], module_name, qmodule)



                                 

        dq_nodes: list[Node] = []

        if isinstance(dq_node_or_nodes, Node):

            dq_nodes = [dq_node_or_nodes]

        elif isinstance(dq_node_or_nodes, (tuple, list)):

            dq_nodes = list(dq_node_or_nodes)



        for dq_node in dq_nodes:

            dn_input = dq_node.args[0]

            ref_node.replace_input_with(dq_node, dn_input)



                           

        qnode_qparams = list(q_node.args)[1:]

                                                             

        q_node_input = q_node.args[0]

        q_node.replace_all_uses_with(q_node_input)

        model.graph.erase_node(q_node)



        is_call_function, is_call_method, is_call_module = is_default_node(

            ref_node, modules

        )

        if is_call_function:

                                                                                                  

                                                                                 

                                    

            qop = get_quantized_operator(ref_node.target)

            args = list(ref_node.args)

            kwargs = dict(ref_node.kwargs)

            if qop in QOP_TO_ARG_NAMES_TO_SKIP:

                args_to_skip = QOP_TO_ARG_NAMES_TO_SKIP[qop]

                for arg in args_to_skip:

                    if arg in kwargs:

                        kwargs.pop(arg)

            kwargs["output_scale"] = qnode_qparams[0]

            kwargs["output_zero_point"] = qnode_qparams[1]

            with model.graph.inserting_after(qnode_qparams[1]):

                qop_node = create_node_from_old_node_preserve_meta(

                    model.graph, ("call_function", qop, tuple(args), kwargs), ref_node

                )

                ref_node.replace_all_uses_with(qop_node)

                model.graph.erase_node(ref_node)

        else:

                                                            

            for n in qnode_qparams:

                if isinstance(n, Node):

                    model.graph.erase_node(n)



    return model





def _lower_getattr_tensor_metadta_op(model: GraphModule):

    

    for n in model.graph.nodes:

        if is_getattr_tensor_metadata_node(n):

            maybe_dq = n.args[0]

            if maybe_dq.op != "call_method" or maybe_dq.target != "dequantize":

                continue

                                      

            args = list(n.args)

            args[0] = n.args[0].args[0]

            n.args = tuple(args)





def _lower_get_tensor_info_op(model: GraphModule):

    

    for n in model.graph.nodes:

        if not is_get_tensor_info_node(n):

            continue

        maybe_dq = n.args[0]

        if maybe_dq.op != "call_method" or maybe_dq.target != "dequantize":

            continue

                                  

        args = list(n.args)

        args[0] = n.args[0].args[0]

        n.args = tuple(args)





def _lower_to_native_backend(

    model: GraphModule,

    qconfig_map: dict[str, QConfigAny],

    node_name_to_scope: dict[str, tuple[str, type]],

    keep_original_weights: bool = False,

) -> GraphModule:

    

    _lower_static_weighted_ref_module(model, qconfig_map)

    _lower_static_weighted_ref_module_with_two_inputs(model, qconfig_map)

    _lower_dynamic_weighted_ref_module(model)

    _lower_weight_only_weighted_ref_module(model)

    _lower_static_weighted_ref_functional(model, qconfig_map)

    _lower_dynamic_weighted_ref_functional(model, qconfig_map)

    _lower_quantized_binary_op(model, qconfig_map)

    _lower_getattr_tensor_metadta_op(model)

    _lower_get_tensor_info_op(model)

    special_pattern_replacement(model)

    model.graph.eliminate_dead_code()

    model = fold_weight(model, node_name_to_scope, keep_original_weights)

    model.graph.eliminate_dead_code()

    model.recompile()

    model.graph.lint()

    return model

