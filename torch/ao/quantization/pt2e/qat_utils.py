                          

import copy

import dataclasses

import itertools

import operator

from typing import Any, Callable, Optional, TYPE_CHECKING



import torch

import torch.nn.functional as F

from torch.ao.quantization.fx._decomposed import quantized_decomposed_lib              

from torch.ao.quantization.pt2e.export_utils import _WrapperModule

from torch.ao.quantization.quantizer import (

    DerivedQuantizationSpec,

    EdgeOrNode,

    QuantizationSpecBase,

    SharedQuantizationSpec,

)

from torch.fx import Graph, GraphModule, Node

from torch.fx.subgraph_rewriter import replace_pattern_with_filters, ReplacedPatterns



from .utils import (

    _get_aten_graph_module_for_pattern,

    _is_bn_node,

    _is_conv_or_conv_transpose_node,

    _is_conv_transpose_fn,

    fold_bn_weights_into_conv_node,

)





if TYPE_CHECKING:

    from torch.fx.passes.utils.matcher_with_name_node_map_utils import InternalMatch



__all__ = []                               





def _get_quantized_conv_bn_example_inputs_kwargs(

    is_per_channel: bool,

    has_bias: bool,

    bias_is_quantized: bool,

    is_cuda: bool,

) -> dict[str, Any]:

    

    kwargs = {}

                                                                       

                                                               

    if is_per_channel:

        kwargs["weight_scale"] = torch.tensor([1], dtype=torch.float)

        kwargs["weight_zero_point"] = torch.tensor([0], dtype=torch.int)

        if has_bias and bias_is_quantized:

            kwargs["bias_scale"] = torch.tensor([1], dtype=torch.float)

            kwargs["bias_zero_point"] = torch.tensor([0], dtype=torch.int)

    if has_bias:

        kwargs["conv_bias"] = torch.randn(1)

    if is_cuda:

        for k, v in kwargs.items():

            if isinstance(v, torch.Tensor):

                kwargs[k] = v.cuda()

    return kwargs





def _get_conv_bn_pattern(conv_fn: Callable) -> Callable:

    def _conv_bn_pattern(

        x: torch.Tensor,

        conv_weight: torch.Tensor,

        conv_bias: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

    ) -> torch.Tensor:

        x = conv_fn(x, conv_weight, conv_bias)

        x = F.batch_norm(

            x, bn_running_mean, bn_running_var, bn_weight, bn_bias, training=True

        )

        return x



    return _WrapperModule(_conv_bn_pattern)





                                               

def _get_qat_conv_bn_pattern(conv_fn: Callable) -> Callable:

    def _qat_conv_bn_pattern(

        x: torch.Tensor,

        conv_weight: torch.Tensor,

        conv_bias: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

    ) -> torch.Tensor:

        

                                 

        bn_eps = 1e-5

        running_std = torch.sqrt(bn_running_var + bn_eps)

        scale_factor = bn_weight / running_std

        weight_shape = [1] * len(conv_weight.shape)

        weight_in_channel_axis = 1 if _is_conv_transpose_fn(conv_fn) else 0

        weight_shape[weight_in_channel_axis] = -1

        bias_shape = [1] * len(conv_weight.shape)

        bias_shape[1] = -1

        scaled_weight = conv_weight * scale_factor.reshape(weight_shape)

        zero_bias = torch.zeros_like(conv_bias, dtype=x.dtype)

        x = conv_fn(x, scaled_weight, zero_bias)

        x = x / scale_factor.reshape(bias_shape)

        x = x + conv_bias.reshape(bias_shape)

        x = F.batch_norm(

            x,

            bn_running_mean,

            bn_running_var,

            bn_weight,

            bn_bias,

            training=True,

            eps=bn_eps,

        )

        return x



    return _WrapperModule(_qat_conv_bn_pattern)





def _get_qat_conv_bn_pattern_no_conv_bias(conv_fn: Callable) -> Callable:

    def _qat_conv_bn_pattern_no_conv_bias(

        x: torch.Tensor,

        conv_weight: torch.Tensor,

                                                 

        conv_bias: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

    ) -> torch.Tensor:

        

                                 

        bn_eps = 1e-5

        running_std = torch.sqrt(bn_running_var + bn_eps)

        scale_factor = bn_weight / running_std

        weight_shape = [1] * len(conv_weight.shape)

        weight_in_channel_axis = 1 if _is_conv_transpose_fn(conv_fn) else 0

        weight_shape[weight_in_channel_axis] = -1

        bias_shape = [1] * len(conv_weight.shape)

        bias_shape[1] = -1

        scaled_weight = conv_weight * scale_factor.reshape(weight_shape)

        x = conv_fn(x, scaled_weight, None)

        x = x / scale_factor.reshape(bias_shape)

        x = F.batch_norm(

            x,

            bn_running_mean,

            bn_running_var,

            bn_weight,

            bn_bias,

            training=True,

            eps=bn_eps,

        )

        return x



    return _WrapperModule(_qat_conv_bn_pattern_no_conv_bias)





def _append_qdq(x, is_per_channel, is_bias, kwargs):

    

                                           

    per_channel_axis = 0

    scale_key = "bias_scale" if is_bias else "weight_scale"

    zp_key = "bias_zero_point" if is_bias else "weight_zero_point"

    scale = kwargs[scale_key] if is_per_channel else 1.0

    zp = kwargs[zp_key] if is_per_channel else 0

    qmin = -127

    qmax = 127

    dtype = torch.int8



    qd = torch.ops.quantized_decomposed

    if is_per_channel:

        x = qd.quantize_per_channel(x, scale, zp, per_channel_axis, qmin, qmax, dtype)

        x = qd.dequantize_per_channel(x, scale, zp, per_channel_axis, qmin, qmax, dtype)

    else:

        x = qd.quantize_per_tensor(x, scale, zp, qmin, qmax, dtype)

        x = qd.dequantize_per_tensor(x, scale, zp, qmin, qmax, dtype)

    return x





def _get_quantized_qat_conv_bn_pattern(

    is_per_channel: bool,

    has_bias: bool,

    bias_is_quantized: bool,

    conv_fn: Callable,

    bn_is_training: bool,

) -> Callable:

    

                             

    bn_eps = 1e-5



    def _quantized_qat_conv_bn_pattern(

        x: torch.Tensor,

        conv_weight: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

        **kwargs,

    ) -> torch.Tensor:

        running_std = torch.sqrt(bn_running_var + bn_eps)

        scale_factor = bn_weight / running_std

        weight_shape = [1] * len(conv_weight.shape)

        weight_shape[0] = -1

        bias_shape = [1] * len(conv_weight.shape)

        bias_shape[1] = -1

        scaled_weight = conv_weight * scale_factor.reshape(weight_shape)

        scaled_weight = _append_qdq(

            scaled_weight,

            is_per_channel,

            is_bias=False,

            kwargs=kwargs,

        )

        if has_bias:

            zero_bias = torch.zeros_like(kwargs["conv_bias"], dtype=x.dtype)

            if bias_is_quantized:

                zero_bias = _append_qdq(

                    zero_bias,

                    is_per_channel,

                    is_bias=True,

                    kwargs=kwargs,

                )

            x = conv_fn(x, scaled_weight, zero_bias)

        else:

            x = conv_fn(x, scaled_weight, None)

        x = x / scale_factor.reshape(bias_shape)

        if has_bias:

            x = x + kwargs["conv_bias"].reshape(bias_shape)

        x = F.batch_norm(

            x,

            bn_running_mean,

            bn_running_var,

            bn_weight,

            bn_bias,

            training=bn_is_training,

            eps=bn_eps,

        )

        return x



    return _WrapperModule(_quantized_qat_conv_bn_pattern)





def _get_folded_quantized_qat_conv_bn_pattern(

    is_per_channel: bool,

    has_bias: bool,

    bias_is_quantized: bool,

    conv_fn: Callable,

    bn_is_training: bool,

) -> Callable:

    

                             

    bn_eps = 1e-5



    def _folded_quantized_qat_conv_bn_pattern(

        x: torch.Tensor,

        conv_weight: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

        **kwargs,

    ) -> torch.Tensor:

        conv_weight = _append_qdq(

            conv_weight,

            is_per_channel,

            is_bias=False,

            kwargs=kwargs,

        )

        if has_bias:

            bias = kwargs["conv_bias"]

            if bias_is_quantized:

                bias = _append_qdq(

                    bias,

                    is_per_channel,

                    is_bias=True,

                    kwargs=kwargs,

                )

        else:

            bias = None

        x = conv_fn(x, conv_weight, bias)

        x = F.batch_norm(

            x,

            bn_running_mean,

            bn_running_var,

            bn_weight,

            bn_bias,

            training=bn_is_training,

            eps=bn_eps,

        )

        return x



    return _WrapperModule(_folded_quantized_qat_conv_bn_pattern)





def _has_conv_bias_filter(

    match: "InternalMatch",

    original_graph: Graph,

    pattern_graph: Graph,

) -> bool:

    

    for n in match.nodes_map.values():

        if _is_conv_or_conv_transpose_node(n):

            return len(n.args) > 2 and n.args[2] is not None

    raise ValueError("Could not find conv node in matched conv + bn pattern")





def _no_conv_bias_filter(

    match: "InternalMatch",

    original_graph: Graph,

    pattern_graph: Graph,

) -> bool:

    

    return not _has_conv_bias_filter(match, original_graph, pattern_graph)





def _is_quantize(n: Node) -> bool:

    return n.target in [

        torch.ops.quantized_decomposed.quantize_per_tensor.default,

        torch.ops.quantized_decomposed.quantize_per_tensor.tensor,

        torch.ops.quantized_decomposed.quantize_per_channel.default,

    ]





def _is_dequantize(n: Node) -> bool:

    return n.target in [

        torch.ops.quantized_decomposed.dequantize_per_tensor.default,

        torch.ops.quantized_decomposed.dequantize_per_tensor.tensor,

        torch.ops.quantized_decomposed.dequantize_per_channel.default,

    ]





def _get_conv_bn_pattern_nodes(r: ReplacedPatterns) -> dict[str, tuple[Node, Node]]:

    



    def _get_nodes(nodes: list[Node]) -> tuple[Node, Node, Optional[Node]]:

        

        conv_node, bn_node, getitem_node = None, None, None

        for n in nodes:

            if n.op != "call_function":

                continue

            if _is_conv_or_conv_transpose_node(n):

                assert conv_node is None

                conv_node = n

            if _is_bn_node(n):

                assert bn_node is None

                bn_node = n

            if n.target == operator.getitem:

                assert getitem_node is None

                getitem_node = n

        assert conv_node is not None

        assert bn_node is not None

        return (conv_node, bn_node, getitem_node)



    def _get_q_dq_nodes(n: Node) -> tuple[Node, Node, Node]:

        

        assert _is_dequantize(n)

        q_node = n.args[0]

        assert isinstance(q_node, Node)

        assert _is_quantize(q_node)

        orig_node = q_node.args[0]

        assert isinstance(orig_node, Node)

        return (orig_node, q_node, n)



    original_nodes = list(_filter_nodes_map(r.nodes_map).values())

    o_conv, o_bn, o_getitem = _get_nodes(original_nodes)

    r_conv, r_bn, r_getitem = _get_nodes(r.replacements)



                                                               

    assert o_getitem is None

    assert r_getitem is None

    mapping = {

        "conv": (o_conv, r_conv),

        "bn": (o_bn, r_bn),

    }



                                   

                                                                                   

                                                                                      

    (p_conv, _, _) = _get_nodes(list(r.nodes_map.keys()))

    (p_conv_input, p_conv_weight, *_) = p_conv.args

    (r_conv_input, r_conv_weight, *_) = r_conv.args

    assert isinstance(p_conv_input, Node)

    assert isinstance(p_conv_weight, Node)

    assert isinstance(r_conv_input, Node)

    assert isinstance(r_conv_weight, Node)

    o_conv_input = r.nodes_map[p_conv_input]

    o_conv_weight = r.nodes_map[p_conv_weight]



                                                           

    if _is_dequantize(p_conv_weight):

        p_conv_weight, p_conv_weight_q, p_conv_weight_dq = _get_q_dq_nodes(

            p_conv_weight

        )

        r_conv_weight, r_conv_weight_q, r_conv_weight_dq = _get_q_dq_nodes(

            r_conv_weight

        )

        o_conv_weight = r.nodes_map[p_conv_weight]

        o_conv_weight_q = r.nodes_map[p_conv_weight_q]

        o_conv_weight_dq = r.nodes_map[p_conv_weight_dq]

        mapping["conv_weight_q"] = (o_conv_weight_q, r_conv_weight_q)

        mapping["conv_weight_dq"] = (o_conv_weight_dq, r_conv_weight_dq)

    mapping["conv_input"] = (o_conv_input, r_conv_input)

    mapping["conv_weight"] = (o_conv_weight, r_conv_weight)



                       

    if len(p_conv.args) > 2 and len(r_conv.args) > 2:

        p_conv_bias = p_conv.args[2]

        r_conv_bias = r_conv.args[2]

        assert isinstance(p_conv_bias, Node)

        assert isinstance(r_conv_bias, Node)

        o_conv_bias = r.nodes_map[p_conv_bias]



                                                             

        if _is_dequantize(p_conv_bias):

            p_conv_bias, p_conv_bias_q, p_conv_bias_dq = _get_q_dq_nodes(p_conv_bias)

            r_conv_bias, r_conv_bias_q, r_conv_bias_dq = _get_q_dq_nodes(r_conv_bias)

            o_conv_bias = r.nodes_map[p_conv_bias]

            o_conv_bias_q = r.nodes_map[p_conv_bias_q]

            o_conv_bias_dq = r.nodes_map[p_conv_bias_dq]

            mapping["conv_bias_q"] = (o_conv_bias_q, r_conv_bias_q)

            mapping["conv_bias_dq"] = (o_conv_bias_dq, r_conv_bias_dq)

        mapping["conv_bias"] = (o_conv_bias, r_conv_bias)

    return mapping





def _filter_nodes_map(nodes_map: dict[Node, Node]) -> dict[Node, Node]:

    

    new_nodes_map: dict[Node, Node] = {}

    for pattern_node, graph_node in nodes_map.items():

                          

        if graph_node is None:

            continue

                                        

        if pattern_node.op == "placeholder":

            continue

        new_nodes_map[pattern_node] = graph_node

    return new_nodes_map





                                                                                    

def _copy_over_literal_conv_args(original_node: Node, new_node: Node):

    

    assert _is_conv_or_conv_transpose_node(original_node)

    assert _is_conv_or_conv_transpose_node(new_node)

                                                                                      

    new_args = list(new_node.args)

    if len(new_args) < 3:

                                                                       

        new_args.append(None)

    new_node.args = tuple(new_args[:3]) + original_node.args[3:]





def _update_conv_input_qspec_map_after_replacement(

    original_node: Node, replacement_node: Node

):

    

    assert _is_conv_or_conv_transpose_node(original_node)

    assert _is_conv_or_conv_transpose_node(replacement_node)

    if "quantization_annotation" not in original_node.meta:

        return

    original_input_qspec_map = original_node.meta[

        "quantization_annotation"

    ].input_qspec_map

    input_qspec_map = {}

                                                                          

                                                                      

                                                                                                        

    all_configs = list(original_input_qspec_map.items())

                      

    input_qspec_map[replacement_node.args[0]] = all_configs[0][1]

            

    input_qspec_map[replacement_node.args[1]] = all_configs[1][1]

          

    if len(replacement_node.args) > 2 and len(all_configs) > 2:

        input_qspec_map[replacement_node.args[2]] = all_configs[2][1]

    replacement_node.meta["quantization_annotation"].input_qspec_map = input_qspec_map





def _update_special_qspecs_after_replacement(

    node: Node,

    original_to_replacement_node: dict[Node, Node],

):

    



    def _get_new_edge_or_node(edge_or_node: EdgeOrNode):

        if isinstance(edge_or_node, Node):

            _node = edge_or_node

            return original_to_replacement_node.get(_node, _node)

        elif (

            isinstance(edge_or_node, tuple)

            and len(edge_or_node) == 2

            and all(isinstance(x, Node) for x in edge_or_node)

        ):

            src, dest = edge_or_node

            return (

                original_to_replacement_node.get(src, src),

                original_to_replacement_node.get(dest, dest),

            )

        else:

            raise ValueError("unexpected type for edge_or_node: ", type(edge_or_node))



    def _get_new_qspec(qspec: QuantizationSpecBase):

        if isinstance(qspec, SharedQuantizationSpec):

            new_edge_or_node = _get_new_edge_or_node(qspec.edge_or_node)

            return SharedQuantizationSpec(new_edge_or_node)

        elif isinstance(qspec, DerivedQuantizationSpec):

            new_derived_from = [_get_new_edge_or_node(x) for x in qspec.derived_from]

            return dataclasses.replace(qspec, derived_from=new_derived_from)

        else:

            return qspec



    if "quantization_annotation" not in node.meta:

        return

    annotation = node.meta["quantization_annotation"]

    for input_node, qspec in annotation.input_qspec_map.items():

        annotation.input_qspec_map[input_node] = _get_new_qspec(qspec)

    annotation.output_qspec = _get_new_qspec(annotation.output_qspec)





def _fuse_conv_bn_qat(m: GraphModule) -> GraphModule:

                                           

    _conv1d_bn_example_inputs = (

        torch.randn(1, 1, 3),     

        torch.randn(1, 1, 1),               

        torch.randn(1),             

        torch.randn(1),             

        torch.randn(1),           

        torch.randn(1),                   

        torch.randn(1),                  

    )



                                           

    _conv2d_bn_example_inputs = (

        torch.randn(1, 1, 3, 3),     

        torch.randn(1, 1, 1, 1),               

        torch.randn(1),             

        torch.randn(1),             

        torch.randn(1),           

        torch.randn(1),                   

        torch.randn(1),                  

    )



    has_bn = any(_is_bn_node(n) for n in m.graph.nodes)

    if not has_bn:

        return m

    is_cuda_options = [True, False] if torch.cuda.is_available() else [False]

    for is_cuda in is_cuda_options:

        m = _fuse_conv_bn_qat_helper(

            m, F.conv1d, _conv1d_bn_example_inputs, is_cuda=is_cuda

        )

        m = _fuse_conv_bn_qat_helper(

            m, F.conv2d, _conv2d_bn_example_inputs, is_cuda=is_cuda

        )

        m = _fuse_conv_bn_qat_helper(

            m, F.conv_transpose1d, _conv1d_bn_example_inputs, is_cuda=is_cuda

        )

        m = _fuse_conv_bn_qat_helper(

            m, F.conv_transpose2d, _conv2d_bn_example_inputs, is_cuda=is_cuda

        )

    return m





def _fuse_conv_bn_qat_helper(

    m: GraphModule,

    conv_fn: Callable,

    example_inputs: tuple[Any, ...],

    is_cuda: bool,

) -> GraphModule:

    

    m.graph.eliminate_dead_code()

    m.recompile()



    conv_bn_pattern = _get_conv_bn_pattern(conv_fn)

    match_pattern = _get_aten_graph_module_for_pattern(

        conv_bn_pattern,

        example_inputs,

        is_cuda,

    )



                                               

     

                                                                                   

                                                                               

                                                                                     



    qat_conv_bn_pattern = _get_qat_conv_bn_pattern(conv_fn)

    replacement_pattern_with_conv_bias = _get_aten_graph_module_for_pattern(

        qat_conv_bn_pattern,

        example_inputs,

        is_cuda,

    )

    replacements_with_conv_bias = replace_pattern_with_filters(

        m,

        match_pattern,

        replacement_pattern_with_conv_bias,

        match_filters=[_has_conv_bias_filter],

        ignore_literals=True,

    )

    m.recompile()



                                                  



    qat_conv_bn_pattern_no_conv_bias = _get_qat_conv_bn_pattern_no_conv_bias(conv_fn)

    replacement_pattern_no_conv_bias = _get_aten_graph_module_for_pattern(

        qat_conv_bn_pattern_no_conv_bias,

        example_inputs,

        is_cuda,

    )

    replacements_no_conv_bias = replace_pattern_with_filters(

        m,

        match_pattern,

        replacement_pattern_no_conv_bias,

        match_filters=[_no_conv_bias_filter],

        ignore_literals=True,

    )

    m.recompile()



                               

     

                                                                             

                                              

     

                                                                                    

                                                             

     

                                                                      

                                                                

     

                                                                                    

                                                                             

     

                                                                                 

                                                                                     

                                                                            



    all_original_to_replacement_nodes = {}

    for r in replacements_with_conv_bias + replacements_no_conv_bias:

        replacement_dict = _get_conv_bn_pattern_nodes(r)

                                                    

        conv_nn_module = replacement_dict["conv"][0].meta.get("nn_module_stack", None)

        for k, node_tuple in replacement_dict.items():

            original_node, replacement_node = node_tuple

                                                                                  

            replacement_node.meta = original_node.meta

                                                                                   

                                                                                

            if (

                k in ["conv_input", "conv_weight"]

                and conv_nn_module

                and "nn_module_stack" not in replacement_node.meta

            ):

                replacement_node.meta["nn_module_stack"] = copy.deepcopy(conv_nn_module)

            if _is_conv_or_conv_transpose_node(original_node):

                                                        

                _copy_over_literal_conv_args(original_node, replacement_node)

                                                                                     

                _update_conv_input_qspec_map_after_replacement(

                    original_node, replacement_node

                )

            all_original_to_replacement_nodes[original_node] = replacement_node



                                                                                       

    for n in m.graph.nodes:

        _update_special_qspecs_after_replacement(n, all_original_to_replacement_nodes)



    return m





def _duplicate_dequantize_node(m: GraphModule):

    

    dq_op = torch.ops.quantized_decomposed.dequantize_per_tensor

    for n in m.graph.nodes:

        if n.op != "call_function" or n.target != dq_op or len(n.users) == 1:

            continue

        for user in list(n.users):

            with m.graph.inserting_before(n):

                new_node = m.graph.create_node("call_function", dq_op, n.args, n.kwargs)

            user.replace_input_with(n, new_node)

        m.graph.erase_node(n)

    m.recompile()





def _remove_extra_dequantize(m: GraphModule):

    

    dq_op = torch.ops.quantized_decomposed.dequantize_per_tensor

    for n in m.graph.nodes:

        dq_users = [

            user

            for user in n.users

            if user.op == "call_function" and user.target == dq_op

        ]

        if len(dq_users) > 1:

            with m.graph.inserting_after(dq_users[0]):

                new_node = m.graph.create_node(

                    "call_function", dq_op, dq_users[0].args, {}

                )

            for dq_user in dq_users:

                dq_user.replace_all_uses_with(new_node)

                m.graph.erase_node(dq_user)

    m.recompile()





def _copy_over_q_dq_args(original_node: Node, replacement_node: Node):

    

                                                                              

                                                                                     

    assert original_node.target == replacement_node.target

    if original_node.target in (

        torch.ops.quantized_decomposed.quantize_per_tensor.default,

        torch.ops.quantized_decomposed.dequantize_per_tensor.default,

    ):

                                                     

        start_copy_arg_index = 1

    elif original_node.target in (

        torch.ops.quantized_decomposed.quantize_per_channel.default,

        torch.ops.quantized_decomposed.dequantize_per_channel.default,

    ):

                                                           

        start_copy_arg_index = 3

    else:

        raise ValueError(

            f"Expected quantize/dequantize nodes, got '{original_node.target}'"

        )

    replacement_node.args = (

        replacement_node.args[:start_copy_arg_index]

        + original_node.args[start_copy_arg_index:]

    )





def _fold_conv_bn_qat(m: GraphModule) -> GraphModule:

                                                                                

    _quantized_conv1d_bn_example_inputs = (

        torch.randn(1, 1, 3),     

        torch.randn(1, 1, 1),               

        torch.randn(1),             

        torch.randn(1),           

        torch.randn(1),                   

        torch.randn(1),                  

    )



                                                                                

    _quantized_conv2d_bn_example_inputs = (

        torch.randn(1, 1, 3, 3),     

        torch.randn(1, 1, 1, 1),               

        torch.randn(1),             

        torch.randn(1),           

        torch.randn(1),                   

        torch.randn(1),                  

    )



    has_bn = any(_is_bn_node(n) for n in m.graph.nodes)

    if not has_bn:

        return m

    is_cuda_options = [True, False] if torch.cuda.is_available() else [False]

    for is_cuda in is_cuda_options:

        m = _fold_conv_bn_qat_helper(

            m, F.conv1d, _quantized_conv1d_bn_example_inputs, is_cuda=is_cuda

        )

        m = _fold_conv_bn_qat_helper(

            m, F.conv2d, _quantized_conv2d_bn_example_inputs, is_cuda=is_cuda

        )

        m = _fold_conv_bn_qat_helper(

            m, F.conv_transpose1d, _quantized_conv1d_bn_example_inputs, is_cuda=is_cuda

        )

        m = _fold_conv_bn_qat_helper(

            m, F.conv_transpose2d, _quantized_conv2d_bn_example_inputs, is_cuda=is_cuda

        )



                                                                

    for node in m.graph.nodes:

        if (

            node.target == torch.ops.aten.add_.Tensor

            and node.args[0].op == "get_attr"

            and node.args[1] == 1

            and (

                torch.nn.modules.batchnorm.BatchNorm2d

                in [val[1] for val in node.meta["source_fn_stack"]]

                or torch.nn.modules.batchnorm.BatchNorm1d

                in [val[1] for val in node.meta["source_fn_stack"]]

            )

        ):

            m.graph.erase_node(node)



    m.graph.eliminate_dead_code()

    m.recompile()



    return m





def _fold_conv_bn_qat_helper(

    m: GraphModule,

    conv_fn: Callable,

    example_inputs: tuple[Any, ...],

    is_cuda: bool,

) -> GraphModule:

    



    m.graph.eliminate_dead_code()

    m.recompile()

    _duplicate_dequantize_node(m)



                                                                   

    replacements = []

    replacement_options = itertools.product(

        [True, False],                  

        [True, False],            

        [True, False],                     

        [True, False],                  

    )

    for (

        is_per_channel,

        has_bias,

        bias_is_quantized,

        bn_is_training,

    ) in replacement_options:

                                                                                               

                                                                                       

        if not has_bias and bias_is_quantized:

            continue

        kwargs = _get_quantized_conv_bn_example_inputs_kwargs(

            is_per_channel, has_bias, bias_is_quantized, is_cuda

        )

        match_pattern = _get_quantized_qat_conv_bn_pattern(

            is_per_channel, has_bias, bias_is_quantized, conv_fn, bn_is_training

        )

        match_pattern = _get_aten_graph_module_for_pattern(

            match_pattern,

            example_inputs,

            is_cuda,

            **kwargs,

        )

        replacement_pattern = _get_folded_quantized_qat_conv_bn_pattern(

            is_per_channel, has_bias, bias_is_quantized, conv_fn, bn_is_training

        )

        replacement_pattern = _get_aten_graph_module_for_pattern(

            replacement_pattern,

            example_inputs,

            is_cuda,

            **kwargs,

        )

        replacements.extend(

            replace_pattern_with_filters(

                m,

                match_pattern,

                replacement_pattern,

                ignore_literals=True,

            )

        )

    m.recompile()

    _remove_extra_dequantize(m)



    for r in replacements:

        node_map = _get_conv_bn_pattern_nodes(r)



                                                             

        for original_node, replacement_node in node_map.values():

            replacement_node.meta = original_node.meta



                                                                                

        _copy_over_q_dq_args(*node_map["conv_weight_q"])

        _copy_over_q_dq_args(*node_map["conv_weight_dq"])

        if "conv_bias_q" in node_map:

            assert "conv_bias_dq" in node_map

            _copy_over_q_dq_args(*node_map["conv_bias_q"])

            _copy_over_q_dq_args(*node_map["conv_bias_dq"])



                                             

        conv_bias = None

        (_, conv_node) = node_map["conv"]

        (_, bn_node) = node_map["bn"]

        (_, conv_weight) = node_map["conv_weight"]

        if "conv_bias" in node_map:

            (_, conv_bias) = node_map["conv_bias"]

        fold_bn_weights_into_conv_node(conv_node, conv_weight, conv_bias, bn_node, m)



                                         

        for original_node in _filter_nodes_map(r.nodes_map).values():

            if _is_conv_or_conv_transpose_node(original_node):

                _copy_over_literal_conv_args(original_node, conv_node)



    m.graph.eliminate_dead_code()

    m.recompile()

    return m

