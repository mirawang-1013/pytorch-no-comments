                          

import logging

from typing import Optional



import torch

from torch._export.error import InternalError

from torch.ao.quantization.pt2e.utils import (

    _filter_sym_size_users,

    _find_q_dq_node_for_user,

    _is_valid_annotation,

)

from torch.ao.quantization.quantizer import QuantizationSpecBase

from torch.fx.passes.infra.pass_base import PassBase, PassResult





logger = logging.getLogger(__name__)

logger.setLevel(logging.ERROR)



__all__ = ["PortNodeMetaForQDQ"]



_METADATA_TO_PORT = [

    "stack_trace",

    "quantization_tag",

]



_QUANTIZE_OPS = [

    torch.ops.quantized_decomposed.quantize_per_tensor.default,

    torch.ops.quantized_decomposed.quantize_per_tensor.tensor,

    torch.ops.quantized_decomposed.quantize_per_channel.default,

    torch.ops.pt2e_quant.quantize_affine,

]



_DEQUANTIZE_OPS = [

    torch.ops.quantized_decomposed.dequantize_per_tensor.default,

    torch.ops.quantized_decomposed.dequantize_per_tensor.tensor,

    torch.ops.quantized_decomposed.dequantize_per_channel.default,

    torch.ops.pt2e_quant.dequantize_affine,

]



_CHOOSE_QPARAMS_OPS = [

    torch.ops.quantized_decomposed.choose_qparams.tensor,

    torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor,

    torch.ops.pt2e_quant.choose_qparams_affine,

]





def _add_metadata(to_node: torch.fx.Node, from_node: torch.fx.Node) -> None:

    from_meta = from_node.meta

    for meta_name in _METADATA_TO_PORT:

        if meta_name in from_meta:

            to_node.meta[meta_name] = from_meta[meta_name]





def _has_quant_annotation(node: torch.fx.Node) -> bool:

    return "quantization_annotation" in node.meta





def _find_choose_qparams_node(node: torch.fx.Node) -> Optional[torch.fx.Node]:

                                    

    from collections import deque



    queue = deque(list(node.users.keys()))

    while len(queue):

        n = queue.popleft()

        if n.op == "output":

            continue

        if n.op == "call_function" and n.target in _CHOOSE_QPARAMS_OPS:

            return n

        for k in n.users.keys():

            queue.append(k)

    return None





def _port_metadata_for_input_quant_nodes(

    input_node: torch.fx.Node,

    node: torch.fx.Node,

    qspec: Optional[QuantizationSpecBase],

):

    if qspec is None:

        return



    is_dynamic_quant = getattr(qspec, "is_dynamic", None)

    if is_dynamic_quant is not None and is_dynamic_quant is True:

        choose_qparams_node = _find_choose_qparams_node(input_node)

        if choose_qparams_node is None:

            raise ValueError(f"No chose qparams node found for {node}")

        choose_qparam_users = _filter_sym_size_users(choose_qparams_node)

        if len(choose_qparam_users) != 2:

            raise InternalError(f"Expecting exactly two user for {choose_qparams_node}")

        scale_node = choose_qparam_users.pop()

        dynamic_q_node = next(iter(scale_node.users.keys()))

        dynamic_q_node_users = _filter_sym_size_users(dynamic_q_node)

        if len(dynamic_q_node_users) > 1:

            raise InternalError(f"Expecting single user for {dynamic_q_node}")

        dynamic_dq_node = dynamic_q_node_users.pop()

        _add_metadata(choose_qparams_node, node)

        _add_metadata(dynamic_q_node, node)

        _add_metadata(dynamic_dq_node, node)

    else:

        q_node, dq_node = _find_q_dq_node_for_user(input_node, node)

        if q_node is None or dq_node is None:

            return

                                                                        

                                                           

        q_to_get_attr_nodes = [q_node]

        q_node_input = q_node.args[0]

        while (

            isinstance(q_node_input, torch.fx.Node)

            and q_node_input.op == "call_function"

            and q_node_input.target

            in [

                torch.ops.aten.flatten.using_ints,

                torch.ops.aten.permute.default,

                torch.ops.aten.permute_copy.default,

                torch.ops.aten.slice_copy.Tensor,

                torch.ops.aten.squeeze.dim,

                torch.ops.aten.squeeze_copy.dim,

                torch.ops.aten.transpose.Dimname,

                torch.ops.aten.transpose.int,

                torch.ops.aten.transpose_,

                torch.ops.aten.view_copy.default,

                torch.ops.aten.view.default,

                torch.ops.aten._mkldnn_transpose,

            ]

        ):

            q_to_get_attr_nodes.append(q_node_input)

            q_node_input = q_node_input.args[0]

        if isinstance(q_node_input, torch.fx.Node) and q_node_input.op == "get_attr":

            for n in q_to_get_attr_nodes:

                _add_metadata(n, q_node_input)

        _add_metadata(dq_node, node)





def _port_metadata_for_output_quant_nodes(

    node: torch.fx.Node, qspec: Optional[QuantizationSpecBase]

):

    if qspec is None:

        return



    node_users = _filter_sym_size_users(node)

    if len(node.users) == 0:

        return

    if len(node_users) != 1:

        logger.warning(f"Expecting {node} to have single user")              

    q_node = node_users.pop()

    if q_node.op != "call_function" or q_node.target not in _QUANTIZE_OPS:

        logger.warning(

            f"Expecting {node} user to be a quantized op but got {q_node}"              

        )              

        return



    _add_metadata(q_node, node)





class PortNodeMetaForQDQ(PassBase):

    



    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:

        for node in graph_module.graph.nodes:

            annotation = node.meta.get("quantization_annotation", None)

            if _is_valid_annotation(annotation):

                input_qspec_map = node.meta["quantization_annotation"].input_qspec_map

                output_qspec = node.meta["quantization_annotation"].output_qspec

                for input_node, qspec in input_qspec_map.items():

                    _port_metadata_for_input_quant_nodes(input_node, node, qspec)

                _port_metadata_for_output_quant_nodes(node, output_qspec)

        return PassResult(graph_module, True)

