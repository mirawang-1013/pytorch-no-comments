                          

"""Utilities for manipulating the torch.Graph object and the torchscript."""



                                                                               

                   



from __future__ import annotations



import dataclasses

import re

import typing

from collections.abc import Iterable, Sequence

from typing import Any



import torch

from torch import _C

from torch.onnx._globals import GLOBALS

from torch.onnx._internal import registration





_ATTR_PATTERN = re.compile("^(.+)_(([ifstgz])|(ty))$")

_SKIP_NODE_ATTRIBUTES = {"inplace", "aten"}





@dataclasses.dataclass

class GraphContext:

    



    graph: _C.Graph

    block: _C.Block

    opset: int

    original_node: _C.Node

    params_dict: dict[str, _C.IValue]

    env: dict[_C.Value, _C.Value]

    values_in_env: set[_C.Value]

    new_nodes: list[_C.Node] = dataclasses.field(default_factory=list)



                                                                                       

                

    def __getattr__(self, name: str) -> Any:

        return getattr(self.graph, name)



    def op(

        self,

        opname: str,

        *raw_args: torch.Tensor | _C.Value,

        outputs: int = 1,

        **kwargs,

    ):

        

                                                                                      

        return _add_op(self, opname, *raw_args, outputs=outputs, **kwargs)



    def aten_op(self, operator: str, *args, overload_name: str = "", **kwargs):

        

        return self.op(

            "aten::ATen",

            *args,

            operator_s=operator,

            overload_name_s=overload_name,

            **kwargs,

        )



                                                                       

                                                                                     

    at = aten_op



    def onnxscript_op(

        self,

        onnx_fn,

        *raw_args: torch.Tensor | _C.Value,

        outputs: int = 1,

        **kwargs,

    ):

        

                                                                                     

                                                   

        symbolic_name = f"{onnx_fn.opset.domain}::{onnx_fn.name}"

        opset_version = onnx_fn.opset.version



        registration.custom_onnx_symbolic(symbolic_name, opset_version)(onnx_fn)



        return _add_op(self, symbolic_name, *raw_args, outputs=outputs, **kwargs)





def add_op_with_blocks(

    graph_context: GraphContext,

    opname: str,

    *inputs: _C.Value,

    outputs: int = 1,

    n_blocks: int = 1,

    **attributes,

) -> tuple[Any, tuple[GraphContext, ...], _C.Node]:

    



    output_values = graph_context.op(opname, *inputs, outputs=outputs, **attributes)

    if isinstance(output_values, Sequence):

        node = output_values[0].node()

    else:

        node = output_values.node()



    new_contexts = []

    for _ in range(n_blocks):

        new_block = node.addBlock()

                                                                       

        new_context = dataclasses.replace(graph_context, block=new_block)

        new_contexts.append(new_context)



    return output_values, tuple(new_contexts), node





def _add_op(

    graph_context: GraphContext,

    opname: str,

    *args: torch.Tensor | _C.Value,

    outputs: int = 1,

    **kwargs,

):

    

    inputs = [_const_if_tensor(graph_context, arg) for arg in args]

                                                                            

                                                                          

    attributes = {k: v for k, v in kwargs.items() if v is not None}



    if "::" not in opname:

        opname = "onnx::" + opname



    node = _create_node(

        graph_context.block,

        opname,

        inputs,

        attributes,

        params_dict=graph_context.params_dict,

        opset_version=graph_context.opset,

        n_outputs=outputs,

        shape_inference=GLOBALS.onnx_shape_inference,

    )

    graph_context.new_nodes.append(node)



    if outputs == 1:

        return node.output()

    return tuple(node.outputs())





def _const_if_tensor(graph_context: GraphContext, arg):

    if arg is None:

        return arg

    if isinstance(arg, _C.Value):

        return arg



    return _add_op(graph_context, "onnx::Constant", value_z=arg)





def _create_node(

    graph_or_block: _C.Graph | _C.Block,

    domain_op: str,

    inputs: Sequence,

    attributes: dict,

    params_dict: dict,

    opset_version: int,

    n_outputs: int,

    shape_inference: bool = True,

) -> _C.Node:

    

    if isinstance(graph_or_block, _C.Graph):

        graph = graph_or_block

        node = graph.create(domain_op, inputs, n_outputs)

        node = graph.insertNode(node)

    elif isinstance(graph_or_block, _C.Block):

        block = graph_or_block

        node = block.addNode(domain_op, inputs)



                                                                                

        if n_outputs > 1:

            for _ in range(1, n_outputs):

                node.addOutput()



    node_outputs = tuple(node.outputs())                                    

    assert len(node_outputs) == n_outputs



    aten = domain_op.startswith("aten::")



                        

    for key, value in sorted(attributes.items()):

        if key in _SKIP_NODE_ATTRIBUTES:

            continue

        _add_attribute(node, key, value, aten=aten)

    if shape_inference:

        _C._jit_pass_onnx_node_shape_type_inference(node, params_dict, opset_version)

    return node





def _is_onnx_list(value):

    return isinstance(value, Iterable) and not isinstance(

        value, (str, bytes, torch.Tensor)

    )





def _scalar(x: torch.Tensor):

    

    assert x.numel() == 1

    return x[0]





def _add_attribute(node: _C.Node, key: str, value: Any, aten: bool):

    

    m = _ATTR_PATTERN.match(key)

    if m is None:

        raise ValueError(

            f"Invalid attribute specifier '{key}' names "

            "must be suffixed with type, e.g. 'dim_i' or 'dims_i'"

        )

    name, kind = m.group(1), m.group(2)

    if _is_onnx_list(value):

        kind += "s"



    return getattr(node, f"{kind}_")(name, value)





                                                                             

def _is_tensor(x: _C.Value) -> bool:

    return x.type().isSubtypeOf(_C.TensorType.get())





def get_device_from_value(value: _C.Value) -> torch.device | None:

    if not _is_tensor(value):

        return None

    tensor_type = typing.cast(_C.TensorType, value.type())

    return tensor_type.device()





def parse_node_kind(kind: str) -> tuple[str, str]:

    

    if "::" not in kind:

        raise ValueError(f"Node kind: {kind} is invalid. '::' is not in node kind.")

    domain, opname = kind.split("::", 1)

    if "::" in opname:

        raise ValueError(f"Node kind: {kind} is invalid. '::' should only appear once.")

    return domain, opname





def is_aten(domain: str) -> bool:

    

    return domain == "aten"





def is_prim(domain: str) -> bool:

    

    return domain == "prim"





def is_onnx(domain: str) -> bool:

    

    return domain == "onnx"

