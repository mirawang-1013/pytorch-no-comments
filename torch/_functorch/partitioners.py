                          

import copy

import functools

import hashlib

import heapq

import itertools

import logging

import math

import operator

import os

import os.path

from collections import defaultdict

from dataclasses import dataclass, replace

from typing import Any, Callable, Optional, TYPE_CHECKING, Union



import torch

import torch._inductor.inductor_prims

import torch.distributed

import torch.fx as fx

import torch.utils._pytree as pytree

from torch._dynamo.utils import counters, is_node_meta_valid

from torch._functorch._activation_checkpointing.ac_logging_utils import (

    create_structured_trace_for_min_cut_info,

)

from torch._inductor import config as inductor_config

from torch._logging import trace_structured

from torch._subclasses.fake_tensor import extract_tensor_metadata

from torch.fx.experimental._backward_state import BackwardState

from torch.fx.experimental.proxy_tensor import is_sym_node, py_sym_types

from torch.fx.experimental.sym_node import magic_methods, method_to_operator

from torch.fx.experimental.symbolic_shapes import (

    find_symbol_binding_fx_nodes,

    free_symbols,

    hint_int,

    is_symbol_binding_fx_node,

    statically_known_false,

    statically_known_true,

)

from torch.fx.passes import graph_drawer

from torch.utils._ordered_set import OrderedSet

from torch.utils.checkpoint import CheckpointPolicy



from . import config

from ._activation_checkpointing.graph_info_provider import GraphInfoProvider

from ._activation_checkpointing.knapsack import (

    dp_knapsack,

    greedy_knapsack,

    ilp_knapsack,

)

from ._activation_checkpointing.knapsack_evaluator import KnapsackEvaluator

from ._aot_autograd.descriptors import AOTOutput, SavedForBackwardsAOTOutput

from ._aot_autograd.logging_utils import get_aot_graph_name

from ._aot_autograd.utils import get_cuda_generator_meta_val, is_with_effects

from .compile_utils import fx_graph_cse, get_aten_target, raise_getitems





if TYPE_CHECKING:

    import sympy





AOT_PARTITIONER_DEBUG: bool = config.debug_partitioner

log: logging.Logger = logging.getLogger(__name__)



aten = torch.ops.aten

prims = torch.ops.prims





@dataclass

class OpTypes:

    



    fusible_ops: OrderedSet[Callable]

    compute_intensive_ops: OrderedSet[Callable]

    random_ops: OrderedSet[Callable]

    view_ops: OrderedSet[Callable]

    recomputable_ops: OrderedSet[Callable]



    def is_fusible(self, node: fx.Node):

        return get_aten_target(node) in self.fusible_ops



    def is_compute_intensive(self, node: fx.Node):

        return get_aten_target(node) in self.compute_intensive_ops



    def is_random(self, node: fx.Node):

        return get_aten_target(node) in self.random_ops



    def is_view(self, node: fx.Node):

        return get_aten_target(node) in self.view_ops



    def is_recomputable(self, node: fx.Node):

        return get_aten_target(node) in self.recomputable_ops





@dataclass

class NodeInfo:

                                                                              

                      

    inputs: list[fx.Node]

    _required_fw_nodes: OrderedSet[fx.Node]

    required_bw_nodes: OrderedSet[fx.Node]

    unclaimed_nodes: OrderedSet[fx.Node]

    fw_order: dict[fx.Node, int]

                                                             

    static_lifetime_input_nodes: OrderedSet[fx.Node]



    @functools.cached_property

    def required_fw_nodes(self) -> list[fx.Node]:

        return sorted(

            (n for n in self._required_fw_nodes), key=lambda n: self.fw_order[n]

        )



    def is_required_fw(self, n: fx.Node) -> bool:

        return n in self._required_fw_nodes



    def is_required_bw(self, n: fx.Node) -> bool:

        return n in self.required_bw_nodes



    def is_unclaimed(self, n: fx.Node) -> bool:

        return n in self.unclaimed_nodes



    def get_fw_order(self, n: fx.Node) -> int:

        assert n in self._required_fw_nodes, f"Node {n} not in fw nodes!"

        return self.fw_order[n]





@dataclass

class MinCutOptions:

    ban_if_used_far_apart: bool

    ban_if_long_fusible_chains: bool

    ban_if_materialized_backward: bool

    ban_if_not_in_allowlist: bool

    ban_if_reduction: bool





def must_recompute(node: fx.Node) -> bool:

    return node.meta.get("recompute", None) in [

        CheckpointPolicy.MUST_RECOMPUTE,

        CheckpointPolicy.PREFER_RECOMPUTE,

    ]





def has_recomputable_ops(fx_g: fx.GraphModule) -> bool:

    for node in fx_g.graph.nodes:

        if must_recompute(node):

            return True

    return False





def has_recomputable_rng_ops(fx_g: fx.GraphModule) -> bool:

    for node in fx_g.graph.nodes:

        if (

            must_recompute(node)

            and hasattr(node.target, "tags")

            and torch.Tag.nondeterministic_seeded in node.target.tags

        ):

            return True

    return False





def sym_node_size(node: fx.Node) -> int:

    if isinstance(node.meta["val"], (torch.SymInt, torch.SymBool)):

        return 1

    assert isinstance(node.meta["val"], torch.SymFloat)

    return 4





class InvalidNodeBase:

    def __repr__(self):

        return "Invalid Node"





InvalidNode = InvalidNodeBase()





def _extract_graph_with_inputs_outputs(

    joint_graph: fx.Graph,

    inputs: list[fx.Node],

    outputs: list[fx.Node],

    outputs_descs: list[AOTOutput],

    subgraph: Optional[str] = None,

) -> fx.Graph:

    

    new_graph = fx.Graph()

    env = {}



                                                                    

    for node in inputs:

        new_node = new_graph.placeholder(node.name)

                                                                                                

        new_node.meta = node.meta

        env[node] = new_node



    for node in joint_graph.nodes:

        if _must_be_in_backward(node) and subgraph != "backward":

            env[node] = InvalidNode                            

            continue



        if _must_be_in_forward(node) and subgraph != "forward":

            env[node] = InvalidNode                            

            continue



        if node in env:

                                                                                

                                                                                

                                 

            continue

        elif node.op == "placeholder":

            env[node] = InvalidNode                            

        elif node.op == "call_function":

            all_args = pytree.arg_tree_leaves(*node.args, **node.kwargs)

            all_args = [

                isinstance(env[x], InvalidNodeBase)

                for x in all_args

                if isinstance(x, fx.Node)

            ]

            if any(all_args):

                env[node] = InvalidNode                            

                continue

            env[node] = new_graph.node_copy(node, lambda x: env[x])

        elif node.op == "get_attr":

            env[node] = new_graph.node_copy(node, lambda x: env[x])

        elif node.op == "output":

            pass

    output_values = []

    for x in outputs:

        if isinstance(x, fx.Node):

            if x not in env:

                raise RuntimeError(f"Node {x} couldn't be found in env")

            assert not isinstance(env[x], InvalidNodeBase), (

                f"Node {x} was invalid, but is output"

            )

            output_values.append(env[x])

        else:

            output_values.append(x)

    out = new_graph.output(tuple(output_values))

    out.meta["desc"] = outputs_descs



    new_graph.eliminate_dead_code()

    new_graph.lint()

    return new_graph





def _is_primal(node: fx.Node) -> bool:

    return (

        node.op == "placeholder"

        and "tangents" not in str(node.target)

        and not _is_bwd_seed_offset(node)

        and not _is_fwd_seed_offset(node)

    )





def _is_tangent(node: fx.Node) -> bool:

    return node.op == "placeholder" and "tangents" in str(node.target)





def _is_bwd_seed_offset(node: fx.Node) -> bool:

    return node.op == "placeholder" and (

        "bwd_seed" in str(node.target) or "bwd_base_offset" in str(node.target)

    )





def _is_fwd_seed_offset(node: fx.Node) -> bool:

    return node.op == "placeholder" and (

        "fwd_seed" in str(node.target) or "fwd_base_offset" in str(node.target)

    )





def _is_backward_state(node: fx.Node) -> bool:

    return node.op == "placeholder" and isinstance(node.meta.get("val"), BackwardState)





def _has_tag_is_backward(node: fx.Node) -> bool:

    return node.meta.get("partitioner_tag", None) == "is_backward"





def _has_tag_must_be_in_forward(node: fx.Node) -> bool:

    return node.meta.get("partitioner_tag", None) == "must_be_in_forward"





def _has_tag_must_be_in_backward(node: fx.Node) -> bool:

    return node.meta.get("partitioner_tag", None) == "must_be_in_backward"





def _must_be_in_forward(node: fx.Node) -> bool:

    return _has_tag_must_be_in_forward(node)





def _must_be_in_backward(node: fx.Node) -> bool:

    return _has_tag_must_be_in_backward(node) or (

        _has_tag_is_backward(node) and is_with_effects(node)

    )





def _extract_fwd_bwd_outputs(

    joint_module: fx.GraphModule, *, num_fwd_outputs

) -> tuple[list[fx.Node], list[fx.Node], list[AOTOutput], list[AOTOutput]]:

    outputs = pytree.arg_tree_leaves(

        *(node.args for node in joint_module.graph.find_nodes(op="output"))

    )

    outputs_descs = pytree.arg_tree_leaves(

        next(iter(joint_module.graph.find_nodes(op="output"))).meta.get(

            "desc", [None] * len(outputs)

        )

    )

    fwd_outputs = outputs[:num_fwd_outputs]

    bwd_outputs = outputs[num_fwd_outputs:]

    fwd_outputs_descs = outputs_descs[:num_fwd_outputs]

    bwd_outputs_descs = outputs_descs[num_fwd_outputs:]

    return fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs





def _remove_by_name(saved_values: list[fx.Node], name: str):

    for saved_value in saved_values:

        if saved_value.name == name:

            saved_values.remove(saved_value)

            break





def find_first_sym_node(

    fwd_module_outputs: Union[list[fx.Node], tuple[fx.Node]],

) -> int:

    idx = len(fwd_module_outputs)

    for i in range(len(fwd_module_outputs) - 1, -1, -1):

        if not is_sym_node(fwd_module_outputs[i]):

            idx = i + 1

            break

    return idx





def calculate_quantization_scaling(

    graph: torch.fx.Graph,

    node: torch.fx.Node,

    max: float = 57344.0,

    min: float = 1e-12,

):

    with graph.inserting_after(node):

        abs_node = graph.call_function(

            torch.ops.aten.abs.default,

            args=(node,),

        )

        abs_node.meta["val"] = torch.ops.aten.abs.default(node.meta["val"])

        abs_node.meta["tensor_meta"] = extract_tensor_metadata(abs_node.meta["val"])

    with graph.inserting_after(abs_node):

        amax_node = graph.call_function(

            torch.ops.aten.amax.default,

            args=(abs_node, [-1], True),

        )

        amax_node.meta["val"] = torch.ops.aten.amax.default(

            abs_node.meta["val"], [-1], True

        )

        amax_node.meta["tensor_meta"] = extract_tensor_metadata(amax_node.meta["val"])

    with graph.inserting_after(amax_node):

        amax_64_node = graph.call_function(

            torch.ops.prims.convert_element_type.default,

            args=(amax_node, torch.float64),

        )

        amax_64_node.meta["val"] = torch.ops.prims.convert_element_type.default(

            amax_node.meta["val"], torch.float64

        )

        amax_64_node.meta["tensor_meta"] = extract_tensor_metadata(

            amax_64_node.meta["val"]

        )

    with graph.inserting_after(amax_64_node):

        clamp_min_node = graph.call_function(

            torch.ops.aten.clamp_min.default,

            args=(amax_64_node, min),

        )

        clamp_min_node.meta["val"] = torch.ops.aten.clamp_min.default(

            amax_64_node.meta["val"], min

        )

        clamp_min_node.meta["tensor_meta"] = extract_tensor_metadata(

            clamp_min_node.meta["val"]

        )

    with graph.inserting_after(clamp_min_node):

        reciprocal_node = graph.call_function(

            torch.ops.aten.reciprocal.default,

            args=(clamp_min_node,),

        )

        reciprocal_node.meta["val"] = torch.ops.aten.reciprocal.default(

            clamp_min_node.meta["val"]

        )

        reciprocal_node.meta["tensor_meta"] = extract_tensor_metadata(

            reciprocal_node.meta["val"]

        )

    with graph.inserting_after(reciprocal_node):

        mul_node = graph.call_function(

            torch.ops.aten.mul.Tensor,

            args=(reciprocal_node, max),

        )

        mul_node.meta["val"] = torch.ops.aten.mul.Tensor(

            reciprocal_node.meta["val"], max

        )

        mul_node.meta["tensor_meta"] = extract_tensor_metadata(mul_node.meta["val"])

    with graph.inserting_after(mul_node):

        scale_node = graph.call_function(

            torch.ops.prims.convert_element_type.default,

            args=(mul_node, torch.float32),

            name="fp8_scale_" + str(node.name),

        )

        scale_node.meta["val"] = torch.ops.prims.convert_element_type.default(

            mul_node.meta["val"], torch.float32

        )

        scale_node.meta["tensor_meta"] = extract_tensor_metadata(scale_node.meta["val"])

    return scale_node





def perform_quantization(

    graph: torch.fx.Graph,

    node: torch.fx.Node,

    scale_node: torch.fx.Node,

    quant_type: torch.dtype,

    clamp_min: float,

    clamp_max: float,

) -> torch.fx.Node:

    with graph.inserting_after(scale_node):

        target_node_32 = graph.call_function(

            torch.ops.prims.convert_element_type.default,

            args=(node, torch.float32),

        )

        target_node_32.meta["val"] = torch.ops.prims.convert_element_type.default(

            node.meta["val"], torch.float32

        )

        target_node_32.meta["tensor_meta"] = extract_tensor_metadata(

            target_node_32.meta["val"]

        )

    with graph.inserting_after(target_node_32):

        scaled_target_node = graph.call_function(

            torch.ops.aten.mul.Tensor,

            args=(target_node_32, scale_node),

        )

        scaled_target_node.meta["val"] = torch.ops.aten.mul.Tensor(

            target_node_32.meta["val"], scale_node.meta["val"]

        )

        scaled_target_node.meta["tensor_meta"] = extract_tensor_metadata(

            scaled_target_node.meta["val"]

        )

    with graph.inserting_after(scaled_target_node):

        clamp_min_scaled_node = graph.call_function(

            torch.ops.aten.clamp_min.default,

            args=(scaled_target_node, clamp_min),

        )

        clamp_min_scaled_node.meta["val"] = torch.ops.aten.clamp_min.default(

            scaled_target_node.meta["val"], clamp_min

        )

        clamp_min_scaled_node.meta["tensor_meta"] = extract_tensor_metadata(

            clamp_min_scaled_node.meta["val"]

        )

    with graph.inserting_after(clamp_min_scaled_node):

        clamp_max_scaled_node = graph.call_function(

            torch.ops.aten.clamp_max.default,

            args=(clamp_min_scaled_node, clamp_max),

        )

        clamp_max_scaled_node.meta["val"] = torch.ops.aten.clamp_max.default(

            clamp_min_scaled_node.meta["val"], clamp_max

        )

        clamp_max_scaled_node.meta["tensor_meta"] = extract_tensor_metadata(

            clamp_max_scaled_node.meta["val"]

        )

    with graph.inserting_after(clamp_max_scaled_node):

        quant_activation_node = graph.call_function(

            torch.ops.prims.convert_element_type.default,

            args=(clamp_max_scaled_node, quant_type),

            name="fp8_quant_" + str(node.name),

        )

        quant_activation_node.meta["val"] = (

            torch.ops.prims.convert_element_type.default(

                clamp_max_scaled_node.meta["val"], quant_type

            )

        )

        quant_activation_node.meta["tensor_meta"] = extract_tensor_metadata(

            quant_activation_node.meta["val"]

        )

    return quant_activation_node





def calculate_tensor_size(tensor: torch.Tensor) -> float:

    

                                                 

    num_elements = tensor.numel()

    element_size = tensor.element_size()



    return (num_elements * element_size) / (1024 * 1024)





def get_allowed_dtypes() -> list[torch.dtype]:

    allowed_dtypes = torch._inductor.config.post_grad_fusion_options[

        "activation_quantization_aten_pass"

    ].get("allowed_dtypes", "torch.bfloat16")

    allowed_dtypes = [

        getattr(torch, dtype.split(".")[-1]) for dtype in allowed_dtypes.split(";")

    ]

    return allowed_dtypes





def should_quantize(node: torch.fx.Node) -> bool:

    allowed_dtypes = get_allowed_dtypes()

    if not is_node_meta_valid(node) or node.meta["val"].dtype not in allowed_dtypes:

        return False

    size_threshold = torch._inductor.config.post_grad_fusion_options[

        "activation_quantization_aten_pass"

    ].get("size_in_mb", 100)

                                    

    size_in_mb = calculate_tensor_size(node.meta["val"])

    if not torch._inductor.config.post_grad_fusion_options[

        "activation_quantization_aten_pass"

    ].get("skip_dynamo_guards", False):

        return size_in_mb >= size_threshold

    else:

                                                                

        if torch._inductor.config.post_grad_fusion_options[

            "activation_quantization_aten_pass"

        ].get("quantize_dynamic_shape", False):

            return statically_known_true(

                size_in_mb >= size_threshold

            ) or not statically_known_false(size_in_mb >= size_threshold)

        else:

                                                                        

            return statically_known_true(size_in_mb >= size_threshold)





def get_quant_type() -> torch.dtype:

    quant_type = torch._inductor.config.post_grad_fusion_options[

        "activation_quantization_aten_pass"

    ].get("quant_type", "torch.float8_e5m2")



    return getattr(torch, quant_type.split(".")[-1])





def calculate_range(dtype: torch.dtype) -> tuple:

    

    info = torch.finfo(dtype)

    return info.min, info.max





def quantize_activation_fw(graph: torch.fx.Graph) -> None:

    output = graph.find_nodes(op="output")[0]

    fwd_outputs = output.args[0]

    quant_type = get_quant_type()

    clamp_min, clamp_max = calculate_range(quant_type)

    node_to_quant = dict()

    tensor_scale_nodes, sym_scale_nodes = [], []

    for node in fwd_outputs:

                                                                         

        if node.meta.get("saved_for_quantization", False):

                               

            if torch._inductor.config.post_grad_fusion_options[

                "activation_quantization_aten_pass"

            ].get("use_scaling", True):

                                       

                scale_node = calculate_quantization_scaling(

                    graph, node, clamp_max, 1e-12

                )

                                   

                quant_node = perform_quantization(

                    graph, node, scale_node, quant_type, clamp_min, clamp_max

                )

                if not is_sym_node(scale_node):

                    tensor_scale_nodes.append(scale_node)

                else:

                    sym_scale_nodes.append(scale_node)

            else:

                                          

                with graph.inserting_after(node):

                    quant_node = graph.call_function(

                        torch.ops.prims.convert_element_type.default,

                        args=(node, quant_type),

                        name="fp8_quant_" + str(node.name),

                    )

                    quant_node.meta["val"] = (

                        torch.ops.prims.convert_element_type.default(

                            node.meta["val"], quant_type

                        )

                    )

                    quant_node.meta["tensor_meta"] = extract_tensor_metadata(

                        quant_node.meta["val"]

                    )

            node_to_quant[node] = quant_node

                                                                            

    output_updated_args = [

        node_to_quant[node] if node in node_to_quant else node for node in fwd_outputs

    ]

                                                                             

    idx = find_first_sym_node(output_updated_args)

    scale_nodes = tensor_scale_nodes + sym_scale_nodes

    if scale_nodes:

        output_updated_args = (

            output_updated_args[:idx] + scale_nodes + output_updated_args[idx:]

        )



    output.update_arg(0, tuple(output_updated_args))

    counters["inductor"]["activation_quantization_fwd_aten_pass"] += 1





def quantize_activation_bw(graph: torch.fx.Graph) -> None:

    bw_inputs = [node for node in graph.nodes if node.op == "placeholder"]

    activation_node = None

    for node in bw_inputs:

        if node.meta.get("saved_for_quantization", False):

            node.meta.pop("saved_for_quantization")

            dequant_type = node.meta.pop("dequant_type")

                                 

            if torch._inductor.config.post_grad_fusion_options[

                "activation_quantization_aten_pass"

            ].get("use_scaling", False):

                                   

                with graph.inserting_after(node):

                                                   

                    scale_name = "fp8_scale_" + node.name.replace("fp8_quant_", "")

                    scale_node = next(

                        bwd_input

                        for bwd_input in bw_inputs

                        if bwd_input.name == scale_name

                    )

                with graph.inserting_after(scale_node):

                    activation_node = graph.call_function(

                        torch.ops.prims.convert_element_type.default,

                        args=(node, dequant_type),

                    )

                    activation_node.meta["val"] = (

                        torch.ops.prims.convert_element_type.default(

                            node.meta["val"], dequant_type

                        )

                    )

                    activation_node.meta["tensor_meta"] = extract_tensor_metadata(

                        activation_node.meta["val"]

                    )

                with graph.inserting_after(activation_node):

                    divided_target_node_32 = graph.call_function(

                        torch.ops.aten.div.Tensor,

                        args=(activation_node, scale_node),

                    )

                    divided_target_node_32.meta["val"] = torch.ops.aten.div.Tensor(

                        activation_node.meta["val"], scale_node.meta["val"]

                    )

                    divided_target_node_32.meta["tensor_meta"] = (

                        extract_tensor_metadata(divided_target_node_32.meta["val"])

                    )

                with graph.inserting_after(divided_target_node_32):

                    dequant_node = graph.call_function(

                        torch.ops.prims.convert_element_type.default,

                        args=(divided_target_node_32, dequant_type),

                    )

                    dequant_node.meta["val"] = (

                        torch.ops.prims.convert_element_type.default(

                            divided_target_node_32.meta["val"], dequant_type

                        )

                    )

                    dequant_node.meta["tensor_meta"] = extract_tensor_metadata(

                        dequant_node.meta["val"]

                    )

            else:

                with graph.inserting_after(node):

                    dequant_node = graph.call_function(

                        torch.ops.prims.convert_element_type.default,

                        args=(node, dequant_type),

                        name="dequant_" + str(node.name),

                    )

                    dequant_node.meta["val"] = (

                        torch.ops.prims.convert_element_type.default(

                            node.meta["val"], dequant_type

                        )

                    )

                    dequant_node.meta["tensor_meta"] = extract_tensor_metadata(

                        dequant_node.meta["val"]

                    )

                                                                                                   

            for user in list(node.users.keys()):

                if user != dequant_node and user != activation_node:

                    user.replace_input_with(node, dequant_node)



    counters["inductor"]["activation_quantization_bwd_aten_pass"] += 1





def perform_fp8_activation_quantization(

    fwd_module: fx.GraphModule,

    bwd_module: fx.GraphModule,

    bwd_module_inputs: dict[str, fx.Node],

) -> None:

    trace_structured(

        "artifact",

        metadata_fn=lambda: {

            "name": "before_activation_quantization_fwd_aten_pass",

            "encoding": "string",

        },

        payload_fn=lambda: fwd_module.print_readable(

            print_output=False, include_stride=True, include_device=True

        ),

    )



    quantize_activation_fw(fwd_module.graph)



    trace_structured(

        "artifact",

        metadata_fn=lambda: {

            "name": "after_activation_quantization_fwd_aten_pass",

            "encoding": "string",

        },

        payload_fn=lambda: fwd_module.print_readable(

            print_output=False, include_stride=True, include_device=True

        ),

    )



    trace_structured(

        "artifact",

        metadata_fn=lambda: {

            "name": "before_activation_quantization_bwd_aten_pass",

            "encoding": "string",

        },

        payload_fn=lambda: bwd_module.print_readable(

            print_output=False, include_stride=True, include_device=True

        ),

    )



    quant_fwd_module_outputs = fwd_module.graph.find_nodes(op="output")[0].args[0]

                                                                             

    for fwd_node in quant_fwd_module_outputs:

        if "fp8_quant_" in fwd_node.name:

            bwd_input = bwd_module_inputs[fwd_node.name.replace("fp8_quant_", "")]

            with bwd_module.graph.inserting_after(bwd_input):

                quant_bwd_input = bwd_module.graph.placeholder(name=fwd_node.name)

            dequant_type = bwd_input.meta["dequant_type"]

            quant_bwd_input.meta.update(fwd_node.meta)

            quant_bwd_input.meta["saved_for_quantization"] = True

            quant_bwd_input.meta["dequant_type"] = dequant_type

            bwd_input.replace_all_uses_with(quant_bwd_input)

            bwd_module.graph.erase_node(bwd_input)

                                                                

    if torch._inductor.config.post_grad_fusion_options[

        "activation_quantization_aten_pass"

    ].get("use_scaling", True):

        quant_bwd_module_inputs = list(bwd_module.graph.find_nodes(op="placeholder"))

                                                                                 

        bwd_input_loc = quant_bwd_module_inputs[-1]

        for bw_input in reversed(quant_bwd_module_inputs):

            if not _is_tangent(bw_input):

                bwd_input_loc = bw_input

                break



        scaled_fwd_module_outputs = fwd_module.graph.find_nodes(op="output")[0].args[0]

        for fwd_node in scaled_fwd_module_outputs:

            if "fp8_scale_" in fwd_node.name:

                                          

                with bwd_module.graph.inserting_after(bwd_input_loc):

                    scale_bwd_input = bwd_module.graph.placeholder(name=fwd_node.name)

                scale_bwd_input.meta.update(fwd_node.meta)

                bwd_input_loc = scale_bwd_input



    quantize_activation_bw(bwd_module.graph)



    trace_structured(

        "artifact",

        metadata_fn=lambda: {

            "name": "after_activation_quantization_bwd_aten_pass",

            "encoding": "string",

        },

        payload_fn=lambda: bwd_module.print_readable(

            print_output=False, include_stride=True, include_device=True

        ),

    )





def enable_activation_quantization(

    saved_values: list[fx.Node],

    fwd_module: fx.GraphModule,

    bwd_module: fx.GraphModule,

    static_lifetime_input_nodes: Optional[OrderedSet[fx.Node]] = None,

) -> None:

    if (

        inductor_config.post_grad_fusion_options.get(

            "activation_quantization_aten_pass", None

        )

        is None

    ):

        return



    static_input_names = (

        [node.name for node in static_lifetime_input_nodes]

        if static_lifetime_input_nodes

        else []

    )

    saved_values_names = {node.name: node for node in saved_values}

    if torch._inductor.config.post_grad_fusion_options[

        "activation_quantization_aten_pass"

    ].get("exclude_primals", False):

        saved_values_names = {

            node.name: node for node in saved_values if "primals" not in node.name

        }

    fwd_module_outputs = fwd_module.graph.find_nodes(op="output")[0].args[0]

    bwd_module_inputs = {

        node.name: node for node in bwd_module.graph.find_nodes(op="placeholder")

    }

    should_perform_fp8_quant = False

    for node in fwd_module_outputs:

        if node.name in saved_values_names and should_quantize(node):

            if node.name in static_input_names:

                log.debug("Skipping quantization of static input %s: ", node.name)

                continue

            node.meta["saved_for_quantization"] = True

            node.meta["dequant_type"] = node.meta["val"].dtype

                                                                                  

            bwd_module_inputs[node.name].meta["saved_for_quantization"] = True

            bwd_module_inputs[node.name].meta["dequant_type"] = node.meta["val"].dtype

            should_perform_fp8_quant = True



    if should_perform_fp8_quant:

        perform_fp8_activation_quantization(fwd_module, bwd_module, bwd_module_inputs)





def _extract_fwd_bwd_modules(

    joint_module: fx.GraphModule,

    saved_values: list[fx.Node],

    saved_sym_nodes: list[fx.Node],

    *,

    num_fwd_outputs: int,

    static_lifetime_input_nodes: Optional[OrderedSet[fx.Node]] = None,

) -> tuple[fx.GraphModule, fx.GraphModule]:

    fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs = (

        _extract_fwd_bwd_outputs(joint_module, num_fwd_outputs=num_fwd_outputs)

    )

    placeholders = joint_module.graph.find_nodes(op="placeholder")

    primal_inputs = [*filter(_is_primal, placeholders)]

    tangent_inputs = [*filter(_is_tangent, placeholders)]

    fwd_seed_offset_inputs = [*filter(_is_fwd_seed_offset, placeholders)]

    bwd_seed_offset_inputs = [*filter(_is_bwd_seed_offset, placeholders)]

    backward_state_inputs = [*filter(_is_backward_state, placeholders)]



    bwd_graph = _extract_graph_with_inputs_outputs(

        joint_module.graph,

        saved_sym_nodes + saved_values + tangent_inputs + bwd_seed_offset_inputs,

        bwd_outputs,

        bwd_outputs_descs,

        "backward",

    )



    distributed_enabled = torch.distributed.is_available()



    for node in bwd_graph.find_nodes(op="placeholder"):

                                                                                                        

        if not node.users:

            _remove_by_name(saved_values, node.name)

            _remove_by_name(saved_sym_nodes, node.name)

                                                                                                  

                                                            

                                                                                 

                                                                                      

        elif distributed_enabled and all(

            n.target is torch.ops._c10d_functional.wait_tensor.default

            and len(n.users) == 0

            for n in node.users

        ):

            _remove_by_name(saved_values, node.name)

            _remove_by_name(saved_sym_nodes, node.name)

        elif _is_backward_state(node):

                                             

            _remove_by_name(saved_values, node.name)

            assert backward_state_inputs



                                                                            

                                                                        

                                                                              

                        

    saved_symbols: OrderedSet[sympy.Symbol] = OrderedSet()

    saved_sym_nodes_binding = []

    saved_sym_nodes_derived = []



                                                                        

                                                 

    for node in saved_sym_nodes:

        symbol = is_symbol_binding_fx_node(node)

        if symbol:

            saved_symbols.add(symbol)

            saved_sym_nodes_binding.append(node)

        else:

            saved_sym_nodes_derived.append(node)



                                                                         

                                   

    symbol_bindings = find_symbol_binding_fx_nodes(joint_module.graph)

    for node in itertools.chain(saved_sym_nodes_derived, saved_values, tangent_inputs):

        if "val" not in node.meta:

            continue

        new_symbols = free_symbols(node.meta["val"]) - saved_symbols

                                         

        for s in sorted(new_symbols, key=lambda s: s.name):

                                                                              

                                                                              

                                                         

            if s not in symbol_bindings:

                continue

            saved_sym_nodes_binding.append(symbol_bindings[s])

        saved_symbols |= new_symbols



                                                                           

                                                                               

                                           

    saved_sym_nodes.clear()

    saved_sym_nodes.extend(saved_sym_nodes_binding + saved_sym_nodes_derived)



                                             

                                                                      

    fwd_graph = _extract_graph_with_inputs_outputs(

        joint_module.graph,

        primal_inputs + fwd_seed_offset_inputs,

        fwd_outputs + saved_values + saved_sym_nodes,

        fwd_outputs_descs

        + [

            SavedForBackwardsAOTOutput(i)

            for i in range(len(saved_values) + len(saved_sym_nodes))

        ],

        "forward",

    )

    bwd_graph = _extract_graph_with_inputs_outputs(

        joint_module.graph,

        saved_sym_nodes

        + saved_values

        + tangent_inputs

        + bwd_seed_offset_inputs

        + backward_state_inputs,

        bwd_outputs,

        bwd_outputs_descs,

        "backward",

    )



    fwd_module = fx._lazy_graph_module._make_graph_module(joint_module, fwd_graph)

    bwd_module = fx._lazy_graph_module._make_graph_module(joint_module, bwd_graph)

    enable_activation_quantization(

        saved_values, fwd_module, bwd_module, static_lifetime_input_nodes

    )

    return fwd_module, bwd_module





def default_partition(

    joint_module: fx.GraphModule,

    _joint_inputs,

    *,

    num_fwd_outputs,

    static_lifetime_input_indices: Optional[list[int]] = None,

    static_lifetime_input_nodes: Optional[OrderedSet[fx.Node]] = None,

) -> tuple[fx.GraphModule, fx.GraphModule]:

    

    if has_recomputable_ops(joint_module):

        return min_cut_rematerialization_partition(

            joint_module,

            _joint_inputs,

            num_fwd_outputs=num_fwd_outputs,

            static_lifetime_input_indices=static_lifetime_input_indices,

        )

    primal_inputs = list(filter(_is_primal, joint_module.graph.nodes))

    fwd_seed_offset_inputs = list(filter(_is_fwd_seed_offset, joint_module.graph.nodes))

    inputs = primal_inputs + fwd_seed_offset_inputs

    fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs = (

        _extract_fwd_bwd_outputs(joint_module, num_fwd_outputs=num_fwd_outputs)

    )

    forward_only_graph = _extract_graph_with_inputs_outputs(

        joint_module.graph, inputs, fwd_outputs, fwd_outputs_descs, "forward"

    )

    forward_node_names = OrderedSet(

        node.name for node in forward_only_graph.nodes if node.op != "output"

    )

    saved_values = []

    saved_sym_nodes = []



    for node in joint_module.graph.nodes:

        if node.name not in forward_node_names:

            continue

        if is_sym_node(node):

                                                                                          

                                                                               

            saved_sym_nodes.append(node)

        elif "tensor_meta" not in node.meta and node.op == "call_function":

                                                                                                  

            users = node.users

            assert all(user.target == operator.getitem for user in users)

            saved_values.extend(users)

        else:

            backward_usages = [

                n for n in node.users if n.name not in forward_node_names

            ]

            if "tensor_meta" in node.meta and all(

                is_sym_node(n) for n in backward_usages

            ):

                                                                                                              

                                                 

                                                                                                          

                 

                                                                                    

                                                                                                         

                                                                                                     

                                                             

                saved_sym_nodes.extend(backward_usages)

            else:

                saved_values.append(node)

    saved_values = list(dict.fromkeys(saved_values).keys())

    saved_sym_nodes = list(dict.fromkeys(saved_sym_nodes).keys())



    return _extract_fwd_bwd_modules(

        joint_module,

        saved_values,

        saved_sym_nodes=saved_sym_nodes,

        num_fwd_outputs=num_fwd_outputs,

        static_lifetime_input_nodes=static_lifetime_input_nodes,

    )





INT_INF = int(1e6)





def _tensor_nbytes(numel: int, dtype) -> int:

    return numel * dtype.itemsize





def _size_of(node: fx.Node) -> int:

    def object_nbytes(x) -> int:

        if not isinstance(x, torch.Tensor):

            return 0

        return _tensor_nbytes(hint_int(x.numel(), fallback=4096), x.dtype)



    if "val" in node.meta:

        val = node.meta["val"]

        if isinstance(val, py_sym_types):

            return 1

                                                                               

                                                                        

                             

        elif isinstance(val, (list, tuple)):

            return sum(object_nbytes(n) for n in val)

        elif isinstance(val, dict):

            return sum(object_nbytes(n) for _, n in val.items())

        elif isinstance(val, torch.Tensor):

            return object_nbytes(val)



        raise RuntimeError(f"Unknown metadata type {type(val)} on node {node}")

    if node.op == "get_attr" or node.target is torch.ops.aten._assert_scalar.default:

        return 0

    raise RuntimeError(

        f"Node {node} didn't have `val` metadata; we should always have `val` metadata on the nodes."

    )





                                      

def _count_ops(graph: fx.Graph):

    from collections import defaultdict



    cnt: dict[str, int] = defaultdict(int)

    for node in graph.nodes:

        if node.op == "call_function":

            cnt[node.target.__name__] += 1

    log.info("%s", sorted(cnt.items(), key=operator.itemgetter(1), reverse=True))





@functools.cache

def pointwise_ops():

    ops = []

    for attr_name in dir(torch.ops.aten):

        opoverloadpacket = getattr(torch.ops.aten, attr_name)

        if not isinstance(opoverloadpacket, torch._ops.OpOverloadPacket):

            continue



        for overload in opoverloadpacket.overloads():

            op_overload = getattr(opoverloadpacket, overload)

            if torch.Tag.pointwise in op_overload.tags:

                                                                 

                ops.append(opoverloadpacket)

                break



    return ops





def sort_depths(args, depth_map: dict[fx.Node, int]) -> list[tuple[fx.Node, int]]:

    arg_depths = {

        arg: depth_map[arg] for arg in args if isinstance(arg, torch.fx.node.Node)

    }

    return sorted(arg_depths.items(), key=operator.itemgetter(1), reverse=True)





def reordering_to_mimic_autograd_engine(gm: fx.GraphModule) -> fx.GraphModule:

    



    new_graph = fx.Graph()

    env: dict[fx.Node, fx.Node] = {}



                                                                    

    for node in gm.graph.find_nodes(op="placeholder"):

        env[node] = new_graph.node_copy(node, lambda x: env[x])



    order = {node: idx for idx, node in enumerate(gm.graph.nodes)}



    def insert_node_in_graph(node):

        cur_nodes = [node]

        insertable_nodes: OrderedSet[fx.Node] = OrderedSet()

        while len(cur_nodes) > 0:

            node = cur_nodes.pop()

            if node in insertable_nodes or node in env:

                continue

            insertable_nodes.add(node)



                                                                                   

                                  

            cur_nodes += node.all_input_nodes



        insertable_nodes = sorted(insertable_nodes, key=lambda n: order[n])

        for node in insertable_nodes:

            env[node] = new_graph.node_copy(node, lambda x: env[x])



                                      

    tangent_inputs = list(filter(_is_tangent, gm.graph.nodes))

    first_node_in_bwd = None

    minimum_order = math.inf

    for tangent in tangent_inputs:

        for user in tangent.users:

            if order[user] < minimum_order:

                minimum_order = order[user]

                first_node_in_bwd = user



                                                                                                

    if first_node_in_bwd is None:

        return gm



                                                                               

                                                              

    for node in list(gm.graph.nodes)[: order[first_node_in_bwd]]:

        if node.op == "call_function" and node.target == torch.ops.aten.copy_.default:

            insert_node_in_graph(node)



    for node in list(gm.graph.nodes)[order[first_node_in_bwd] :]:

        insert_node_in_graph(node)



                                                        

    new_gm = torch.fx.GraphModule(gm, new_graph)

    return new_gm





def apply_graphsafe_rng_functionalization(

    fw_module: torch.fx.GraphModule,

    bw_module: torch.fx.GraphModule,

    fw_node: torch.fx.Node,

    bw_node: torch.fx.Node,

    device: torch.device,

    rng_count: int,

    last_fwd_input: torch.fx.Node,

    last_bwd_input: torch.fx.Node,

):

    

    device_idx = device.index

    assert device_idx is not None

    fw_graph = fw_module.graph

    bw_graph = bw_module.graph

    graphsafe_run_with_rng_state = torch._prims.rng_prims.graphsafe_run_with_rng_state



                         



                                                  

                                                                             

                                                                               

    with fw_module.graph.inserting_after(last_fwd_input):

        fwd_rng_state = fw_module.graph.placeholder(f"fwd_rng_state_{rng_count}")

        fwd_rng_state.meta["val"] = get_cuda_generator_meta_val(device_idx)

        last_fwd_input = fwd_rng_state



                          

    with bw_module.graph.inserting_after(last_bwd_input):

        bwd_rng_state = bw_module.graph.placeholder(f"bwd_rng_state_{rng_count}")

                                                                             

        bwd_rng_state.meta["val"] = get_cuda_generator_meta_val(device_idx)

        last_bwd_input = bwd_rng_state



                         

    fw_kwargs = dict(fw_node.kwargs)

    fw_kwargs["rng_state"] = fwd_rng_state

    with fw_module.graph.inserting_after(fw_node):

        functional_fw_node = fw_graph.create_node(

            "call_function",

            graphsafe_run_with_rng_state,

            args=(fw_node.target, *fw_node.args),                          

            kwargs=fw_kwargs,

        )

    fw_node.replace_all_uses_with(functional_fw_node)

    fw_graph.erase_node(fw_node)



                          

    bwd_kwargs = dict(bw_node.kwargs)

    bwd_kwargs["rng_state"] = bwd_rng_state

    with bw_graph.inserting_before(bw_node):

        rng_output = bw_graph.create_node(

            "call_function",

            graphsafe_run_with_rng_state,

            args=(bw_node.target, *bw_node.args),                          

            kwargs=bwd_kwargs,

        )

        bw_node.replace_all_uses_with(rng_output)

        bw_graph.erase_node(bw_node)



    return last_fwd_input, last_bwd_input





def functionalize_rng_ops(

    joint_module: fx.GraphModule,

    fw_module: fx.GraphModule,

    bw_module: fx.GraphModule,

    num_sym_nodes: int,

) -> tuple[fx.GraphModule, fx.GraphModule]:

                                                                               

                                                                               

                                                                             

                                               



                                       

                                                                                          

                                            

                                                           

                                                                              

                                                                          

                                                                             

                                    

                                            

                                                                                  

                                                             

                                                        



                                

    uid = itertools.count()



    def get_rng_ops(gmod):

        random_nodes = {}

        for node in gmod.graph.nodes:

            if (

                node.op == "call_function"

                and hasattr(node.target, "tags")

                and torch.Tag.nondeterministic_seeded in node.target.tags

            ):

                random_nodes[node.name] = node

        return random_nodes



    def get_device(node) -> Optional[torch.device]:

        

        if "val" not in node.meta:

            return None



        candidates = node.meta["val"]

        if not isinstance(candidates, tuple):

            candidates = (candidates,)



        for candidate in candidates:

            if isinstance(candidate, torch.Tensor):

                if candidate.device.type == "cuda":

                    return candidate.device



        return torch.device("cpu")



    def get_sample_rng_state(device: Optional[torch.device]):

        from torch._guards import detect_fake_mode              



        fake_mode = detect_fake_mode()

        assert fake_mode is not None

        with fake_mode:

            if device is not None and device.type == "cuda":

                return fake_mode.from_tensor(torch.cuda.get_rng_state())

            return fake_mode.from_tensor(torch.get_rng_state())



                                                                                          

    joint_graph_rng_ops = get_rng_ops(joint_module)

    fw_graph_rng_ops = get_rng_ops(fw_module)

    bw_graph_rng_ops = get_rng_ops(bw_module)

    recomputable_rng_ops_map = {}

    for node in joint_module.graph.nodes:

        if (

            must_recompute(node)

            and hasattr(node.target, "tags")

            and torch.Tag.nondeterministic_seeded in node.target.tags

        ):

            base_node = joint_graph_rng_ops[node.name]

            fw_node = fw_graph_rng_ops[node.name]

            bw_node = bw_graph_rng_ops[node.name]

            recomputable_rng_ops_map[base_node] = {"fwd": fw_node, "bwd": bw_node}



    run_and_save_rng = torch._prims.rng_prims.run_and_save_rng_state

    run_with_rng_state = torch._prims.rng_prims.run_with_rng_state



    bw_tangent_start_node = None

    for node in bw_module.graph.find_nodes(op="placeholder"):

        if "tangent" in node.name:

            bw_tangent_start_node = node

            break

    if bw_tangent_start_node is None:

        raise RuntimeError(

            "Couldn't find tangent node in graph inputs. This is unexpected, please file a bug if you see this"

        )



    fw_rng_state_outputs = []



    last_fwd_input = next(reversed(fw_module.graph.find_nodes(op="placeholder")))

    last_bwd_input = next(reversed(bw_module.graph.find_nodes(op="placeholder")))



    devices = OrderedSet(

        get_device(node_pair["fwd"]) for node_pair in recomputable_rng_ops_map.values()

    )

    devices.discard(torch.device("cpu"))

                                                              

                                                 

    multi_cuda_devices = len(devices) > 1



                                                                            

    ind_config = torch._inductor.config

    use_rng_graphsafe_rng_functionalization = (

        config.graphsafe_rng_functionalization

        and not multi_cuda_devices

        and (

            not ind_config.fallback_random

            or ind_config.test_configs.graphsafe_rng_func_ignores_fallback_random

        )

    )



    for rng_count, (base_node, node_pair) in enumerate(

        recomputable_rng_ops_map.items()

    ):

                                                

        fw_node = node_pair["fwd"]

        bw_node = node_pair["bwd"]

        device = get_device(fw_node)



        fw_graph = fw_module.graph

        bw_graph = bw_module.graph



        if (

            use_rng_graphsafe_rng_functionalization

            and device is not None

            and device.type == "cuda"

        ):

            last_fwd_input, last_bwd_input = apply_graphsafe_rng_functionalization(

                fw_module,

                bw_module,

                fw_node,

                bw_node,

                device,

                rng_count,

                last_fwd_input,

                last_bwd_input,

            )

        else:

            with fw_graph.inserting_before(fw_node):

                functional_fw_node = fw_graph.create_node(

                    "call_function",

                    run_and_save_rng,

                    args=(fw_node.target, *fw_node.args),

                    kwargs=fw_node.kwargs,

                )

                state = fw_graph.create_node(

                    "call_function",

                    operator.getitem,

                    args=(functional_fw_node, 0),

                    kwargs={},

                )

                state.meta["val"] = get_sample_rng_state(device)



                rng_output = fw_graph.create_node(

                    "call_function",

                    operator.getitem,

                    args=(

                        functional_fw_node,

                        1,

                    ),

                    kwargs={},

                )

                                                           

                rng_output.meta = copy.copy(fw_node.meta)



                fw_node.replace_all_uses_with(rng_output)

                fw_graph.erase_node(fw_node)

                fw_rng_state_outputs.append(state)



                                                    

            with bw_graph.inserting_before(bw_tangent_start_node):

                state_name = f"rng_state_output_{next(uid)}"

                bw_rng_state_node = bw_graph.placeholder(state_name)

                bw_rng_state_node.meta["val"] = get_sample_rng_state(device)



            with bw_graph.inserting_before(bw_node):

                rng_output = bw_graph.create_node(

                    "call_function",

                    run_with_rng_state,

                    args=(bw_rng_state_node, bw_node.target, *bw_node.args),

                    kwargs=bw_node.kwargs,

                )



                bw_node.replace_all_uses_with(rng_output)

                bw_graph.erase_node(bw_node)



                                                                             

                                                                              

                             

    if fw_rng_state_outputs:

        fw_output_node = next(iter(fw_module.graph.find_nodes(op="output")))

        fw_outputs = fw_output_node.args[0]

        sym_node_start_idx = len(fw_outputs) - num_sym_nodes

        outputs = (

            fw_outputs[:sym_node_start_idx]

            + tuple(fw_rng_state_outputs)

            + fw_outputs[sym_node_start_idx:]

        )

        fw_module.graph.output(outputs)

        fw_module.graph.erase_node(fw_output_node)

    fw_module.recompile()

    bw_module.recompile()

    return fw_module, bw_module





def force_save_collectives(joint_module: fx.GraphModule) -> None:

    

    for node in joint_module.graph.nodes:

        if (

            isinstance(node.target, torch._ops.OpOverload)

            and node.target.namespace == "_c10d_functional"

            and not must_recompute(node)

        ):

            node.meta["recompute"] = CheckpointPolicy.MUST_SAVE





def force_save_bw_mutation_src(joint_module: fx.GraphModule) -> None:

                                                                      

                                                                      

    has_mutation_in_bw: OrderedSet[torch.fx.Node] = OrderedSet()

    for node in reversed(joint_module.graph.nodes):

        if node.op == "output":

            continue



        is_copy_ = node.target == torch.ops.aten.copy_.default

        if is_copy_:

            if _has_tag_must_be_in_backward(node):

                has_mutation_in_bw.add(node.args[0])



            if _has_tag_must_be_in_forward(node) and node.args[0] in has_mutation_in_bw:

                node.args[1].meta["recompute"] = CheckpointPolicy.MUST_SAVE

        else:

                                                          

                                                       

                                                                    

                                                               

            break





def cleanup_recompute_tags(joint_module: fx.GraphModule) -> fx.GraphModule:

    

    for node in joint_module.graph.nodes:

        if must_recompute(node):

            for user in node.users:

                if (

                    must_recompute(user)

                    and user.meta["ac_graph_id"] > node.meta["ac_graph_id"]

                ):

                    node.meta["recompute"] = CheckpointPolicy.MUST_SAVE

            if node.meta.get("has_backward_hook", False) and not any(

                must_recompute(user) for user in node.users

            ):

                                                                                                                

                                                                                     

                          

                     

                                                                

                                            

                     

                                                      

                                                                                                          

                                                                                                                         

                                               

                                                                                                              

                                                     

                 

                                                                                                        

                                                                                                  

                node.meta["recompute"] = CheckpointPolicy.MUST_SAVE

    return joint_module





def solve_min_cut(

    joint_graph: fx.Graph,

    node_info: NodeInfo,

    min_cut_options: MinCutOptions,

    dont_ban: Optional[OrderedSet[fx.Node]] = None,

):

    if dont_ban is None:

        dont_ban = OrderedSet()

    op_types = get_default_op_list()



    if AOT_PARTITIONER_DEBUG:

        joint_module_ops = OrderedSet(

            str(node.target._overloadpacket)

            for node in joint_graph.nodes

            if node.op == "call_function" and hasattr(node.target, "_overloadpacket")

        )

        ops_ignored = joint_module_ops - OrderedSet(

            str(i) for i in op_types.recomputable_ops

        )

        log.info("Ops banned from re-materialization: %s", ops_ignored)



    def can_fuse_into_auto_functionalized(a, b):

        if b.target != torch.ops.higher_order.auto_functionalized:

            return False

        mutable_op = b.args[0]

        (

            mutable_arg_names,

            _,

        ) = torch._higher_order_ops.auto_functionalize.get_mutable_args(mutable_op)

        for name in mutable_arg_names:

            arg = b.kwargs[name]

            if a is arg:

                return True

            if isinstance(arg, list):

                if a in arg:

                    return True

        return False



    def can_fuse_into_triton_kernel_wrapper_functional(a, b):

        if b.target != torch.ops.higher_order.triton_kernel_wrapper_functional:

            return False

        mutable_arg_names = b.kwargs["tensors_to_clone"]

        for name in mutable_arg_names:

            arg = b.kwargs["kwargs"][name]

            if a is arg:

                return True

        return False



    def is_fusible(a, b):

                                                                        

                              

        if get_aten_target(b) == aten.cat:

            return True

        if can_fuse_into_auto_functionalized(a, b):

            return True

        if can_fuse_into_triton_kernel_wrapper_functional(a, b):

            return True

        if (

            a.target is operator.getitem

            and a.args[0].target

            is torch.ops.higher_order.triton_kernel_wrapper_functional

        ):

                                                         

                                                                     

            return False

        return op_types.is_fusible(a) and op_types.is_fusible(b)



    try:

        import networkx as nx

    except ImportError as e:

        raise RuntimeError(

            "Need networkx installed to perform smart recomputation heuristics"

        ) from e



    def is_materialized_backwards(node):

        if op_types.is_view(node):

            return False

        cur_nodes = OrderedSet([node])

        while len(cur_nodes) > 0:

            cur = cur_nodes.pop()

            for user in cur.users:

                if not node_info.is_required_fw(user) and not is_fusible(cur, user):

                    return True

                if op_types.is_view(user):

                    cur_nodes.add(user)



        return False



    def should_ban_recomputation(node):

        if node.op != "call_function":

            return False

        if node.target == operator.getitem:

            return False

        if node.meta.get("recompute", None) == CheckpointPolicy.MUST_SAVE:

            return True

        if config.recompute_views and op_types.is_view(node):

            return False

        if node.target in [aten.lift_fresh_copy.default, aten.lift_fresh.default]:

            return False



        if min_cut_options.ban_if_not_in_allowlist:

            if not op_types.is_recomputable(node):

                return True

        else:

            if op_types.is_random(node) or op_types.is_compute_intensive(node):

                return True



                                                                         

                                                                       

                                                                           

                                                                           

                                                                   

        if min_cut_options.ban_if_materialized_backward and is_materialized_backwards(

            node

        ):

            log.debug("materialized backwards: %s %s", node, tuple(node.users))

            return True



                                                                       

                                                                              

                          

                                                                    

        if node.dist_from_bw < 1000 and node.dist_from_bw > config.max_dist_from_bw:

            return True



                                                                  

                                                                      

                                                                            

                                                                          

                                          

        if min_cut_options.ban_if_reduction:

            input_tensors_size = sum(

                _size_of(i) for i in node.args if isinstance(i, fx.Node)

            )

            output_size = _size_of(node)

            return output_size * 4 < input_tensors_size

        return False



    def is_materialized(node):

        if node.op == "placeholder":

            return True



        return not all(is_fusible(node, user) for user in node.users)



    def get_node_weight(node, static_lifetime_input_nodes) -> float:

        if (

            config.treat_parameters_as_free_to_save

            and node in static_lifetime_input_nodes

        ):

            return 0

        mem_sz = _size_of(node)

        if config.recompute_views and op_types.is_view(node):

                                                                                      

                                                                                          

                         

                                                                             

                                                                               

                                                                              

                  

            return math.inf



        if isinstance(node.meta["val"], py_sym_types):

                                             

            if not isinstance(node.meta["val"], torch.SymInt):

                return INT_INF



                                                                      

                                            

        mem_sz = int(mem_sz * (1.1 ** max(min(node.dist_from_bw, 100), 1)))

        if is_materialized(node):

            return mem_sz

        else:

            return mem_sz * 2



    nx_graph = nx.DiGraph()

    banned_nodes: OrderedSet[fx.Node] = OrderedSet()



    def ban_recomputation_if_allowed(node):

        if op_types.is_view(node):

            return False

        if node in dont_ban:

                                                                                   

                                                                                                         

            is_collective = (

                isinstance(node.target, torch._ops.OpOverload)

                and node.target.namespace == "_c10d_functional"

            )

            if config.unsafe_allow_optimization_of_collectives or not is_collective:

                return False

                                                                                

                         

        if must_recompute(node):

            return False



        if "val" in node.meta and isinstance(node.meta["val"], torch.SymFloat):

            return False

        banned_nodes.add(node)

                                                                        

                                                                            

                                                                              

                                    

        nx_graph.add_edge("source", node.name + "_in", capacity=math.inf)

        return True



    for node in joint_graph.nodes:

        if node.op == "output":

            continue



        if node in node_info.required_bw_nodes:

            if node not in node_info.inputs:

                nx_graph.add_edge(node.name + "_in", "sink", capacity=math.inf)

                continue

                                                                      

                                                                              

                                                                      

                                                                           

                                                                          

                                                                           

                                                                             

                       

            nx_graph.add_edge(node.name + "_out", "sink", capacity=math.inf)



        if must_recompute(node):

                                                                                

                                                                   

                                                                                               

                                                                            

            nx_graph.add_edge(node.name + "_in", "sink", capacity=math.inf)

            continue



        if _is_primal(node) or _is_fwd_seed_offset(node):

            ban_recomputation_if_allowed(node)



                                                                               

                                                                                 

                                                                                                        

        if node_info.is_required_fw(node) and should_ban_recomputation(node):

            ban_recomputation_if_allowed(node)



                                                                                                                           

        is_non_tensor_node = (

            "val" not in node.meta and "tensor_meta" not in node.meta

        ) or ("val" in node.meta and not isinstance(node.meta["val"], torch.Tensor))



        if is_sym_node(node):

            weight = float(sym_node_size(node))

        elif is_non_tensor_node:

            weight = (

                0.0 if isinstance(node.meta.get("val"), BackwardState) else math.inf

            )

        else:

            weight = get_node_weight(node, node_info.static_lifetime_input_nodes)

                                                

        nx_graph.add_edge(node.name + "_in", node.name + "_out", capacity=weight)

        for user in node.users:

            nx_graph.add_edge(node.name + "_out", user.name + "_in", capacity=math.inf)



                                                                                            

                                                                           

                                 



                                                                                

                                                                              

                                                                          

                                



                                                                             

                                                                          

                                                       



                                                                                

                                                                             

               



    def find_first_unfusible(start_nodes: list[fx.Node], max_range: int) -> int:

        

        sorted_nodes: list[tuple[int, fx.Node, bool]] = []

        for n in start_nodes:

            heapq.heappush(sorted_nodes, (node_info.get_fw_order(n), n, True))



        while len(sorted_nodes) > 0:

            _, node, node_is_fusible = heapq.heappop(sorted_nodes)

            if not node_is_fusible:

                return node_info.get_fw_order(node)

            for user in node.users:

                if node_info.is_required_fw(user):

                    if node_info.get_fw_order(user) > max_range:

                        continue

                    val: tuple[int, fx.Node, bool] = (

                        node_info.get_fw_order(user),

                        user,

                        is_fusible(node, user),

                    )

                    if val not in sorted_nodes:

                        heapq.heappush(sorted_nodes, val)

        return max_range



    if min_cut_options.ban_if_used_far_apart:

        for used_node in node_info.required_fw_nodes:

            orders = [

                node_info.get_fw_order(user)

                for user in used_node.users

                if node_info.is_required_fw(user)

            ]

            fw_users = [

                user for user in used_node.users if node_info.is_required_fw(user)

            ]

            if len(orders) > 0:

                first_unfusible_use = find_first_unfusible(fw_users, max(orders))

                for user in tuple(used_node.users):

                    if (

                        node_info.is_required_fw(user)

                        and node_info.get_fw_order(user) > first_unfusible_use

                        and is_fusible(used_node, user)

                    ):

                        if user in banned_nodes:

                            continue

                        log.info(

                            "used above/below fusible %s:(%s) -> %s -> %s:(%s)",

                            used_node,

                            node_info.get_fw_order(used_node),

                            first_unfusible_use,

                            user,

                            node_info.get_fw_order(user),

                        )

                        ban_recomputation_if_allowed(user)



                                                                               

                                                                                    

                                                                               

                                                   



                                                                                       

                                                                         

                                       



                                                                                     



    if min_cut_options.ban_if_long_fusible_chains:

        visited: OrderedSet[fx.Node] = OrderedSet()

        for start_node in joint_graph.nodes:

            if not node_info.is_required_fw(start_node):

                continue

            fusible: list[tuple[int, fx.Node]] = [

                (node_info.get_fw_order(start_node), start_node)

            ]

            start_order = node_info.get_fw_order(start_node)

            while len(fusible) > 0:

                _, cur = heapq.heappop(fusible)

                if cur in visited:

                    continue

                visited.add(cur)

                                                                             

                if (

                    node_info.get_fw_order(cur) > start_order + 100

                    and len(fusible) == 0

                ):

                    log.info(

                        "too long %s %s %s %s",

                        cur,

                        start_node,

                        node_info.get_fw_order(cur),

                        node_info.get_fw_order(start_node),

                    )

                    ban_recomputation_if_allowed(cur)

                    break



                for user in cur.users:

                    if (

                        node_info.is_required_fw(user)

                        and is_fusible(cur, user)

                        and user not in banned_nodes

                    ):

                        heapq.heappush(fusible, (node_info.get_fw_order(user), user))



    try:

        cut_value, partition = nx.minimum_cut(nx_graph, "source", "sink")

    except Exception:

        log.info("Failed to compute min-cut on following graph:")

        log.info("\n".join(nx.readwrite.edgelist.generate_edgelist(nx_graph)))

        visualize_min_cut_graph(nx_graph)

        raise



    reachable, non_reachable = partition

    cutset: OrderedSet[tuple[str, str]] = OrderedSet()

    for u, nbrs in ((n, nx_graph[n]) for n in reachable):

        cutset.update((u, v) for v in nbrs if v in non_reachable)



    cut_nodes: OrderedSet[str] = OrderedSet()

    for node_in, node_out in cutset:

        assert node_in[:-3] == node_out[:-4]

        node_name = node_in[:-3]

        cut_nodes.add(node_name)



    name_to_node = get_name_to_node(joint_graph)

                                      

    node_idx = {node: idx for idx, node in enumerate(joint_graph.nodes)}

    saved_values = sorted(

        (name_to_node[node] for node in cut_nodes), key=lambda x: node_idx[x]

    )

    return saved_values, banned_nodes





def visualize_min_cut_graph(nx_graph):

    import networkx as nx

    import pydot



    dot_format = nx.nx_pydot.to_pydot(nx_graph).to_string()

    dot_graph = pydot.graph_from_dot_data(dot_format)[0]                       

    for edge in dot_graph.get_edges():

        weight = nx_graph[edge.get_source()][edge.get_destination()]["capacity"]

                                  

        edge.set_label(str(weight))                            

                                              

        if weight == float("inf"):

            edge.set_color("red")                            

    log.info("Visualizing the failed graph to min_cut_failed.svg")

    dot_graph.write_svg("min_cut_failed.svg")                            





def get_default_op_list() -> OpTypes:

    default_recomputable_ops: list[Callable] = [

        aten.add,

        aten.sub,

        aten.div,

        aten.atan2,

        aten.mul,

        aten.max,

        aten.min,

        aten.pow,

        aten.remainder,

        aten.fmod,

        aten.__and__,

        aten.__or__,

        aten.__xor__,

        aten.__lshift__,

        aten.__rshift__,

        aten.eq,

        aten.ne,

        aten.ge,

        aten.gt,

        aten.le,

        aten.lt,

        aten.abs,

        aten.bitwise_not,

        aten.ceil,

        aten.floor,

        aten.frac,

        aten.neg,

        aten.relu,

        aten.round,

        aten.silu,

        aten.trunc,

        aten.log,

        aten.log10,

        aten.log1p,

        aten.log2,

        aten.lgamma,

        aten.exp,

        aten.expm1,

        aten.erf,

        aten.erfc,

        aten.cos,

        aten.acos,

        aten.cosh,

        aten.sin,

        aten.asin,

        aten.sinh,

        aten.tan,

        aten.atan,

        aten.tanh,

        aten.atanh,

        aten.sqrt,

        aten.rsqrt,

        aten.reciprocal,

        aten.sigmoid,

        aten.softplus,

        aten.threshold,

        aten.threshold_backward,

        aten.clamp,

        aten.where,

        aten.lerp,

        aten.addcmul,

        aten.gelu,

        aten.gelu_backward,

        aten.sum,

        aten.mean,

        aten._grad_sum_to_size,

        aten.sum_to_size,

        aten.amax,

        aten.to,

        aten.type_as,

        operator.getitem,

        aten.squeeze,

        aten.unsqueeze,

        aten.rsub,

        aten._to_copy,

    ]                   

    recomputable_view_ops = [aten.squeeze, aten.unsqueeze, aten.alias]

    recomputable_view_ops += [

        aten.view,

        aten.slice,

        aten.t,

        prims.broadcast_in_dim,

        aten.expand,

        aten.as_strided,

        aten.permute,

        aten.select,

        aten.split,

    ]

    view_ops = recomputable_view_ops

    default_recomputable_ops += [

        prims.div,

        prims.convert_element_type,

        aten.clone,

        aten._to_copy,

        aten.full_like,

        prims.var,

        prims.sum,

        aten.var,

        aten.std,

        prims.broadcast_in_dim,

        aten.select,

        aten._unsafe_view,

        aten.view,

        aten.expand,

        aten.slice,

        aten.reshape,

        aten.broadcast_tensors,

        aten.scalar_tensor,

        aten.ones,

        aten.new_zeros,

        aten.lift_fresh_copy,

        aten.arange,

        aten.triu,

        aten.var_mean,

        aten.isinf,

        aten.any,

        aten.full,

        aten.as_strided,

        aten.zeros,

        aten.empty,

        aten.empty_like,

        aten.argmax,

        aten.maximum,

        prims.iota,

        prims._low_memory_max_pool_offsets_to_indices,

    ]                   

                                                               

    default_recomputable_ops += [aten.index, aten.gather]

    default_recomputable_ops += view_ops



    default_recomputable_ops += pointwise_ops()



    default_recomputable_ops += [

        aten.zeros_like,

    ]



    default_recomputable_ops += [method_to_operator(m) for m in magic_methods]

    recomputable_ops = OrderedSet(default_recomputable_ops)



    random_ops = OrderedSet[Callable[..., Any]](

        [aten.native_dropout, aten.rand_like, aten.randn_like]

    )

    compute_intensive_ops = [

        aten.mm,

        aten.convolution,

        aten.convolution_backward,

        aten.bmm,

        aten.addmm,

        aten._scaled_dot_product_flash_attention,

        aten._scaled_dot_product_efficient_attention,

        aten._flash_attention_forward,

        aten._efficient_attention_forward,

        aten.upsample_bilinear2d,

        aten._scaled_mm,

    ]                   



    fusible_ops = recomputable_ops | random_ops

    return OpTypes(

        fusible_ops,

        OrderedSet(compute_intensive_ops),

        random_ops,

        OrderedSet(view_ops),

        recomputable_ops,

    )





def get_name_to_node(graph: fx.Graph):

    name_to_node = {}

    for node in graph.nodes:

        name_to_node[node.name] = node

    return name_to_node





def _optimize_runtime_with_given_memory(

    joint_graph: fx.Graph,

    memory: list[float],

    runtimes: list[float],

    max_memory: float,

    node_info: NodeInfo,

    all_recomputable_banned_nodes: list[fx.Node],

) -> tuple[float, list[int], list[int]]:

    SOLVER = config.activation_memory_budget_solver

    if SOLVER == "greedy":

        return greedy_knapsack(memory, runtimes, max_memory)

    elif SOLVER == "ilp":

        return ilp_knapsack(memory, runtimes, max_memory)

    elif SOLVER == "dp":

        return dp_knapsack(memory, runtimes, max_memory)

    elif SOLVER == "dynamic_memory_budget_dp":

        log.warning(

            "dynamic_memory_budget_dp is an experimental solver. "

            "It does not guarantee performance improvements. "

            "Additionally, it is not guaranteed to be stable."

        )

        graph_info_provider = GraphInfoProvider.inialize_from_graph(

            joint_graph=joint_graph,

            all_recomputable_banned_nodes=all_recomputable_banned_nodes,

            recorded_knapsack_input_memories=memory,

            recorded_knapsack_input_runtimes=runtimes,

        )

        return dp_knapsack(

            memory,

            runtimes,

            KnapsackEvaluator(

                graph_info_provider=graph_info_provider,

            ).get_knee_point_memory_budget(

                knapsack_algo=dp_knapsack,

                max_mem_budget=max_memory,

            ),

        )

    elif callable(SOLVER):

        saved_node_idx, recomp_node_idx = SOLVER(

            memory, joint_graph, max_memory, node_info, all_recomputable_banned_nodes

        )

        return (0.0, saved_node_idx, recomp_node_idx)

    else:

        raise RuntimeError(f"Not aware of memory budget knapsack solver: {SOLVER}")





from torch.utils._mode_utils import no_dispatch





                                                                        

def _remove_symbols_without_guarding(x: torch.Tensor, fallback: int) -> torch.Tensor:

    shape = list(x.shape)



    def realize_symbol(d):

        return hint_int(d, fallback=fallback)



    shape = [realize_symbol(s) for s in shape]

    stride = [realize_symbol(s) for s in x.stride()]

    return x.new_empty_strided(shape, stride=stride)





def estimate_runtime(node):

    RUNTIME_MODE = config.activation_memory_budget_runtime_estimator



    def materialize_arg(x):

        if isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.Tensor):

            return _remove_symbols_without_guarding(x.meta["val"], fallback=4096)

        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.SymInt):

            return hint_int(x.meta["val"], fallback=4096)

        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.SymFloat):

            return 1.0

        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.SymBool):

            return True

        else:

            return x



    if RUNTIME_MODE == "testing":

        return 1



    elif RUNTIME_MODE == "profile":

        with no_dispatch():

            from torch._inductor.runtime.benchmarking import benchmarker



            args, kwargs = pytree.tree_map(materialize_arg, (node.args, node.kwargs))

            ms = benchmarker.benchmark_gpu(lambda: node.target(*args, **kwargs))

            return ms



    elif RUNTIME_MODE == "flops":

                                                        

        from torch.utils.flop_counter import FlopCounterMode



        args, kwargs = pytree.tree_map(materialize_arg, (node.args, node.kwargs))

        with FlopCounterMode(display=False) as mode:

            node.target(*args, **kwargs)

        counted_flops = mode.get_total_flops()

        return max(counted_flops, 1)

    else:

        raise RuntimeError(f"Not aware of runtime estimator: {RUNTIME_MODE}")





def choose_saved_values_set(

    joint_graph: fx.Graph,

    node_info: NodeInfo,

    memory_budget=1,

) -> list[fx.Node]:

    if memory_budget > 1 or memory_budget < 0:

        raise RuntimeError(

            f"The valid ranges for memory budget are 0 <= m <= 1. The provided value is {memory_budget}"

        )

    min_cut_options = MinCutOptions(

        ban_if_used_far_apart=config.ban_recompute_used_far_apart,

        ban_if_long_fusible_chains=config.ban_recompute_long_fusible_chains,

        ban_if_materialized_backward=config.ban_recompute_materialized_backward,

        ban_if_not_in_allowlist=config.ban_recompute_not_in_allowlist,

        ban_if_reduction=config.ban_recompute_reductions,

    )



    if config.aggressive_recomputation:

        min_cut_options = replace(

            min_cut_options,

            ban_if_used_far_apart=False,

            ban_if_long_fusible_chains=False,

            ban_if_materialized_backward=False,

            ban_if_not_in_allowlist=False,

        )

    if memory_budget == 0:

        return node_info.inputs



    runtime_optimized_saved_values, _ = solve_min_cut(

        joint_graph,

        node_info,

        min_cut_options,

    )

                                           

    if memory_budget == 1:

        return runtime_optimized_saved_values



    def estimate_activations_size(saved_values: list[fx.Node]) -> float:

        return sum(map(_size_of, saved_values)) / 1e9



    min_act_size = estimate_activations_size(node_info.inputs)

    max_act_size = estimate_activations_size(runtime_optimized_saved_values)

                                                             

    if max_act_size <= min_act_size:

        return runtime_optimized_saved_values



    def get_normalized_size(sz):

        return (sz / 1e9) / (max_act_size - min_act_size)



    def get_mem_ratio(activations: list[fx.Node]):

        return (estimate_activations_size(activations) - min_act_size) / (

            max_act_size - min_act_size

        )



    more_aggressive_options = replace(

        min_cut_options,

        ban_if_used_far_apart=False,

        ban_if_long_fusible_chains=False,

        ban_if_materialized_backward=False,

    )

    more_aggressive_saved_values, _ = solve_min_cut(

        joint_graph, node_info, more_aggressive_options

    )

    if get_mem_ratio(more_aggressive_saved_values) < memory_budget:

        return more_aggressive_saved_values



    aggressive_options = replace(

        more_aggressive_options,

        ban_if_not_in_allowlist=False,

    )

    aggressive_recomputation_saved_values, banned_nodes = solve_min_cut(

        joint_graph, node_info, aggressive_options

    )



    if get_mem_ratio(aggressive_recomputation_saved_values) < memory_budget:

        return aggressive_recomputation_saved_values



    from torch._inductor.fx_utils import get_node_storage



    input_storages = OrderedSet(get_node_storage(node) for node in node_info.inputs)



    def get_recomputable_banned_nodes(

        banned_nodes: OrderedSet[fx.Node],

    ) -> list[fx.Node]:

        return [

            i

            for i in banned_nodes

            if (

                                                                                

                i.dist_from_bw < int(1e9)                              

                and get_node_storage(i) not in input_storages

            )

        ]



    recomputable_banned_nodes = get_recomputable_banned_nodes(banned_nodes)

    must_save_nodes = [

        i

        for i in recomputable_banned_nodes

        if i.meta.get("recompute", False) == CheckpointPolicy.MUST_SAVE

    ]

    recomputable_banned_nodes = [

        i for i in recomputable_banned_nodes if i not in must_save_nodes

    ]



                                             

                                                   

                                                            



    all_recomputable_banned_nodes = sorted(

        recomputable_banned_nodes, key=_size_of, reverse=True

    )

    if len(all_recomputable_banned_nodes) == 0:

        return node_info.inputs + must_save_nodes

    memories_banned_nodes = [

        get_normalized_size(_size_of(i)) for i in all_recomputable_banned_nodes

    ]

    runtimes_banned_nodes = [

        estimate_runtime(node) for node in all_recomputable_banned_nodes

    ]

    from torch.utils._mode_utils import no_dispatch



    def get_saved_values_knapsack(memory_budget, node_info, joint_graph):

        with no_dispatch():

            (

                expected_runtime,

                saved_node_idxs,

                recomputable_node_idxs,

            ) = _optimize_runtime_with_given_memory(

                joint_graph,

                memories_banned_nodes,

                runtimes_banned_nodes,

                max(memory_budget, 0),

                node_info,

                all_recomputable_banned_nodes,

            )

        dont_ban: OrderedSet[fx.Node] = OrderedSet()

        for idx in recomputable_node_idxs:

                                                      

            try:

                dont_ban.add(all_recomputable_banned_nodes[idx])

            except BaseException:              

                pass



        assert dont_ban.issubset(all_recomputable_banned_nodes)



        saved_values, _ = solve_min_cut(

            joint_graph,

            node_info,

            aggressive_options,

            dont_ban,

        )

        if AOT_PARTITIONER_DEBUG:

            create_structured_trace_for_min_cut_info(

                joint_graph=joint_graph,

                all_recomputable_banned_nodes=all_recomputable_banned_nodes,

                saved_node_idxs=saved_node_idxs,

                recomputable_node_idxs=recomputable_node_idxs,

                expected_runtime=expected_runtime,

                memories_banned_nodes=memories_banned_nodes,

                runtimes_banned_nodes=runtimes_banned_nodes,

                min_cut_saved_values=saved_values,

            )

        return saved_values, expected_runtime



    if config.visualize_memory_budget_pareto:



        def estimate_for_budget(b):

            saved_values, expected_runtime = get_saved_values_knapsack(

                b, node_info=node_info, joint_graph=joint_graph

            )

            return (

                b,

                sum(runtimes_banned_nodes) - expected_runtime,

                get_mem_ratio(saved_values),

            )



        options = [estimate_for_budget(0.0), estimate_for_budget(1.0)]



        if options[0][1:] != options[1][1:]:

            bisects = [(options[0], options[1])]

            while bisects:

                lhs, rhs = bisects.pop()

                if rhs[0] - lhs[0] < 1e-3:

                    options.append(lhs)

                    options.append(rhs)

                    continue

                mid = estimate_for_budget((lhs[0] + rhs[0]) / 2)

                if mid[1:] != lhs[1:]:

                    bisects.append((lhs, mid))

                if mid[1:] != rhs[1:]:

                    bisects.append((mid, rhs))

        options.sort()



        import matplotlib.pyplot as plt



        x_values = [item[2] for item in options]

        y_values = [item[1] for item in options]



                                                                      

        plt.figure(figsize=(10, 6))

        plt.plot(x_values, y_values, marker="o")



                                      

        for i, txt in enumerate(x_values):

            plt.annotate(

                f"{txt:.4f}",

                (txt, y_values[i]),

                textcoords="offset points",

                xytext=(0, 10),

                ha="center",

            )



        plt.xlabel("Memory Budget")

        plt.ylabel("Runtime of Recomputed Components")

        plt.title("Pareto Frontier of Memory Budget vs. Recomputation Runtime")

        plt.grid(True)

        fig = plt.gcf()

        plt.show()

        fig_dir = os.getcwd()

        if config.memory_budget_pareto_dir is not None:

            fig_dir = config.memory_budget_pareto_dir

            os.makedirs(fig_dir, exist_ok=True)

        rank_suffix = ""

        if torch.distributed.is_available() and torch.distributed.is_initialized():

            rank_suffix = f"_rank_{torch.distributed.get_rank()}"

        fig_name = os.path.join(

            fig_dir, f"memory_budget_pareto{rank_suffix}_{get_aot_graph_name()}.svg"

        )

        fig.savefig(fig_name)

        log.warning("Generated Pareto frontier curve at %s", fig_name)



                                                                           

                                                                      

                                                                        

                                                                       

                                     



    return get_saved_values_knapsack(

        memory_budget=memory_budget, node_info=node_info, joint_graph=joint_graph

    )[0]





def _sync_decision_cross_ranks(

    joint_graph: torch.fx.Graph, saved_values: list[torch.fx.Node]

):

                                               

    from torch._subclasses.fake_tensor import unset_fake_temporarily



    def has_collectives(joint_graph):

        for node in joint_graph.nodes:

            if isinstance(

                node.target, torch._ops.OpOverload

            ) and node.target.namespace in {"_c10d_functional", "c10d_functional"}:

                return True

        return False



    def has_same_nodes(joint_graph):

                                                                        

                                                                         

                                                                                    

                                                            

        node_str = "/".join(x.name for x in joint_graph.nodes)

        inputs = hashlib.sha256(node_str.encode("utf-8")).hexdigest()

        all_inputs = [None for _ in range(torch.distributed.get_world_size())]

        with no_dispatch(), unset_fake_temporarily():

                                                        

            torch.distributed.all_gather_object(all_inputs, inputs)

        return all(all_inputs[0] == x for x in all_inputs)



    if (

        torch.distributed.is_available()

        and torch.distributed.is_initialized()

        and torch.distributed.get_world_size() > 1

        and has_collectives(joint_graph)

        and has_same_nodes(joint_graph)

    ):

        with no_dispatch(), unset_fake_temporarily():

            objects = [[x.name for x in saved_values]]

            saved_ops_names_all_ranks: list[list[str]] = [

                [] for _ in range(torch.distributed.get_world_size())

            ]

            torch.distributed.all_gather_object(saved_ops_names_all_ranks, objects[0])

            name_to_node = get_name_to_node(joint_graph)

            saved_sizes: list[int] = []

            saved_ops_with_sizes: dict[str, int] = {}



            for idx, saved_ops_names in enumerate(saved_ops_names_all_ranks):

                saved_nodes = [name_to_node[op_name] for op_name in saved_ops_names]

                saved_size = 0

                for node in saved_nodes:

                    size_of_node = _size_of(node)

                    saved_size += size_of_node

                    if idx == torch.distributed.get_rank():

                        saved_ops_with_sizes[node.name] = size_of_node

                saved_ops_with_sizes["total size"] = saved_size

                saved_sizes.append(saved_size)



            saved_sizes_tensor = torch.tensor(

                saved_sizes,

                device=torch.distributed.distributed_c10d._get_object_coll_device(),

            )

            torch.distributed.all_reduce(

                saved_sizes_tensor, op=torch.distributed.distributed_c10d.ReduceOp.MAX

            )



            picked_rank_idx = int(torch.argmin(saved_sizes_tensor).item())

            sync_decision_cross_ranks_str = f"picked_rank_idx={picked_rank_idx}, saved_nodes of current rank={saved_ops_with_sizes}"

            trace_structured(

                "artifact",

                metadata_fn=lambda: {

                    "name": "aot_joint_graph_sync_decision_cross_ranks",

                    "encoding": "string",

                },

                payload_fn=lambda: sync_decision_cross_ranks_str,

            )



            saved_values = [

                name_to_node[n] for n in saved_ops_names_all_ranks[picked_rank_idx]

            ]



    return saved_values





def thread_graphsafe_rng_from_hops(module, is_backward):

    



    rng_count = 0

    rng_string = "bwd_rng_state" if is_backward else "fwd_rng_state"

    last_input = next(reversed(module.graph.find_nodes(op="placeholder")))

    for hop_node in module.graph.find_nodes(

        op="call_function", target=torch.ops.higher_order.invoke_subgraph

    ):

        subgraph = getattr(module, hop_node.args[0].target)

        if isinstance(subgraph, fx.GraphModule):

            new_rng_inputs = []

            for idx, placeholder_node in enumerate(

                subgraph.graph.find_nodes(op="placeholder")

            ):

                if rng_string in placeholder_node.name:

                                                                              

                                                               

                    with module.graph.inserting_after(last_input):

                        rng_state = module.graph.placeholder(

                            f"{rng_string}_{rng_count}"

                        )

                        rng_count += 1

                        rng_state.meta["val"] = placeholder_node.meta["val"]

                        last_input = rng_state

                        new_rng_inputs.append(rng_state)



            if new_rng_inputs:

                                                                      

                with module.graph.inserting_after(hop_node):

                    new_hop_node_with_fixed_args = module.graph.create_node(

                        "call_function",

                        torch.ops.higher_order.invoke_subgraph,

                        (*hop_node.args, *new_rng_inputs),                          

                        {},

                    )

                    hop_node.replace_all_uses_with(

                        new_hop_node_with_fixed_args, propagate_meta=True

                    )



                                            

                eager_vals = hop_node.meta.get("eager_input_vals")

                if eager_vals:

                    eager_args, eager_kwargs = eager_vals

                    new_eager_args = (

                        *eager_args,

                        *[inp.meta["val"] for inp in new_rng_inputs],

                    )

                    new_hop_node_with_fixed_args.meta["eager_input_vals"] = (

                        new_eager_args,

                        eager_kwargs,

                    )

                module.graph.erase_node(hop_node)



    return module





def min_cut_rematerialization_partition(

    joint_module: fx.GraphModule,

    _joint_inputs,

    compiler="inductor",

    *,

    num_fwd_outputs,

    static_lifetime_input_indices: Optional[list[int]] = None,

) -> tuple[fx.GraphModule, fx.GraphModule]:

    



    joint_module.graph.eliminate_dead_code()

    joint_module.recompile()



    fx_g = joint_module.graph



                       

    if config.cse:

        cse_graph = fx_graph_cse(fx_g)

        joint_module.graph = cse_graph

    joint_graph = joint_module.graph



    graph_has_recomputable_ops = has_recomputable_ops(joint_module)

    graph_has_recomputable_rng_ops = has_recomputable_rng_ops(joint_module)

    if graph_has_recomputable_ops:

        joint_module = cleanup_recompute_tags(joint_module)

    if not config.unsafe_allow_optimization_of_collectives:

        force_save_collectives(joint_module)

    force_save_bw_mutation_src(joint_module)



    def classify_nodes(joint_module, static_lifetime_input_indices):

        name_to_node = get_name_to_node(joint_module.graph)

        required_bw_nodes: OrderedSet[fx.Node] = OrderedSet()

        for node in joint_module.graph.nodes:

            if node.op == "placeholder" and "tangents" in node.target:

                required_bw_nodes.add(node)

            elif _must_be_in_backward(node):

                required_bw_nodes.add(node)



            if node in required_bw_nodes:

                required_bw_nodes.update(node.users)



        primal_inputs = list(filter(_is_primal, joint_module.graph.nodes))

        fwd_seed_offset_inputs = list(

            filter(_is_fwd_seed_offset, joint_module.graph.nodes)

        )

        inputs = primal_inputs + fwd_seed_offset_inputs

        fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs = (

            _extract_fwd_bwd_outputs(joint_module, num_fwd_outputs=num_fwd_outputs)

        )

        required_bw_nodes.update(

            o for o in bwd_outputs if o is not None and o.op != "output"

        )

        forward_only_graph = _extract_graph_with_inputs_outputs(

            joint_module.graph, inputs, fwd_outputs, fwd_outputs_descs, "forward"

        )

        required_fw_nodes: OrderedSet[fx.Node] = OrderedSet(

            name_to_node[node.name]

            for node in forward_only_graph.nodes

            if node.op != "output"

        )

        unclaimed_nodes: OrderedSet[fx.Node] = OrderedSet(

            node

            for node in joint_module.graph.nodes

            if node not in required_fw_nodes and node not in required_bw_nodes

        )

        static_lifetime_input_nodes = OrderedSet(

            p for i, p in enumerate(primal_inputs) if i in static_lifetime_input_indices

        )

        fw_cnt = 0

        fw_order = {}

        for node in joint_module.graph.nodes:

            if node in required_fw_nodes:

                fw_order[node] = fw_cnt

                fw_cnt += 1

        return NodeInfo(

            inputs,

            required_fw_nodes,

            required_bw_nodes,

            unclaimed_nodes,

            fw_order,

            static_lifetime_input_nodes,

        )



    if static_lifetime_input_indices is None:

        static_lifetime_input_indices = []

    node_info = classify_nodes(joint_module, static_lifetime_input_indices)



                                                                 

                                                                                         

                                                                

    if len(node_info.required_bw_nodes) == 0:

        return default_partition(

            joint_module,

            _joint_inputs,

            num_fwd_outputs=num_fwd_outputs,

            static_lifetime_input_indices=static_lifetime_input_indices,

            static_lifetime_input_nodes=node_info.static_lifetime_input_nodes,

        )



    for node in reversed(joint_module.graph.nodes):

        if node.op == "output":

            node.dist_from_bw = int(1e9)

        elif not node_info.is_required_fw(node):

            node.dist_from_bw = 0

        else:

            node.dist_from_bw = int(1e9)

            for user in node.users:

                node.dist_from_bw = min(node.dist_from_bw, user.dist_from_bw + 1)



    memory_budget = config.activation_memory_budget

    for node in joint_graph.nodes:

        if isinstance(node.meta.get("memory_budget", None), float):

            memory_budget = node.meta["memory_budget"]

            break

    saved_values = choose_saved_values_set(

        joint_graph,

        node_info,

        memory_budget=memory_budget,

    )

    if config._sync_decision_cross_ranks:

        saved_values = _sync_decision_cross_ranks(joint_graph, saved_values)

                                                                       

    saved_sym_nodes = list(filter(is_sym_node, saved_values))

    saved_values = list(filter(lambda n: not is_sym_node(n), saved_values))



                                                                             

    fw_module, bw_module = _extract_fwd_bwd_modules(

        joint_module,

        saved_values,

        saved_sym_nodes=saved_sym_nodes,

        num_fwd_outputs=num_fwd_outputs,

        static_lifetime_input_nodes=node_info.static_lifetime_input_nodes,

    )

    if graph_has_recomputable_ops:

        if graph_has_recomputable_rng_ops:

            fw_module, bw_module = functionalize_rng_ops(

                joint_module, fw_module, bw_module, len(saved_sym_nodes)

            )

    bw_module = reordering_to_mimic_autograd_engine(bw_module)



                                                   

                                                                             

    fw_module = raise_getitems(fw_module)

    bw_module = raise_getitems(bw_module)



    fw_module = thread_graphsafe_rng_from_hops(fw_module, is_backward=False)

    bw_module = thread_graphsafe_rng_from_hops(bw_module, is_backward=True)



    if AOT_PARTITIONER_DEBUG:

                                                

        sorted_sizes = sorted([(_size_of(i), str(i)) for i in saved_values])



                                                  

        total_activations_size_gb = sum(_size_of(i) for i in saved_values) / 1e9

        log.info("Theoretical Activations Stored: %.2f GB", total_activations_size_gb)



                                                      

        log.info("Theoretical Per Activation Storage Sizes: %s", sorted_sizes)

        fw_module_nodes = OrderedSet(

            node.name for node in fw_module.graph.nodes if node.op == "call_function"

        )

        bw_module_nodes = OrderedSet(

            node.name for node in bw_module.graph.nodes if node.op == "call_function"

        )

        remat_nodes = fw_module_nodes & bw_module_nodes



        counts: dict[str, int] = defaultdict(int)

        for node in fw_module.graph.nodes:

            if node.name in remat_nodes and hasattr(node.target, "_overloadpacket"):

                counts[str(node.target._overloadpacket)] += 1

        log.info(

            "# remat/fw/bw: %d/%d/%d",

            len(remat_nodes),

            len(fw_module_nodes),

            len(bw_module_nodes),

        )

        rematerialized_ops = sorted(

            counts.items(), key=operator.itemgetter(1), reverse=True

        )

        log.info("Count of Ops Rematerialized: %s", rematerialized_ops)

    return fw_module, bw_module





def draw_graph(

    traced: torch.fx.GraphModule,

    fname: str,

    figname: str = "fx_graph",

    clear_meta: bool = True,

    prog: Optional[Union[str, list[str]]] = None,

    parse_stack_trace: bool = False,

    dot_graph_shape: Optional[str] = None,

) -> None:

    if clear_meta:

        new_graph = copy.deepcopy(traced.graph)

        traced = fx.GraphModule(traced, new_graph)

        for node in traced.graph.nodes:

            node.meta = {}

    base, ext = os.path.splitext(fname)

    if not ext:

        ext = "." + config.torch_compile_graph_format

    log.info("Writing FX graph to file: %s%s", base, ext)

    g = graph_drawer.FxGraphDrawer(

        traced,

        figname,

        parse_stack_trace=parse_stack_trace,

        dot_graph_shape=dot_graph_shape,

    )

    x = g.get_main_dot_graph()

    write_method = getattr(x, "write_" + ext.lstrip("."))

    fname = f"{base}{ext}"

    if prog is None:

        write_method(fname)

    else:

        write_method(fname, prog=prog)

