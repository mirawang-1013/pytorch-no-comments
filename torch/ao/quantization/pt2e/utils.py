                          

import operator

import types

from typing import Any, Callable, Optional, Union



import torch

import torch.ao.quantization.pt2e._affine_quantization              

import torch.nn.functional as F



                                                         

from torch.ao.quantization.fx._decomposed import quantized_decomposed_lib              

from torch.ao.quantization.quantizer import QuantizationAnnotation

from torch.export.unflatten import _assign_attr, _AttrKind

from torch.fx import GraphModule, Node

from torch.nn.utils.fusion import fuse_conv_bn_weights

from torch.utils._pytree import LeafSpec





__all__ = [

    "fold_bn_weights_into_conv_node",

    "remove_tensor_overload_for_qdq_ops",

]



_QUANTIZE_OPS = [

    torch.ops.quantized_decomposed.quantize_per_tensor.default,

    torch.ops.quantized_decomposed.quantize_per_tensor.tensor,

    torch.ops.quantized_decomposed.quantize_per_channel.default,

]





_DEQUANTIZE_OPS = [

    torch.ops.quantized_decomposed.dequantize_per_tensor.default,

    torch.ops.quantized_decomposed.dequantize_per_tensor.tensor,

    torch.ops.quantized_decomposed.dequantize_per_channel.default,

]





def _is_connected(source: torch.fx.Node, dest: torch.fx.Node) -> bool:

    

    quant_workflow_ops = _QUANTIZE_OPS + _DEQUANTIZE_OPS

    quant_workflow_ops.append(torch.ops.quantized_decomposed.choose_qparams.tensor)

    while dest.target in quant_workflow_ops:

        if not isinstance(dest.args[0], torch.fx.Node):

            raise ValueError(

                f"expected arg[0] of quant workflow ops to be a node but found {dest.args[0]}"

            )

        dest = dest.args[0]

    return dest == source





def _find_q_dq_node_for_user(

    produer: torch.fx.Node, user: torch.fx.Node

) -> tuple[Any, Any]:

    

    dq_node = None

    for n in user.args:

        if (

            isinstance(n, torch.fx.Node)

            and n.op == "call_function"

            and n.target in _DEQUANTIZE_OPS

        ):

            if _is_connected(produer, n):

                dq_node = n

                break

    if dq_node is None:

        for n in user.kwargs:

            if (

                isinstance(n, torch.fx.Node)

                and n.op == "call_function"

                and n.target in _DEQUANTIZE_OPS

            ):

                if _is_connected(produer, n):

                    dq_node = n

                    break

    if dq_node is None:

        return (None, None)



    q_node = None

    if (

        isinstance(arg := dq_node.args[0], torch.fx.Node)

        and arg.op == "call_function"

        and arg.target in _QUANTIZE_OPS

    ):

        q_node = arg

    return (q_node, dq_node)





def _is_sym_size_node(node: Node):

    return (

        node.op == "call_function"

        and node.target == torch.ops.aten.sym_size.default

        or node.target == torch.ops.aten.sym_numel.default

        or node.target == torch.ops.aten.sym_numel

        or node.target == torch.ops.aten.sym_size

    )





def _filter_sym_size_users(node: torch.fx.Node) -> list[torch.fx.Node]:

    node_users = list(filter((lambda x: (_is_sym_size_node(x) is False)), node.users))

    return node_users





def _is_valid_annotation(annotation: QuantizationAnnotation) -> bool:

    if annotation is None:

        return False

    input_qspec_map = annotation.input_qspec_map

    output_qspec = annotation.output_qspec

    if len(input_qspec_map) == 0 and output_qspec is None:

        return False

    return True





def _get_tensor_constant_from_node(node, m):

    if node is None:

        return None

    assert node.op == "get_attr"

    target_atoms = node.target.split(".")

    attr_itr = m

    for i, atom in enumerate(target_atoms):

        if not hasattr(attr_itr, atom):

            raise RuntimeError(

                f"Node referenced nonexistent target {'.'.join(target_atoms[:i])}"

            )

        attr_itr = getattr(attr_itr, atom)

    return attr_itr





def _get_all_arguments(orig_args, orig_kwargs, args_schema):

    all_args = []

    for i, schema in enumerate(args_schema):

        if schema.name in orig_kwargs:

            all_args.append(orig_kwargs[schema.name])

        elif not schema.kwarg_only and i < len(orig_args):

            all_args.append(orig_args[i])

        else:

            all_args.append(schema.default_value)

    return all_args





def _is_supported_batch_norm_for_training(node: Node):

    

    supported_ops = [

        torch.ops.aten.batch_norm.default,

        torch.ops.aten._native_batch_norm_legit.default,

                                                                            

                                                                            

                                                           

        torch.ops.aten.cudnn_batch_norm.default,

        torch.ops.aten.miopen_batch_norm.default,

    ]

    return node.target in supported_ops





                                                   

def _is_conv_node(n: Node):

    

    return n.op == "call_function" and n.target in [

        torch.ops.aten.conv1d.default,

        torch.ops.aten.conv1d.padding,

        torch.ops.aten.conv2d.default,

        torch.ops.aten.conv2d.padding,

        torch.ops.aten.conv3d.default,

        torch.ops.aten.conv3d.padding,

    ]





def _is_conv_transpose_node(n: Node):

    

    return n.op == "call_function" and n.target in [

        torch.ops.aten.conv_transpose1d,

        torch.ops.aten.conv_transpose1d.default,

        torch.ops.aten.conv_transpose2d,

        torch.ops.aten.conv_transpose2d.input,

    ]





def _is_conv_or_conv_transpose_node(n: Node):

    

    return _is_conv_node(n) or _is_conv_transpose_node(n)





def _is_conv_transpose_fn(conv_fn: Callable):

    return conv_fn in [F.conv_transpose1d, F.conv_transpose2d]





def _is_bn_node(n: Node):

    return (

        _is_supported_batch_norm_for_training(n)

        or n.target == torch.ops.aten._native_batch_norm_legit_no_training.default

    )





def fold_bn_weights_into_conv_node(

    conv_node: Node,

    conv_weight_node: Node,

    conv_bias_node: Optional[Node],

    bn_node: Node,

    m: GraphModule,

) -> None:

                                                                    

    conv_w = _get_tensor_constant_from_node(conv_weight_node, m)

    conv_b = _get_tensor_constant_from_node(conv_bias_node, m)

    transpose = _is_conv_transpose_node(conv_node)



                                                                                 

                                                                                            

    bn_args_schema = bn_node.target._schema.arguments                            

    bn_args = _get_all_arguments(bn_node.args, bn_node.kwargs, bn_args_schema)

    bn_w = _get_tensor_constant_from_node(bn_args[1], m)

    bn_b = _get_tensor_constant_from_node(bn_args[2], m)

    bn_rm = _get_tensor_constant_from_node(bn_args[3], m)

    bn_rv = _get_tensor_constant_from_node(bn_args[4], m)

    if bn_node.target == torch.ops.aten._native_batch_norm_legit_no_training.default:

        eps_arg_index = 6

    elif _is_supported_batch_norm_for_training(bn_node):

        eps_arg_index = 7

    else:

        raise ValueError("BN node target is unexpected ", bn_node.target)

    bn_eps = bn_args[eps_arg_index]



    fused_weight, fused_bias = fuse_conv_bn_weights(

        conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b, transpose=transpose

    )



                                         

    conv_args = list(conv_node.args)

                                          

    if len(conv_args) == 2:

        conv_args.append(None)



                                                                         

    weight_attr_name = conv_weight_node.target

    assert isinstance(weight_attr_name, str)

    _assign_attr(fused_weight, m, weight_attr_name, _AttrKind.PARAMETER)

    if conv_bias_node is not None:

        bias_attr_name = conv_bias_node.target

        _assign_attr(fused_bias, m, str(bias_attr_name), _AttrKind.PARAMETER)

    else:

        bias_attr_name = weight_attr_name + "_bias"

        _assign_attr(fused_bias, m, bias_attr_name, _AttrKind.PARAMETER)

        with m.graph.inserting_before(conv_node):

            get_bias_node = m.graph.get_attr(bias_attr_name)

                                                                 

        conv_args[2] = get_bias_node

    conv_node.args = tuple(conv_args)



                                                                            

                                                                          

     

    if bn_node.target == torch.ops.aten.batch_norm.default:

                                                                    

                                           

         

                 

                             

                

                       

                                   

        bn_node.replace_all_uses_with(conv_node)

    else:

                 

                                               

                                                

                                               

                

                                          

                    

                                                

                                               

                                                                                              

        for user in bn_node.users:

            if (

                user.op != "call_function"

                or user.target != operator.getitem

                or user.args[1] != 0

            ):

                continue

            user.replace_all_uses_with(conv_node)



                                                                 

                                                                               

                                                                                 

                                                                                  

                                                                      

    m.graph.eliminate_dead_code()

    if len(bn_node.users) == 0:

        m.graph.erase_node(bn_node)





                                                                          

def _fuse_conv_bn_(m: GraphModule) -> None:

    has_bn = any(_is_bn_node(n) for n in m.graph.nodes)

    if not has_bn:

        return

    for n in m.graph.nodes:

        if n.op != "call_function" or n.target not in (

            torch.ops.aten._native_batch_norm_legit_no_training.default,

            torch.ops.aten.batch_norm.default,

        ):

            continue

        bn_node = n

        n = bn_node.args[0]

        if not _is_conv_or_conv_transpose_node(n):

            continue

        conv_node = n

        conv_weight_node = conv_node.args[1]

        conv_bias_node = conv_node.args[2] if len(conv_node.args) > 2 else None

        fold_bn_weights_into_conv_node(

            conv_node, conv_weight_node, conv_bias_node, bn_node, m

        )



    m.graph.eliminate_dead_code()

    m.recompile()





def _get_node_name_to_scope(model: GraphModule) -> dict[str, tuple[str, type]]:

                                                   

    node_name_to_scope: dict[str, tuple[str, type]] = {}

    for n in model.graph.nodes:

        nn_module_stack = n.meta.get("nn_module_stack", None)

        current_scope = ("", type(None))

        if nn_module_stack:

            bt = list(nn_module_stack.values())[-1]

            current_scope = (bt[0].split(".")[-1], bt[1])

        node_name_to_scope[n.name] = current_scope

    return node_name_to_scope





def _get_aten_graph_module_for_pattern(

    pattern: Callable,

    example_inputs: tuple[Any, ...],

    is_cuda: bool = False,

    **kwargs,

) -> GraphModule:

    

    if is_cuda:

        example_inputs = tuple(

            [x.cuda() if isinstance(x, torch.Tensor) else x for x in example_inputs]

        )



    aten_pattern = torch.export.export_for_training(

        pattern,                          

        example_inputs,

        kwargs,

        strict=True,

    ).module()



    aten_pattern.graph.eliminate_dead_code()                                      

    aten_pattern.recompile()                          



                                                          

                                     

    for node in aten_pattern.graph.nodes:                            

        if (

            node.op == "call_function"

            and node.target == torch.ops.aten.copy_.default

            and len(node.users) == 0

        ):

            aten_pattern.graph.erase_node(node)                                      



    aten_pattern.graph.eliminate_dead_code()                                      

    aten_pattern.recompile()                          



    return aten_pattern                              





def remove_tensor_overload_for_qdq_ops(match_pattern: GraphModule) -> None:

    

    _MAP = {

        torch.ops.quantized_decomposed.quantize_per_tensor.default: torch.ops.quantized_decomposed.quantize_per_tensor,

        torch.ops.quantized_decomposed.dequantize_per_tensor.default: torch.ops.quantized_decomposed.dequantize_per_tensor,

        torch.ops.quantized_decomposed.quantize_per_tensor.tensor: torch.ops.quantized_decomposed.quantize_per_tensor,

        torch.ops.quantized_decomposed.dequantize_per_tensor.tensor: torch.ops.quantized_decomposed.dequantize_per_tensor,

        torch.ops.quantized_decomposed.quantize_per_tensor.tensor2: torch.ops.quantized_decomposed.quantize_per_tensor,

        torch.ops.quantized_decomposed.dequantize_per_tensor.tensor2: torch.ops.quantized_decomposed.dequantize_per_tensor,

        torch.ops.quantized_decomposed.quantize_per_channel.default: torch.ops.quantized_decomposed.quantize_per_channel,

        torch.ops.quantized_decomposed.dequantize_per_channel.default: torch.ops.quantized_decomposed.dequantize_per_channel,

        torch.ops.aten.clamp.Tensor: torch.ops.aten.clamp,

    }

    for n in match_pattern.graph.nodes:

        if n.op != "call_function":

            continue

        if n.target in _MAP:

            n.target = _MAP[n.target]





def _is_literal(arg):

    if isinstance(arg, (int, float)):

        return True

    if isinstance(arg, (tuple, list)):

        return all(map(_is_literal, arg))

    return False





def _replace_literals_with_new_placeholders(

    gm: torch.fx.GraphModule,

    merge_dup: bool = False,

    exclude_literals: Optional[list[Any]] = None,

):

    

    last_ph = None

    cnt = 0

    literal_to_ph: dict[Union[float, bool, int, torch.dtype], Node] = {}

    if exclude_literals is None:

        exclude_literals = []



    in_spec = gm._in_spec

    args_spec = in_spec.children_specs[0]

    for node in gm.graph.nodes:

        if node.op == "placeholder":

            last_ph = node

            cnt += 1

            continue

        with gm.graph.inserting_after(last_ph):

            new_args = []

            for arg in node.args:

                if _is_literal(arg) and arg not in exclude_literals:

                    if merge_dup and arg in literal_to_ph:

                        new_args.append(literal_to_ph[arg])

                    else:

                        ph_node = gm.graph.placeholder("arg" + str(cnt))

                        new_args.append(ph_node)

                        args_spec.children_specs.append(LeafSpec())

                        cnt += 1

                        if merge_dup:

                            literal_to_ph[arg] = ph_node

                else:

                    new_args.append(arg)

            new_args = tuple(new_args)



        node.args = new_args



                                                       

    args_spec.__post_init__()

    in_spec.__post_init__()

    return gm





def _replace_literals_with_existing_placeholders(

    gm: torch.fx.GraphModule,

    exclude_literals: Optional[list[Any]] = None,

    literal_to_ph_idx: Optional[dict[Union[float, int, bool, torch.dtype], int]] = None,

):

    

    if exclude_literals is None:

        exclude_literals = []



    if literal_to_ph_idx is None:

        literal_to_ph_idx = {}



    phs = [node for node in gm.graph.nodes if node.op == "placeholder"]



    for node in gm.graph.nodes:

        if node.op != "call_function":

            continue

        new_args = []

        for arg in node.args:

            if (

                _is_literal(arg)

                and arg not in exclude_literals

                and arg in literal_to_ph_idx

            ):

                ph_idx = literal_to_ph_idx[arg]

                ph_node = phs[ph_idx]

                new_args.append(ph_node)

            else:

                new_args.append(arg)

        new_args = tuple(new_args)

        node.args = new_args

    return gm





                                                                                    

                        

def _disallow_eval_train(model: GraphModule):

    

    error_message = """
        Calling train() or eval() is not supported for exported models.
        Please call `torch.ao.quantization.move_exported_model_to_train(model)` (or eval) instead.

        If you cannot replace the calls to `model.train()` and `model.eval()`, you may override
        the behavior for these methods by calling `torch.ao.quantization.allow_exported_model_train_eval(model)`,
        which does the above automatically for you. Note that this has limited effect on switching
        behavior between train and eval modes, and should be used only for special ops such as dropout
        and batchnorm.
        """



    def _train(self, mode: bool = True):

        raise NotImplementedError(error_message)



    def _eval(self, mode: bool = True):

        raise NotImplementedError(error_message)



    model.train = types.MethodType(_train, model)                               

    model.eval = types.MethodType(_eval, model)                               

    return model

