                                

                          

import enum

import operator

from typing import Callable, Optional, Union



import torch

import torch.ao.nn.intrinsic.quantized as nniq

import torch.ao.nn.quantized as nnq

import torch.nn as nn

from torch.ao.quantization import FakeQuantizeBase, ObserverBase

from torch.ao.quantization.observer import _is_activation_post_process

from torch.ao.quantization.utils import getattr_from_fqn

from torch.fx import GraphModule

from torch.fx.graph import Node



from .ns_types import NSNodeTargetType, NSResultsType





toq = torch.ops.quantized





                                                                        

                                                                         

class NodeInputOrOutputType(enum.Enum):

    FP32 = enum.auto()               

    INT8 = enum.auto()                               

    FP16 = enum.auto()                 

    UNKNOWN = enum.auto()                                          

                                                                         

                                                                         

                                                                       

                                     

    FP32_OR_INT8 = enum.auto()                                                     

                                                      





def get_node_first_input_and_output_type(

    node: Node,

    gm: GraphModule,

    logger_cls: Callable,

    node_type_to_io_type_map: dict[str, set[NSNodeTargetType]],

) -> tuple[NodeInputOrOutputType, NodeInputOrOutputType]:

                                    

    FUNS_IO_TYPE_FP32 = node_type_to_io_type_map["funs_io_type_fp32"]

    FUNS_IO_TYPE_FP16 = node_type_to_io_type_map["funs_io_type_fp16"]

    FUNS_IO_TYPE_INT8 = node_type_to_io_type_map["funs_io_type_int8"]

    FUNS_IO_TYPE_FP32_OR_INT8 = node_type_to_io_type_map["funs_io_type_fp32_or_int8"]

    MODS_IO_TYPE_FP32 = node_type_to_io_type_map["mods_io_type_fp32"]

    MODS_IO_TYPE_INT8 = node_type_to_io_type_map["mods_io_type_int8"]

    MODS_IO_TYPE_FP32_OR_INT8 = node_type_to_io_type_map["mods_io_type_fp32_or_int8"]

    METHS_IO_TYPE_FP32_OR_INT8 = node_type_to_io_type_map["meths_io_type_fp32_or_int8"]



    if node.op == "call_function":

        if node.target in FUNS_IO_TYPE_FP32:

            return (NodeInputOrOutputType.FP32, NodeInputOrOutputType.FP32)

        if node.target in FUNS_IO_TYPE_FP16:

            return (NodeInputOrOutputType.FP16, NodeInputOrOutputType.FP16)

        elif node.target in FUNS_IO_TYPE_INT8:

            return (NodeInputOrOutputType.INT8, NodeInputOrOutputType.INT8)

        elif node.target in FUNS_IO_TYPE_FP32_OR_INT8:

            first_arg = get_normalized_nth_input(node, gm, 0)

            assert isinstance(first_arg, Node)

            (

                _prev_node_input_type,

                prev_node_output_type,

            ) = get_node_first_input_and_output_type(

                first_arg, gm, logger_cls, node_type_to_io_type_map

            )

            return (prev_node_output_type, prev_node_output_type)

        else:

            return (NodeInputOrOutputType.UNKNOWN, NodeInputOrOutputType.UNKNOWN)



    elif node.op == "call_module":

        assert node.op == "call_module"

        assert isinstance(node.target, str)

        mod = getattr_from_fqn(gm, node.target)

        is_known_fp32_or_int8_input_module = any(

            isinstance(mod, target_type)                          

            for target_type in MODS_IO_TYPE_FP32_OR_INT8

        )

        if (

            isinstance(mod, (logger_cls, ObserverBase, FakeQuantizeBase))                          

            or is_known_fp32_or_int8_input_module

        ):

                                                                        

                                         

            first_arg = get_normalized_nth_input(node, gm, 0)

            assert isinstance(first_arg, Node)

            (

                _prev_node_input_type,

                prev_node_output_type,

            ) = get_node_first_input_and_output_type(

                first_arg, gm, logger_cls, node_type_to_io_type_map

            )

            return (prev_node_output_type, prev_node_output_type)

        is_known_fp32_input_module = any(

            isinstance(mod, target_type)                          

            for target_type in MODS_IO_TYPE_FP32

        )

        is_known_int8_input_module = any(

            isinstance(mod, target_type)                          

            for target_type in MODS_IO_TYPE_INT8

        )

        if is_known_fp32_input_module:

            return (NodeInputOrOutputType.FP32, NodeInputOrOutputType.FP32)

        elif is_known_int8_input_module:

            return (NodeInputOrOutputType.INT8, NodeInputOrOutputType.INT8)

        else:

            return (NodeInputOrOutputType.UNKNOWN, NodeInputOrOutputType.UNKNOWN)



    elif node.op == "call_method":

        if node.target == "dequantize":

                                                                                  

                                                                                 

                                                      

            prev_node = get_normalized_nth_input(node, gm, 0)

            assert isinstance(prev_node, Node)

            (

                _prev_node_input_type,

                prev_node_output_type,

            ) = get_node_first_input_and_output_type(

                prev_node, gm, logger_cls, node_type_to_io_type_map

            )

            return (prev_node_output_type, NodeInputOrOutputType.FP32)



        elif node.target == "to":

                                                                          

                                                                                 

                                                                                 

                                                       

            prev_node = get_normalized_nth_input(node, gm, 0)

            assert isinstance(prev_node, Node)

            (

                _prev_node_input_type,

                prev_node_output_type,

            ) = get_node_first_input_and_output_type(

                prev_node, gm, logger_cls, node_type_to_io_type_map

            )



            cur_node_dtype_target = get_normalized_nth_input(node, gm, 1)

            assert cur_node_dtype_target is torch.float16, (

                f"{cur_node_dtype_target} handling needs to be added"

            )



            return (prev_node_output_type, NodeInputOrOutputType.FP16)



        elif node.target in METHS_IO_TYPE_FP32_OR_INT8:

            first_arg = get_normalized_nth_input(node, gm, 0)

            assert isinstance(first_arg, Node)

            (

                _prev_node_input_type,

                prev_node_output_type,

            ) = get_node_first_input_and_output_type(

                first_arg, gm, logger_cls, node_type_to_io_type_map

            )

            return (prev_node_output_type, prev_node_output_type)



        return (NodeInputOrOutputType.UNKNOWN, NodeInputOrOutputType.UNKNOWN)

    else:

        return (NodeInputOrOutputType.UNKNOWN, NodeInputOrOutputType.UNKNOWN)





def get_node_input_qparams(

    node: Node,

    gm: GraphModule,

    node_type_to_io_type_map: dict[str, set[NSNodeTargetType]],

) -> Optional[tuple[Union[torch.Tensor, float], Union[torch.Tensor, int]]]:

    

    prev_node = get_normalized_nth_input(node, gm, 0)



    if not isinstance(prev_node, Node):

        return None



    MODS_IO_TYPE_FP32_OR_INT8 = node_type_to_io_type_map["mods_io_type_fp32_or_int8"]



    def _get_scale_zp_from_function_args(node, gm, scale_arg_idx, zp_arg_idx):

        scale_node = get_normalized_nth_input(node, gm, scale_arg_idx)

        zp_node = get_normalized_nth_input(node, gm, zp_arg_idx)

        assert isinstance(scale_node, Node) and isinstance(scale_node.target, str)

        assert isinstance(zp_node, Node) and isinstance(zp_node.target, str)

        scale_obj = getattr_from_fqn(gm, scale_node.target)

        zp_obj = getattr_from_fqn(gm, zp_node.target)

        return (scale_obj, zp_obj)



    if prev_node.op == "call_function":

                                           

        if prev_node.target == torch.quantize_per_tensor:

            return _get_scale_zp_from_function_args(prev_node, gm, 1, 2)

        elif prev_node.target in (toq.add, toq.add_relu, toq.mul, toq.mul_relu):

            return _get_scale_zp_from_function_args(prev_node, gm, 2, 3)



        return None

                                                  

                                                                                 



    elif prev_node.op == "call_module":

                                

        assert isinstance(prev_node.target, str)

        module_obj = getattr_from_fqn(gm, prev_node.target)

        if isinstance(

            module_obj,

            (

                nnq.Linear,

                nnq.Conv1d,

                nnq.Conv2d,

                nniq.ConvReLU2d,

                nnq.Conv3d,

                nnq.BatchNorm2d,

                nnq.BatchNorm3d,

                nnq.ConvTranspose1d,

                nnq.ConvTranspose2d,

                nnq.ELU,

                nnq.GroupNorm,

                nnq.InstanceNorm1d,

                nnq.InstanceNorm2d,

                nnq.InstanceNorm3d,

                nnq.LayerNorm,

                nnq.Hardswish,

                nnq.LeakyReLU,

                nnq.ReLU6,

                nniq.BNReLU2d,

                nniq.BNReLU3d,

                nniq.ConvReLU1d,

                nniq.ConvReLU2d,

                nniq.ConvReLU3d,

                nniq.LinearReLU,

            ),

        ):

            return (module_obj.scale, module_obj.zero_point)                              



        is_known_fp32_or_int8_input_module = any(

            isinstance(module_obj, target_type)                          

            for target_type in MODS_IO_TYPE_FP32_OR_INT8

        )

        if is_known_fp32_or_int8_input_module:

            return get_node_input_qparams(prev_node, gm, node_type_to_io_type_map)



    return None





def return_first_non_observer_node(

    node: Node,

    gm: GraphModule,

) -> Node:

    

    if node.op == "call_module":

        node_obj = getattr_from_fqn(gm, node.target)                          

        if _is_activation_post_process(node_obj):

            assert len(node.args) == 1

            assert isinstance(node.args[0], Node)

            node = node.args[0]

                                                              

            assert isinstance(node.target, str)

            node_obj = getattr_from_fqn(gm, node.target)

            if _is_activation_post_process(node_obj):

                assert len(node.args) == 1

                assert isinstance(node.args[0], Node)

                node = node.args[0]

    return node





def get_number_of_non_param_args(

    node: Node,

    gm: GraphModule,

) -> int:

    

    if node.op == "call_module":

        node_obj = getattr_from_fqn(gm, node.target)                          

        if isinstance(node_obj, nn.LSTM):

            return 2



                  

    return 1





def get_arg_indices_of_inputs_to_log(node: Node) -> list[int]:

    

    if len(node.args) == 0:

        return []

    if node.op == "call_function" and (

                                                                     

        node.target in (torch.add, torch.ops.quantized.add, operator.add)

        or node.target in (torch.mul, torch.ops.quantized.mul, operator.mul)

    ):

        result = [i for i in range(2) if type(node.args[i]) == Node]

        return result

    return [0]





def get_target_type_str(node: Node, gm: GraphModule) -> str:

    

    target_type = ""

    if node.op in ("call_function", "call_method"):

        target_type = torch.typename(node.target)

    elif node.op == "call_module":

        assert isinstance(node.target, str)

        target_mod = getattr_from_fqn(gm, node.target)

        target_type = torch.typename(target_mod)

    return target_type





def rekey_logger_info_on_node_name_of_model(

    results: NSResultsType,

    model_name: str,

) -> NSResultsType:

    

    new_results = {}

    for old_layer_name, result_type_to_results in results.items():

        new_layer_name = None

        for model_name_to_results in result_type_to_results.values():

            for cur_model_name, list_of_results in model_name_to_results.items():

                if cur_model_name == model_name:

                    assert len(list_of_results)

                    new_layer_name = list_of_results[0]["ref_node_name"]

                else:

                    continue

        if new_layer_name is not None:

            new_results[new_layer_name] = result_type_to_results

        else:

            new_results[old_layer_name] = result_type_to_results

    return new_results





def maybe_add_missing_fqns(results: NSResultsType) -> None:

    



                                                                           

    model_name_with_fqns = None

    for result_type_to_results in results.values():

        for model_name_to_results in result_type_to_results.values():

            for model_name, model_results in model_name_to_results.items():

                if len(model_results) > 0:

                    if model_results[0]["fqn"] is not None:

                        model_name_with_fqns = model_name

                        break

            break

        break



    if model_name_with_fqns:

        for result_type_to_results in results.values():

            for model_name_to_results in result_type_to_results.values():

                ref_model_results = model_name_to_results[model_name_with_fqns]

                for model_name, model_results in model_name_to_results.items():

                    if model_name == model_name_with_fqns:

                        continue

                    for i in range(len(model_results)):

                        fqn = ref_model_results[i]["fqn"]

                        model_results[i]["fqn"] = fqn





def maybe_dequantize_first_two_tensor_args_and_handle_tuples(f):

    def inner(*args, **kwargs):

        a0, a1, *a_other = args



        if (isinstance(a0, tuple) and isinstance(a1, tuple)) or (

            isinstance(a0, list) and isinstance(a1, list)

        ):

            results = []

            for el0, el1 in zip(a0, a1):

                new_args = (el0, el1, *a_other)

                results.append(inner(*new_args, **kwargs))

            return results



        elif isinstance(a0, torch.Tensor) and isinstance(a1, torch.Tensor):

            if a0.is_quantized:

                a0 = a0.dequantize()

            if a1.is_quantized:

                a1 = a1.dequantize()



                                                           

        if a0.dtype != torch.float or a1.dtype != torch.float:

            return None



        new_args = (a0, a1, *a_other)

        return f(*new_args, **kwargs)



    return inner





@maybe_dequantize_first_two_tensor_args_and_handle_tuples

def compute_sqnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

    

    Ps = torch.norm(x)

    Pn = torch.norm(x - y)

    return 20 * torch.log10(Ps / Pn)





@maybe_dequantize_first_two_tensor_args_and_handle_tuples

def compute_normalized_l2_error(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

    

    return torch.sqrt(((x - y) ** 2).sum() / (x**2).sum())





@maybe_dequantize_first_two_tensor_args_and_handle_tuples

def compute_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

    

                                                                            

                                                                          

                                             

    x = x.reshape(1, -1)

    y = y.reshape(1, -1)

    return torch.nn.functional.cosine_similarity(x, y)





def op_type_supports_shadowing(node: Node) -> bool:

    if node.op == "call_function":

        if node.target in (

            torch.add,

            torch.mul,

            operator.add,

            operator.mul,

            torch.cat,

            torch.stack,

        ):

                                                                                  

            return False

    return True





def get_normalized_nth_input(node: Node, gm: GraphModule, idx: int) -> Node:

    

    try:

        norm_args_and_kwargs = node.normalized_arguments(

            gm, normalize_to_only_use_kwargs=True

        )

        if norm_args_and_kwargs is not None:

            norm_args, norm_kwargs = norm_args_and_kwargs

            assert len(norm_args) + len(norm_kwargs) > idx

            if idx < len(norm_args):

                return norm_args[idx]

            else:

                                                        

                return list(norm_kwargs.values())[idx]

        else:

            assert len(node.args) + len(node.kwargs) > idx

            if idx < len(node.args):

                return node.args[idx]                              

            else:

                kwargs_idx = idx + len(node.args)

                return list(node.kwargs.values())[kwargs_idx]                              

    except RuntimeError:

                                                                    

                                                                    

                                                                     

        assert len(node.args) + len(node.kwargs) > idx

        if idx < len(node.args):

            return node.args[idx]                              

        else:

            kwargs_idx = idx + len(node.args)

            return list(node.kwargs.values())[kwargs_idx]                              

