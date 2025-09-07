                          

"""Functions to export models into the ONNX IR format.

These models can be loaded with the ONNX library and then
converted to models which run on other deep learning frameworks.
"""



from __future__ import annotations



import contextlib

import copy

import inspect

import re

import typing

import warnings

from typing import Any, Callable, cast

from typing_extensions import deprecated



import torch

import torch._C._onnx as _C_onnx

import torch.jit._trace

import torch.serialization

from torch import _C

from torch.onnx import _constants, errors, symbolic_helper              

from torch.onnx._globals import GLOBALS

from torch.onnx._internal import jit_utils, onnx_proto_utils, registration





if typing.TYPE_CHECKING:

    from collections.abc import Collection, Mapping, Sequence





__all__ = [

    "select_model_mode_for_export",

    "disable_apex_o2_state_dict_hook",

    "setup_onnx_logging",

    "exporter_context",

    "export",

    "model_signature",

    "warn_on_static_input_change",

    "unpack_quantized_tensor",

    "unconvertible_ops",

    "register_custom_op_symbolic",

    "unregister_custom_op_symbolic",

]





                                                                                     

                                                      

_params_dict = {}                               





@deprecated("Please set training mode before exporting the model", category=None)

@contextlib.contextmanager

def select_model_mode_for_export(model, mode: _C_onnx.TrainingMode):

    

    if not isinstance(mode, _C_onnx.TrainingMode):

        raise TypeError(

            f"'mode' should be a torch.onnx.TrainingMode enum, but got '{type(mode)}'."

        )

    originally_training: bool = False



    if hasattr(model, "training"):

        originally_training = model.training



                                                                                     

                                                          

        if mode == _C_onnx.TrainingMode.TRAINING or (

            mode == _C_onnx.TrainingMode.PRESERVE and originally_training

        ):

            GLOBALS.export_training = True

            if GLOBALS.export_onnx_opset_version < 12:

                warnings.warn(

                    "You are exporting the model in training mode with onnx opset "

                    f"version {GLOBALS.export_onnx_opset_version}. "

                    "Opset versions lower than opset 12 will not be able to export "

                    "nodes such as Dropout and BatchNorm correctly."

                )

        else:

            GLOBALS.export_training = False



        GLOBALS.training_mode = mode

        if mode == _C_onnx.TrainingMode.TRAINING:

            model.train(True)

        elif mode == _C_onnx.TrainingMode.EVAL:

            model.train(False)

                                                                



    try:

        yield

    finally:

        if hasattr(model, "training") and not mode == _C_onnx.TrainingMode.PRESERVE:

            model.train(originally_training)





@deprecated(

    "Please remove usage of this function. Copy its logic if it is required in user code",

    category=None,

)

@contextlib.contextmanager

def disable_apex_o2_state_dict_hook(model: torch.nn.Module | torch.jit.ScriptFunction):

    

                                                             

                                                    

                                                              

                                       

    if not isinstance(model, torch.jit.ScriptFunction):

        model_hooks = {}                               

        for module in model.modules():

            for key, hook in module._state_dict_hooks.items():

                if type(hook).__name__ == "O2StateDictHook":

                    if module not in model_hooks:

                        model_hooks[module] = {}

                    model_hooks[module][key] = hook

            if module in model_hooks:

                for key in model_hooks[module]:

                    module._state_dict_hooks.pop(key)

        try:

            yield

        finally:

                                

            for module, m_map in model_hooks.items():

                for key, hook in m_map.items():

                    module._state_dict_hooks[key] = hook

    else:

        try:

            yield

        finally:

            pass





@deprecated("The feature will be removed. Please remove usage of this function")

@contextlib.contextmanager

def setup_onnx_logging(verbose: bool):

    

    is_originally_enabled = _C._jit_is_onnx_log_enabled

    if is_originally_enabled or verbose:                                 

        _C._jit_set_onnx_log_enabled(True)

    try:

        yield

    finally:

        if not is_originally_enabled:                                 

            _C._jit_set_onnx_log_enabled(False)





@deprecated(

    "The feature will be removed. Please remove usage of this function "

    "and implement equivalent logic if needed",

    category=None,

)

@contextlib.contextmanager

def exporter_context(model, mode: _C_onnx.TrainingMode, verbose: bool):

    

    with (

        select_model_mode_for_export(model, mode) as mode_ctx,

        disable_apex_o2_state_dict_hook(model) as apex_ctx,

        setup_onnx_logging(verbose) as log_ctx,

    ):

        yield (mode_ctx, apex_ctx, log_ctx)





def _get_torch_export_args(

    args: tuple[Any, ...],

    kwargs: dict[str, Any] | None,

) -> tuple[tuple[Any, ...], dict[str, Any] | None]:

    

    if not kwargs and args and isinstance(args[-1], dict):

        kwargs = args[-1]

        args = args[:-1]

    return args, kwargs





def export(

    model: torch.nn.Module | torch.jit.ScriptModule | torch.jit.ScriptFunction,

    args: tuple[Any, ...] | torch.Tensor,

    f: str,

    *,

    kwargs: dict[str, Any] | None = None,

    export_params: bool = True,

    verbose: bool = False,

    training: _C_onnx.TrainingMode = _C_onnx.TrainingMode.EVAL,

    input_names: Sequence[str] | None = None,

    output_names: Sequence[str] | None = None,

    operator_export_type: _C_onnx.OperatorExportTypes = _C_onnx.OperatorExportTypes.ONNX,

    opset_version: int | None = None,

    do_constant_folding: bool = True,

    dynamic_axes: Mapping[str, Mapping[int, str]]

    | Mapping[str, Sequence[int]]

    | None = None,

    keep_initializers_as_inputs: bool | None = None,

    custom_opsets: Mapping[str, int] | None = None,

    export_modules_as_functions: bool | Collection[type[torch.nn.Module]] = False,

    autograd_inlining: bool = True,

) -> None:

    

    if operator_export_type != _C_onnx.OperatorExportTypes.ONNX:

        warnings.warn(

            "Setting `operator_export_type` to something other than default is deprecated. "

            "The option will be removed in a future release.",

            category=DeprecationWarning,

        )

    if training == _C_onnx.TrainingMode.TRAINING:

        warnings.warn(

            "Setting `training` to something other than default is deprecated. "

            "The option will be removed in a future release. Please set the training mode "

            "before exporting the model.",

            category=DeprecationWarning,

        )



    args = (args,) if isinstance(args, torch.Tensor) else args

    if kwargs is not None:

        args = args + (kwargs,)



    _export(

        model,

        args,

        f,

        export_params,

        verbose,

        training,

        input_names,

        output_names,

        operator_export_type=operator_export_type,

        opset_version=opset_version,

        do_constant_folding=do_constant_folding,

        dynamic_axes=dynamic_axes,

        keep_initializers_as_inputs=keep_initializers_as_inputs,

        custom_opsets=custom_opsets,

        export_modules_as_functions=export_modules_as_functions,

        autograd_inlining=autograd_inlining,

    )



    return None





def _is_constant_tensor_list(node):

    if node.kind() != "prim::Constant":

        return False

    output_type = node.output().type()

    if output_type.isSubtypeOf(_C.ListType.ofTensors()):

        return True

    if output_type.isSubtypeOf(_C.ListType(_C.OptionalType.ofTensor())):

        return True





                                                                  

                                                                                 





def _split_tensor_list_constants(g, block):

    for node in block.nodes():

        for subblock in node.blocks():

            _split_tensor_list_constants(g, subblock)

        if _is_constant_tensor_list(node):

            inputs = []

            for val in node.output().toIValue():

                input = g.insertConstant(val)

                input.node().moveBefore(node)

                input.node().copyMetadata(node)

                inputs.append(input)



            lc = (

                g.create("prim::ListConstruct", inputs)

                .insertBefore(node)

                .output()

                .setType(_C.ListType.ofTensors())

            )

            lc.node().copyMetadata(node)

            node.output().replaceAllUsesWith(lc)





def _optimize_graph(

    graph: _C.Graph,

    operator_export_type: _C_onnx.OperatorExportTypes,

    _disable_torch_constant_prop: bool = False,

    fixed_batch_size: bool = False,

    params_dict=None,

    dynamic_axes=None,

    input_names=None,

    module=None,

):

    if params_dict is None:

        params_dict = {}



                       

    _C._jit_pass_inline(graph)



                            

    _C._jit_pass_inline_fork_wait(graph)

    _C._jit_pass_lint(graph)

    if GLOBALS.autograd_inlining:

        _C._jit_pass_onnx_autograd_function_process(graph)

    _C._jit_pass_lower_all_tuples(graph)



                                            

                                                          

                                                                     

                                                    

    if _disable_torch_constant_prop is False:

        _C._jit_pass_constant_propagation(graph)



    _split_tensor_list_constants(graph, graph)

                                                                       

                                                  

    _C._jit_pass_dce(graph)

    _C._jit_pass_lint(graph)



                                                                       

                                                                                                                        

                                                                                  

    if _C._jit_pass_cse(graph):

        _C._jit_pass_onnx_lint(graph)



    _C._jit_pass_canonicalize_graph_fuser_ops(graph)

    _C._jit_pass_lint(graph)

    _C._jit_pass_peephole(graph, True)

    _C._jit_pass_fuse_addmm(graph)

    _C._jit_pass_lint(graph)



    _C._jit_pass_peephole(graph, True)

    _C._jit_pass_lower_all_tuples(graph)

                                                                                    

                                                                                   

                                                                                                    

                                                              

                                                                                                  

                               

    _C._jit_pass_onnx_remove_inplace_ops_for_onnx(graph, module)

    _C._jit_pass_onnx_preprocess(graph)



                                                         

    _C._jit_pass_lint(graph)



                                                                               

    _C._jit_pass_prepare_division_for_onnx(graph)



    _C._jit_pass_onnx_remove_print(graph)

    _C._jit_pass_onnx_preprocess_caffe2(graph)



    symbolic_helper._quantized_ops.clear()

                                                                             

    _C._jit_pass_onnx_unpack_quantized_weights(graph, params_dict)

                                                                              

    _C._jit_pass_erase_number_types(graph)

    if GLOBALS.onnx_shape_inference:

        input_names = [] if input_names is None else input_names

        dynamic_axes = {} if dynamic_axes is None else dynamic_axes

        _C._jit_pass_onnx_set_dynamic_input_shape(graph, dynamic_axes, input_names)

    _C._jit_pass_onnx_lint(graph)



    graph = _C._jit_pass_onnx(graph, operator_export_type)

    _C._jit_pass_onnx_lint(graph)

    _C._jit_pass_lint(graph)



    _C._jit_pass_onnx_scalar_type_analysis(

        graph, True, GLOBALS.export_onnx_opset_version

    )

    _C._jit_pass_lint(graph)



    _C._jit_pass_onnx_peephole(

        graph, GLOBALS.export_onnx_opset_version, fixed_batch_size

    )

    _C._jit_pass_lint(graph)



                                                                             

                                                                              

                                                                               

                                                                            

                                                                                 

    _C._jit_pass_dce_allow_deleting_nodes_with_side_effects(graph)

    _C._jit_pass_lint(graph)

    graph = _C._jit_pass_canonicalize(graph)

    _C._jit_pass_lint(graph)

    if GLOBALS.onnx_shape_inference:

        try:

            _C._jit_pass_onnx_graph_shape_type_inference(

                graph, params_dict, GLOBALS.export_onnx_opset_version

            )

        except RuntimeError:

                                                                                 

                                                              

            pass



    return graph





def warn_on_static_input_change(input_states):

    

    for input, traced_input in zip(input_states[0], input_states[1]):

        if isinstance(input, dict):

            if list(input.keys()) != list(traced_input.keys()):

                warning = (

                    "We detected that you are modifying a dictionary that is an input to your "

                    "model. "

                    "Note that dictionaries are allowed as inputs in ONNX but they should be "

                    "handled with care. "

                    "Usages of dictionaries is not recommended, and should not be used except "

                    "for configuration use. "

                    "Also note that the order and values of the keys must remain the same. "

                )

                warnings.warn(warning)

        elif isinstance(input, str):

            if input != traced_input:

                warning = (

                    "The model seems to have string inputs/outputs. "

                    "Note that strings will not appear as inputs/outputs of the ONNX graph. "

                )

                warnings.warn(warning)





def _resolve_args_by_export_type(arg_name, arg_value, operator_export_type):

    

    return arg_value





def _decide_keep_init_as_input(

    keep_initializers_as_inputs: bool | None,

    operator_export_type: _C_onnx.OperatorExportTypes,

    opset_version: int,

):

    



    if opset_version < 9:

        if keep_initializers_as_inputs is False:

            warnings.warn(

                "Setting 'keep_initializers_as_inputs=False' for opset version"

                "8 or lower would lead to an invalid ONNX graph. Therefore, "

                "'keep_initializers_as_inputs=False' is ignored during export."

                "Exported model will have initializers as graph inputs (compliant "

                " to ONNX IR v3)."

            )

        return True                                                                  

    val_keep_init_as_ip = (

        True if keep_initializers_as_inputs is None else keep_initializers_as_inputs

    )

    if (

        keep_initializers_as_inputs is None

        and operator_export_type is _C_onnx.OperatorExportTypes.ONNX

    ):

        val_keep_init_as_ip = False

    return val_keep_init_as_ip





def _decide_add_node_names(add_node_names, operator_export_type):

    return _resolve_args_by_export_type(

        "add_node_names", add_node_names, operator_export_type

    )





def _decide_constant_folding(do_constant_folding, operator_export_type, training):

    do_constant_folding = _resolve_args_by_export_type(

        "do_constant_folding", do_constant_folding, operator_export_type

    )

    if do_constant_folding and (

        training is not None and training is not _C_onnx.TrainingMode.EVAL

    ):

        warnings.warn(

            "It is recommended that constant folding be turned off ('do_constant_folding=False') "

            "when exporting the model in training-amenable mode, i.e. with 'training=TrainingMode.TRAIN' "

            "or 'training=TrainingMode.PRESERVE' (when model is in training mode). Otherwise, some "

            "learnable model parameters may not translate correctly in the exported ONNX model "

            "because constant folding mutates model parameters. Please consider "

            "turning off constant folding or setting the training=TrainingMode.EVAL."

        )

    return do_constant_folding





def _signature(model) -> inspect.Signature:

    should_be_callable = getattr(model, "forward", model)

    if callable(should_be_callable):

        return inspect.signature(should_be_callable)

    raise ValueError("model has no forward method and is not callable")





def _decide_input_format(model, args):

    try:

        sig = _signature(model)

    except ValueError as e:

        warnings.warn(f"{e}, skipping _decide_input_format")

        return args

    try:

        ordered_list_keys = list(sig.parameters.keys())

        if ordered_list_keys[0] == "self":

            ordered_list_keys = ordered_list_keys[1:]

        args_dict: dict = {}

        if isinstance(args, list):

            args_list = args

        elif isinstance(args, tuple):

            args_list = list(args)

        else:

            args_list = [args]

        if isinstance(args_list[-1], dict):

            args_dict = args_list[-1]

            args_list = args_list[:-1]

        n_nonkeyword = len(args_list)

        for optional_arg in ordered_list_keys[n_nonkeyword:]:

            if optional_arg in args_dict:

                args_list.append(args_dict[optional_arg])

                                                   

            else:

                param = sig.parameters[optional_arg]

                if param.default != param.empty:

                    args_list.append(param.default)

        args = args_list if isinstance(args, list) else tuple(args_list)

                                        

    except IndexError:

        warnings.warn("No input args, skipping _decide_input_format")

    except Exception as e:

        warnings.warn(f"Skipping _decide_input_format\n {e.args[0]}")

    return args





def _trace(func, args, operator_export_type, return_outs=False):

                                                             

    if isinstance(args, torch.Tensor):

        args = (args,)



    trace_graph, torch_out, inputs_states = torch.jit._get_trace_graph(

        func,

        args,

        strict=False,

        _force_outplace=False,

        _return_inputs_states=True,

    )

    warn_on_static_input_change(inputs_states)



    trace_graph = _optimize_graph(trace_graph, operator_export_type, params_dict={})

    if return_outs:

        return trace_graph, torch_out

    return trace_graph





def _trace_and_get_graph_from_model(model, args):

                                                                      

                                                     

    orig_state_dict_keys = torch.jit._unique_state_dict(model).keys()



                                                                         

                               

                                                                                                          

    prev_autocast_cache_enabled = torch.is_autocast_cache_enabled()

    torch.set_autocast_cache_enabled(False)

    trace_graph, torch_out, inputs_states = torch.jit._get_trace_graph(

        model,

        args,

        strict=False,

        _force_outplace=False,

        _return_inputs_states=True,

    )

    torch.set_autocast_cache_enabled(prev_autocast_cache_enabled)



    warn_on_static_input_change(inputs_states)



    if orig_state_dict_keys != torch.jit._unique_state_dict(model).keys():

        raise RuntimeError(

            "state_dict changed after running the tracer; "

            "something weird is happening in your model!"

        )



    return trace_graph, torch_out





def _get_param_count_list(method_graph, args_params):

    param_count_list = []

    for input_, arg_params_ in zip(method_graph.inputs(), args_params):

        if "PackedParams" in str(input_.type()):

            in_vars, _ = torch.jit._flatten(arg_params_)

            param_count_list.append(len(in_vars))

        else:

            param_count_list.append(arg_params_ is not None)



    return param_count_list





def _check_flatten_did_not_remove(original, jit_flattened):

    



    def flatten(x):

        if isinstance(x, (list, tuple)):

            for inner in x:

                yield from flatten(inner)

        elif isinstance(x, dict):

            for inner in x.values():

                yield from flatten(inner)

        else:

            yield x



    flattened_with_none = list(flatten(original))

    num_none = len(flattened_with_none) - len(jit_flattened)

    assert num_none >= 0

    if num_none:

        raise ValueError(

            f"args contained {num_none} None's after flattening. "

            "When exporting a ScriptModule or ScriptFunction, no args may "

            "be None because that breaks type propagation."

        )





def _create_jit_graph(

    model: torch.nn.Module | torch.jit.ScriptFunction, args: Sequence[Any]

) -> tuple[_C.Graph, list[_C.IValue], Any | None, _C.ScriptModule | None]:

    if isinstance(model, (torch.jit.ScriptFunction, torch.jit.ScriptModule)):

        flattened_args = tuple(torch.jit._flatten(tuple(args))[0])

        _check_flatten_did_not_remove(args, flattened_args)

        torch_out = None



        if isinstance(model, torch.jit.ScriptModule):

            try:

                graph = model.forward.graph                              

            except AttributeError as e:

                raise RuntimeError("'forward' method must be a script method") from e

            _C._jit_pass_onnx_function_substitution(graph)

            freezed_module = _C._freeze_module(

                cast(_C.ScriptModule, model._c), preserveParameters=True

            )

            module, params = _C._jit_onnx_list_model_parameters(freezed_module)

            method_graph = module._get_method("forward").graph

            args_params = tuple(args) + tuple(params)

            param_count_list = _get_param_count_list(method_graph, args_params)

            in_vars, _ = torch.jit._flatten(args_params)

            graph = _C._propagate_and_assign_input_shapes(

                method_graph, tuple(in_vars), param_count_list, False, False

            )

            return graph, params, torch_out, module



                                  

        params = []

        graph = model.graph

        _C._jit_pass_onnx_function_substitution(graph)

        param_count_list = _get_param_count_list(graph, args)

        graph = _C._propagate_and_assign_input_shapes(

            graph, flattened_args, param_count_list, False, False

        )

        return graph, params, torch_out, None



    graph, torch_out = _trace_and_get_graph_from_model(model, args)

    _C._jit_pass_onnx_lint(graph)

    state_dict = torch.jit._unique_state_dict(model)

    params = list(state_dict.values())

    graph_inputs = list(graph.inputs())

    user_input_num = len(graph_inputs) - len(state_dict)

    param_names = list(state_dict.keys())

    for i, inp in enumerate(graph_inputs):

        if i >= user_input_num:

            inp.setDebugName(param_names[i - user_input_num])

    _C._jit_pass_onnx_function_substitution(graph)

    return graph, params, torch_out, None





def _get_named_param_dict(graph, params):

    input_and_param_names = [val.debugName() for val in graph.inputs()]

    param_names = input_and_param_names[len(input_and_param_names) - len(params) :]

    _params_dict = dict(zip(param_names, params))

    return _params_dict





def _get_example_outputs(model, args):

    input_args = copy.deepcopy(args)

    input_kwargs = {}

    if input_args and isinstance(input_args[-1], dict):

        input_kwargs = input_args[-1]

        input_args = input_args[:-1]



    example_outputs = model(*input_args, **input_kwargs)

    if isinstance(example_outputs, list):

        example_outputs = [example_outputs]

    elif not isinstance(example_outputs, tuple):

        example_outputs = (example_outputs,)



    return example_outputs





_qtype_vtype_map = {

    torch.quint8: torch.uint8,

    torch.qint8: torch.int8,

    torch.qint32: torch.int32,

    torch.quint4x2: torch.int8,

}





def unpack_quantized_tensor(value, cast_onnx_accepted=True):

    if isinstance(value, torch.Tensor) and value.dtype in _qtype_vtype_map:

        q_value_dequantize = value.dequantize()

        q_scale = (

            torch.tensor(value.q_scale(), dtype=torch.double)

            if cast_onnx_accepted

            else torch.tensor(value.q_scale(), dtype=torch.float32)

        )

        q_zero_point = (

            torch.tensor(value.q_zero_point(), dtype=torch.int64)

            if cast_onnx_accepted

            else torch.tensor(value.q_zero_point(), dtype=_qtype_vtype_map[value.dtype])

        )

        q_value = q_value_dequantize / q_scale + q_zero_point

        q_value = q_value.to(dtype=_qtype_vtype_map[value.dtype])

        return q_value, q_scale, q_zero_point

    else:

        return (value,)





def _pre_trace_quant_model(model, args):

    

    if any(

        hasattr(m, "_packed_params") for m in getattr(model, "modules", list)()

    ) or any(getattr(arg, "is_quantized", False) for arg in args):

        return torch.jit.trace(model, args)

    return model





def _model_to_graph(

    model,

    args,

    verbose=False,

    input_names=None,

    output_names=None,

    operator_export_type=_C_onnx.OperatorExportTypes.ONNX,

    do_constant_folding=True,

    _disable_torch_constant_prop=False,

    fixed_batch_size=False,

    training=_C_onnx.TrainingMode.EVAL,

    dynamic_axes=None,

) -> tuple[

    _C.Graph,

    dict[str, torch.Tensor],

    torch.Tensor

    | tuple[torch.Tensor, ...]

    | list[torch.Tensor]

    | dict[str, torch.Tensor]

    | Any

    | None,

]:

    

                                                                            



                                                             

    if isinstance(args, (torch.Tensor, int, float, bool)):

        args = (args,)



    model = _pre_trace_quant_model(model, args)

    graph, params, torch_out, module = _create_jit_graph(model, args)

    params_dict = _get_named_param_dict(graph, params)



    try:

        graph = _optimize_graph(

            graph,

            operator_export_type,

            _disable_torch_constant_prop=_disable_torch_constant_prop,

            fixed_batch_size=fixed_batch_size,

            params_dict=params_dict,

            dynamic_axes=dynamic_axes,

            input_names=input_names,

            module=module,

        )

    except Exception:

        _C._jit_onnx_log("Torch IR graph at exception: ", graph)

        raise



    is_script = isinstance(model, (torch.jit.ScriptFunction, torch.jit.ScriptModule))

    if is_script:

        example_outputs = _get_example_outputs(model, args)

        example_outputs_final = ()

        for example_output in example_outputs:

            example_outputs_final += unpack_quantized_tensor(example_output)

        out_vars, desc = torch.jit._flatten(example_outputs_final)

        _C._jit_pass_onnx_assign_output_shape(

            graph,

            out_vars,

            desc,

            GLOBALS.onnx_shape_inference,

            is_script,

            GLOBALS.export_onnx_opset_version,

        )



                                                                               

                                                                          

    else:

        if not isinstance(torch_out, (list, tuple)):

            output_wrapped = [torch_out]

        else:

            output_wrapped = torch_out                            



        output_tensors, out_desc = torch.jit._flatten(tuple(output_wrapped))

                                                                            

                                                                              

                                  

        if not any(getattr(out, "is_quantized", False) for out in output_tensors):

            _C._jit_pass_onnx_assign_output_shape(

                graph,

                output_tensors,

                out_desc,

                GLOBALS.onnx_shape_inference,

                is_script,

                GLOBALS.export_onnx_opset_version,

            )



    _set_input_and_output_names(graph, input_names, output_names)

    params_dict = _get_named_param_dict(graph, params)



    if (

        do_constant_folding

        and GLOBALS.export_onnx_opset_version

        >= _constants.ONNX_CONSTANT_FOLDING_MIN_OPSET

    ):

        if training is None or training == _C_onnx.TrainingMode.EVAL:

            params_dict = _C._jit_pass_onnx_eval_peephole(graph, params_dict)



        params_dict = _C._jit_pass_onnx_constant_fold(

            graph, params_dict, GLOBALS.export_onnx_opset_version

        )

        _C._jit_pass_dce_allow_deleting_nodes_with_side_effects(graph)



    if GLOBALS.onnx_shape_inference:

        try:

            _C._jit_pass_onnx_graph_shape_type_inference(

                graph, params_dict, GLOBALS.export_onnx_opset_version

            )

        except RuntimeError:

                                                                                 

                                                              

            pass



    params_dict = _C._jit_pass_onnx_eliminate_unused_items(graph, params_dict)



                                                                                       

                                                                                           

    if GLOBALS.export_onnx_opset_version < 9:

        _C._jit_pass_onnx_cast_all_constant_to_floating(graph)



    params_dict = _C._jit_pass_filter_non_tensor_arguments(params_dict)

    _C._jit_decay_packed_param_input_types(graph)



                                                                                

                                                     

    _apply_friendly_debug_names(graph, params_dict)



    return graph, params_dict, torch_out





@deprecated(

    "Unconvertible ops are not definitive. Please remove usage of this function"

)

def unconvertible_ops(

    model,

    args,

    training: _C_onnx.TrainingMode = _C_onnx.TrainingMode.EVAL,

    opset_version: int | None = None,

) -> tuple[_C.Graph, list[str]]:

    



    opset_version = opset_version or _constants.ONNX_DEFAULT_OPSET

    GLOBALS.export_onnx_opset_version = opset_version



    try:

        with exporter_context(model, training, verbose=False):

                                                                              

                                                                

                                                                                

                                                                             

                                                                                      

                                                                                 

                                      

            args = _decide_input_format(model, args)

            model = _pre_trace_quant_model(model, args)

            graph, _, _, module = _create_jit_graph(model, args)

            _C._jit_pass_inline(graph)

            _C._jit_pass_onnx_remove_inplace_ops_for_onnx(graph, module)

            _C._jit_pass_erase_number_types(graph)

            _C._jit_pass_dce_allow_deleting_nodes_with_side_effects(graph)

    except Exception as e:

        raise errors.OnnxExporterError(

            "Failed to discover unconvertible ops because of errors during the JIT graph "

            "generation process."

        ) from e



    unsupported_ops = []

    for node in graph.nodes():

        domain_op = node.kind()

        if domain_op.startswith(("onnx::", "prim::")):

                                                                                     

                                                                                

                                                                                    

                                                                     

            continue

        if not registration.registry.is_registered_op(

            domain_op.rstrip("_"), opset_version

        ):

                                                                                    

                                                                                    

                                          

                                                                                   

            unsupported_ops.append(domain_op)

    return graph, unsupported_ops





def _setup_trace_module_map(

    model: torch.nn.Module | torch.jit.ScriptModule,

    export_modules_as_functions: bool | Collection[type[torch.nn.Module]],

) -> set[str]:

    def __register_attribute_hook():

        attr_name = "_onnx_attrs"



        def _track_module_attributes_forward_pre_hook(module, input):

            setattr(module, attr_name, _get_module_attributes(module))



        def _track_module_attributes_forward_hook(module, input, output):

            tracing_state = _C._get_tracing_state()

            if not tracing_state:

                return



            graph = tracing_state.graph()

            onnx_attrs = {}

            if hasattr(module, attr_name):

                onnx_attrs = getattr(module, attr_name)

                delattr(module, attr_name)



            _C._jit_pass_onnx_track_scope_attributes(graph, onnx_attrs)



        for m in model.modules():

            m.register_forward_hook(_track_module_attributes_forward_hook)

            m.register_forward_pre_hook(_track_module_attributes_forward_pre_hook)



    def _unqualified_variable_name(qualified_name: str) -> str:

        

        name_atoms = qualified_name.split(".")

        for i, atom in reversed(list(enumerate(name_atoms))):

            if not atom.isnumeric():

                return ".".join(name_atoms[i:])

        return qualified_name



    trace_module_map = {

        _m: torch._C._jit_onnx_create_full_scope_name(

            torch.typename(type(_m)), _unqualified_variable_name(_n)

        )

        for _n, _m in model.named_modules()

    }

    torch.jit._trace._trace_module_map = trace_module_map

    if isinstance(export_modules_as_functions, bool) and export_modules_as_functions:

        module_typenames = {torch.typename(type(module)) for module in trace_module_map}

    elif isinstance(export_modules_as_functions, set) and export_modules_as_functions:



        def _find_typename(v):

            if isinstance(v, type):

                return torch.typename(v)

            else:

                raise RuntimeError(

                    "Only type of the `nn.Module` should be "

                    "passed in the set for argument `export_modules_as_functions`. "

                    f"Got `{type(v).__name__}`."

                )



        module_typenames = {_find_typename(v) for v in export_modules_as_functions}

    else:

        module_typenames = set()



    if module_typenames:

        __register_attribute_hook()



    return module_typenames





def _reset_trace_module_map():

    torch.jit._trace._trace_module_map = None

    _C._jit_pass_onnx_clear_scope_records()





def _get_module_attributes(module):

    annotations = typing.get_type_hints(type(module))

    base_m_annotations = typing.get_type_hints(torch.nn.Module)

    [annotations.pop(k, None) for k in base_m_annotations]

                                                                   

                                                                 

                  

     

                                                                       

                                                                         

                                                                             

                         

     

                                                                                                                                 

    attrs = {}

    for k in annotations:

        try:

            attrs[k] = getattr(module, k)

        except AttributeError:

            _C._jit_onnx_log(f"Skipping module attribute '{k}'")

            continue

    return attrs





def _export(

    model,

    args,

    f,

    export_params=True,

    verbose=False,

    training=_C_onnx.TrainingMode.EVAL,

    input_names=None,

    output_names=None,

    operator_export_type=_C_onnx.OperatorExportTypes.ONNX,

    export_type=None,

    opset_version=None,

    do_constant_folding=True,

    dynamic_axes=None,

    keep_initializers_as_inputs=None,

    fixed_batch_size=False,

    custom_opsets=None,

    add_node_names=True,

    onnx_shape_inference=True,

    export_modules_as_functions: Any = False,

    autograd_inlining=True,

):

    assert GLOBALS.in_onnx_export is False



    if isinstance(model, torch.nn.DataParallel):

        raise ValueError(

            "torch.nn.DataParallel is not supported by ONNX "

            "exporter, please use 'attribute' module to "

            "unwrap model from torch.nn.DataParallel. Try "

            "torch.onnx.export(model.module, ...)"

        )



    GLOBALS.onnx_shape_inference = onnx_shape_inference



    if opset_version is None:

        opset_version = _constants.ONNX_DEFAULT_OPSET



    if opset_version > _constants.ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET:

        warnings.warn(

            f"Exporting to ONNX opset version {opset_version} is not supported. "

            f"by 'torch.onnx.export()'. "

            f"The highest opset version supported is {_constants.ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET}. "

            f"To use a newer opset version, consider 'torch.onnx.export(..., dynamo=True)'. ",

            category=errors.OnnxExporterWarning,

        )



    if export_modules_as_functions and opset_version < 15:

        raise ValueError(

            "`export_modules_as_functions` is not supported for `opset_version` < 15."

            "This is because `opset_version` < 15 implies IR version < 8, which means "

            "no local function support. "

        )

    if not operator_export_type:

        operator_export_type = _C_onnx.OperatorExportTypes.ONNX



                                             

                                                                            

                                                                     

                                                        

                                                                       

                                                            

    GLOBALS.export_onnx_opset_version = opset_version

    GLOBALS.operator_export_type = operator_export_type



    try:

        GLOBALS.in_onnx_export = True

        _autograd_inlining_previous = GLOBALS.autograd_inlining

        GLOBALS.autograd_inlining = autograd_inlining



        module_typenames_to_export_as_functions: set[str] = set()

        if isinstance(model, (torch.nn.Module, torch.jit.ScriptModule)):

            module_typenames_to_export_as_functions = _setup_trace_module_map(

                model, export_modules_as_functions

            )



        with exporter_context(model, training, verbose):

            val_keep_init_as_ip = _decide_keep_init_as_input(

                keep_initializers_as_inputs,

                operator_export_type,

                opset_version,

            )

            val_add_node_names = _decide_add_node_names(

                add_node_names, operator_export_type

            )

            val_do_constant_folding = _decide_constant_folding(

                do_constant_folding, operator_export_type, training

            )

                                                                                                             

                                                                                

            if isinstance(f, str):

                model_file_location = f

            else:

                model_file_location = ""

            args = _decide_input_format(model, args)

            if dynamic_axes is None:

                dynamic_axes = {}

            _validate_dynamic_axes(dynamic_axes, model, input_names, output_names)



            graph, params_dict, torch_out = _model_to_graph(

                model,

                args,

                verbose,

                input_names,

                output_names,

                operator_export_type,

                val_do_constant_folding,

                fixed_batch_size=fixed_batch_size,

                training=training,

                dynamic_axes=dynamic_axes,

            )



            if custom_opsets is None:

                custom_opsets = {}



            _C._jit_pass_dce_allow_deleting_nodes_with_side_effects(graph)

            node_attr_to_name = {}                               

            if module_typenames_to_export_as_functions:

                                                                                                   

                node_attr_to_name = _C._jit_pass_onnx_function_extraction(

                    graph,

                    module_typenames_to_export_as_functions,

                    list(params_dict.keys()),

                )



            if keep_initializers_as_inputs is not True:

                params_dict = _C._jit_pass_onnx_deduplicate_initializers(                            

                    graph,

                    params_dict,                          

                    getattr(model, "training", False),                          

                )

            _C._jit_pass_onnx_assign_scoped_names_for_node_and_value(graph)

            defer_weight_export = False

            if export_params:

                (

                    proto,

                    export_map,

                    _val_use_external_data_format,

                    _node_names,

                ) = graph._export_onnx(                              

                    params_dict,

                    opset_version,

                    dynamic_axes,

                    defer_weight_export,

                    operator_export_type,

                    not verbose,

                    val_keep_init_as_ip,

                    custom_opsets,

                    val_add_node_names,

                    model_file_location,

                    node_attr_to_name,

                )

            else:

                (

                    proto,

                    export_map,

                    _,

                    _,

                ) = graph._export_onnx(                              

                    {},

                    opset_version,

                    dynamic_axes,

                    defer_weight_export,

                    operator_export_type,

                    not verbose,

                    val_keep_init_as_ip,

                    custom_opsets,

                    val_add_node_names,

                    model_file_location,

                    node_attr_to_name,

                )

                                                     

            proto = onnx_proto_utils._add_onnxscript_fn(

                proto,

                custom_opsets,

            )

            if verbose:

                _C._jit_onnx_log("Exported graph: ", graph)

            onnx_proto_utils._export_file(proto, f, export_map)

    finally:

        assert GLOBALS.in_onnx_export

        GLOBALS.in_onnx_export = False

        GLOBALS.autograd_inlining = _autograd_inlining_previous

        _reset_trace_module_map()



    return torch_out





def _apply_friendly_debug_names(graph, params):

    for n in graph.nodes():

        for v in n.inputs():

            old_name = v.debugName()

            if old_name != str(v.unique()):

                continue

            new_name = f"{n.kind()}_{v.unique()}"

            v.setDebugName(new_name)

            if old_name in params:

                params[new_name] = params.pop(old_name)





def _set_input_and_output_names(graph, input_names, output_names):

    def set_names(node_list, name_list, descriptor):

        if name_list is None:

            return

        if len(name_list) > len(node_list):

            raise RuntimeError(

                f"number of {descriptor} names provided ({len(name_list)}) "

                f"exceeded number of {descriptor}s ({len(node_list)})"

            )



                                                          

        output_node_set = set()

        for i, (name, node) in enumerate(zip(name_list, node_list)):

                                                                                                                     

            if descriptor == "output":

                if node in output_node_set:

                    identity_node = graph.create("onnx::Identity")

                    identity_node.insertAfter(node.node())

                    identity_node.addInput(node)

                    identity_node.output().setType(node.type())

                    graph.return_node().replaceInput(i, identity_node.output())

                    node = identity_node.output()

                output_node_set.add(node)



            if node.debugName() != name:

                node.setDebugName(name)



    set_names(list(graph.inputs()), input_names, "input")

    set_names(list(graph.outputs()), output_names, "output")





def _run_symbolic_method(g, op_name, symbolic_fn, args):

    

    try:

        graph_context = jit_utils.GraphContext(

            graph=g,

            block=g.block(),

            opset=GLOBALS.export_onnx_opset_version,

            original_node=None,                          

            params_dict=_params_dict,

            env={},

            values_in_env=set(),

            new_nodes=[],

        )

        return symbolic_fn(graph_context, *args)

    except TypeError as e:

                                                                        

                                                                       

                   

        e.args = (f"{e.args[0]} (occurred when translating {op_name})",)

        raise





def _add_block(node: _C.Node) -> _C.Block:

    return node.addBlock()





def _add_input_to_block(block: _C.Block):

    return block.addInputToBlock()                              





def _add_output_to_block(block: _C.Block, value: _C.Value) -> int:

    return block.registerOutput(value)





def _should_aten_fallback(

    name: str, opset_version: int, operator_export_type: _C_onnx.OperatorExportTypes

):

                                                                            

                                                                           



    is_exportable_aten_op = registration.registry.is_registered_op(name, opset_version)

    is_onnx_aten_export = operator_export_type == _C_onnx.OperatorExportTypes.ONNX_ATEN

    is_aten_fallback_export = (

        operator_export_type == _C_onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK

    )



    if not name.startswith("aten::"):

        return False



    if is_onnx_aten_export or (is_aten_fallback_export and not is_exportable_aten_op):

        return True



    return False





def _get_aten_op_overload_name(n: _C.Node) -> str:

                                                                        

    schema = n.schema()

    if not schema.startswith("aten::"):

        return ""

    return _C.parse_schema(schema).overload_name





def _run_symbolic_function(

    graph: _C.Graph,

    block: _C.Block,

    node: _C.Node,

    inputs: Any,

    env: dict[_C.Value, _C.Value],

    values_in_env: set[_C.Value],

    new_nodes: list[_C.Node],

    operator_export_type=_C_onnx.OperatorExportTypes.ONNX,

) -> _C.Value | Sequence[_C.Value | None] | None:

    



    opset_version = GLOBALS.export_onnx_opset_version



                               

    node_kind = node.kind()

    if node_kind.endswith("_"):

                                               

        ns_op_name = node_kind[:-1]

    else:

        ns_op_name = node_kind



    namespace, op_name = jit_utils.parse_node_kind(ns_op_name)



    graph_context = jit_utils.GraphContext(

        graph=graph,

        block=block,

        opset=opset_version,

        original_node=node,

        params_dict=_params_dict,

        env=env,

        values_in_env=values_in_env,

        new_nodes=new_nodes,

    )



                                  

    if _should_aten_fallback(ns_op_name, opset_version, operator_export_type):

        attrs = {

            k + "_" + node.kindOf(k)[0]: symbolic_helper._node_get(node, k)

            for k in node.attributeNames()

        }

        outputs = node.outputsSize()

        attrs["outputs"] = outputs

        return graph_context.aten_op(

            op_name,

            *inputs,

            overload_name=_get_aten_op_overload_name(node),

            **attrs,

        )



    try:

        domain = namespace

        symbolic_function_name = f"{domain}::{op_name}"



        symbolic_function_group = registration.registry.get_function_group(

            symbolic_function_name

        )

        if symbolic_function_group is not None:

            symbolic_fn = symbolic_function_group.get(opset_version)

            if symbolic_fn is not None:

                                                                                        

                attrs = {

                    k: symbolic_helper._node_get(node, k) for k in node.attributeNames()

                }

                return symbolic_fn(graph_context, *inputs, **attrs)



        attrs = {

            k + "_" + node.kindOf(k)[0]: symbolic_helper._node_get(node, k)

            for k in node.attributeNames()

        }

        if namespace == "onnx":

                                                        

            return graph_context.op(

                op_name, *inputs, **attrs, outputs=node.outputsSize()

            )                              



        raise errors.UnsupportedOperatorError(

            symbolic_function_name,

            opset_version,

            symbolic_function_group.get_min_supported()

            if symbolic_function_group

            else None,

        )



    except RuntimeError:

        if operator_export_type == _C_onnx.OperatorExportTypes.ONNX_FALLTHROUGH:

            return None

        elif operator_export_type == _C_onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK:

                                                                                                

            attrs = {

                k + "_" + node.kindOf(k)[0]: symbolic_helper._node_get(node, k)

                for k in node.attributeNames()

            }

            return graph_context.aten_op(

                op_name,

                *inputs,

                overload_name=_get_aten_op_overload_name(node),

                **attrs,

            )

        raise

    except TypeError as e:

                                                                         

                                                                

        e.args = (f"{e.args[0]} \n(Occurred when translating {op_name}).",)

        raise





def _verify_custom_op_name(symbolic_name: str):

    if not re.match(r"^[a-zA-Z0-9-_]+::[a-zA-Z-_]+[a-zA-Z0-9-_]*$", symbolic_name):

        raise errors.OnnxExporterError(

            f"Failed to register operator {symbolic_name}. "

            "The symbolic name must match the format domain::name, "

            "and should start with a letter and contain only "

            "alphanumerical characters"

        )



    ns, _ = jit_utils.parse_node_kind(symbolic_name)

    if ns == "onnx":

        raise ValueError(

            f"Failed to register operator {symbolic_name}. {ns} domain cannot be modified."

        )





def register_custom_op_symbolic(

    symbolic_name: str,

    symbolic_fn: Callable,

    opset_version: int,

):

    

    if symbolic_name.startswith("::"):

        symbolic_name = f"aten{symbolic_name}"



    _verify_custom_op_name(symbolic_name)



    registration.custom_onnx_symbolic(symbolic_name, opset_version)(symbolic_fn)





def unregister_custom_op_symbolic(symbolic_name: str, opset_version: int):

    

    if symbolic_name.startswith("::"):

        symbolic_name = f"aten{symbolic_name}"



    _verify_custom_op_name(symbolic_name)



    registration.registry.unregister(symbolic_name, opset_version)





def _validate_dynamic_axes(dynamic_axes, model, input_names, output_names):

    

    if len(dynamic_axes) == 0:

        return



    if hasattr(model, "graph"):

                                                                                        

        if (input_names is None) or len(input_names) == 0:

            input_names = [x.debugName() for x in model.graph.inputs()]

        if (output_names is None) or len(output_names) == 0:

            output_names = [y.debugName() for y in model.graph.outputs()]



    valid_names = set((input_names or []) + (output_names or []))



                                                                                

                                                                                   

                                                                               

                                                     

    for key, value in dynamic_axes.items():

        if key not in valid_names:

            warnings.warn(

                f"Provided key {key} for dynamic axes is not a valid input/output name"

            )

        if isinstance(value, list):

            warnings.warn(

                "No names were found for specified dynamic axes of provided input."

                f"Automatically generated names will be applied to each dynamic axes of input {key}"

            )



            value_dict = {}

            for i, x in enumerate(value):

                if not isinstance(x, int):

                    raise ValueError(

                        "The type of axis index is expected to be an integer"

                    )

                if x in value_dict:

                    warnings.warn(

                        f"Duplicate dynamic axis index {x} was provided for input {key}."

                    )

                else:

                    value_dict[x] = str(key) + "_dynamic_axes_" + str(i + 1)

            dynamic_axes[key] = value_dict





def model_signature(model: torch.nn.Module | Callable) -> inspect.Signature:

    return inspect.signature(

        model.forward if isinstance(model, torch.nn.Module) else model

    )

