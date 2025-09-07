                          

"""
``torch.autograd`` provides classes and functions implementing automatic differentiation of arbitrary scalar valued functions.

It requires minimal changes to the existing code - you only need to declare :class:`Tensor` s
for which gradients should be computed with the ``requires_grad=True`` keyword.
As of now, we only support autograd for floating point :class:`Tensor` types (
half, float, double and bfloat16) and complex :class:`Tensor` types (cfloat, cdouble).
"""



import warnings

from collections.abc import Sequence

from typing import cast, Optional, Union



import torch

from torch import _vmap_internals

from torch.overrides import handle_torch_function, has_torch_function, is_tensor_like

from torch.types import _size, _TensorOrTensors, _TensorOrTensorsOrGradEdge



from . import forward_ad, functional, graph

from .anomaly_mode import detect_anomaly, set_detect_anomaly

from .function import Function, NestedIOFunction

from .grad_mode import (

    _force_original_view_tracking,

    _unsafe_preserve_version_counter,

    enable_grad,

    inference_mode,

    no_grad,

    set_grad_enabled,

    set_multithreading_enabled,

)

from .gradcheck import gradcheck, gradgradcheck

from .graph import _engine_run_backward

from .variable import Variable





__all__ = [

    "Variable",

    "Function",

    "backward",

    "grad_mode",

    "NestedIOFunction",

    "detect_anomaly",

    "enable_grad",

    "grad",

    "gradcheck",

    "gradgradcheck",

    "inference_mode",

    "no_grad",

    "set_detect_anomaly",

    "set_grad_enabled",

    "set_multithreading_enabled",

    "variable",

]



_OptionalTensor = Optional[torch.Tensor]

_ShapeorNestedShape = Union[_size, Sequence[_size], torch.Tensor]





def _calculate_shape(

    output: Union[torch.Tensor, graph.GradientEdge],

    grad: torch.Tensor,

    is_grads_batched: bool,

) -> tuple[_ShapeorNestedShape, _ShapeorNestedShape]:

                                                                            

                     

    from torch.nested._internal.nested_tensor import NestedTensor



    if isinstance(output, graph.GradientEdge):

                                                                    

        if is_grads_batched:

            raise RuntimeError("Batched grads are not supported with GradientEdge")

        out_metadata = output.node._input_metadata[output.output_nr]

        return torch.Size(out_metadata.shape), grad.shape



    if output.is_nested and not isinstance(output, NestedTensor):

        if is_grads_batched:

            raise RuntimeError("Batched grads are not supported with Nested Tensor.")

        out_shape = output._nested_tensor_size()

        grad_shape = grad._nested_tensor_size()



        return out_shape, grad_shape



    reg_out_shape = output.shape

    reg_grad_shape = grad.shape if not is_grads_batched else grad.shape[1:]

    return reg_out_shape, reg_grad_shape





def _make_grads(

    outputs: Union[Sequence[torch.Tensor], Sequence[graph.GradientEdge]],

    grads: Sequence[_OptionalTensor],

    is_grads_batched: bool,

) -> tuple[_OptionalTensor, ...]:

    new_grads: list[_OptionalTensor] = []

    for out, grad in zip(outputs, grads):

        out = cast(Union[torch.Tensor, graph.GradientEdge], out)

        out_size = None

        out_device = None



        if isinstance(out, graph.GradientEdge):

            out_metadata = out.node._input_metadata[out.output_nr]

            out_size = torch.Size(out_metadata.shape)

            out_dtype = out_metadata.dtype

            out_device = out_metadata.device

            out_is_nested = out_metadata.is_nested_tensor

            if out_metadata.is_cpp_nested_tensor:

                raise RuntimeError(

                    "C++ NestedTensor are not supported with GradientEdge"

                )

            out_is_cpp_nested = False

        else:

                             

            from torch.nested._internal.nested_tensor import NestedTensor



            assert isinstance(out, torch.Tensor)

            out_dtype = out.dtype

            out_is_nested = out.is_nested

            out_is_cpp_nested = out_is_nested and not isinstance(out, NestedTensor)

            if not out_is_cpp_nested:

                out_size = out.shape



        if isinstance(grad, torch.Tensor):

            from torch.fx.experimental.symbolic_shapes import expect_true, sym_eq



            first_grad = grad if not is_grads_batched else grad[0]



                                                                        

                                                                              

                                     

            if out_is_cpp_nested:

                assert isinstance(out, torch.Tensor)

                shape_matches = torch.is_same_size(out, first_grad)

            else:

                                                                           

                                                                     

                                                                 

                assert out_size is not None

                shape_matches = expect_true(sym_eq(out_size, first_grad.size()))



            if not shape_matches:

                out = cast(Union[torch.Tensor, graph.GradientEdge], out)                                

                out_shape, grad_shape = _calculate_shape(

                    out, first_grad, is_grads_batched

                )

                if is_grads_batched:

                    raise RuntimeError(

                        "If `is_grads_batched=True`, we interpret the first "

                        "dimension of each grad_output as the batch dimension. "

                        "The sizes of the remaining dimensions are expected to match "

                        "the shape of corresponding output, but a mismatch "

                        "was detected: grad_output["

                        + str(grads.index(grad))

                        + "] has a shape of "

                        + str(grad_shape)

                        + " and output["

                        + str(outputs.index(out))

                        + "] has a shape of "

                        + str(out_shape)

                        + ". "

                        "If you only want some tensors in `grad_output` to be considered "

                        "batched, consider using vmap."

                    )

                else:

                    raise RuntimeError(

                        "Mismatch in shape: grad_output["

                        + str(grads.index(grad))

                        + "] has a shape of "

                        + str(grad_shape)

                        + " and output["

                        + str(outputs.index(out))

                        + "] has a shape of "

                        + str(out_shape)

                        + "."

                    )

            if out_dtype.is_complex != grad.dtype.is_complex:

                raise RuntimeError(

                    "For complex Tensors, both grad_output and output"

                    " are required to have the same dtype."

                    " Mismatch in dtype: grad_output["

                    + str(grads.index(grad))

                    + "] has a dtype of "

                    + str(grad.dtype)

                    + " and output["

                    + str(outputs.index(out))

                    + "] has a dtype of "

                    + str(out_dtype)

                    + "."

                )

            new_grads.append(grad)

        elif grad is None:

            if isinstance(out, graph.GradientEdge) or out.requires_grad:                              

                if isinstance(out, graph.GradientEdge):

                    assert out_size is not None

                    out_numel_is_1 = all(o == 1 for o in out_size)

                else:

                    assert isinstance(out, torch.Tensor)

                    out_numel_is_1 = out.numel() == 1

                if not out_numel_is_1:

                    raise RuntimeError(

                        "grad can be implicitly created only for scalar outputs"

                    )

                if not out_dtype.is_floating_point:

                    msg = (

                        "grad can be implicitly created only for real scalar outputs"

                        f" but got {out_dtype}"

                    )

                    raise RuntimeError(msg)

                if isinstance(out, graph.GradientEdge):

                    assert out_size is not None

                    assert out_device is not None

                    new_grads.append(

                        torch.ones(

                            out_size,

                            dtype=out_dtype,

                            device=out_device,

                        )

                    )

                else:

                    assert isinstance(out, torch.Tensor)

                    new_grads.append(

                        torch.ones_like(out, memory_format=torch.preserve_format)

                    )

            else:

                new_grads.append(None)

        else:

            raise TypeError(

                "gradients can be either Tensors or None, but got "

                + type(grad).__name__

            )

    return tuple(new_grads)





def _tensor_or_tensors_to_tuple(

    tensors: Optional[_TensorOrTensors], length: int

) -> tuple[_OptionalTensor, ...]:

    if tensors is None:

        return (None,) * length

    if isinstance(tensors, torch.Tensor):

        return (tensors,)

    return tuple(tensors)





def backward(

    tensors: _TensorOrTensorsOrGradEdge,

    grad_tensors: Optional[_TensorOrTensors] = None,

    retain_graph: Optional[bool] = None,

    create_graph: bool = False,

    grad_variables: Optional[_TensorOrTensors] = None,

    inputs: Optional[_TensorOrTensorsOrGradEdge] = None,

) -> None:

    

    if torch._C._are_functorch_transforms_active():

        raise RuntimeError(

            "backward() called inside a functorch transform. This is not "

            "supported, please use functorch.grad or functorch.vjp instead "

            "or call backward() outside of functorch transforms."

        )



    if grad_variables is not None:

        warnings.warn(

            "`grad_variables` is deprecated. Use `grad_tensors` instead.",

            FutureWarning,

            stacklevel=2,

        )

        if grad_tensors is None:

            grad_tensors = grad_variables

        else:

            raise RuntimeError(

                "`grad_tensors` and `grad_variables` (deprecated) "

                "arguments both passed to `backward()`. Please only "

                "use `grad_tensors`."

            )



    inputs_tuple: tuple[Union[torch.Tensor, graph.GradientEdge], ...]

    if inputs is None:

        inputs_tuple = ()

    elif isinstance(inputs, (torch.Tensor, graph.GradientEdge)):

        inputs_tuple = (inputs,)

    else:

        inputs_tuple = tuple(inputs)

        if len(inputs_tuple) == 0:

            raise RuntimeError("`inputs` argument to `backward()` cannot be empty.")



    if is_tensor_like(tensors) or isinstance(tensors, graph.GradientEdge):

        tensors = cast(

            Union[tuple[torch.Tensor], tuple[graph.GradientEdge]], (tensors,)

        )

    else:

        tensors = tuple(tensors)



    grad_tensors_ = _tensor_or_tensors_to_tuple(grad_tensors, len(tensors))

    grad_tensors_ = _make_grads(tensors, grad_tensors_, is_grads_batched=False)

    if retain_graph is None:

        retain_graph = create_graph



                                                         

                                                                            

                                                             

    _engine_run_backward(

        tensors,

        grad_tensors_,

        retain_graph,

        create_graph,

        inputs_tuple,

        allow_unreachable=True,

        accumulate_grad=True,

    )





def grad(

    outputs: _TensorOrTensorsOrGradEdge,

    inputs: _TensorOrTensorsOrGradEdge,

    grad_outputs: Optional[_TensorOrTensors] = None,

    retain_graph: Optional[bool] = None,

    create_graph: bool = False,

    only_inputs: bool = True,

    allow_unused: Optional[bool] = None,

    is_grads_batched: bool = False,

    materialize_grads: bool = False,

) -> tuple[torch.Tensor, ...]:

    

    if materialize_grads and allow_unused is False:

        raise ValueError(

            "Expected allow_unused to be True or not passed when materialize_grads=True, "

            "but got: allow_unused=False."

        )

    if allow_unused is None:

        allow_unused = materialize_grads

    if is_tensor_like(outputs) or isinstance(outputs, graph.GradientEdge):

        outputs = cast(

            Union[Sequence[torch.Tensor], Sequence[graph.GradientEdge]], (outputs,)

        )

    else:

        outputs = tuple(outputs)

    if is_tensor_like(inputs) or isinstance(inputs, graph.GradientEdge):

        inputs = cast(_TensorOrTensorsOrGradEdge, (inputs,))

    else:

        inputs = tuple(inputs)

    t_outputs = tuple(i for i in outputs if is_tensor_like(i))

    t_inputs = tuple(i for i in inputs if is_tensor_like(i))

    overridable_args = t_outputs + t_inputs

    if has_torch_function(overridable_args):

        return handle_torch_function(

            grad,

            overridable_args,

            outputs,

            inputs,

            grad_outputs=grad_outputs,

            retain_graph=retain_graph,

            create_graph=create_graph,

            only_inputs=only_inputs,

            allow_unused=allow_unused,

            is_grads_batched=is_grads_batched,

            materialize_grads=materialize_grads,

        )



    if not only_inputs:

        warnings.warn(

            "only_inputs argument is deprecated and is ignored now "

            "(defaults to True). To accumulate gradient for other "

            "parts of the graph, please use torch.autograd.backward.",

            FutureWarning,

            stacklevel=2,

        )



    grad_outputs_ = _tensor_or_tensors_to_tuple(grad_outputs, len(outputs))

    grad_outputs_ = _make_grads(

        outputs, grad_outputs_, is_grads_batched=is_grads_batched

    )



    if retain_graph is None:

        retain_graph = create_graph



                                                                          

                                                                          

                                                             

    if is_grads_batched:



        def vjp(gO):

            return _engine_run_backward(

                outputs,

                gO,

                retain_graph,

                create_graph,

                inputs,

                allow_unused,

                accumulate_grad=False,

            )



        result = _vmap_internals._vmap(vjp, 0, 0, allow_none_pass_through=True)(

            grad_outputs_

        )

    else:

        result = _engine_run_backward(

            outputs,

            grad_outputs_,

            retain_graph,

            create_graph,

            inputs,

            allow_unused,

            accumulate_grad=False,

        )

    if materialize_grads:

        if any(

            result[i] is None and not is_tensor_like(inputs[i])

            for i in range(len(inputs))

        ):

            raise RuntimeError(

                "materialize_grads cannot be used when the given input is a GradientEdge"

            )

        result = tuple(

            output

            if output is not None

            else torch.zeros_like(input, requires_grad=True)

            for (output, input) in zip(result, inputs)

        )

    return result





                                                                    

                                                                          

                                                                       

                                                                               

                                                                               

                                                             

 

                                                                                       

                                                                                   

                                                                              

                                                                         

                                                              

                                                                              

def _is_checkpoint_valid():

    return Variable._execution_engine.is_checkpoint_valid()





def variable(*args, **kwargs):              

    raise RuntimeError(

        "torch.autograd.variable(...) is deprecated, use torch.tensor(...) instead"

    )





                                                                                           

                                                                                                

                                                                                                  

                                      

variable.Variable = Variable                              



if not torch._C._autograd_init():

    raise RuntimeError("autograd initialization failed")



                                  

from torch._C._autograd import (

    _add_metadata_json,

    _disable_profiler,

    _disable_profiler_legacy,

    _enable_profiler,

    _enable_profiler_legacy,

    _enable_record_function,

    _get_sequence_nr,

    _kineto_step,

    _KinetoEvent,

    _pop_saved_tensors_default_hooks,

    _prepare_profiler,

    _profiler_enabled,

    _ProfilerResult,

    _push_saved_tensors_default_hooks,

    _record_function_with_args_enter,

    _record_function_with_args_exit,

    _set_empty_test_observer,

    _supported_activities,

    _toggle_collection_dynamic,

    DeviceType,

    kineto_available,

    ProfilerEvent,

    SavedTensor,

)

from torch._C._profiler import ProfilerActivity, ProfilerConfig, ProfilerState



from . import profiler





def _register_py_tensor_class_for_device(device, cls):

    if not isinstance(cls, type):

        raise RuntimeError("cls isn't a typeinfo object")

    torch._C._register_py_class_for_device(device, cls)





is_multithreading_enabled = torch._C._is_multithreading_enabled

torch._C._add_docstr(

    is_multithreading_enabled, "Returns True if multithreading is currently enabled."

)



is_view_replay_enabled = torch._C._is_view_replay_enabled

torch._C._add_docstr(

    is_view_replay_enabled, "Returns True if view-replay is currently enabled."

)

