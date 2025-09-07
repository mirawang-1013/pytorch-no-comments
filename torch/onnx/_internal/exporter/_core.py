                          

                                                                      

from __future__ import annotations



import ctypes

import datetime

import inspect

import itertools

import logging

import operator

import pathlib

import textwrap

import traceback

import typing

from collections.abc import Mapping, Sequence

from typing import Any, Callable, Literal



import onnxscript

import onnxscript.evaluator

from onnxscript import ir

from onnxscript.ir import convenience as ir_convenience



import torch

import torch.fx

from torch.export import graph_signature

from torch.onnx._internal._lazy_import import onnxscript_apis

from torch.onnx._internal.exporter import (

    _analysis,

    _building,

    _capture_strategies,

    _constants,

    _dispatching,

    _errors,

    _flags,

    _fx_passes,

    _ir_passes,

    _onnx_program,

    _registration,

    _reporting,

    _tensors,

    _type_casting,

    _verification,

)





if typing.TYPE_CHECKING:

    import os



    import numpy.typing as npt





                                                                                         

_TORCH_DTYPE_TO_ONNX: dict[torch.dtype, ir.DataType] = {

    torch.bfloat16: ir.DataType.BFLOAT16,

    torch.bool: ir.DataType.BOOL,

    torch.complex128: ir.DataType.COMPLEX128,

    torch.complex64: ir.DataType.COMPLEX64,

    torch.float16: ir.DataType.FLOAT16,

    torch.float32: ir.DataType.FLOAT,

    torch.float64: ir.DataType.DOUBLE,

    torch.float8_e4m3fn: ir.DataType.FLOAT8E4M3FN,

    torch.float8_e4m3fnuz: ir.DataType.FLOAT8E4M3FNUZ,

    torch.float8_e5m2: ir.DataType.FLOAT8E5M2,

    torch.float8_e5m2fnuz: ir.DataType.FLOAT8E5M2FNUZ,

    torch.float4_e2m1fn_x2: ir.DataType.FLOAT4E2M1,

    torch.int16: ir.DataType.INT16,

    torch.int32: ir.DataType.INT32,

    torch.int64: ir.DataType.INT64,

    torch.int8: ir.DataType.INT8,

    torch.uint8: ir.DataType.UINT8,

    torch.uint16: ir.DataType.UINT16,

    torch.uint32: ir.DataType.UINT32,

    torch.uint64: ir.DataType.UINT64,

}

_BLUE = "\033[96m"

_END = "\033[0m"



_STEP_ONE_ERROR_MESSAGE = textwrap.dedent(

    f"""\
    Failed to export the model with torch.export. {_BLUE}This is step 1/3{_END} of exporting the model to ONNX. Next steps:
    - Modify the model code for `torch.export.export` to succeed. Refer to https://pytorch.org/docs/stable/generated/exportdb/index.html for more information.
    - Debug `torch.export.export` and summit a PR to PyTorch.
    - Create an issue in the PyTorch GitHub repository against the {_BLUE}*torch.export*{_END} component and attach the full error stack as well as reproduction scripts."""

)



_STEP_TWO_ERROR_MESSAGE = textwrap.dedent(

    f"""\
    Failed to decompose the FX graph for ONNX compatibility. {_BLUE}This is step 2/3{_END} of exporting the model to ONNX. Next steps:
    - Create an issue in the PyTorch GitHub repository against the {_BLUE}*torch.export*{_END} component and attach the full error stack as well as reproduction scripts.
    - Create an error report with `torch.onnx.export(..., report=True)`, and save the ExportedProgram as a pt2 file. Create an issue in the PyTorch GitHub repository against the {_BLUE}*onnx*{_END} component. Attach the error report and the pt2 model."""

)



_STEP_THREE_ERROR_MESSAGE = textwrap.dedent(

    f"""\
    Failed to convert the exported program to an ONNX model. {_BLUE}This is step 3/3{_END} of exporting the model to ONNX. Next steps:
    - If there is a missing ONNX function, implement it and register it to the registry.
    - If there is an internal error during ONNX conversion, debug the error and summit a PR to PyTorch.
    - Create an error report with `torch.onnx.export(..., report=True)`, and save the ExportedProgram as a pt2 file. Create an issue in the PyTorch GitHub repository against the {_BLUE}*onnx*{_END} component. Attach the error report and the pt2 model."""

)



logger = logging.getLogger(__name__)

                                                               

                                                            

current_tracer: _building.OpRecorder | None = None





def torch_dtype_to_onnx_dtype(dtype: torch.dtype) -> ir.DataType:

    return _TORCH_DTYPE_TO_ONNX[dtype]





class TorchTensor(ir.Tensor):

    def __init__(self, tensor: torch.Tensor, name: str | None = None):

                                                                    

        if tensor.dtype == torch.float4_e2m1fn_x2:

                                                    

            shape = ir.Shape(_type_casting.get_float4_shape(tensor), frozen=True)

        else:

                                                                     

            shape = None

        super().__init__(

            tensor,

            dtype=torch_dtype_to_onnx_dtype(tensor.dtype),

            shape=shape,

            name=name,

        )



    def numpy(self) -> npt.NDArray:

        self.raw: torch.Tensor



                                                                 

                                                                             

                                                                           

                                                                                

                                 

        if self.dtype == ir.DataType.BFLOAT16:

            return (

                self.raw.view(torch.uint16).numpy(force=True).view(self.dtype.numpy())

            )

        if self.dtype in {

            ir.DataType.FLOAT8E4M3FN,

            ir.DataType.FLOAT8E4M3FNUZ,

            ir.DataType.FLOAT8E5M2,

            ir.DataType.FLOAT8E5M2FNUZ,

        }:

            return self.raw.view(torch.uint8).numpy(force=True).view(self.dtype.numpy())

        if self.dtype == ir.DataType.FLOAT4E2M1:

            return _type_casting.unpack_float4x2_as_uint8(self.raw).view(

                self.dtype.numpy()

            )



        return self.raw.numpy(force=True)



    def __array__(self, dtype: Any = None, copy: bool | None = None) -> npt.NDArray:

        del copy                                        

        if dtype is None:

            return self.numpy()

        return self.numpy().__array__(dtype)



    def tobytes(self) -> bytes:

                                                                                            

                                                                     

                                            

        import torch._subclasses.fake_tensor



        with torch._subclasses.fake_tensor.unset_fake_temporarily():

                                                                                      

            tensor = self.raw.detach().cpu().contiguous()



        if isinstance(tensor, torch._subclasses.fake_tensor.FakeTensor):

            raise TypeError(

                f"Cannot take content out from the FakeTensor ('{self.name}'). Please replace the tensor "

                "with a tensor backed by real data using ONNXProgram.apply_weights() "

                "or save the model without initializers by setting include_initializers=False."

            )



        return bytes(

            (ctypes.c_ubyte * tensor.element_size() * tensor.numel()).from_address(

                tensor.data_ptr()

            )

        )





                                                                                                                               

                        

                         

                        

                     

                              

                         

                    



                                                                                                                               

                         

                          

                          

                              

                                    

                                     

                                  

                    





def _set_shape_types(

    values: Sequence[ir.Value],

    meta_vals: Sequence[torch.Tensor],

    complex_to_float: bool = True,

) -> None:

    if not isinstance(meta_vals, Sequence):

        logger.warning(

            "Expected meta_vals to be a sequence, but got %s. There may be an internal error.",

            meta_vals,

        )

        meta_vals = (meta_vals,)

    for value, meta_val in zip(values, meta_vals):

        _set_shape_type(value, meta_val, complex_to_float=complex_to_float)





def _set_shape_type(

    value: ir.Value,

    meta_val: torch.Tensor

    | torch.SymBool

    | torch.SymInt

    | torch.SymFloat

    | tuple[torch.Tensor],

    complex_to_float: bool,

) -> None:

    if isinstance(meta_val, tuple):

        logger.warning("Setting shape and type of tensors is not supported yet")

    if isinstance(meta_val, torch.Tensor):

        dims = []

        shape: tuple[int, ...]

        if meta_val.dtype == torch.float4_e2m1fn_x2:

                                                    

            shape = _type_casting.get_float4_shape(meta_val)

        else:

            shape = meta_val.shape

        for dim in shape:

            if isinstance(dim, int):

                dims.append(dim)

            else:

                dims.append(str(dim.node))



                                                                      

                                        

         

                                                                             

                                                                                     

                                                                             

        if value.dtype is None:

            value.dtype = torch_dtype_to_onnx_dtype(meta_val.dtype)

            if complex_to_float:

                if meta_val.dtype == torch.complex64:

                    value.dtype = ir.DataType.FLOAT

                                                                                                      

                    dims.append(2)

                elif meta_val.dtype == torch.complex128:

                    value.dtype = ir.DataType.DOUBLE

                                                                                                      

                    dims.append(2)



        value.shape = ir.Shape(dims)

    elif isinstance(meta_val, (int, torch.SymInt)):

                                                                    

                                                           

        value.dtype = ir.DataType.INT64

        value.shape = ir.Shape([])

    elif isinstance(meta_val, (bool, torch.SymBool)):

        value.dtype = ir.DataType.BOOL

        value.shape = ir.Shape([])

    elif isinstance(meta_val, (float, torch.SymFloat)):

        value.dtype = ir.DataType.FLOAT

        value.shape = ir.Shape([])

    else:

        pass





def _get_qualified_module_name(cls: Any) -> str:

    if isinstance(cls, str):

        return cls

    module = cls.__module__

    if module is None or module == str.__class__.__module__:

        return cls.__name__

    return module + "." + cls.__name__





def _get_node_namespace(node: torch.fx.Node) -> tuple[str, list[str], list[str]]:

    

    nn_module_stack = node.meta.get("nn_module_stack")

    logger.debug("%s", nn_module_stack)

    if nn_module_stack is None:

        logger.warning(

            "nn_module_stack not found for node '%s'. Skip adding metadata...",

            node.name,

        )

        return f"{node.name}: {node.target}", [str(node.target)], [node.name]

    namespaces = []

    class_hierarchy = []

    name_scopes = []

    for name, nn_module in nn_module_stack.values():

        name_scopes.append(name)

        nn_module_name = _get_qualified_module_name(nn_module)

        class_hierarchy.append(nn_module_name)

        namespaces.append(f"{name}: {_get_qualified_module_name(nn_module)}")

    namespaces.append(f"{node.name}: {node.target}")

    class_hierarchy.append(str(node.target))

    name_scopes.append(node.name)



    return "/".join(namespaces), class_hierarchy, name_scopes





def _set_node_metadata(fx_node: torch.fx.Node, ir_node: ir.Node) -> None:

    

    namespace, class_hierarchy, name_scopes = _get_node_namespace(fx_node)

    ir_node.metadata_props["namespace"] = namespace

    ir_node.metadata_props["pkg.torch.onnx.class_hierarchy"] = repr(class_hierarchy)

    ir_node.metadata_props["pkg.torch.onnx.name_scopes"] = repr(name_scopes)

    ir_node.metadata_props["pkg.torch.onnx.fx_node"] = str(fx_node.format_node())

    ir_node.metadata_props["pkg.torch.onnx.stack_trace"] = fx_node.meta.get(

        "stack_trace", ""

    )





def _handle_getitem_node(

    node: torch.fx.Node, node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]]

) -> ir.Value:

    

    assert len(node.all_input_nodes) == 1

    source = node.all_input_nodes[0]

    source_outputs = node_name_to_values[source.name]

    assert isinstance(source_outputs, Sequence), (

        f"Expected {source.name} to output sequence, got {node_name_to_values[source.name]}"

    )

    index = typing.cast(int, node.args[1])

    value = source_outputs[index]

                                                             

                                    

    node_name_to_values[node.name] = value

                                                     

    value.name = node.name

    return value





def _handle_call_function_node(

    graph_like: ir.Graph | ir.Function,

    node: torch.fx.Node,

    node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]],

) -> None:

    

    if node.target == operator.getitem:

        _handle_getitem_node(node, node_name_to_values)

                         

    op = str(node.target)

    fx_inputs, attributes, input_names, output_names = _get_inputs_and_attributes(node)

    inputs: list[ir.Value | None] = []

    for i, input_ in enumerate(fx_inputs):

        if input_ is None:

            inputs.append(None)

        elif hasattr(input_, "name"):

            if isinstance(input_, torch.fx.Node) and input_.target == operator.getitem:

                actual_input = _handle_getitem_node(input_, node_name_to_values)

                inputs.append(actual_input)

            else:

                value = node_name_to_values[input_.name]

                assert not isinstance(value, Sequence)

                inputs.append(value)

        else:

            attributes[f"arg_{i}"] = input_



    outputs = [ir.Value(name=name) for name in output_names]

    if len(outputs) > 1:

        _set_shape_types(outputs, node.meta["val"], complex_to_float=False)

        node_name_to_values[node.name] = outputs

    else:

        _set_shape_type(outputs[0], node.meta["val"], complex_to_float=False)

        node_name_to_values[node.name] = outputs[0]

    ir_node = ir.Node(

        "pkg.torch.ops",

        op,

        inputs,

        attributes=ir_convenience.convert_attributes(attributes),

        outputs=outputs,

        name=node.name,

    )

    ir_node.meta["node"] = node

    ir_node.metadata_props["pkg.torch.onnx.input_names"] = repr(input_names)

                                             

    _set_node_metadata(node, ir_node)



    graph_like.append(ir_node)





def _convert_fx_arg_to_onnx_arg(

    arg,

    node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]],

    node_name_to_local_functions: dict[str, ir.Function],

) -> Any:

    

    if arg is None:

                                                                               

                                                                                

                                    

                                                                             

        return None

    if hasattr(arg, "name"):

        if isinstance(arg, torch.fx.Node) and arg.target == operator.getitem:

            source = arg.all_input_nodes[0]

            source_outputs = node_name_to_values[source.name]

            if isinstance(source_outputs, Sequence):

                                                                                                                

                return _handle_getitem_node(arg, node_name_to_values)

            else:

                                                                               

                                                                              

                pass

        if isinstance(arg, torch.fx.Node) and arg.op == "get_attr":

            return node_name_to_local_functions[arg.name]

                                                                

        return node_name_to_values[arg.name]

    if isinstance(arg, (list, tuple)):

        return [

            _convert_fx_arg_to_onnx_arg(

                elem, node_name_to_values, node_name_to_local_functions

            )

            for elem in arg

        ]

    if isinstance(arg, (torch.device, torch.memory_format, torch.layout)):

        return str(arg)

    if isinstance(arg, torch.dtype):

        return torch_dtype_to_onnx_dtype(arg)

                          

    return arg





def _get_onnxscript_opset(opset_version: int) -> onnxscript.values.Opset:

    return onnxscript.values.Opset("", opset_version)





def _is_onnx_op(op: Any) -> bool:

    

    if not isinstance(op, torch._ops.OpOverload):

        return False

    return op.name().startswith("onnx::")





def _parse_onnx_op(op: torch._ops.OpOverload) -> tuple[str, int]:

    

    name = op.name()[len("onnx::") :]

    name, _, opset = name.partition(".opset")

    return name, int(opset)





def _handle_call_function_node_with_lowering(

    model: ir.Model,

    node: torch.fx.Node,

    node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]],

    *,

    graph_like: ir.Graph | ir.Function,

    constant_farm: dict[Any, ir.Value],

    registry: _registration.ONNXRegistry,

    opset: onnxscript.values.Opset,

    node_name_to_local_functions: dict[str, ir.Function],

) -> None:

    

    if node.target == operator.getitem:

        source = node.all_input_nodes[0]

        source_outputs = node_name_to_values[source.name]

        if isinstance(source_outputs, Sequence):

            _handle_getitem_node(node, node_name_to_values)

            return

        else:

                                                                           

                                                                          

            pass



                                                            

                                                             

    fx_args = node.args

    fx_kwargs = node.kwargs



                                                 

    onnx_args = [

        _convert_fx_arg_to_onnx_arg(

            input_, node_name_to_values, node_name_to_local_functions

        )

        for input_ in fx_args

    ]



    onnx_kwargs = {}

    for key, value in fx_kwargs.items():

        onnx_kwargs[key] = _convert_fx_arg_to_onnx_arg(

            value, node_name_to_values, node_name_to_local_functions

        )

        if key == "dtype" and onnx_kwargs[key] is None:

                                           

                                                       

            onnx_kwargs[key] = -1



    if _is_onnx_op(node.target):

                                                                                   

        op_type, opset_version = _parse_onnx_op(node.target)                          

                                                                   

        for input_ in reversed(onnx_args):

            if input_ is not None:

                break

            onnx_args.pop()

        onnx_node = ir.Node(

            "",

            op_type,

            onnx_args,

            ir.convenience.convert_attributes(onnx_kwargs),

            name=node.name,

            num_outputs=len(node.target._schema.returns),                            

            version=opset_version,

        )

                                                                                                           

        onnx_nodes = [onnx_node]

        if len(onnx_node.outputs) == 1:

            outputs = onnx_node.outputs[0]

        else:

            outputs = onnx_node.outputs                            

    else:

                                                      

                                                              

        onnx_function, message = _dispatching.dispatch(node, registry)



        if onnx_function is None:

            raise _errors.DispatchError(

                f"No ONNX function found for {node.target!r}. Failure message: {message}"

            )



        with onnxscript.evaluator.default_as(

            tracer := _building.OpRecorder(opset, constant_farm)

        ):

            global current_tracer

            current_tracer = tracer

            try:

                outputs = onnx_function(*onnx_args, **onnx_kwargs)

            except Exception as e:

                raise _errors.GraphConstructionError(

                    f"Error when calling function '{onnx_function}' with args '{onnx_args}' and kwargs '{onnx_kwargs}'"

                ) from e

            finally:

                current_tracer = None



                                                

        for identifier, onnxscript_function in tracer.functions.items():

            if identifier in model.functions:

                continue

            if isinstance(onnxscript_function, ir.Function):

                ir_function = onnxscript_function

            else:

                                                                           

                proto = onnxscript_function.to_function_proto()

                ir_function = ir.serde.deserialize_function(proto)

            model.functions[identifier] = ir_function

                                                                                      



        onnx_nodes = tracer.nodes

        del tracer                              



                                                                       

                                                                       

                                                                     

                                                                        

     

                                                               

                                      

    if isinstance(outputs, Sequence):

        _set_shape_types(outputs, node.meta["val"], complex_to_float=True)

        node_name_to_values[node.name] = outputs

        for i, output in enumerate(outputs):

            output.name = f"{node.name}__{i}"

                                                                                        

            producer = output.producer()

            if producer is not None:

                producer.name = f"node_{output.name}"

    else:

        _set_shape_type(outputs, node.meta["val"], complex_to_float=True)

        node_name_to_values[node.name] = outputs

        outputs.name = node.name

        producer = outputs.producer()

        if producer is not None:

            producer.name = f"node_{outputs.name}"



    for ir_node in onnx_nodes:

        ir_node.meta["node"] = node

                                                 

        _set_node_metadata(node, ir_node)



                                               

                                                                                                                     

    graph_like.extend(onnx_nodes)





def _handle_placeholder_node(

    node: torch.fx.Node,

    node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]],

    *,

    graph_like: ir.Graph | ir.Function,

    lower: str,

    opset: onnxscript.values.Opset,

) -> None:

                                       

                                                        

                                      

    name = node.name

    input_ = _tensors.SymbolicTensor(opset, name=name)

    input_.meta["node"] = node

    _set_shape_type(input_, node.meta["val"], complex_to_float=lower != "none")

    node_name_to_values[name] = input_

                                                

    graph_like.inputs.append(input_)





def _handle_get_attr_node(

    node: torch.fx.Node,

    *,

    owned_graphs: Mapping[str, ir.Function],

    node_name_to_local_functions: dict[str, ir.Function],

) -> None:

    

    if not isinstance(node.target, str):

        logger.warning(

            "Expected node.target for the node %s to be a string, but got '%s'. There may be an internal error.",

            node,

            type(node.target),

        )

        return

    function = owned_graphs[node.target]

    node_name_to_local_functions[node.name] = function





def _handle_output_node(

    node: torch.fx.Node,

    node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]],

    graph_like: ir.Graph | ir.Function,

) -> None:

    

                                                                                 

                                                                                             

    for output in node.args[0]:                                  

        if output is None:

            logger.warning(

                "Output node %s has None output. The output is ignored in the exported graph. Please ensure the graph output order is expected",

                node.name,

            )

            continue

        output_value_name = output.name                            

        assert isinstance(output_value_name, str), (

            f"Bug: Expected {output_value_name!r} to be a string"

        )

        values = node_name_to_values[output_value_name]

        if isinstance(values, Sequence):

            graph_like.outputs.extend(values)

            return

        graph_like.outputs.append(values)





def _translate_fx_graph(

    fx_graph: torch.fx.Graph,

    model: ir.Model,

    *,

    graph_like: ir.Graph | ir.Function,

    owned_graphs: Mapping[str, ir.Function],

    lower: Literal["at_conversion", "none"],

    registry: _registration.ONNXRegistry,

) -> dict[str, ir.Value | Sequence[ir.Value]]:

    

    node_name_to_values: dict[str, ir.Value | Sequence[ir.Value]] = {}

                                                                                 

                                                                                         

                                                               

    node_name_to_local_functions: dict[str, ir.Function] = {}

    constant_farm: dict[Any, ir.Value] = {}

    opset = _get_onnxscript_opset(registry.opset_version)



    for node in fx_graph.nodes:

        logger.debug(

            "%s", (node.name, node.args, node.target, node.op, node.type, node.kwargs)

        )

        try:

            if node.op == "placeholder":

                _handle_placeholder_node(

                    node,

                    node_name_to_values,

                    graph_like=graph_like,

                    lower=lower,

                    opset=opset,

                )

            elif node.op == "call_function":

                if lower == "at_conversion":

                    _handle_call_function_node_with_lowering(

                        model,

                        node,

                        node_name_to_values,

                        graph_like=graph_like,

                        constant_farm=constant_farm,

                        registry=registry,

                        opset=opset,

                        node_name_to_local_functions=node_name_to_local_functions,

                    )

                else:

                                 

                    _handle_call_function_node(graph_like, node, node_name_to_values)

            elif node.op == "get_attr":

                _handle_get_attr_node(

                    node,

                    owned_graphs=owned_graphs,

                    node_name_to_local_functions=node_name_to_local_functions,

                )

            elif node.op == "output":

                _handle_output_node(

                    node,

                    node_name_to_values,

                    graph_like=graph_like,

                )

        except Exception as e:

            raise _errors.ConversionError(

                f"Error when translating node {node.format_node()}. See the stack trace for more information."

            ) from e

    return node_name_to_values





def _get_inputs_and_attributes(

    node: torch.fx.Node,

) -> tuple[list[torch.fx.Node | None], dict[str, Any], list[str], list[str]]:

    

    if inspect.isbuiltin(node.target) or isinstance(node.target, str):

        inputs = list(node.args)

        return inputs, {}, [], [node.name]                              



                                               

    assert hasattr(node.target, "_schema"), (

        f"The target should be an ATen operator now, but node target {node.target} has no schema"

    )

    node_schema: torch.FunctionSchema = node.target._schema



                                                                  

                                                       

    inputs: list[Any] = []                          

    input_names: list[str] = []

    attributes: dict[str, Any] = {}



    if inspect.isbuiltin(node.target):

        inputs = list(node.args)

    else:

        for arg, schema_arg in zip(node.args, node_schema.arguments):

            if arg is None or isinstance(arg, torch.fx.Node):

                inputs.append(arg)

                input_names.append(schema_arg.name)

            elif isinstance(arg, Sequence) and all(

                elem is None or isinstance(elem, torch.fx.Node) for elem in arg

            ):

                inputs.extend(arg)

                input_names.extend([schema_arg.name] * len(arg))

            elif isinstance(arg, torch.device):

                attributes[schema_arg.name] = str(arg)

            elif isinstance(arg, torch.dtype):

                attributes[schema_arg.name] = torch_dtype_to_onnx_dtype(arg)

            else:

                attributes[schema_arg.name] = arg

        for schema_arg in node_schema.arguments:

            if schema_arg.name not in node.kwargs:

                continue

            kwarg = node.kwargs[schema_arg.name]

            if schema_arg.name in {

                "layout",

                "device",

                "requires_grad",

                "memory_format",

                "implicit",

            } or isinstance(kwarg, torch.device):

                attr = str(kwarg)

            elif isinstance(kwarg, torch.dtype):

                attr = torch_dtype_to_onnx_dtype(kwarg)                            

            else:

                attr = kwarg                            



            attributes[schema_arg.name] = attr



    output_names = [f"{node.name}_{output.name}" for output in node_schema.returns]



    return inputs, attributes, input_names, output_names                              





def _maybe_start_profiler(should_profile: bool) -> Any:

    if should_profile:

        import pyinstrument                                  



        profiler = pyinstrument.Profiler(async_mode="disabled")

        profiler.start()

        return profiler

    return None





def _maybe_stop_profiler_and_get_result(profiler) -> str | None:

    if profiler is None:

        return None

    profiler.stop()

    return profiler.output_text(unicode=True)





def _format_exception(e: Exception) -> str:

    

    return "\n".join(traceback.format_exception(type(e), e, e.__traceback__))





def _summarize_exception_stack(e: BaseException) -> str:

    

    causes = [e]

    while e.__cause__ is not None:

        causes.append(e.__cause__)

        e = e.__cause__

    return (

        "\n\n## Exception summary\n\n"

        + "⬆️\n".join([f"{type(e)}: {e}\n" for e in reversed(causes)])

        + "\n(Refer to the full stack trace above for more information.)"

    )





def _format_exceptions_for_all_strategies(

    results: list[_capture_strategies.Result],

) -> str:

    

    return "\n".join(

        [

            f"# ⚠️ Errors from strategy '{result.strategy}': -----------------------\n\n"

            f"{_format_exception(result.exception)}\n"

            for result in results

            if result.exception is not None

        ]

    )





def exported_program_to_ir(

    exported_program: torch.export.ExportedProgram,

    *,

    registry: _registration.ONNXRegistry | None = None,

    lower: Literal["at_conversion", "none"] = "at_conversion",

) -> ir.Model:

    

    if registry is None:

        registry = _registration.ONNXRegistry.from_torchlib()

    if lower != "none":

        exported_program = _prepare_exported_program_for_export(

            exported_program, registry=registry

        )

    return _exported_program_to_onnx_program(

        exported_program, registry=registry, lower=lower

    ).model





def _prepare_exported_program_for_export(

    exported_program: torch.export.ExportedProgram,

    *,

    registry: _registration.ONNXRegistry,

) -> torch.export.ExportedProgram:

    



                                                                 

    exported_program = _fx_passes.decompose_with_registry(exported_program, registry)



    graph_module = exported_program.graph_module

                                           

    _fx_passes.insert_type_promotion_nodes(graph_module)

    graph_module = _fx_passes.remove_assertion_nodes(graph_module)

                                                     

    exported_program._graph_module = graph_module

    return exported_program





def _get_scope_name(scoped_name: str) -> tuple[str, str]:

    

    if "." in scoped_name:

        scope, name = scoped_name.rsplit(".", 1)

    else:

        scope, name = "", scoped_name

    return scope, name





def _exported_program_to_onnx_program(

    exported_program: torch.export.ExportedProgram,

    *,

    registry: _registration.ONNXRegistry,

    lower: Literal["at_conversion", "none"] = "at_conversion",

) -> _onnx_program.ONNXProgram:

    

    model = ir.Model(

        graph=ir.Graph(

            [],

            [],

            nodes=[],

                                                                                      

            name="main_graph",

            metadata_props={

                "pkg.torch.export.ExportedProgram.graph_signature": str(

                    exported_program.graph_signature

                ),

                "pkg.torch.export.ExportedProgram.range_constraints": str(

                    exported_program.range_constraints

                ),

            },

        ),

        ir_version=_constants.ONNX_IR_VERSION,

        producer_name="pytorch",

        producer_version=torch.__version__,

    )



                                                                                                    

                                                          

    scoped_subgraphs: dict[str, dict[str, ir.Function]] = {}

    values = None



                                                                

                                                                                             

    module: torch.fx.GraphModule

                                                                                      

                                            

    for name, module in reversed(

        tuple(exported_program.graph_module.named_modules(remove_duplicate=False))

    ):

                                                                          

        owned_graphs = scoped_subgraphs.setdefault(name, {})

        fx_graph = module.graph



        graph_like: ir.Graph | ir.Function

        if name == "":

                        

            graph_like = model.graph

        else:

            function_name = name.replace(".", "__")

                                                                           

            func = ir.Function(

                domain=_constants.LOCAL_FUNCTION_DOMAIN,

                name=function_name,

                graph=ir.Graph((), (), nodes=()),

                attributes=(),

            )

                                                             

            scope, subgraph_name = _get_scope_name(name)

            scoped_subgraphs.setdefault(scope, {})[subgraph_name] = func

            model.functions[func.identifier()] = func

            graph_like = func



        values = _translate_fx_graph(

            fx_graph,

            model,

            graph_like=graph_like,

            owned_graphs=owned_graphs,

            lower=lower,

            registry=registry,

        )



    assert name == "", "The last module processed should be the root module"

    assert values is not None



                                                                            

                                             

    model.graph.inputs.clear()

    model.graph.outputs.clear()



                                                                 

                                                                                

                                                                                         

    user_inputs = [

        spec

        for spec in exported_program.graph_signature.input_specs

        if spec.kind == graph_signature.InputKind.USER_INPUT

    ]

    non_user_inputs = [

        spec

        for spec in exported_program.graph_signature.input_specs

        if spec.kind != graph_signature.InputKind.USER_INPUT

    ]



    for spec in itertools.chain(user_inputs, non_user_inputs):

                                                                   

        if isinstance(spec.arg, graph_signature.ConstantArgument):

            logger.debug("Skipping constant argument %s", spec.arg)

            continue

        value_name = spec.arg.name

        input_kind = spec.kind

        persistent = spec.persistent

        value = values[value_name]



        assert not isinstance(value, Sequence), (

            f"Input '{value_name}' should not be a sequence. This is unexpected."

        )



        value.metadata_props["pkg.torch.export.graph_signature.InputSpec.kind"] = (

            input_kind.name

        )

        value.metadata_props[

            "pkg.torch.export.graph_signature.InputSpec.persistent"

        ] = str(persistent)



        if input_kind == graph_signature.InputKind.USER_INPUT:

                                               

                                                                                     

            model.graph.inputs.append(value)

        else:

            model.graph.initializers[value_name] = value



                                                                         

    user_outputs = [

        spec

        for spec in exported_program.graph_signature.output_specs

        if spec.kind == graph_signature.OutputKind.USER_OUTPUT

    ]

    non_user_outputs = [

        spec

        for spec in exported_program.graph_signature.output_specs

        if spec.kind != graph_signature.OutputKind.USER_OUTPUT

    ]

    for spec in itertools.chain(user_outputs, non_user_outputs):

        if isinstance(spec.arg, graph_signature.ConstantArgument):

            logger.warning("Skipping constant argument %s", spec.arg)

            continue

        value_name = spec.arg.name

        output_kind = spec.kind

        value = values[value_name]



        if not isinstance(value, (ir.Value, Sequence)):

            raise TypeError(

                f"Output '{value_name}' should be an ir.Value. Actual type is '{type(value)}': {value!r}. "

                "This may be due to an incorrect implementation of the ONNX function that produced this output."

            )



                                                                                       

        _values = (value,) if not isinstance(value, Sequence) else value



        if len(_values) > 1:

            logger.warning(

                "Model output '%s' has multiple values: %s (output spec: %s). Please make sure this is expected.",

                value_name,

                _values,

                spec,

            )



        for value in _values:

            value.metadata_props["pkg.torch.export.graph_signature.OutputSpec.kind"] = (

                output_kind.name

            )

            if output_kind == graph_signature.OutputKind.USER_OUTPUT:

                model.graph.outputs.append(value)



                                                          

    for name, param_name in itertools.chain(

        exported_program.graph_signature.inputs_to_parameters.items(),

        exported_program.graph_signature.inputs_to_buffers.items(),

        exported_program.graph_signature.inputs_to_lifted_tensor_constants.items(),

    ):

        initializer = model.graph.initializers.pop(name)

        initializer.name = param_name

                                                                                  

                           

        initializer.metadata_props["pkg.torch.onnx.original_node_name"] = name

        model.graph.initializers[param_name] = initializer



                                      

                                                                  

                                                                          

                                                  

    for name, torch_tensor in itertools.chain(

        exported_program.named_parameters(),

        exported_program.named_buffers(),

        exported_program.constants.items(),

    ):

        initializer = model.graph.initializers.get(name)                            

        if initializer is None:

            logger.warning("Tensor '%s' is not one of the initializers", name)

            continue

        if not isinstance(torch_tensor, torch.Tensor):

            raise NotImplementedError(

                f"Tensor '{name}' should be a torch.Tensor. Actual type is '{type(torch_tensor)}': {torch_tensor!r}. "

                "This is unexpected and not yet supported."

            )

        ir_tensor = TorchTensor(torch_tensor, name=name)

        initializer.const_value = ir_tensor

        _set_shape_type(

            initializer,

            torch_tensor,

            complex_to_float=lower != "none",

        )



                                                                      



                                        

    _ir_passes.add_torchlib_common_imports(model)



                                                

    _ir_passes.add_opset_imports(model)



    return _onnx_program.ONNXProgram(model, exported_program)





def _verbose_printer(verbose: bool | None) -> Callable[..., None]:

    

    if verbose is False:

        return lambda *_, **__: None

    return lambda *args, **kwargs: print("[torch.onnx]", *args, **kwargs)





@_flags.set_onnx_exporting_flag

def export(

    model: torch.nn.Module

    | torch.export.ExportedProgram

    | torch.fx.GraphModule

    | torch.jit.ScriptModule

    | torch.jit.ScriptFunction,

    args: tuple[Any, ...] = (),

    kwargs: dict[str, Any] | None = None,

    *,

    registry: _registration.ONNXRegistry | None = None,

    dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,

    input_names: Sequence[str] | None = None,

    output_names: Sequence[str] | None = None,

    report: bool = False,

    verify: bool = False,

    profile: bool = False,

    dump_exported_program: bool = False,

    artifacts_dir: str | os.PathLike = ".",

    verbose: bool | None = None,

) -> _onnx_program.ONNXProgram:

    

                                           

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")

    profiler = _maybe_start_profiler(profile)



                                                         

    artifacts_dir = pathlib.Path(artifacts_dir)

    if report or profile or dump_exported_program:

        artifacts_dir.mkdir(parents=True, exist_ok=True)



    verbose_print = _verbose_printer(verbose)

    export_status = _reporting.ExportStatus()

    failed_results: list[_capture_strategies.Result] = []



    program: torch.export.ExportedProgram | None = None

    capture_strategy: str | None = None

                                                                                                      

    if isinstance(model, torch.export.ExportedProgram):

                                                                                                

                       

        program = model

                                                         

        export_status.torch_export_non_strict = True

    else:

                                                    

                                                                     

                                                                                     

        result: _capture_strategies.Result | None = None

        for strategy_class in _capture_strategies.CAPTURE_STRATEGIES:

            strategy = strategy_class(                          

                verbose=verbose is not False,                         

                dump=dump_exported_program,

                artifacts_dir=artifacts_dir,

                timestamp=timestamp,

            )

            result = strategy(model, args, kwargs, dynamic_shapes=dynamic_shapes)



                               

            if strategy_class is _capture_strategies.TorchExportNonStrictStrategy:

                export_status.torch_export_non_strict = result.success

            elif strategy_class is _capture_strategies.TorchExportStrictStrategy:

                export_status.torch_export_strict = result.success



            if result.exception is not None:

                failed_results.append(result)

            if result.success:

                assert result.exported_program is not None

                program = result.exported_program

                break



        assert result is not None

        capture_strategy = result.strategy

        if result.exported_program is None:

                                                                                       

            profile_result = _maybe_stop_profiler_and_get_result(profiler)



            if report:

                report_path = artifacts_dir / _reporting.construct_report_file_name(

                    timestamp, export_status

                )



                try:

                    _reporting.create_torch_export_error_report(

                        report_path,

                        _format_exceptions_for_all_strategies(failed_results),

                        export_status=export_status,

                        profile_result=profile_result,

                    )

                except Exception as e_report:

                    verbose_print(

                        f"Failed to save error report due to an error: {e_report}"

                    )

            else:

                report_path = None



            first_error = failed_results[0].exception

            assert first_error is not None



                                                                                       

                                                                                       

                                                                                   

                                                     

            raise _errors.TorchExportError(

                _STEP_ONE_ERROR_MESSAGE

                + (

                    f"\nError report has been saved to '{report_path}'."

                    if report

                    else ""

                )

                + _summarize_exception_stack(first_error)

            ) from first_error



    assert program is not None



    if dump_exported_program:

        verbose_print("Dumping ExportedProgram because `dump_exported_program=True`...")

        program_path = artifacts_dir / f"onnx_export_{timestamp}.pt2"

        try:

            torch.export.save(program, program_path)

        except Exception as e:

            verbose_print(f"Failed to save ExportedProgram due to an error: {e}")

        else:

            verbose_print(f"ExportedProgram has been saved to '{program_path}'.")



                                                                            

    verbose_print("Run decomposition...")



    try:

                                          

        if registry is None:

            registry = _registration.ONNXRegistry.from_torchlib()



                                                                                     

        decomposed_program = _prepare_exported_program_for_export(

            program, registry=registry

        )

    except Exception as e:

        export_status.decomposition = False

        verbose_print("Run decomposition... ❌")

        profile_result = _maybe_stop_profiler_and_get_result(profiler)



        if report:

            report_path = artifacts_dir / _reporting.construct_report_file_name(

                timestamp, export_status

            )



                                                      

            try:

                _reporting.create_onnx_export_report(

                    report_path,

                    f"{_format_exceptions_for_all_strategies(failed_results)}\n\n{_format_exception(e)}",

                    program,

                    export_status=export_status,

                    profile_result=profile_result,

                    registry=registry,

                )

            except Exception:

                logger.exception("Failed to save report due to an error.")

        else:

            report_path = None



        raise _errors.ConversionError(

            _STEP_TWO_ERROR_MESSAGE

            + (f"\nError report has been saved to '{report_path}'." if report else "")

            + _summarize_exception_stack(e)

        ) from e

    else:

        export_status.decomposition = True

        verbose_print("Run decomposition... ✅")



                                                                              

    verbose_print("Translate the graph into ONNX...")

    if report or profile:

        pre_decomp_unique_ops, post_decomp_unique_ops = _analysis.compare_ops(

            program, decomposed_program

        )

    else:

        pre_decomp_unique_ops = None

        post_decomp_unique_ops = None



    try:

                                                       

        onnx_program = _exported_program_to_onnx_program(

            decomposed_program, registry=registry

        )

                                                                                            

        onnx_program._capture_strategy = capture_strategy



                             

        if input_names:

            _ir_passes.rename_inputs(onnx_program.model, input_names)

        if output_names:

            _ir_passes.rename_outputs(onnx_program.model, output_names)



        export_status.onnx_translation = True

        verbose_print("Translate the graph into ONNX... ✅")

    except Exception as e:

        export_status.onnx_translation = False

        verbose_print("Translate the graph into ONNX... ❌")

        profile_result = _maybe_stop_profiler_and_get_result(profiler)



        if report:

            report_path = artifacts_dir / _reporting.construct_report_file_name(

                timestamp, export_status

            )



            try:

                assert pre_decomp_unique_ops is not None

                assert post_decomp_unique_ops is not None



                                                          

                _reporting.create_onnx_export_report(

                    report_path,

                    f"{_format_exceptions_for_all_strategies(failed_results)}\n\n{_format_exception(e)}",

                    decomposed_program,

                    decomp_comparison=_reporting.format_decomp_comparison(

                        pre_decomp_unique_ops, post_decomp_unique_ops

                    ),

                    export_status=export_status,

                    profile_result=profile_result,

                    registry=registry,

                )

                verbose_print(f"Export report has been saved to '{report_path}'.")

            except Exception:

                logger.exception("Failed to save report due to an error.")

        else:

            report_path = None



        raise _errors.ConversionError(

            _STEP_THREE_ERROR_MESSAGE

            + (f"\nError report has been saved to '{report_path}'." if report else "")

            + _summarize_exception_stack(e)

        ) from e



    profile_result = _maybe_stop_profiler_and_get_result(profiler)



    assert onnx_program.exported_program is not None



    if not verify:

                                                 

        if report:

            try:

                assert pre_decomp_unique_ops is not None

                assert post_decomp_unique_ops is not None

                report_path = artifacts_dir / _reporting.construct_report_file_name(

                    timestamp, export_status

                )

                _reporting.create_onnx_export_report(

                    report_path,

                    "No errors"

                    if not failed_results

                    else _format_exceptions_for_all_strategies(failed_results),

                    onnx_program.exported_program,

                    decomp_comparison=_reporting.format_decomp_comparison(

                        pre_decomp_unique_ops, post_decomp_unique_ops

                    ),

                    export_status=export_status,

                    profile_result=profile_result,

                    model=onnx_program.model,

                    registry=registry,

                )

                verbose_print(f"Export report has been saved to '{report_path}'.")

            except Exception:

                logger.exception("Failed to save report due to an error.")

        elif profile and profile_result is not None:

            verbose_print("Profile result:")

            verbose_print(profile_result)

        return onnx_program



                                                                  

    try:

        verbose_print("Check the ONNX model...")

        onnxscript_apis.check_model(onnx_program.model)

        export_status.onnx_checker = True

        verbose_print("Check the ONNX model... ✅")

    except Exception as e:

        export_status.onnx_checker = False

        verbose_print("Check the ONNX model... ❌")

        if report:

            try:

                assert pre_decomp_unique_ops is not None

                assert post_decomp_unique_ops is not None

                report_path = artifacts_dir / _reporting.construct_report_file_name(

                    timestamp, export_status

                )

                _reporting.create_onnx_export_report(

                    report_path,

                    f"{_format_exceptions_for_all_strategies(failed_results)}\n\n{_format_exception(e)}",

                    onnx_program.exported_program,

                    decomp_comparison=_reporting.format_decomp_comparison(

                        pre_decomp_unique_ops, post_decomp_unique_ops

                    ),

                    export_status=export_status,

                    profile_result=profile_result,

                    model=onnx_program.model,

                    registry=registry,

                )

                verbose_print(f"Export report has been saved to '{report_path}'.")

            except Exception:

                logger.exception("Failed to save report due to an error.")

        logger.warning(

            "Conversion successful but the ONNX model fails ONNX checker. "              

            "Please create an issue "

            f"in the PyTorch GitHub repository against the {_BLUE}*onnx*{_END} component and "

            "attach the full error stack as well as reproduction scripts. ",

            exc_info=e,

        )

        return onnx_program



                                                               

    try:

        verbose_print("Execute the model with ONNX Runtime...")

        verification_results = _verification.verify_onnx_program(onnx_program)

        verbose_print("Execute the model with ONNX Runtime... ✅")

        export_status.onnx_runtime = True

        onnx_runtime_error_message = None

    except Exception as e:

        verbose_print("Execute the model with ONNX Runtime... ❌")

        export_status.onnx_runtime = False

        onnx_runtime_error_message = _format_exception(e)

        verification_message = None



    else:

                                                          

        verbose_print("Verify output accuracy...")

        export_status.output_accuracy = True

        for verification_result in verification_results:

                                                                     

            if verification_result.max_abs_diff >= 5e-3:

                logger.warning(

                    "Output '%s' has a large absolute difference of %f. ",

                    verification_result.name,

                    verification_result.max_abs_diff,

                )

                export_status.output_accuracy = False

            if verification_result.max_rel_diff >= 1e-1:

                logger.warning(

                    "Output '%s' has a large relative difference of %f. ",

                    verification_result.name,

                    verification_result.max_rel_diff,

                )

                export_status.output_accuracy = False

        if export_status.output_accuracy:

            verbose_print("Verify output accuracy... ✅")

        else:

            verbose_print("Verify output accuracy... ❌")

        verification_message = _reporting.format_verification_infos(

            verification_results

        )



    if report:

        try:

            assert pre_decomp_unique_ops is not None

            assert post_decomp_unique_ops is not None



            traceback_lines = []

            if failed_results:

                traceback_lines.append(

                    _format_exceptions_for_all_strategies(failed_results)

                )

            if onnx_runtime_error_message:

                traceback_lines.append("# ⚠️ ONNX Runtime error -----------------------")

                traceback_lines.append(onnx_runtime_error_message)

            if not traceback_lines:

                traceback_lines.append("No errors")



            report_path = artifacts_dir / _reporting.construct_report_file_name(

                timestamp, export_status

            )

            _reporting.create_onnx_export_report(

                report_path,

                "\n\n".join(traceback_lines),

                onnx_program.exported_program,

                profile_result=profile_result,

                export_status=export_status,

                decomp_comparison=_reporting.format_decomp_comparison(

                    pre_decomp_unique_ops, post_decomp_unique_ops

                ),

                model=onnx_program.model,

                registry=registry,

                verification_result=verification_message,

            )

            verbose_print(f"Export report has been saved to '{report_path}'.")

        except Exception:

            logger.exception("Failed to save report due to an error.")



                                                               

    onnx_program.release()

    return onnx_program

