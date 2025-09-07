



                          

                                     

from __future__ import annotations



import copy

import inspect

import logging

from collections.abc import Iterable, Mapping, Sequence

from typing import Any, TYPE_CHECKING, Union



import onnxscript

from onnxscript import evaluator, ir

from onnxscript.ir import convenience as ir_convenience



import torch

from torch.onnx._internal.exporter import _errors, _schemas, _tensors





if TYPE_CHECKING:

    import onnx





logger = logging.getLogger(__name__)



ValidAttributeType = Union[

    ir.TensorProtocol, int, float, bool, str, Sequence[int], Sequence[float], None

]



AllowedArgType = Union[

    ir.Value, Sequence[Union[ir.Value, ValidAttributeType]], ValidAttributeType

]





                                                                                  

def _construct_named_inputs_and_attrs(

    signature: _schemas.OpSignature,

    args: Sequence[AllowedArgType],

    kwargs: Mapping[str, AllowedArgType],

) -> tuple[dict[str, AllowedArgType], dict[str, ValidAttributeType]]:

    

                                                                                                     

                                                                      

                                                                                                              

                                

                                                    

    named_inputs: dict[str, Any] = {}

    named_attrs: dict[str, Any] = {}

    reversed_args_stack = list(reversed(args))

    for param in signature.params:

        if isinstance(param, _schemas.Parameter):

                           

            if reversed_args_stack:

                                                        

                if param.variadic:

                                               

                    named_inputs[param.name] = tuple(args)

                    reversed_args_stack.clear()

                else:

                    named_inputs[param.name] = reversed_args_stack.pop()                            

            elif param.name in kwargs:

                named_inputs[param.name] = kwargs[param.name]                            

            elif param.required:

                raise ValueError(

                    f"Required parameter '{param.name}' is not provided. "

                    f"Signature: {signature}. Args: {args}. Kwargs: {kwargs}."

                )

            else:

                logger.debug(

                    "Optional parameter '%s' is not provided. Added as None. Signature: %s",

                    param.name,

                    signature,

                )

                named_inputs[param.name] = None                            

        else:

                               

            attribute: ValidAttributeType | ir.Attr

            assert isinstance(param, _schemas.AttributeParameter), (

                f"Expected AttributeParameter, got {type(param)}"

            )

            if reversed_args_stack:

                                                        

                attribute = reversed_args_stack.pop()                            

            elif param.name in kwargs:

                attribute = kwargs[param.name]                            

            elif param.default is not None:

                attribute = param.default

            else:

                attribute = None



            if attribute is None:

                if param.required:

                    raise ValueError(

                        f"Required attribute '{param.name}' is not provided. "

                        f"Signature: {signature}. Args: {args}. Kwargs: {kwargs}."

                    )

                else:

                    logger.debug(

                        "Optional attribute '%s' is None. Dropped. Signature: %s",

                        param.name,

                        signature,

                    )

                    continue



            if isinstance(attribute, ir.Attr):

                                                                                                

                attr_copied = copy.copy(attribute)

                                                                                                                

                attr_copied.name = param.name

                attribute = attr_copied



            if isinstance(attribute, int) and param.type == ir.AttributeType.FLOAT:

                                                                                   

                                                                             

                attribute = float(attribute)

            named_attrs[param.name] = attribute

    return named_inputs, named_attrs                              





def _resolve_parameter_dtypes(

    signature: _schemas.OpSignature, named_inputs: Mapping[str, AllowedArgType]

) -> Mapping[_schemas.TypeConstraintParam, ir.TypeProtocol]:

    

                                                          

                                        

                                                             

                                                       

                                                                       

    type_binding = {}

    for name, arg in named_inputs.items():

        param = signature.params_map[name]

        assert isinstance(param, _schemas.Parameter), (

            f"Expected Parameter, got {type(param)}"

        )

        if isinstance(arg, (int, float, bool, str, Sequence, torch.Tensor)):

                                                                                              

            continue

        elif isinstance(arg, ir.Value):

            if arg.type is None:

                                                          

                continue

                                                                             

            assert arg.type is not None, f"Expected type to be set for {arg}"

                                                                     

            type_binding[param.type_constraint] = arg.type

    return type_binding





def _determine_input_dtype(

    param: _schemas.Parameter,

    arg: AllowedArgType,

    type_binding: Mapping[_schemas.TypeConstraintParam, ir.TypeProtocol],

) -> ir.DataType:

    

    if param.type_constraint in type_binding:

                                                            

        return type_binding[param.type_constraint].dtype

    if len(param.type_constraint.allowed_types) == 1:

                                                         

        return next(iter(param.type_constraint.allowed_types)).dtype



                                                                                              

                                                 

    if isinstance(arg, bool):

        return ir.DataType.BOOL

    if isinstance(arg, float):

        return ir.DataType.FLOAT

    if isinstance(arg, int):

        return ir.DataType.INT64

    if isinstance(arg, str):

        return ir.DataType.STRING

    if isinstance(arg, (ir.Tensor, ir.TensorProtocol)):

        return arg.dtype

    if isinstance(arg, complex):

        return ir.DataType.FLOAT

    if arg is None:

        return ir.DataType.UNDEFINED



                      

    if isinstance(arg, (tuple, list)):

        if len(arg) == 0:

                                                                                              

            return ir.DataType.INT64



                                                        

        for val in arg:

            if isinstance(val, ir.Value) and val.dtype is not None:

                return val.dtype



        if any(isinstance(val, float) for val in arg):

                                                         

            return ir.DataType.FLOAT

        elif any(isinstance(val, int) for val in arg):

                                                               

            return ir.DataType.INT64



    raise ValueError(

        f"Could not determine the dtype for the input '{param.name}'. "

        f"param={param}, arg={arg}, param_type_constraint={param.type_constraint}, "

        f"type_binding={type_binding}"

    )





def _allowed_types_are_sequence_types(allowed_types: Iterable[ir.TypeProtocol]) -> bool:

    

    return all(isinstance(t, ir.SequenceType) for t in allowed_types)





def _get_or_create_constant(

    constant_farm: dict[

        tuple[

            bool | int | float | str | tuple[int] | tuple[float],

            ir.DataType,

        ],

        ir.Value,

    ],

    arg: bool

    | int

    | float

    | str

    | tuple[int]

    | tuple[float]

    | tuple[bool]

    | list[int]

    | list[float]

    | list[bool],

    dtype: ir.DataType,

    opset: onnxscript.values.Opset,

) -> ir.Value:

                                             

    if isinstance(arg, complex):

                                               

        arg = (arg.real, arg.imag)



    if isinstance(arg, list):

                               

        arg = tuple(arg)                            



    constant_value = constant_farm.get((arg, dtype))                          

    if constant_value is None:

        constant_tensor = ir.tensor(value=arg, dtype=dtype)                          

        constant_value = opset.Constant(value=constant_tensor)

        constant_farm[(arg, dtype)] = constant_value                                

    return constant_value





def _process_python_constants(

    signature: _schemas.OpSignature,

    named_inputs: dict[str, AllowedArgType],

    type_binding: Mapping[_schemas.TypeConstraintParam, ir.TypeProtocol],

    constant_farm: dict[

        tuple[

            bool | int | float | str | tuple[int] | tuple[float],

            ir.DataType,

        ],

        ir.Value,

    ],

    opset: onnxscript.values.Opset,

) -> dict[str, ir.Value | None]:

    

                                                                                   

                            

                                                                       

                                                  

                                                  

                                                                 

                                                                                                               

                                                                       

    for name, arg in named_inputs.items():

        param = signature.params_map[name]

        assert isinstance(param, _schemas.Parameter), (

            f"Expected Parameter, got {type(param)}"

        )



        if isinstance(arg, ir.Value):

                                                                 

            continue



        if (

            isinstance(arg, Sequence)

            and len(arg) > 0

            and any(isinstance(val, ir.Value) for val in arg)

        ):

                                                                                         

                                                             

            continue

        if param.variadic:

                                                  

            continue

        if _allowed_types_are_sequence_types(param.type_constraint.allowed_types):

                                                  

            continue



        dtype = _determine_input_dtype(param, arg, type_binding)



        if arg is None:

            constant_value = None

        elif isinstance(arg, (ir.Tensor, ir.TensorProtocol)):

            constant_value = opset.Constant(value=arg)

        else:

                                       

            constant_value = _get_or_create_constant(constant_farm, arg, dtype, opset)                          



        named_inputs[param.name] = constant_value

    return named_inputs                              





def _reshape_to_1d_tensor(opset: onnxscript.values.Opset, arg: ir.Value) -> ir.Value:

    



    return opset.Reshape(

        arg, opset.Constant(value=ir.tensor([-1], dtype=ir.DataType.INT64))

    )





def _process_python_sequences(

    signature: _schemas.OpSignature,

    named_inputs: dict[str, AllowedArgType],

    type_binding: Mapping[_schemas.TypeConstraintParam, ir.TypeProtocol],

    constant_farm: dict[

        tuple[

            bool | int | float | str | ir.TensorProtocol | tuple[int] | tuple[float],

            ir.DataType,

        ],

        ir.Value,

    ],

    opset: onnxscript.values.Opset,

):

    

    for name, arg in named_inputs.items():

        param = signature.params_map[name]

        assert isinstance(param, _schemas.Parameter), (

            f"Expected Parameter, got {type(param)}"

        )



        if not isinstance(arg, (tuple, list)):

            continue



        if len(arg) == 0:

                                  

            continue



                                       

        if _allowed_types_are_sequence_types(param.type_constraint.allowed_types):

                                                

                                                                                          

                                       

            named_inputs[name] = opset.SequenceConstruct(*arg)

            continue



                            

                                                                                                  

                                   

                                                                   

        if param.variadic:

            if all(isinstance(val, ir.Value) for val in arg):

                                                                    

                continue



            dtype = _determine_input_dtype(param, arg, type_binding)

            new_args = []

            for val in arg:

                if isinstance(val, ir.Value):

                    new_args.append(val)

                else:

                    constant_tensor = ir.tensor(value=val, dtype=dtype)                          

                    constant_value = opset.Constant(value=constant_tensor)

                    new_args.append(constant_value)

            named_inputs[name] = new_args

            continue

        else:

                                                  

                                                                                    

                                                   

                                                      

            if all(isinstance(val, ir.Value) for val in arg):

                expanded_args = [_reshape_to_1d_tensor(opset, val) for val in arg]

                named_inputs[name] = opset.Concat(*expanded_args, axis=0)

                continue



            dtype = _determine_input_dtype(param, arg, type_binding)

            new_args = []

            for val in arg:

                if isinstance(val, ir.Value):

                    new_args.append(_reshape_to_1d_tensor(opset, val))

                elif val is None:

                                      

                    continue

                elif isinstance(val, (ir.Tensor, ir.TensorProtocol)):

                    new_args.append(

                        _reshape_to_1d_tensor(opset, opset.Constant(value=val))

                    )

                else:

                                                                              

                    assert isinstance(val, (bool, int, float)), (

                        f"Expected int or float, got {type(val)}"

                    )

                    new_args.append(

                        _get_or_create_constant(constant_farm, [val], dtype, opset)                          

                    )

            named_inputs[name] = opset.Concat(*new_args, axis=0)

            continue

    return named_inputs





def _determine_output_number(

    signature: _schemas.OpSignature, named_attrs: Mapping[str, ValidAttributeType]

) -> int:

    

    if signature.domain == "":

        if signature.name == "BatchNormalization":

            if not named_attrs.get("training_mode", 0):

                return 1

        if signature.name == "Split":

            num_outputs = named_attrs.get("num_outputs")

            if num_outputs is not None and isinstance(num_outputs, int):

                return num_outputs

            else:

                raise ValueError(

                    "Could not determine the number of outputs for Split. "

                    "num_outputs must be provided"

                )

    return len(signature.outputs)





def _construct_node(

    signature: _schemas.OpSignature,

    named_inputs: Mapping[str, ir.Value | None],

    named_attrs: Mapping[str, ValidAttributeType],

    opset: onnxscript.values.Opset,

    num_outputs: int,

) -> ir.Node:

    

    inputs: list[ir.Value | None] = []

                             

    for value in named_inputs.values():

        if isinstance(value, Sequence):

            inputs.extend(value)

        else:

            inputs.append(value)



                                                               

    for input in reversed(inputs):

        if input is not None:

            break

        inputs.pop()



                                              

    attributes = [

        attr

        for attr in ir_convenience.convert_attributes(named_attrs)

        if attr.value is not None

    ]

    outputs = [_tensors.SymbolicTensor(opset) for _ in range(num_outputs)]

    return ir.Node(

        signature.domain,

        signature.name,

        inputs=inputs,

        attributes=attributes,

        outputs=outputs,

        version=signature.opset_version,

    )





class OpRecorder(evaluator.Evaluator):

    



    def __init__(

        self, opset: onnxscript.values.Opset, constant_farm: dict[Any, ir.Value]

    ):

        self.nodes: list[ir.Node] = []

        self.opset = opset

        self.functions: dict[

            ir.OperatorIdentifier, onnxscript.OnnxFunction | ir.Function

        ] = {}

        self.constant_farm = constant_farm



    def _call_op(

        self,

        op_signature: _schemas.OpSignature,

        named_inputs: dict[str, AllowedArgType],

        named_attrs: dict[str, ValidAttributeType],

        num_outputs: int,

    ) -> Sequence[_tensors.SymbolicTensor]:

        

        type_binding = _resolve_parameter_dtypes(op_signature, named_inputs)

        try:

            converted_named_inputs = _process_python_constants(

                op_signature, named_inputs, type_binding, self.constant_farm, self.opset

            )

            converted_named_inputs = _process_python_sequences(

                op_signature,

                converted_named_inputs,                          

                type_binding,

                self.constant_farm,

                self.opset,

            )



        except Exception as e:

            raise _errors.GraphConstructionError(

                f"Error processing Python constants for operator '{op_signature.domain}::{op_signature.name}'. "

                f"named_inputs={named_inputs}, named_attrs={named_attrs}, opset={self.opset}, op_signature={op_signature}."

            ) from e



        try:

            self.nodes.append(

                node := _construct_node(

                    op_signature,

                    converted_named_inputs,

                    named_attrs,

                    self.opset,

                    num_outputs,

                )

            )

        except Exception as e:

            raise _errors.GraphConstructionError(

                f"Error constructing node for operator '{op_signature.domain}::{op_signature.name}'. "

                f"named_inputs={named_inputs}, converted_named_inputs={converted_named_inputs}, "

                f"named_attrs={named_attrs}, opset={self.opset}, op_signature={op_signature}."

            ) from e

        return node.outputs                              



    def eval(

        self,

        schema: onnx.defs.OpSchema,

        args: Sequence[AllowedArgType],                          

        kwargs: Mapping[str, AllowedArgType],

    ) -> _tensors.SymbolicTensor | Sequence[_tensors.SymbolicTensor]:

        try:

            op_signature = _schemas.OpSignature.from_opschema(schema)

            named_inputs, named_attrs = _construct_named_inputs_and_attrs(

                op_signature, args, kwargs

            )

                                            

            if schema.name == "CastLike":

                assert len(named_inputs) == 2

                                                                          

                src_input = named_inputs["input"]

                target_type = named_inputs["target_type"]



                if (

                    isinstance(src_input, ir.Value)

                    and isinstance(target_type, ir.Value)

                    and src_input.dtype is not None

                    and target_type.dtype is not None

                ):

                                          

                    if src_input.dtype == target_type.dtype:

                                                   

                        return src_input                              

                    else:

                                            

                        return self.opset.Cast(src_input, to=target_type.dtype)                                         



            num_outputs = _determine_output_number(op_signature, named_attrs)

            outputs = self._call_op(

                op_signature, named_inputs, named_attrs, num_outputs

            )

            if len(outputs) == 1:

                return outputs[0]

            return outputs

        except Exception as e:

            raise _errors.GraphConstructionError(

                f"Error calling operator '{schema.name}' with args {args} and kwargs {kwargs}."

            ) from e



    def eval_function(                          

        self,

        function: onnxscript.OnnxFunction,

        args: Sequence[AllowedArgType],

        kwargs: Mapping[str, AllowedArgType],

    ) -> _tensors.SymbolicTensor | Sequence[_tensors.SymbolicTensor] | bool | int:

        try:

                                                                               

                                                          

            if function.name == "IsScalar":

                if len(args) != 1:

                    raise TypeError(

                        f"Expected 1 positional argument for function '{function}', got {len(args)}."

                    )

                if isinstance(args[0], _tensors.SymbolicTensor):

                    if args[0].rank is not None:

                        return args[0].rank == 0

                    else:

                                                        

                        pass

                elif isinstance(args[0], Sequence):

                    return False

                else:

                                                  

                    return True

            if function.name == "Rank":

                if len(args) != 1:

                    raise TypeError(

                        f"Expected 1 positional argument for function '{function}', got {len(args)}."

                    )

                if isinstance(args[0], _tensors.SymbolicTensor):

                    if args[0].rank is not None:

                        return args[0].rank

                    else:

                                                        

                        pass

                elif isinstance(args[0], Sequence):

                    if all(isinstance(arg, (int, float)) for arg in args[0]):

                        return 1

                    else:

                                                        

                        pass

                else:

                                                  

                    return 0



                                                                                       

            if hasattr(function, "_pt_onnx_signature"):

                op_signature = function._pt_onnx_signature                              

            else:

                op_signature = _schemas.OpSignature.from_function(

                    function,

                    function.function_ir.domain,

                    function.name,

                    opset_version=function.opset.version,

                )

                function._pt_onnx_signature = op_signature                              



            named_inputs, named_attrs = _construct_named_inputs_and_attrs(

                op_signature, args, kwargs

            )



                                                                                

                                                                                                   

                                                                           

            if function.traceable:

                                                                                  

                                                                      

                named_attrs = {

                    name: attr.value if isinstance(attr, ir.Attr) else attr

                    for name, attr in named_attrs.items()

                }



                                                                               

                                                            

                type_binding = _resolve_parameter_dtypes(op_signature, named_inputs)

                try:

                                                                                                   

                                                      

                    converted_named_inputs = _process_python_constants(

                        op_signature,

                        named_inputs,

                        type_binding,

                        self.constant_farm,

                        self.opset,

                    )



                except Exception as e:

                    raise _errors.GraphConstructionError(

                        f"Error processing Python constants for operator '{op_signature.domain}::{op_signature.name}'. "

                        f"named_inputs={named_inputs}, named_attrs={named_attrs}, opset={self.opset}, op_signature={op_signature}."

                    ) from e



                return function.function(**converted_named_inputs, **named_attrs)



            outputs = self._call_op(

                op_signature,

                named_inputs,

                named_attrs,

                len(op_signature.outputs),

            )



            self.functions[(function.function_ir.domain, function.name, "")] = function

            if len(outputs) == 1:

                return outputs[0]

            return outputs

        except Exception as e:

            try:

                source_file = inspect.getsourcefile(function.function)

                _, lineno = inspect.getsourcelines(function.function)

            except Exception:

                source_file = lineno = None

            raise _errors.GraphConstructionError(

                f"Error calling function '{function.name}' with args {args} and kwargs {kwargs}."

                + f" The function is defined at '{source_file}:{lineno}'."

                if source_file

                else ""

            ) from e

