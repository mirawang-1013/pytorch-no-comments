                          

                                                      

from __future__ import annotations





__all__ = ["ONNXProgram"]



import contextlib

import copy

import gc

import logging

import os

import tempfile

import textwrap

import warnings

from collections.abc import Sequence

from typing import Any, Callable, TYPE_CHECKING



import torch

from torch.onnx._internal._lazy_import import onnx, onnxscript_apis, onnxscript_ir as ir

from torch.onnx._internal.exporter import _dynamic_shapes, _ir_passes

from torch.utils import _pytree





                                                                                         

                                                  



if TYPE_CHECKING:

    import numpy as np

    import onnxruntime as ort



_LARGE_MODEL_THRESHOLD = 1536 * 1024 * 1024          

_NP_UNSUPPORTED_DTYPES_8BIT = frozenset(

    {

        torch.float8_e4m3fn,

        torch.float8_e4m3fnuz,

        torch.float8_e5m2,

        torch.float8_e5m2fnuz,

    }

)



logger = logging.getLogger(__name__)





def _ort_session_initializer(model: str | bytes) -> ort.InferenceSession:

    

    import onnxruntime as ort



    session_options = ort.SessionOptions()

    session_options.log_severity_level = 3            

    possible_providers = (

        "CUDAExecutionProvider",

        "CPUExecutionProvider",

    )

    available_providers = set(ort.get_available_providers())

    providers = [

        provider for provider in possible_providers if provider in available_providers

    ]

    return ort.InferenceSession(

        model, providers=providers, sess_options=session_options

    )





def _count_initializer_size(graph: ir.Graph) -> int:

    

    return sum(

        v.const_value.nbytes

        for v in graph.initializers.values()

        if v.const_value is not None

    )





@contextlib.contextmanager

def _set_graph_outputs(

    graph: ir.Graph,

    outputs: list[ir.Value],

):

    

    original_outputs = list(graph.outputs)

    graph.outputs.clear()

    graph.outputs.extend(outputs)

    try:

        yield

    finally:

        graph.outputs.clear()

        graph.outputs.extend(original_outputs)





def _create_value_mapping(graph: ir.Graph) -> dict[str, ir.Value]:

    

    values: dict[str, ir.Value] = {}

    values.update(graph.initializers)

                                                                         

    for input in graph.inputs:

        if not input.name:

            continue

        values[input.name] = input

    for node in graph:

        for value in node.outputs:

            if not value.name:

                continue

            values[value.name] = value

    return values





def _to_numpy_array(input: torch.Tensor | int | float | str | bool) -> np.ndarray:

    if isinstance(input, (int, float, str, bool)):

        return ir.tensor(input).numpy()



    from torch.onnx._internal.exporter import _core



    return _core.TorchTensor(input).numpy()





def _from_numpy_array(array: np.ndarray) -> torch.Tensor:

    

    import ml_dtypes

    import numpy as np



    if array.dtype == ml_dtypes.bfloat16:

        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)

    if array.dtype == ml_dtypes.float8_e4m3fn:

        return torch.from_numpy(array.view(np.uint8)).view(torch.float8_e4m3fn)

    if array.dtype == ml_dtypes.float8_e4m3fnuz:

        return torch.from_numpy(array.view(np.uint8)).view(torch.float8_e4m3fnuz)

    if array.dtype == ml_dtypes.float8_e5m2:

        return torch.from_numpy(array.view(np.uint8)).view(torch.float8_e5m2)

    if array.dtype == ml_dtypes.float8_e5m2fnuz:

        return torch.from_numpy(array.view(np.uint8)).view(torch.float8_e5m2fnuz)

    return torch.from_numpy(array)





def _to_ort_value(input: torch.Tensor | int | float | str | bool) -> ort.OrtValue:

    

    import numpy as np

    import onnxruntime as ort



    from torch.onnx._internal.exporter import _core



    if isinstance(input, (int, float, str, bool)):

                                           

        dtype_mapping = {

            int: np.int64,

            float: np.float32,

        }

        dtype = dtype_mapping.get(type(input), None)

        return ort.OrtValue.ortvalue_from_numpy(np.array(input, dtype=dtype))



    if input.dtype == torch.bfloat16 or input.dtype in _NP_UNSUPPORTED_DTYPES_8BIT:

        if hasattr(ort.OrtValue, "ortvalue_from_numpy_with_onnx_type"):

                                                      

            if input.dtype == torch.bfloat16:

                uint_type = torch.uint16

            else:

                uint_type = torch.uint8

            onnx_type = _core.torch_dtype_to_onnx_dtype(input.dtype)

                                                           

            input = input.contiguous()

            return ort.OrtValue.ortvalue_from_numpy_with_onnx_type(

                input.view(uint_type).numpy(force=True), onnx_element_type=onnx_type

            )

        raise RuntimeError(

            f"Failed to convert tensor of type '{input.dtype}' to OrtValue. "

            "Please ensure that ONNX Runtime is built with DLPack support or is the latest version"

        )

                                                             

    return ort.OrtValue.ortvalue_from_numpy(input.numpy(force=True))





def _from_ort_value(value: ort.OrtValue) -> torch.Tensor:

    if value.element_type() in (

        ir.DataType.BFLOAT16,

        ir.DataType.FLOAT8E4M3FN,

        ir.DataType.FLOAT8E4M3FNUZ,

        ir.DataType.FLOAT8E5M2,

        ir.DataType.FLOAT8E5M2FNUZ,

    ):

                                                  

        try:

            return torch.from_dlpack(value._get_c_value())

        except Exception as e:

            raise RuntimeError(

                "Failed to convert OrtValue to torch.Tensor. "

                "Please ensure that ONNX Runtime is built with DLPack support or is the latest version"

            ) from e

    return torch.from_numpy(value.numpy())





class ONNXProgram:

    



    def __init__(

        self, model: ir.Model, exported_program: torch.export.ExportedProgram | None

    ):

        

        self.model: ir.Model = model

        self.exported_program = exported_program

        self._inference_session: ort.InferenceSession | None = None

        self._tempdir: tempfile.TemporaryDirectory | None = None

                                                       

        self._capture_strategy: str | None = None



    def __repr__(self) -> str:

        return f"""\
ONNXProgram(
    model=
{textwrap.indent(str(self.model), " " * 8)}
    ,
    exported_program=
{textwrap.indent(str(self.exported_program), " " * 8)}
)
"""



    def __call__(self, *args, **kwargs) -> Sequence[torch.Tensor]:

        

        import onnxruntime as ort



        flatten_args = _process_args(args, kwargs)



        if self._inference_session is None:

            self.initialize_inference_session()



        assert self._inference_session is not None



        ort_input = {

            k.name: _to_ort_value(v)

            for k, v in zip(self.model.graph.inputs, flatten_args)

        }

        run_options = ort.RunOptions()

        run_options.log_severity_level = 3            

        logger.debug("Running the inference session with %s arguments.", len(ort_input))

        outputs = self._inference_session.run_with_ort_values(

            None, ort_input, run_options=run_options

        )

        logger.debug("Inference session run completed.")

        return tuple(_from_ort_value(output) for output in outputs)



    def call_reference(self, *args, **kwargs) -> Sequence[torch.Tensor]:

        

        import onnx.reference



        evaluator = onnx.reference.ReferenceEvaluator(self.model_proto)



        flatten_args = _process_args(args, kwargs)

        ref_input = {

            k.name: _to_numpy_array(v)

            for k, v in zip(self.model.graph.inputs, flatten_args)

        }

        outputs = evaluator.run(None, ref_input)                          

        assert isinstance(outputs, Sequence)

        return tuple(_from_numpy_array(output) for output in outputs)



    def compute_values(

        self, value_names: Sequence[str], args=(), kwargs=None

    ) -> Sequence[torch.Tensor]:

        

        if kwargs is None:

            kwargs = {}

        self.release()

        values = _create_value_mapping(self.model.graph)

        for name in value_names:

            if name not in values:

                raise ValueError(

                    f"Value '{name}' not found in the model. "

                    "Please provide a valid value name."

                )

        temporary_outputs = [values[name] for name in value_names]

        with _set_graph_outputs(self.model.graph, temporary_outputs):

            try:

                result = self(*args, **kwargs)

            finally:

                self.release()

        return result



    @property

    def model_proto(self) -> onnx.ModelProto:

        

        return ir.serde.serialize_model(self.model)



    def optimize(self) -> None:

        

        self.model = onnxscript_apis.optimize(self.model)



    def save(

        self,

        destination: str | os.PathLike,

        *,

        include_initializers: bool = True,

        keep_initializers_as_inputs: bool = False,

        external_data: bool | None = None,

    ):

        

        original_initializers = copy.copy(self.model.graph.initializers)

        original_inputs = copy.copy(self.model.graph.inputs)



                                           

        if not include_initializers:

            self.model.graph.initializers.clear()

        if keep_initializers_as_inputs:

            self.model.graph.inputs.extend(original_initializers.values())                          



        try:

                                    

            if (

                external_data

                or _count_initializer_size(self.model.graph) > _LARGE_MODEL_THRESHOLD

            ):

                onnxscript_apis.save_model_with_external_data(self.model, destination)

            else:

                ir.save(self.model, destination)

        finally:

                                             

            if not include_initializers:

                self.model.graph.initializers.update(original_initializers)

            if keep_initializers_as_inputs:

                self.model.graph.inputs.clear()

                self.model.graph.inputs.extend(original_inputs)



    def apply_weights(self, state_dict: dict[str, torch.Tensor]) -> None:

        

        from torch.onnx._internal.exporter import _core



        for name, tensor in state_dict.items():

            if name in self.model.graph.initializers:

                self.model.graph.initializers[name].const_value = _core.TorchTensor(

                    tensor, name

                )

            else:

                warnings.warn(

                    f"Weight '{name}' not found in the model. Skipped applying.",

                    category=torch.onnx.errors.OnnxExporterWarning,

                    stacklevel=1,

                )



    def initialize_inference_session(

        self,

        initializer: Callable[

            [str | bytes], ort.InferenceSession

        ] = _ort_session_initializer,

    ) -> None:

        

                                                              

        logger.debug("Initializing the inference session.")

        if (

            byte_size := _count_initializer_size(self.model.graph)

        ) > _LARGE_MODEL_THRESHOLD:

            logger.debug("The model initializers is larger than 1.5GB (%s).", byte_size)

                                                             

            self._tempdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

            model_path = os.path.join(self._tempdir.name, "model.onnx")

            self.save(model_path, external_data=True)

            model = model_path

        else:

            model = self.model_proto.SerializeToString()                            



        self._inference_session = initializer(model)

        logger.debug("Inference session initialized.")



    def release(self) -> None:

        

                                                                                   

        if self._inference_session is not None:

            self._inference_session = None

        gc.collect()

        if self._tempdir is not None:

            self._tempdir.cleanup()

            self._tempdir = None



    def _rename_dynamic_axes(

        self,

        dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any],

    ) -> None:

        

        rename_mapping = _dynamic_shapes.create_rename_mapping(

            self.model.graph.inputs, dynamic_shapes

        )

        _ir_passes.rename_axis(self.model, rename_mapping)





def _process_args(args, kwargs) -> tuple[torch.Tensor, ...]:

    

    args = _flatten_inputs(args, kwargs)

    args = _remove_none_from_inputs(args)

    args = _convert_complex_to_real_representation(args)

    return args





def _flatten_inputs(model_args, model_kwargs):

    flattened_args, _ = _pytree.tree_flatten((model_args, model_kwargs))

    return flattened_args





def _remove_none_from_inputs(model_args):

    return tuple(arg for arg in model_args if arg is not None)





def _convert_complex_to_real_representation(model_args):

    

    return tuple(

        torch.view_as_real(arg.resolve_conj())

        if isinstance(arg, torch.Tensor) and arg.is_complex()

        else arg

        for arg in model_args

    )

