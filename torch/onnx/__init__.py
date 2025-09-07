                          

from __future__ import annotations





__all__ = [

             

    "errors",

    "ops",

    "symbolic_helper",

    "utils",

                

    "symbolic_opset7",

    "symbolic_opset8",

    "symbolic_opset9",

    "symbolic_opset10",

    "symbolic_opset11",

    "symbolic_opset12",

    "symbolic_opset13",

    "symbolic_opset14",

    "symbolic_opset15",

    "symbolic_opset16",

    "symbolic_opset17",

    "symbolic_opset18",

    "symbolic_opset19",

    "symbolic_opset20",

           

    "OperatorExportTypes",

    "TrainingMode",

    "TensorProtoDataType",

    "JitScalarType",

                      

    "export",

    "is_in_onnx_export",

    "select_model_mode_for_export",

    "register_custom_op_symbolic",

    "unregister_custom_op_symbolic",

                

    "OnnxExporterError",

    "ONNXProgram",

]



from typing import Any, Callable, TYPE_CHECKING

from typing_extensions import deprecated



import torch

from torch._C import _onnx as _C_onnx

from torch._C._onnx import OperatorExportTypes, TensorProtoDataType, TrainingMode



from ._internal.exporter._onnx_program import ONNXProgram

from ._type_utils import JitScalarType

from .errors import OnnxExporterError

from .utils import (

    _run_symbolic_function,

    _run_symbolic_method,

    register_custom_op_symbolic,

    select_model_mode_for_export,

    unregister_custom_op_symbolic,

)





from . import (                                                                    

    errors,

    ops,

    symbolic_helper,

    symbolic_opset7,

    symbolic_opset8,

    symbolic_opset9,

    symbolic_opset10,

    symbolic_opset11,

    symbolic_opset12,

    symbolic_opset13,

    symbolic_opset14,

    symbolic_opset15,

    symbolic_opset16,

    symbolic_opset17,

    symbolic_opset18,

    symbolic_opset19,

    symbolic_opset20,

    utils,

)





if TYPE_CHECKING:

    import os

    from collections.abc import Collection, Mapping, Sequence



                                         

JitScalarType.__module__ = "torch.onnx"

ONNXProgram.__module__ = "torch.onnx"

OnnxExporterError.__module__ = "torch.onnx"



producer_name = "pytorch"

producer_version = _C_onnx.PRODUCER_VERSION





def export(

    model: torch.nn.Module

    | torch.export.ExportedProgram

    | torch.jit.ScriptModule

    | torch.jit.ScriptFunction,

    args: tuple[Any, ...] = (),

    f: str | os.PathLike | None = None,

    *,

    kwargs: dict[str, Any] | None = None,

    export_params: bool = True,

    verbose: bool | None = None,

    input_names: Sequence[str] | None = None,

    output_names: Sequence[str] | None = None,

    opset_version: int | None = None,

    dynamic_axes: Mapping[str, Mapping[int, str]]

    | Mapping[str, Sequence[int]]

    | None = None,

    keep_initializers_as_inputs: bool = False,

    dynamo: bool = False,

                         

    external_data: bool = True,

    dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,

    custom_translation_table: dict[Callable, Callable | Sequence[Callable]]

    | None = None,

    report: bool = False,

    optimize: bool = True,

    verify: bool = False,

    profile: bool = False,

    dump_exported_program: bool = False,

    artifacts_dir: str | os.PathLike = ".",

    fallback: bool = False,

                        

    training: _C_onnx.TrainingMode = _C_onnx.TrainingMode.EVAL,

    operator_export_type: _C_onnx.OperatorExportTypes = _C_onnx.OperatorExportTypes.ONNX,

    do_constant_folding: bool = True,

    custom_opsets: Mapping[str, int] | None = None,

    export_modules_as_functions: bool | Collection[type[torch.nn.Module]] = False,

    autograd_inlining: bool = True,

) -> ONNXProgram | None:

    

    if dynamo is True or isinstance(model, torch.export.ExportedProgram):

        from torch.onnx._internal.exporter import _compat



        if isinstance(args, torch.Tensor):

            args = (args,)

                                                                 

        legacy_export_kwargs = {

            "training": training,

            "operator_export_type": operator_export_type,

            "do_constant_folding": do_constant_folding,

            "custom_opsets": custom_opsets,

            "export_modules_as_functions": export_modules_as_functions,

            "autograd_inlining": autograd_inlining,

        }



        return _compat.export_compat(

            model,

            args,

            f,

            kwargs=kwargs,

            export_params=export_params,

            verbose=verbose,

            input_names=input_names,

            output_names=output_names,

            opset_version=opset_version,

            custom_translation_table=custom_translation_table,

            dynamic_axes=dynamic_axes,

            keep_initializers_as_inputs=keep_initializers_as_inputs,

            external_data=external_data,

            dynamic_shapes=dynamic_shapes,

            report=report,

            optimize=optimize,

            verify=verify,

            profile=profile,

            dump_exported_program=dump_exported_program,

            artifacts_dir=artifacts_dir,

            fallback=fallback,

            legacy_export_kwargs=legacy_export_kwargs,

        )

    else:

        import warnings



        from torch.onnx.utils import export



        warnings.warn(

            "You are using the legacy TorchScript-based ONNX export. Starting in PyTorch 2.9, "

            "the new torch.export-based ONNX exporter will be the default. To switch now, set "

            "dynamo=True in torch.onnx.export. This new exporter supports features like exporting "

            "LLMs with DynamicCache. We encourage you to try it and share feedback to help improve "

            "the experience. Learn more about the new export logic: "

            "https://pytorch.org/docs/stable/onnx_dynamo.html. For exporting control flow: "

            "https://pytorch.org/tutorials/beginner/onnx/export_control_flow_model_to_onnx_tutorial.html.",

            category=DeprecationWarning,

            stacklevel=2,

        )



        if dynamic_shapes:

            raise ValueError(

                "The exporter only supports dynamic shapes "

                "through parameter dynamic_axes when dynamo=False."

            )



        export(

            model,

            args,

            f,                          

            kwargs=kwargs,

            export_params=export_params,

            verbose=verbose is True,

            input_names=input_names,

            output_names=output_names,

            opset_version=opset_version,

            dynamic_axes=dynamic_axes,

            keep_initializers_as_inputs=keep_initializers_as_inputs,

            training=training,

            operator_export_type=operator_export_type,

            do_constant_folding=do_constant_folding,

            custom_opsets=custom_opsets,

            export_modules_as_functions=export_modules_as_functions,

            autograd_inlining=autograd_inlining,

        )

        return None





def is_in_onnx_export() -> bool:

    

    from torch.onnx._globals import GLOBALS

    from torch.onnx._internal.exporter import _flags



    return GLOBALS.in_onnx_export or _flags._is_onnx_exporting

