import logging

import os

import warnings

import zipfile

from collections.abc import Mapping

from typing import Any, Callable, Optional, Union

from typing_extensions import deprecated



import torch

import torch.utils._pytree as pytree

from torch.fx.passes.infra.pass_base import PassResult

from torch.types import FileLike





__all__ = [

    "AdditionalInputs",

    "Constraint",

    "CustomDecompTable",

    "default_decompositions",

    "Dim",

    "dims",

    "draft_export",

    "export_for_training",

    "export",

    "ExportBackwardSignature",

    "ExportedProgram",

    "ExportGraphSignature",

    "FlatArgsAdapter",

    "load",

    "ModuleCallEntry",

    "ModuleCallSignature",

    "register_dataclass",

    "save",

    "ShapesCollection",

    "unflatten",

    "UnflattenedModule",

]



                                                    

import torch.export.custom_ops



from .decomp_utils import CustomDecompTable

from .dynamic_shapes import AdditionalInputs, Constraint, Dim, dims, ShapesCollection

from .exported_program import (

    default_decompositions,

    ExportedProgram,

    ModuleCallEntry,

    ModuleCallSignature,

)

from .graph_signature import ExportBackwardSignature, ExportGraphSignature

from .unflatten import FlatArgsAdapter, unflatten, UnflattenedModule





PassType = Callable[[torch.fx.GraphModule], Optional[PassResult]]



log: logging.Logger = logging.getLogger(__name__)





@deprecated(

    "`torch.export.export_for_training` is deprecated and will be removed in PyTorch 2.10. "

    "Please use `torch.export.export` instead, which is functionally equivalent.",

    category=FutureWarning,

)

def export_for_training(

    mod: torch.nn.Module,

    args: tuple[Any, ...],

    kwargs: Optional[Mapping[str, Any]] = None,

    *,

    dynamic_shapes: Optional[Union[dict[str, Any], tuple[Any, ...], list[Any]]] = None,

    strict: bool = False,

    preserve_module_call_signature: tuple[str, ...] = (),

    prefer_deferred_runtime_asserts_over_guards: bool = False,

) -> ExportedProgram:

    

    from ._trace import _export_for_training



    if not isinstance(mod, torch.nn.Module):

        raise ValueError(

            f"Expected `mod` to be an instance of `torch.nn.Module`, got {type(mod)}."

        )

    if isinstance(mod, torch.jit.ScriptModule):

        raise ValueError(

            "Exporting a ScriptModule is not supported. "

            "Maybe try converting your ScriptModule to an ExportedProgram "

            "using `TS2EPConverter(mod, args, kwargs).convert()` instead."

        )

    return _export_for_training(

        mod,

        args,

        kwargs,

        dynamic_shapes,

        strict=strict,

        preserve_module_call_signature=preserve_module_call_signature,

        allow_complex_guards_as_runtime_asserts=prefer_deferred_runtime_asserts_over_guards,

    )





def export(

    mod: torch.nn.Module,

    args: tuple[Any, ...],

    kwargs: Optional[Mapping[str, Any]] = None,

    *,

    dynamic_shapes: Optional[Union[dict[str, Any], tuple[Any, ...], list[Any]]] = None,

    strict: bool = False,

    preserve_module_call_signature: tuple[str, ...] = (),

    prefer_deferred_runtime_asserts_over_guards: bool = False,

) -> ExportedProgram:

    

    from ._trace import _export



    if not isinstance(mod, torch.nn.Module):

        raise ValueError(

            f"Expected `mod` to be an instance of `torch.nn.Module`, got {type(mod)}."

        )

    if isinstance(mod, torch.jit.ScriptModule):

        raise ValueError(

            "Exporting a ScriptModule is not supported. "

            "Maybe try converting your ScriptModule to an ExportedProgram "

            "using `TS2EPConverter(mod, args, kwargs).convert()` instead."

        )



    try:

        return _export(

            mod,

            args,

            kwargs,

            dynamic_shapes,

            strict=strict,

            preserve_module_call_signature=preserve_module_call_signature,

            pre_dispatch=True,

            allow_complex_guards_as_runtime_asserts=prefer_deferred_runtime_asserts_over_guards,

        )

    except Exception as e:

        draft_export_msg = (

            "The error above occurred when calling torch.export.export. If you would "

            "like to view some more information about this error, and get a list "

            "of all other errors that may occur in your export call, you can "

            "replace your `export()` call with `draft_export()`."

        )



                                                                                

                                              

        if isinstance(

            e,

            (

                torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,

                torch._subclasses.fake_tensor.UnsupportedOperatorException,

                torch._dynamo.exc.UserError,

                torch.fx.experimental.symbolic_shapes.ConstraintViolationError,

            ),

        ):

            new_msg = str(e) + "\n\n" + draft_export_msg

            e.args = (new_msg,)

        elif isinstance(e, RuntimeError) and "no fake impl registered" in str(e):

            new_msg = str(e) + "\n\n" + draft_export_msg

            e.args = (new_msg,)

        raise e





DEFAULT_PICKLE_PROTOCOL = 2





def save(

    ep: ExportedProgram,

    f: FileLike,

    *,

    extra_files: Optional[dict[str, Any]] = None,

    opset_version: Optional[dict[str, int]] = None,

    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,

) -> None:

    

    if not isinstance(ep, ExportedProgram):

        raise TypeError(

            f"The 'ep' parameter must be an instance of 'ExportedProgram', got '{type(ep).__name__}' instead."

        )



    from torch.export.pt2_archive._package import package_pt2



    package_pt2(

        f,

        exported_programs={"model": ep},

        extra_files=extra_files,

        pickle_protocol=pickle_protocol,

        opset_version=opset_version,

    )





def load(

    f: FileLike,

    *,

    extra_files: Optional[dict[str, Any]] = None,

    expected_opset_version: Optional[dict[str, int]] = None,

) -> ExportedProgram:

    

    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)



    extra_files = extra_files or {}



    from torch.export.pt2_archive._package import load_pt2, PT2ArchiveContents



    try:

        pt2_contents = load_pt2(

            f,

            expected_opset_version=expected_opset_version,

        )

    except RuntimeError as e:

        log.warning("Ran into the following error when deserializing: %s", e)

        pt2_contents = PT2ArchiveContents({}, {}, {})



    if len(pt2_contents.exported_programs) > 0 or len(pt2_contents.extra_files) > 0:

        for k, v in pt2_contents.extra_files.items():

            extra_files[k] = v



        return pt2_contents.exported_programs["model"]



                                                                                                          

    with zipfile.ZipFile(f, "r") as zipf:

        if "version" not in zipf.namelist():

            raise RuntimeError(

                "We ran into an error when deserializing the saved file. "

                "Please check the warnings above for possible errors. "

            )



        log.warning(

            "Trying to deserialize for the older format. This version of file is "

            "deprecated. Please generate a new pt2 saved file."

        )



                           

        version = zipf.read("version").decode().split(".")

        from torch._export.serde.schema import (

            SCHEMA_VERSION,                                                 

        )



        assert len(version) == len(SCHEMA_VERSION), (

            "Version in the saved file has incorrect length, double check if the file is generated by torch.export.save()"

        )

        if version[0] != str(SCHEMA_VERSION[0]):

            raise RuntimeError(

                f"Serialized version {version} does not match our current "

                f"schema version {SCHEMA_VERSION}."

            )



        from torch._export.serde.serialize import deserialize, SerializedArtifact



                                                                        



        serialized_exported_program: Optional[bytes] = None

        serialized_state_dict: Optional[bytes] = None

        serialized_constants: Optional[bytes] = None

        serialized_example_inputs: Optional[bytes] = None



        for file_info in zipf.infolist():

            file_content = zipf.read(file_info.filename)



            if file_info.filename == "serialized_exported_program.json":

                serialized_exported_program = file_content

            elif file_info.filename == "serialized_state_dict.json":

                warnings.warn("This version of file is deprecated")

                serialized_state_dict = file_content

            elif file_info.filename == "serialized_constants.json":

                warnings.warn("This version of file is deprecated")

                serialized_constants = file_content

            elif file_info.filename == "serialized_state_dict.pt":

                serialized_state_dict = file_content

            elif file_info.filename == "serialized_constants.pt":

                serialized_constants = file_content

            elif file_info.filename == "serialized_example_inputs.pt":

                serialized_example_inputs = file_content

            elif file_info.filename.startswith("extra_files"):

                filename = file_info.filename.split("/", 1)[1]

                extra_files[filename] = file_content.decode("utf-8")



        assert serialized_exported_program is not None

        assert serialized_state_dict is not None

        assert serialized_constants is not None

        assert serialized_example_inputs is not None

        artifact: SerializedArtifact = SerializedArtifact(

            serialized_exported_program,

            serialized_state_dict,

            serialized_constants,

            serialized_example_inputs,

        )



                                     

        ep = deserialize(artifact, expected_opset_version)



        return ep





def draft_export(

    mod: torch.nn.Module,

    args: tuple[Any, ...],

    kwargs: Optional[Mapping[str, Any]] = None,

    *,

    dynamic_shapes: Optional[Union[dict[str, Any], tuple[Any, ...], list[Any]]] = None,

    preserve_module_call_signature: tuple[str, ...] = (),

    strict: bool = False,

) -> ExportedProgram:

    

    from ._draft_export import draft_export



    return draft_export(

        mod=mod,

        args=args,

        kwargs=kwargs,

        dynamic_shapes=dynamic_shapes,

        preserve_module_call_signature=preserve_module_call_signature,

        strict=strict,

    )





def register_dataclass(

    cls: type[Any],

    *,

    serialized_type_name: Optional[str] = None,

) -> None:

    

    pytree.register_dataclass(cls, serialized_type_name=serialized_type_name)

