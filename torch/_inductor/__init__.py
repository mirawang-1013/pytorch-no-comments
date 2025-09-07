                          

from __future__ import annotations



import io

import logging

import os

from typing import Any, IO, Literal, Optional, TYPE_CHECKING, Union



import torch.fx



from .standalone_compile import CompiledArtifact               





if TYPE_CHECKING:

    from torch._inductor.utils import InputType

    from torch.export import ExportedProgram

    from torch.export.pt2_archive._package import AOTICompiledModel

    from torch.export.pt2_archive._package_weights import Weights

    from torch.types import FileLike



__all__ = [

    "compile",

    "list_mode_options",

    "list_options",

    "cudagraph_mark_step_begin",

    "standalone_compile",

]





log = logging.getLogger(__name__)





def compile(

    gm: torch.fx.GraphModule,

    example_inputs: list[InputType],

    options: Optional[dict[str, Any]] = None,

):

    

    from .compile_fx import compile_fx



    return compile_fx(gm, example_inputs, config_patches=options)





def aoti_compile_and_package(

    exported_program: ExportedProgram,

    _deprecated_unused_args=None,

    _deprecated_unused_kwargs=None,

    *,

    package_path: Optional[FileLike] = None,

    inductor_configs: Optional[dict[str, Any]] = None,

) -> str:

    

    from torch.export import ExportedProgram



    from .debug import aot_inductor_minifier_wrapper



    if not isinstance(exported_program, ExportedProgram):

        raise ValueError("Only ExportedProgram is supported")



    if exported_program.example_inputs is None:

        raise RuntimeError(

            "exported_program.example_inputs is required to be set in order "

            "for AOTInductor compilation."

        )



    if _deprecated_unused_args is not None or _deprecated_unused_kwargs is not None:

        log.warning(

            "You no longer need to specify args/kwargs to aoti_compile_and_package "

            "as we can get this information from exported_program.example_inputs."

        )



    assert (

        package_path is None

        or (

            isinstance(package_path, (io.IOBase, IO))

            and package_path.writable()

            and package_path.seekable()

        )

        or (

            isinstance(package_path, (str, os.PathLike))

            and os.fspath(package_path).endswith(".pt2")

        )

    ), (

        f"Expect package path to be a file ending in .pt2, is None, or is a buffer. Instead got {package_path}"

    )



    inductor_configs = inductor_configs or {}

    inductor_configs["aot_inductor.package"] = True



    if inductor_configs.get("aot_inductor.output_path"):

        raise RuntimeError(

            "Please pass in a package path to aot_inductor_compile() instead "

            "of setting the aot_inductor.output_path config."

        )



                                                      

    return aot_inductor_minifier_wrapper(

        _aoti_compile_and_package_inner,

        exported_program,

        package_path=package_path,

        inductor_configs=inductor_configs,

    )





def _aoti_compile_and_package_inner(

    gm: torch.nn.Module,

                                     

    args: tuple[Any],

    kwargs: Optional[dict[str, Any]] = None,

    *,

    load_and_run: bool = False,

    check_accuracy: Optional[str] = None,

    package_path: Optional[Union[str, io.BytesIO]] = None,

    inductor_configs: Optional[dict[str, Any]] = None,

):

    



    if check_accuracy:

        assert kwargs is None or len(kwargs) == 0, (

            "when checking for accuracy, the inputs must have been flattened and kwargs is None"

        )



    from .package import package_aoti



    assert isinstance(gm, torch.fx.GraphModule)



    kwargs = kwargs or {}



    aoti_files = aot_compile(gm, args, kwargs, options=inductor_configs)

    assert isinstance(aoti_files, list)



    if package_path is None:

        path = [

            os.path.splitext(file)[0]

            for file in aoti_files

            if isinstance(file, str) and os.path.splitext(file)[1] == ".so"

        ]

        if len(path) == 0:

            path = [

                os.path.splitext(file)[0]

                for file in aoti_files

                if isinstance(file, str) and os.path.splitext(file)[1] == ".cpp"

            ]

        package_path = path[0] + ".pt2"



    res = package_aoti(package_path, aoti_files)

    assert res == package_path



    if load_and_run or check_accuracy:

        compiled_model = aoti_load_package(package_path)

        if check_accuracy:

            from torch._dynamo.debug_utils import AccuracyError, same_two_models



                                                                                    

                                                                                      

                                                                              

                        

            not_strict_accuracy = check_accuracy == "accuracy"

            if not same_two_models(

                gm,

                compiled_model,                          

                args,

                only_fwd=True,

                require_fp64=not_strict_accuracy,

                ignore_non_fp=not_strict_accuracy,

            ):

                raise AccuracyError("Bad accuracy detected")

        else:

            compiled_model(*args, **kwargs)



    return package_path





def aoti_load_package(

    path: FileLike, run_single_threaded: bool = False, device_index: int = -1

) -> AOTICompiledModel:

    

    from torch._inductor.package import load_package



    return load_package(

        path, run_single_threaded=run_single_threaded, device_index=device_index

    )





def aot_compile(

    gm: torch.fx.GraphModule,

    args: tuple[Any],

    kwargs: Optional[dict[str, Any]] = None,

    *,

    options: Optional[dict[str, Any]] = None,

) -> Union[str, list[Union[str, Weights]], torch.fx.GraphModule]:

    

    from .compile_fx import _aoti_flatten_inputs, compile_fx_aot



    flat_example_inputs, options = _aoti_flatten_inputs(

        gm, args, kwargs, options=options

    )

    from torch._export.utils import _compiling_state_context



    with _compiling_state_context():

        return compile_fx_aot(

            gm,

            flat_example_inputs,                          

            config_patches=options,

        )





def list_mode_options(

    mode: Optional[str] = None, dynamic: Optional[bool] = None

) -> dict[str, Any]:

    



    mode_options: dict[str, dict[str, bool]] = {

        "default": {},

                           

        "reduce-overhead": {

            "triton.cudagraphs": True,

        },

                             

        "max-autotune-no-cudagraphs": {

            "max_autotune": True,

            "coordinate_descent_tuning": True,

        },

                             

                           

        "max-autotune": {

            "max_autotune": True,

            "triton.cudagraphs": True,

            "coordinate_descent_tuning": True,

        },

    }

    try:

        return mode_options[mode] if mode else mode_options

    except KeyError as e:

        raise RuntimeError(

            f"Unrecognized mode={mode}, should be one of: {', '.join(mode_options.keys())}"

        ) from e





def list_options() -> list[str]:

    



    from torch._inductor import config



    current_config: dict[str, Any] = config.get_config_copy()



    return list(current_config.keys())





def cudagraph_mark_step_begin():

    

    from .cudagraph_trees import mark_step_begin



    mark_step_begin()





def standalone_compile(

    gm: torch.fx.GraphModule,

    example_inputs: list[InputType],

    *,

    dynamic_shapes: Literal[

        "from_example_inputs", "from_tracing_context", "from_graph"

    ] = "from_graph",

    options: Optional[dict[str, Any]] = None,

) -> CompiledArtifact:

    

    from .standalone_compile import standalone_compile



    options = options if options else {}

    return standalone_compile(

        gm, example_inputs, dynamic_shapes=dynamic_shapes, options=options

    )

