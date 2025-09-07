



from __future__ import annotations





__all__ = ["assert_onnx_program"]



from typing import Any, Literal, TYPE_CHECKING



import torch

from torch.utils import _pytree





if TYPE_CHECKING:

    from torch.onnx._internal.exporter import _onnx_program





def assert_onnx_program(

    program: _onnx_program.ONNXProgram,

    *,

    rtol: float | None = None,

    atol: float | None = None,

    args: tuple[Any, ...] | None = None,

    kwargs: dict[str, Any] | None = None,

    strategy: str | None = "TorchExportNonStrictStrategy",

    backend: Literal["onnxruntime", "reference"] = "onnxruntime",

) -> None:

    

    if strategy is not None:

        if program._capture_strategy != strategy:

            raise ValueError(

                f"Expected strategy '{strategy}' is used to capture the exported program, "

                f"but got '{program._capture_strategy}'."

            )

    exported_program = program.exported_program

    if exported_program is None:

        raise ValueError(

            "The ONNXProgram does not contain an ExportedProgram. "

            "To verify the ONNX program, initialize ONNXProgram with an ExportedProgram, "

            "or assign the ExportedProgram to the ONNXProgram.exported_program attribute."

        )

    if args is None and kwargs is None:

                                                                             

        if exported_program.example_inputs is None:

            raise ValueError(

                "No example inputs provided and the exported_program does not contain example inputs. "

                "Please provide arguments to verify the ONNX program."

            )

        args, kwargs = exported_program.example_inputs

    if args is None:

        args = ()

    if kwargs is None:

        kwargs = {}

    torch_module = exported_program.module()

    torch_outputs, _ = _pytree.tree_flatten(torch_module(*args, **kwargs))

                                                                                                       

    torch_outputs_adapted = []

    for output in torch_outputs:

                                                                   

        if output is None:

            continue

        if not isinstance(output, torch.Tensor):

            torch_outputs_adapted.append(torch.tensor(output))

        elif torch.is_complex(output):

            torch_outputs_adapted.append(torch.view_as_real(output))

        else:

            torch_outputs_adapted.append(output)



                                                         

    if backend == "onnxruntime":

        onnx_outputs = program(*args, **kwargs)

    elif backend == "reference":

        onnx_outputs = program.call_reference(*args, **kwargs)

    else:

        raise ValueError(

            f"Unsupported backend '{backend}'. Supported backends are 'onnxruntime' and 'reference'."

        )



                                                                  

    torch.testing.assert_close(

        tuple(onnx_outputs),

        tuple(torch_outputs_adapted),

        rtol=rtol,

        atol=atol,

        equal_nan=True,

        check_device=False,

    )

