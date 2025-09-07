from __future__ import annotations





__all__ = [

    "VerificationInfo",

    "verify_onnx_program",

]



import dataclasses

import logging

import math

from typing import Any, TYPE_CHECKING



import torch

from torch.utils import _pytree





if TYPE_CHECKING:

    from onnxscript import ir



    from torch.onnx._internal.exporter import _onnx_program





logger = logging.getLogger(__name__)





@dataclasses.dataclass

class VerificationInfo:

    



    name: str

    max_abs_diff: float

    max_rel_diff: float

    abs_diff_hist: tuple[torch.Tensor, torch.Tensor]

    rel_diff_hist: tuple[torch.Tensor, torch.Tensor]

    expected_dtype: torch.dtype

    actual_dtype: torch.dtype

                                                                                      

                                



    @classmethod

    def from_tensors(

        cls,

        name: str,

        expected: torch.Tensor | float | int | bool,

        actual: torch.Tensor | float | int | bool,

    ) -> VerificationInfo:

        

        if not isinstance(expected, torch.Tensor):

            expected = torch.tensor(expected)

        if not isinstance(actual, torch.Tensor):

            actual = torch.tensor(actual)



        max_abs_diff, max_rel_diff, abs_diff, rel_diff = _compare_tensors(

            expected, actual

        )

        bins = torch.tensor(

            [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10, 1000000],

            dtype=torch.float,

        )

        abs_diff_hist = torch.histogram(abs_diff.float(), bins=bins)

        rel_diff_hist = torch.histogram(rel_diff.float(), bins=bins)

        return cls(

            name=name,

            max_abs_diff=max_abs_diff,

            max_rel_diff=max_rel_diff,

            abs_diff_hist=abs_diff_hist,

            rel_diff_hist=rel_diff_hist,

            expected_dtype=expected.dtype,

            actual_dtype=actual.dtype,

        )



    def asdict(self) -> dict[str, Any]:

        

        return {

            "name": self.name,

            "max_abs_diff": self.max_abs_diff,

            "max_rel_diff": self.max_rel_diff,

            "abs_diff_hist": [

                self.abs_diff_hist[0].tolist(),

                self.abs_diff_hist[1].tolist(),

            ],

            "rel_diff_hist": [

                self.rel_diff_hist[0].tolist(),

                self.rel_diff_hist[1].tolist(),

            ],

            "expected_dtype": str(self.expected_dtype),

            "actual_dtype": str(self.actual_dtype),

        }





def _compare_tensors(

    expected: torch.Tensor,

    actual: torch.Tensor,

) -> tuple[float, float, torch.Tensor, torch.Tensor]:

                                     

    expected = expected.detach().cpu()

    actual = actual.detach().cpu()

    if expected.numel() == 0 or actual.numel() == 0:

        return math.inf, math.inf, torch.tensor(math.inf), torch.tensor(math.inf)

    if expected.dtype == torch.bool:

        expected = expected.to(torch.float32)

        actual = actual.to(torch.float32)

    if torch.is_complex(expected):

        expected = torch.view_as_real(expected)

    abs_diff = torch.abs(expected - actual)

    eps = 1e-7

    normalizer = torch.abs(expected) + eps

    rel_diff = abs_diff / normalizer



    max_absolute_difference = abs_diff.max().item()

    max_relative_difference = rel_diff.max().item()



    return max_absolute_difference, max_relative_difference, abs_diff, rel_diff





def verify_onnx_program(

    onnx_program: _onnx_program.ONNXProgram,

    args: tuple[Any, ...] | None = None,

    kwargs: dict[str, Any] | None = None,

    compare_intermediates: bool = False,

) -> list[VerificationInfo]:

    

    exported_program = onnx_program.exported_program

    if exported_program is None:

        raise ValueError(

            "The ONNX program does not contain an exported_program. "

            "Please provide an exported_program to verify the ONNX program."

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



                                                                   

    flat_args, _ = exported_program._get_flat_args_with_check(args, kwargs)



    if not compare_intermediates:

                                   

        torch_outputs, _ = _pytree.tree_flatten(

            exported_program.module()(*args, **kwargs)

        )

        onnx_outputs = onnx_program(*flat_args)

        results = []

        for torch_output, onnx_output, output_val in zip(

            torch_outputs, onnx_outputs, onnx_program.model.graph.outputs

        ):

            results.append(

                VerificationInfo.from_tensors(

                    name=str(output_val.name),

                    expected=torch_output,

                    actual=onnx_output,

                )

            )

        return results



                                                                     

                                                  

    interpreter = _VerificationInterpreter(onnx_program)

    interpreter.run(*flat_args)



    return interpreter.verification_infos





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





class _VerificationInterpreter(torch.fx.Interpreter):

    



    def __init__(self, onnx_program: torch.onnx.ONNXProgram) -> None:

        

        if onnx_program.exported_program is None:

            raise ValueError(

                "The ONNX program does not contain an exported_program. "

                "Please provide an exported_program to verify the ONNX program."

            )

        super().__init__(onnx_program.exported_program.module())

        self._onnx_program = onnx_program

        self._onnx_values = _create_value_mapping(onnx_program.model.graph)

        self._args: tuple[Any, ...] = ()

        self.verification_infos: list[VerificationInfo] = []



    def run(

        self,

        *args: Any,

        initial_env: dict[torch.fx.Node, Any] | None = None,

        enable_io_processing: bool = True,

    ) -> Any:

        

        self.verification_infos = []

        self._args = args

        return super().run(

            *args,

            initial_env=initial_env,

            enable_io_processing=enable_io_processing,

        )



    def run_node(self, n: torch.fx.Node) -> Any:

        result = super().run_node(n)

        if n.op != "call_function":

            return result

        node_name = n.name

        if node_name not in self._onnx_values:

            return result

        try:

            (onnx_result,) = self._onnx_program.compute_values([node_name], self._args)

        except Exception as e:

            logger.warning(

                "Failed to compute value for node %s: %s",

                node_name,

                e,

                exc_info=True,

            )

            return result

        info = VerificationInfo.from_tensors(

            name=node_name,

            expected=result,

            actual=onnx_result,

        )

        self.verification_infos.append(info)

        if info.max_abs_diff > 0.01 or info.max_rel_diff > 0.1:

            logger.warning(

                "Verification info for node %s: max_abs_diff: %s, max_rel_diff: %s",

                node_name,

                info.max_abs_diff,

                info.max_rel_diff,

            )

        else:

            logger.info(

                "Verification info for node %s: max_abs_diff: %s, max_rel_diff: %s",

                node_name,

                info.max_abs_diff,

                info.max_rel_diff,

            )

        return result

