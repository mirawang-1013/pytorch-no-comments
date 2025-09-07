                          

import re

from typing import Callable



import torch

from torch import Tensor





__all__: list[str] = []





class _CodeParser:

    def __init__(self, code_string: str):

        optional_ws = r"\s*"

        required_ws = r"\s+"

        template_params = r"(?P<template_params>\<.+\>)"

        return_type = r"(?P<return_type>\w+)"

        function_name = r"(?P<function_name>\w+)"

        function_params = r"(?P<function_params>\(.+\))"

        function_body = r"(?P<function_body>\{.+\})"



        pattern = (

            optional_ws

            + "template"

            + optional_ws

            + template_params

            + optional_ws

            + return_type

            + required_ws

            + function_name

            + optional_ws

            + function_params

            + optional_ws

            + function_body

            + optional_ws

        )



        result = re.match(

            pattern, code_string, re.DOTALL

        )                                 



        if result is None:

            raise Exception(                

                f"Couldn't parse code, please check correctness:\n {code_string}"

            )



        self.template_params = result["template_params"]

        self.return_type = result["return_type"]

        self.function_name = result["function_name"]

        self.function_params = result["function_params"]

        self.function_body = result["function_body"]





class _JittedFunction:

    def __init__(

        self, code_string: str, return_by_ref: bool, num_outputs: int, **kwargs

    ):

        self.code_string = code_string



        assert return_by_ref or num_outputs == 1, (

            "Return by value only works for single output. "

        )

        self.return_by_ref = return_by_ref

        self.num_outputs = num_outputs



        parsed_code = _CodeParser(code_string)

        self.kernel_name = parsed_code.function_name



        self.kwargs_dict = kwargs

        self.is_cuda_available = torch.cuda.is_available()



    def __call__(self, *tensors: Tensor, **kwargs):

                                                                    

                                                                            

        assert self.is_cuda_available, (

            "Jiterator is only supported on CUDA and ROCm GPUs, none are available."

        )



        assert len(tensors) <= 8, "jiterator only supports up to 8 tensor inputs."



        expanded_kwargs = self.kwargs_dict.copy()

        for key, value in kwargs.items():

            if key in self.kwargs_dict:

                expanded_kwargs[key] = value

            else:

                raise KeyError(f"{key} is not declared in function definition")



        return torch._C._cuda_jiterator_compile_and_launch_kernel(

            self.code_string,

            self.kernel_name,

            self.return_by_ref,

            self.num_outputs,

            tensors,

            expanded_kwargs,

        )





def _create_jit_fn(code_string: str, **kwargs) -> Callable:

    

    return _JittedFunction(code_string, return_by_ref=False, num_outputs=1, **kwargs)





def _create_multi_output_jit_fn(

    code_string: str, num_outputs: int, **kwargs

) -> Callable:

    

    return _JittedFunction(

        code_string, return_by_ref=True, num_outputs=num_outputs, **kwargs

    )

