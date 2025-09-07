import os

import shutil

import unittest

import warnings

from collections import namedtuple



import torch

import torch.testing._internal.common_nn as common_nn

import torch.utils.cpp_extension

from torch.testing._internal.common_cuda import TEST_CUDA





                                                                            

                                                              

                                                                                        

TorchNNModuleTestParams = namedtuple(

    "TorchNNModuleTestParams",

    [

                                         

        "module_name",

                                                                                

        "module_variant_name",

                                                                             

                                                                                              

        "test_instance",

                                                                                   

                                                                        

                                                                      

                                                                                        

                                

        "cpp_constructor_args",

                                                         

                                                                                           

               

             

                      

                                             

                                               

                               

                          

           

             

           

        "arg_dict",

                                                                                  

                       

        "has_parity",

                              

        "device",

                                                                                          

        "cpp_tmp_folder",

    ],

)



                                                                            

                                                              

                                                                                        

TorchNNFunctionalTestParams = namedtuple(

    "TorchNNFunctionalTestParams",

    [

                                                          

        "functional_name",

                                                                                      

        "functional_variant_name",

                                                                             

                                                                                              

        "test_instance",

                                                                                       

                                         

                                                                                                       

                                                                                                                

        "cpp_function_call",

                                                              

                                                                                           

               

             

                      

                                             

                                               

                               

                          

           

             

           

        "arg_dict",

                                                                                      

                       

        "has_parity",

                              

        "device",

                                                                                          

        "cpp_tmp_folder",

    ],

)



CppArg = namedtuple("CppArg", ["name", "value"])



TORCH_NN_COMMON_TEST_HARNESS = """
#include <torch/script.h>

void write_ivalue_to_file(const torch::IValue& ivalue, const std::string& file_path) {
    auto bytes = torch::jit::pickle_save(ivalue);
    std::ofstream fout(file_path, std::ios::out | std::ios::binary);
    fout.write(bytes.data(), bytes.size());
    fout.close();
}

c10::Dict<std::string, torch::Tensor> load_dict_from_file(const std::string& file_path) {
    c10::Dict<std::string, torch::Tensor> arg_dict;
    auto arg_dict_module = torch::jit::load(file_path);
    for (const auto& p : arg_dict_module.named_buffers(/*recurse=*/false)) {
        arg_dict.insert(p.name, p.value);
    }
    return arg_dict;
}

// Generates rand tensor with non-equal values. This ensures that duplicate
// values won't be causing test failure for modules like MaxPooling.
// size should be small, otherwise randperm fails / long overflows.
torch::Tensor _rand_tensor_non_equal(torch::IntArrayRef size) {
    int64_t total = 1;
    for (int64_t elem : size) {
        total *= elem;
    }
    return torch::randperm(total).view(size).to(torch::kDouble);
}
"""





def compile_cpp_code_inline(name, cpp_sources, functions):

    cpp_module = torch.utils.cpp_extension.load_inline(

        name=name,

        cpp_sources=cpp_sources,

        extra_cflags=[

            "-g"

        ],                                                                

        functions=functions,

        verbose=False,

    )

    return cpp_module





def compute_temp_file_path(cpp_tmp_folder, variant_name, file_suffix):

    return os.path.join(cpp_tmp_folder, f"{variant_name}_{file_suffix}.pt")





def is_torch_nn_functional_test(test_params_dict):

    return "wrap_functional" in str(test_params_dict.get("constructor", ""))





def convert_to_list(python_input):

    if isinstance(python_input, torch.Tensor):

        return [python_input]

    else:

        return list(python_input)





def set_python_tensors_requires_grad(python_tensors):

    return [

        tensor.requires_grad_(True) if tensor.dtype != torch.long else tensor

        for tensor in python_tensors

    ]





def move_python_tensors_to_device(python_tensors, device):

    return [tensor.to(device) for tensor in python_tensors]





def has_test(unit_test_class, test_name):

    return hasattr(unit_test_class, test_name)





def add_test(unit_test_class, test_name, test_fn):

    if has_test(unit_test_class, test_name):

        raise RuntimeError("Found two tests with the same name: " + test_name)

    setattr(unit_test_class, test_name, test_fn)





def set_cpp_tensors_requires_grad(cpp_tensor_stmts, python_tensors):

    assert len(cpp_tensor_stmts) == len(python_tensors)

    return [

        f"{tensor_stmt}.requires_grad_(true)"

        if tensor.dtype != torch.long

        else tensor_stmt

        for tensor_stmt, (_, tensor) in zip(cpp_tensor_stmts, python_tensors)

    ]





def move_cpp_tensors_to_device(cpp_tensor_stmts, device):

    return [f'{tensor_stmt}.to("{device}")' for tensor_stmt in cpp_tensor_stmts]





def is_criterion_test(test_instance):

    return isinstance(test_instance, common_nn.CriterionTest)





                                       

                                                                                       

                                                                                     

 

                                                                               

     

                                                                                 

                                 

                                                                 

                                            

    

                              

         

         

   

     

def compute_cpp_args_construction_stmts_and_forward_arg_symbols(test_params):

    device = test_params.device

    cpp_forward_args_symbols = []



    def add_cpp_forward_args(args):

        args_stmts = []

        for arg_name, _ in args:

            args_stmts.append(f'auto {arg_name} = arg_dict.at("{arg_name}")')

            cpp_forward_args_symbols.append(arg_name)

        return args_stmts



    cpp_forward_input_args_stmts = set_cpp_tensors_requires_grad(

        move_cpp_tensors_to_device(

            add_cpp_forward_args(test_params.arg_dict["input"]), device

        ),

        test_params.arg_dict["input"],

    )

    cpp_forward_target_args_stmts = move_cpp_tensors_to_device(

        add_cpp_forward_args(test_params.arg_dict["target"]), device

    )

    cpp_forward_extra_args_stmts = move_cpp_tensors_to_device(

        add_cpp_forward_args(test_params.arg_dict["extra_args"]), device

    )



                                              

    cpp_other_args_stmts = []

    for arg_name, _ in test_params.arg_dict["other"]:

        cpp_other_args_stmts.append(f'auto {arg_name} = arg_dict.at("{arg_name}")')

    cpp_other_args_stmts = move_cpp_tensors_to_device(cpp_other_args_stmts, device)



    cpp_args_construction_stmts = (

        cpp_forward_input_args_stmts

        + cpp_forward_target_args_stmts

        + cpp_forward_extra_args_stmts

        + cpp_other_args_stmts

    )



    return cpp_args_construction_stmts, cpp_forward_args_symbols





def serialize_arg_dict_as_script_module(arg_dict):

    arg_dict_flat = dict(

        arg_dict["input"]

        + arg_dict["target"]

        + arg_dict["extra_args"]

        + arg_dict["other"]

    )

    arg_dict_module = torch.nn.Module()

    for arg_name, arg_value in arg_dict_flat.items():

        assert isinstance(arg_value, torch.Tensor)

        arg_dict_module.register_buffer(arg_name, arg_value)



    return torch.jit.script(arg_dict_module)





                                                                                                     

                                       

 

                                                    

 

                                    

                                                                                                                         

 

              

     

                                       

                                            

                              

                  

                                               

                                      

                                                               

                                                                                             

                                                       

                                                    

                                                                 

                                                               

                                                            

                                                                         

                                                                        

                                                                                          

       

     

def compute_arg_dict(test_params_dict, test_instance):

    arg_dict = {

        "input": [],

        "target": [],

        "extra_args": [],

        "other": [],

    }



    def put_args_into_arg_dict(arg_type, arg_type_prefix, args):

        for i, arg in enumerate(args):

            arg_dict[arg_type].append(CppArg(name=arg_type_prefix + str(i), value=arg))



    put_args_into_arg_dict("input", "i", convert_to_list(test_instance._get_input()))

    if is_criterion_test(test_instance):

        put_args_into_arg_dict(

            "target", "t", convert_to_list(test_instance._get_target())

        )

    if test_instance.extra_args:

        put_args_into_arg_dict(

            "extra_args", "e", convert_to_list(test_instance.extra_args)

        )



    cpp_var_map = test_params_dict.get("cpp_var_map", {})

    for arg_name, arg_value in cpp_var_map.items():

        if isinstance(arg_value, str):

            if arg_value == "_get_input()":

                arg_dict["other"].append(

                    CppArg(name=arg_name, value=test_instance._get_input())

                )

            else:

                raise RuntimeError(

                    f"`{arg_name}` has unsupported string value: {arg_value}"

                )

        elif isinstance(arg_value, torch.Tensor):

            arg_dict["other"].append(CppArg(name=arg_name, value=arg_value))

        else:

            raise RuntimeError(f"`{arg_name}` has unsupported value: {arg_value}")



    return arg_dict





def decorate_test_fn(test_fn, test_cuda, has_impl_parity, device):

    if device == "cuda":

        test_fn = unittest.skipIf(not TEST_CUDA, "CUDA unavailable")(test_fn)

        test_fn = unittest.skipIf(not test_cuda, "Excluded from CUDA tests")(test_fn)



                                                                               

                                                                               

                       

    if not has_impl_parity:

        test_fn = unittest.expectedFailure(test_fn)



    return test_fn





MESSAGE_HOW_TO_FIX_CPP_PARITY_TEST_FAILURE = """
What should I do when C++ API parity test is failing?

- If you are changing the implementation of an existing `torch.nn` module / `torch.nn.functional` function:
Answer: Ideally you should also change the C++ API implementation for that module / function
(you can start by searching for the module / function name in `torch/csrc/api/` folder).

- If you are adding a new test for an existing `torch.nn` module / `torch.nn.functional` function:
Answer: Ideally you should fix the C++ API implementation for that module / function
to exactly match the Python API implementation (you can start by searching for the module /
function name in `torch/csrc/api/` folder).

- If you are adding a test for a *new* `torch.nn` module / `torch.nn.functional` function:
Answer: Ideally you should add the corresponding C++ API implementation for that module / function,
and it should exactly match the Python API implementation. (We have done a large effort on this
which is tracked at https://github.com/pytorch/pytorch/issues/25883.)

However, if any of the above is proven to be too complicated, you can just add
`test_cpp_api_parity=False` to any failing test in `torch/testing/_internal/common_nn.py`,
and the C++ API parity test will be skipped accordingly. Note that you should
also file an issue when you do this.

For more details on how to add a C++ API parity test, please see:
NOTE [How to check NN module / functional API parity between Python and C++ frontends]
"""





def generate_error_msg(name, cpp_value, python_value):

    return (

        f"Parity test failed: {name} in C++ has value: {cpp_value}, "

        f"which does not match the corresponding value in Python: {python_value}.\n{MESSAGE_HOW_TO_FIX_CPP_PARITY_TEST_FAILURE}"

    )





def try_remove_folder(folder_path):

    if os.path.exists(folder_path):

                                                                                       

        try:

            shutil.rmtree(folder_path)

        except Exception as e:

            warnings.warn(

                f"Non-blocking folder removal fails with the following error:\n{str(e)}"

            )

