                          

import os



import torch

from torch.jit._serialization import validate_map_location





def _load_for_lite_interpreter(f, map_location=None):

    

    if isinstance(f, (str, os.PathLike)):

        if not os.path.exists(f):

            raise ValueError(f"The provided filename {f} does not exist")

        if os.path.isdir(f):

            raise ValueError(f"The provided filename {f} is a directory")



    map_location = validate_map_location(map_location)



    if isinstance(f, (str, os.PathLike)):

        cpp_module = torch._C._load_for_lite_interpreter(os.fspath(f), map_location)

    else:

        cpp_module = torch._C._load_for_lite_interpreter_from_buffer(

            f.read(), map_location

        )



    return LiteScriptModule(cpp_module)





class LiteScriptModule:

    def __init__(self, cpp_module):

        self._c = cpp_module

        super().__init__()



    def __call__(self, *input):

        return self._c.forward(input)



    def find_method(self, method_name):

        return self._c.find_method(method_name)



    def forward(self, *input):

        return self._c.forward(input)



    def run_method(self, method_name, *input):

        return self._c.run_method(method_name, input)





def _export_operator_list(module: LiteScriptModule):

    

    return torch._C._export_operator_list(module._c)





def _get_model_bytecode_version(f_input) -> int:

    

    if isinstance(f_input, (str, os.PathLike)):

        if not os.path.exists(f_input):

            raise ValueError(f"The provided filename {f_input} does not exist")

        if os.path.isdir(f_input):

            raise ValueError(f"The provided filename {f_input} is a directory")



    if isinstance(f_input, (str, os.PathLike)):

        return torch._C._get_model_bytecode_version(os.fspath(f_input))

    else:

        return torch._C._get_model_bytecode_version_from_buffer(f_input.read())





def _get_mobile_model_contained_types(f_input) -> int:

    

    if isinstance(f_input, (str, os.PathLike)):

        if not os.path.exists(f_input):

            raise ValueError(f"The provided filename {f_input} does not exist")

        if os.path.isdir(f_input):

            raise ValueError(f"The provided filename {f_input} is a directory")



    if isinstance(f_input, (str, os.PathLike)):

        return torch._C._get_mobile_model_contained_types(os.fspath(f_input))

    else:

        return torch._C._get_mobile_model_contained_types_from_buffer(f_input.read())





def _backport_for_mobile(f_input, f_output, to_version):

    

    if isinstance(f_input, (str, os.PathLike)):

        if not os.path.exists(f_input):

            raise ValueError(f"The provided filename {f_input} does not exist")

        if os.path.isdir(f_input):

            raise ValueError(f"The provided filename {f_input} is a directory")



    if (isinstance(f_input, (str, os.PathLike))) and (

        isinstance(f_output, (str, os.PathLike))

    ):

        return torch._C._backport_for_mobile(

            os.fspath(f_input), os.fspath(f_output), to_version

        )

    else:

        return torch._C._backport_for_mobile_from_buffer(

            f_input.read(), str(f_output), to_version

        )





def _backport_for_mobile_to_buffer(f_input, to_version):

    

    if isinstance(f_input, (str, os.PathLike)):

        if not os.path.exists(f_input):

            raise ValueError(f"The provided filename {f_input} does not exist")

        if os.path.isdir(f_input):

            raise ValueError(f"The provided filename {f_input} is a directory")



    if isinstance(f_input, (str, os.PathLike)):

        return torch._C._backport_for_mobile_to_buffer(os.fspath(f_input), to_version)

    else:

        return torch._C._backport_for_mobile_from_buffer_to_buffer(

            f_input.read(), to_version

        )





def _get_model_ops_and_info(f_input):

    

    if isinstance(f_input, (str, os.PathLike)):

        if not os.path.exists(f_input):

            raise ValueError(f"The provided filename {f_input} does not exist")

        if os.path.isdir(f_input):

            raise ValueError(f"The provided filename {f_input} is a directory")



    if isinstance(f_input, (str, os.PathLike)):

        return torch._C._get_model_ops_and_info(os.fspath(f_input))

    else:

        return torch._C._get_model_ops_and_info(f_input.read())

