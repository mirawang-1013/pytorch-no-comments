                          

"""Serialization.

This module contains functionality for serializing TorchScript modules, notably:
    * torch.jit.save
    * torch.jit.load

This is not intended to be imported directly; please use the exposed
functionalities in `torch.jit`.
"""



import os



import torch

from torch._jit_internal import _get_model_id

from torch._utils_internal import log_torchscript_usage

from torch.jit._recursive import wrap_cpp_module

from torch.serialization import validate_cuda_device





def save(m, f, _extra_files=None):

    

    log_torchscript_usage("save", model_id=_get_model_id(m))

    if _extra_files is None:

        _extra_files = {}

    if isinstance(f, (str, os.PathLike)):

        m.save(f, _extra_files=_extra_files)

    else:

        ret = m.save_to_buffer(_extra_files=_extra_files)

        f.write(ret)





def load(f, map_location=None, _extra_files=None, _restore_shapes=False):

    

    if isinstance(f, (str, os.PathLike)):

        if not os.path.exists(f):

            raise ValueError(f"The provided filename {f} does not exist")

        if os.path.isdir(f):

            raise ValueError(f"The provided filename {f} is a directory")



    map_location = validate_map_location(map_location)

    if _extra_files is None:

        _extra_files = {}



    cu = torch._C.CompilationUnit()

    if isinstance(f, (str, os.PathLike)):

        cpp_module = torch._C.import_ir_module(

            cu, os.fspath(f), map_location, _extra_files, _restore_shapes

        )                          

    else:

        cpp_module = torch._C.import_ir_module_from_buffer(

            cu, f.read(), map_location, _extra_files, _restore_shapes

        )                          



                                                                           

    ret = wrap_cpp_module(cpp_module)

    log_torchscript_usage("load", model_id=_get_model_id(ret))

    return ret





def validate_map_location(map_location=None):

    if isinstance(map_location, str):

        map_location = torch.device(map_location)

    elif not (map_location is None or isinstance(map_location, torch.device)):

        raise ValueError(

            "map_location should be either None, string or torch.device, "

            "but got type: " + str(type(map_location))

        )



    if str(map_location).startswith("cuda"):

        validate_cuda_device(map_location)



    return map_location





def jit_module_from_flatbuffer(f):

    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)

        return wrap_cpp_module(torch._C._load_jit_module_from_file(f))

    else:

        return wrap_cpp_module(torch._C._load_jit_module_from_bytes(f.read()))





def save_jit_module_to_flatbuffer(m, f, _extra_files=None):

    

    extra_files = _extra_files

    if extra_files is None:

        extra_files = {}



    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)

        torch._C._save_jit_module(m._c, f, extra_files)

    else:

        s = torch._C._save_jit_module_to_bytes(m._c, extra_files)

        f.write(s)





def get_flatbuffer_module_info(path_or_file):

    

    if isinstance(path_or_file, (str, os.PathLike)):

        with open(path_or_file, "rb") as f:

            all_bytes = f.read()

    else:

        all_bytes = path_or_file.read()

    return torch._C._get_module_info_from_flatbuffer(all_bytes)

