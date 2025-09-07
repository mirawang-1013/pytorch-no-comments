                          

from typing import Any, Optional



import torch.nn as nn

from torch.distributed.tensor.parallel._data_parallel_utils import (

    _flatten_tensor,

    _unflatten_tensor,

)





__all__ = []                               





def _get_submodule_n_params(module: nn.Module, path: str):

    

    if "." in path:

        path_list = path.split(".")

        parent_module_path = ".".join(path_list[:-1])

        module = module.get_submodule(parent_module_path)

        path = path_list[-1]

    return module, path





def _update_module_param(param_list: list[tuple[nn.Module, str, nn.Parameter]]):

    

    for item in param_list:

        parent_module, module_path, t = item

        assert hasattr(parent_module, module_path)

        delattr(parent_module, module_path)

        setattr(parent_module, module_path, t)





def _reconstruct_dtensor(module: nn.Module, _input: Any):

    

    param_list = []

                                                        

    for name, t in module.named_parameters():

        if hasattr(t, "_st_info"):

            dtensor = _unflatten_tensor(t, t._st_info)

            param_list.append((*_get_submodule_n_params(module, name), dtensor))

    _update_module_param(param_list)                          





def _localize_dtensor(

    module: nn.Module, *_: Any, ignored_params: Optional[set[nn.Parameter]] = None

):

    

    if ignored_params is None:

        ignored_params = set()

    param_list = []

    for name, param in module.named_parameters():

        if param in ignored_params:

            continue

        t, sharding_info = _flatten_tensor(param)

        if sharding_info is not None:

            t = nn.Parameter(t)

            t._st_info = sharding_info                              

            param_list.append((*_get_submodule_n_params(module, name), t))

    _update_module_param(param_list)                          





def _pre_dp_module_transform(module: nn.Module):

    



    _localize_dtensor(module, None, None)

                                                                         

    module.register_forward_pre_hook(_reconstruct_dtensor)

    module.register_forward_hook(_localize_dtensor)

