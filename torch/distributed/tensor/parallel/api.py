                                                   

import warnings

from fnmatch import fnmatch

from typing import Optional, Union



import torch

import torch.nn as nn

from torch.distributed.device_mesh import _mesh_resources, DeviceMesh

from torch.distributed.tensor.parallel.style import ParallelStyle





__all__ = ["parallelize_module"]





def parallelize_module(                        

    module: nn.Module,

    device_mesh: Optional[DeviceMesh] = None,

    parallelize_plan: Optional[Union[ParallelStyle, dict[str, ParallelStyle]]] = None,

    *,

    src_data_rank: Optional[int] = 0,

) -> nn.Module:

    

    torch._C._log_api_usage_once("torch.distributed.tensor.parallel.parallelize_module")



    device_mesh = device_mesh or _mesh_resources.get_current_mesh()



    if parallelize_plan is None:

        warnings.warn(

            "No parallelize_plan is provided and auto-parallel is not supported "

            "at the moment, so this parallelize_module call will do nothing."

        )

        return module



                                                                                        

                       



    if isinstance(parallelize_plan, ParallelStyle):

        parallelize_plan.src_data_rank = src_data_rank

        return parallelize_plan._apply(module, device_mesh)

    elif isinstance(parallelize_plan, dict):

        for module_path, parallelize_style in parallelize_plan.items():

            if module_path == "":

                                                                                      

                parallelize_module(module, device_mesh, parallelize_style)

                continue



            path_splits = module_path.split(".")

                                                                       

                                                                

            token = path_splits[0]



            matched_children = list(

                filter(

                                          

                    lambda t: fnmatch(t[0], token),

                    module.named_children(),

                )

            )

            if not matched_children:

                                                                                    

                warnings.warn(

                    f"Parallelize plan key '{module_path}' could not be resolved: "

                    f"no submodule matching token '{token}' in module {module}, "

                    f"skipping this plan entry."

                )

                continue



                                                                 

            path_splits.pop(0)

                                                      

            for _, submodule in matched_children:

                if path_splits:

                                                                      

                    leaf_path = ".".join(path_splits)                                  

                    parallelize_module(

                        submodule,

                        device_mesh,

                        {leaf_path: parallelize_style},

                        src_data_rank=src_data_rank,

                    )

                else:

                                                                       

                    parallelize_module(

                        submodule,

                        device_mesh,

                        parallelize_style,

                        src_data_rank=src_data_rank,

                    )

        return module

    else:

        raise TypeError(                  

            "Expect Union[ParallelStyle, Dict[str, ParallelStyle]] for"

            f" parallelize_plan, {type(parallelize_plan)} found!"

        )

