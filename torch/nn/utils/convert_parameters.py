from collections.abc import Iterable

from typing import Optional



import torch





def parameters_to_vector(parameters: Iterable[torch.Tensor]) -> torch.Tensor:

    

                                                        

    param_device = None



    vec = []

    for param in parameters:

                                                              

        param_device = _check_param_device(param, param_device)



        vec.append(param.view(-1))

    return torch.cat(vec)





def vector_to_parameters(vec: torch.Tensor, parameters: Iterable[torch.Tensor]) -> None:

    

                               

    if not isinstance(vec, torch.Tensor):

        raise TypeError(f"expected torch.Tensor, but got: {torch.typename(vec)}")

                                                        

    param_device = None



                                                       

    pointer = 0

    for param in parameters:

                                                              

        param_device = _check_param_device(param, param_device)



                                     

        num_param = param.numel()

                                                                                 

        param.data = vec[pointer : pointer + num_param].view_as(param).data



                               

        pointer += num_param





def _check_param_device(param: torch.Tensor, old_param_device: Optional[int]) -> int:

    

                              

    support_device_types = ["cuda", torch._C._get_privateuse1_backend_name()]

    if old_param_device is None:

        old_param_device = (

            param.get_device() if param.device.type in support_device_types else -1

        )

    else:

        warn = False

        if (

            param.device.type in support_device_types

        ):                                    

            warn = param.get_device() != old_param_device

        else:                   

            warn = old_param_device != -1

        if warn:

            raise TypeError(

                "Found two parameters on different devices, "

                "this is currently not supported."

            )

    return old_param_device

