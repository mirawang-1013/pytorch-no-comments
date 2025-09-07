from typing import Optional

from typing_extensions import TypeAlias



import torch

from torch import Tensor

from torch.autograd.grad_mode import no_grad





def _get_foreach_kernels_supported_devices() -> list[str]:

    

    return ["cuda", "xpu", "mtia", torch._C._get_privateuse1_backend_name()]





def _get_fused_kernels_supported_devices() -> list[str]:

    

    return [

        "mps",

        "cuda",

        "xpu",

        "hpu",

        "cpu",

        "mtia",

        torch._C._get_privateuse1_backend_name(),

    ]





TensorListList: TypeAlias = list[list[Optional[Tensor]]]

Indices: TypeAlias = list[int]

_foreach_supported_types = [torch.Tensor]





                                                                                                   

                                                                                                

                                                                                                           

                             

                                                            

                                                                              

                                                                                                         

                                                                                                       

                                                                                                      

                                                                                                     

                                                                  

@no_grad()

def _group_tensors_by_device_and_dtype(

    tensorlistlist: TensorListList,

    with_indices: bool = False,

) -> dict[tuple[torch.device, torch.dtype], tuple[TensorListList, Indices]]:

    return torch._C._group_tensors_by_device_and_dtype(tensorlistlist, with_indices)





def _device_has_foreach_support(device: torch.device) -> bool:

    return (

        device.type in (_get_foreach_kernels_supported_devices() + ["cpu"])

        and not torch.jit.is_scripting()

    )





def _has_foreach_support(tensors: list[Tensor], device: torch.device) -> bool:

    return _device_has_foreach_support(device) and all(

        t is None or type(t) in _foreach_supported_types for t in tensors

    )

