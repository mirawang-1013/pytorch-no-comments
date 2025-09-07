from __future__ import annotations



from typing import TypeVar



import torch





_M = TypeVar("_M", bound="torch.nn.Module")





def convert_conv2d_weight_memory_format(

    module: _M, memory_format: torch.memory_format

) -> _M:

    

                                                                           

                             

    if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):

        weight_data = module.weight.detach().clone(memory_format=memory_format)

        module.weight.data = weight_data.resize_(

            weight_data.size(), memory_format=memory_format

        )

    for child in module.children():

        convert_conv2d_weight_memory_format(child, memory_format)

    return module





def convert_conv3d_weight_memory_format(

    module: _M, memory_format: torch.memory_format

) -> _M:

    



                                                                           

                             

    if isinstance(module, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):

        weight_data = module.weight.detach().clone(memory_format=memory_format)

        module.weight.data = weight_data.resize_(

            weight_data.size(), memory_format=memory_format

        )

    for child in module.children():

        convert_conv3d_weight_memory_format(child, memory_format)

    return module





__all__ = [

    "convert_conv2d_weight_memory_format",

    "convert_conv3d_weight_memory_format",

]

