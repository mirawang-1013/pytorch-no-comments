from typing import Any



import torch



                                                                       

from torch._utils import _get_device_index as _torch_get_device_index





def _get_device_index(

    device: Any, optional: bool = False, allow_cpu: bool = False

) -> int:

    

    if isinstance(device, int):

        return device

    if isinstance(device, str):

        device = torch.device(device)

    if isinstance(device, torch.device):

        if allow_cpu:

            if device.type not in ["mtia", "cpu"]:

                raise ValueError(f"Expected a mtia or cpu device, but got: {device}")

        elif device.type != "mtia":

            raise ValueError(f"Expected a mtia device, but got: {device}")

    if not torch.jit.is_scripting():

        if isinstance(device, torch.mtia.device):

            return device.idx

    return _torch_get_device_index(device, optional, allow_cpu)

