



from typing import Optional

from typing_extensions import deprecated



import torch



from ._utils import _device_t, _get_device_index

from .memory import (

    empty_cache,

    max_memory_allocated,

    max_memory_reserved,

    memory_allocated,

    memory_reserved,

    memory_stats,

    reset_accumulated_memory_stats,

    reset_peak_memory_stats,

)





__all__ = [

    "current_accelerator",

    "current_device_idx",              

    "current_device_index",

    "current_stream",

    "empty_cache",

    "device_count",

    "device_index",

    "is_available",

    "max_memory_allocated",

    "max_memory_reserved",

    "memory_allocated",

    "memory_reserved",

    "memory_stats",

    "reset_accumulated_memory_stats",

    "reset_peak_memory_stats",

    "set_device_idx",              

    "set_device_index",

    "set_stream",

    "synchronize",

]





def device_count() -> int:

    

    acc = current_accelerator()

    if acc is None:

        return 0



    mod = torch.get_device_module(acc)

    return mod.device_count()





def is_available() -> bool:

    

                                                                           

                                                                                   

                                                                 

                                                                                 

    acc = current_accelerator()

    if acc is None:

        return False



    mod = torch.get_device_module(acc)

    return mod.is_available()





def current_accelerator(check_available: bool = False) -> Optional[torch.device]:

    

    if (acc := torch._C._accelerator_getAccelerator()) is not None:

        if (not check_available) or (check_available and is_available()):

            return acc

    return None





def current_device_index() -> int:

    

    return torch._C._accelerator_getDeviceIndex()





current_device_idx = deprecated(

    "Use `current_device_index` instead.",

    category=FutureWarning,

)(current_device_index)



current_device_idx.__doc__ = r"""
    (Deprecated) Return the index of a currently selected device for the current :ref:`accelerator<accelerators>`.

    Returns:
        int: the index of a currently selected device.

    .. warning::

        :func:`torch.accelerator.current_device_idx` is deprecated in favor of :func:`torch.accelerator.current_device_index`
        and will be removed in a future PyTorch release.
    """





def set_device_index(device: _device_t, /) -> None:

    

    device_index = _get_device_index(device, optional=False)

    torch._C._accelerator_setDeviceIndex(device_index)





set_device_idx = deprecated(

    "Use `set_device_index` instead.",

    category=FutureWarning,

)(set_device_index)



set_device_idx.__doc__ = r"""
    (Deprecated) Set the current device index to a given device.

    Args:
        device (:class:`torch.device`, str, int): a given device that must match the current
            :ref:`accelerator<accelerators>` device type.

    .. warning::

        :func:`torch.accelerator.set_device_idx` is deprecated in favor of :func:`torch.accelerator.set_device_index`
        and will be removed in a future PyTorch release.
    """





def current_stream(device: _device_t = None, /) -> torch.Stream:

    

    device_index = _get_device_index(device, optional=True)

    return torch._C._accelerator_getStream(device_index)





def set_stream(stream: torch.Stream) -> None:

    

    torch._C._accelerator_setStream(stream)





def synchronize(device: _device_t = None, /) -> None:

    

    device_index = _get_device_index(device, optional=True)

    torch._C._accelerator_synchronizeDevice(device_index)





class device_index:

    



    def __init__(self, device: Optional[int], /) -> None:

        self.idx = device

        self.prev_idx = -1



    def __enter__(self) -> None:

        if self.idx is not None:

            self.prev_idx = torch._C._accelerator_exchangeDevice(self.idx)



    def __exit__(self, *exc_info: object) -> None:

        if self.idx is not None:

            torch._C._accelerator_maybeExchangeDevice(self.prev_idx)

