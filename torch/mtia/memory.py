             



r"""This package adds support for device memory management implemented in MTIA."""



from typing import Any, Optional



import torch



from . import _device_t, is_initialized

from ._utils import _get_device_index





def memory_stats(device: Optional[_device_t] = None) -> dict[str, Any]:

    

    if not is_initialized():

        return {}

    return torch._C._mtia_memoryStats(_get_device_index(device, optional=True))





def max_memory_allocated(device: Optional[_device_t] = None) -> int:

    

    if not is_initialized():

        return 0

    return memory_stats(device).get("dram", 0).get("peak_bytes", 0)





def memory_allocated(device: Optional[_device_t] = None) -> int:

    

    if not is_initialized():

        return 0

    return memory_stats(device).get("dram", 0).get("allocated_bytes", 0)





def reset_peak_memory_stats(device: Optional[_device_t] = None) -> None:

    

    if not is_initialized():

        return

    torch._C._mtia_resetPeakMemoryStats(_get_device_index(device, optional=True))





__all__ = [

    "memory_stats",

    "max_memory_allocated",

    "memory_allocated",

    "reset_peak_memory_stats",

]

