import collections

from typing import Any, Union



import torch

from torch.types import Device



from . import _get_device_index, is_initialized





_device_t = Union[Device, str, int, None]





def empty_cache() -> None:

    

    if is_initialized():

        torch._C._xpu_emptyCache()





def reset_peak_memory_stats(device: _device_t = None) -> None:

    

    device = _get_device_index(device, optional=True)

    return torch._C._xpu_resetPeakMemoryStats(device)





def reset_accumulated_memory_stats(device: _device_t = None) -> None:

    

    device = _get_device_index(device, optional=True)

    return torch._C._xpu_resetAccumulatedMemoryStats(device)





def memory_stats_as_nested_dict(device: _device_t = None) -> dict[str, Any]:

    

    if not is_initialized():

        return {}

    device = _get_device_index(device, optional=True)

    return torch._C._xpu_memoryStats(device)





def memory_stats(device: _device_t = None) -> dict[str, Any]:

    

    result = []



    def _recurse_add_to_result(prefix: str, obj: Any) -> None:

        if isinstance(obj, dict):

            if len(prefix) > 0:

                prefix += "."

            for k, v in obj.items():

                _recurse_add_to_result(prefix + k, v)

        else:

            result.append((prefix, obj))



    stats = memory_stats_as_nested_dict(device=device)

    _recurse_add_to_result("", stats)

    result.sort()



    return collections.OrderedDict(result)





def memory_allocated(device: _device_t = None) -> int:

    

    return memory_stats(device=device).get("allocated_bytes.all.current", 0)





def max_memory_allocated(device: _device_t = None) -> int:

    

    return memory_stats(device=device).get("allocated_bytes.all.peak", 0)





def memory_reserved(device: _device_t = None) -> int:

    

    return memory_stats(device=device).get("reserved_bytes.all.current", 0)





def max_memory_reserved(device: _device_t = None) -> int:

    

    return memory_stats(device=device).get("reserved_bytes.all.peak", 0)





def mem_get_info(device: _device_t = None) -> tuple[int, int]:

    

    device = _get_device_index(device, optional=True)

    return torch._C._xpu_getMemoryInfo(device)





__all__ = [

    "empty_cache",

    "max_memory_allocated",

    "max_memory_reserved",

    "mem_get_info",

    "memory_allocated",

    "memory_reserved",

    "memory_stats",

    "memory_stats_as_nested_dict",

    "reset_accumulated_memory_stats",

    "reset_peak_memory_stats",

]

