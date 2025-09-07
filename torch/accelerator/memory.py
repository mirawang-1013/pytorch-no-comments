from collections import OrderedDict

from typing import Any



import torch



from ._utils import _device_t, _get_device_index





__all__ = [

    "empty_cache",

    "max_memory_allocated",

    "max_memory_reserved",

    "memory_allocated",

    "memory_reserved",

    "memory_stats",

    "reset_accumulated_memory_stats",

    "reset_peak_memory_stats",

]





def empty_cache() -> None:

    

    if not torch._C._accelerator_isAllocatorInitialized():

        return

    torch._C._accelerator_emptyCache()





def memory_stats(device_index: _device_t = None, /) -> OrderedDict[str, Any]:

    

    if not torch._C._accelerator_isAllocatorInitialized():

        return OrderedDict()

    device_index = _get_device_index(device_index, optional=True)

    stats = torch._C._accelerator_getDeviceStats(device_index)

    flat_stats = []



    def flatten(prefix: str, value: Any) -> None:

        if isinstance(value, dict):

            for k, v in value.items():

                nested_prefix = f"{prefix}.{k}" if prefix else k

                flatten(nested_prefix, v)

        else:

            flat_stats.append((prefix, value))



    flatten("", stats)

    flat_stats.sort()

    return OrderedDict(flat_stats)





def memory_allocated(device_index: _device_t = None, /) -> int:

    

    return memory_stats(device_index).get("allocated_bytes.all.current", 0)





def max_memory_allocated(device_index: _device_t = None, /) -> int:

    

    return memory_stats(device_index).get("allocated_bytes.all.peak", 0)





def memory_reserved(device_index: _device_t = None, /) -> int:

    

    return memory_stats(device_index).get("reserved_bytes.all.current", 0)





def max_memory_reserved(device_index: _device_t = None, /) -> int:

    

    return memory_stats(device_index).get("reserved_bytes.all.peak", 0)





def reset_accumulated_memory_stats(device_index: _device_t = None, /) -> None:

    

    device_index = _get_device_index(device_index, optional=True)

    return torch._C._accelerator_resetAccumulatedStats(device_index)





def reset_peak_memory_stats(device_index: _device_t = None, /) -> None:

    

    device_index = _get_device_index(device_index, optional=True)

    return torch._C._accelerator_resetPeakStats(device_index)

