                          

r"""This package adds support for device memory management implemented in CUDA."""



import collections

import contextlib

import ctypes

import pickle

import sys

import warnings

from inspect import signature

from typing import Any, Literal, Optional, TYPE_CHECKING

from typing_extensions import deprecated



import torch

from torch import _C

from torch._utils import _dummy_type



from . import (

    _get_amdsmi_device_index,

    _get_device_index,

    _get_nvml_device_index,

    _lazy_init,

    is_initialized,

)

from ._memory_viz import memory as _memory, segments as _segments





if TYPE_CHECKING:

    from torch.types import Device





__all__ = [

    "caching_allocator_alloc",

    "caching_allocator_delete",

    "caching_allocator_enable",

    "get_per_process_memory_fraction",

    "set_per_process_memory_fraction",

    "empty_cache",

    "memory_stats",

    "memory_stats_as_nested_dict",

    "reset_accumulated_memory_stats",

    "reset_peak_memory_stats",

    "reset_max_memory_allocated",

    "reset_max_memory_cached",

    "host_memory_stats",

    "host_memory_stats_as_nested_dict",

    "reset_accumulated_host_memory_stats",

    "reset_peak_host_memory_stats",

    "memory_allocated",

    "max_memory_allocated",

    "memory_reserved",

    "max_memory_reserved",

    "memory_cached",

    "max_memory_cached",

    "memory_snapshot",

    "memory_summary",

    "list_gpu_processes",

    "mem_get_info",

    "get_allocator_backend",

    "CUDAPluggableAllocator",

    "change_current_allocator",

    "MemPool",

    "use_mem_pool",

]





if not hasattr(torch._C, "_cuda_CUDAAllocator"):

                               

    torch._C.__dict__["_cuda_CUDAAllocator"] = _dummy_type("_cuda_CUDAAllocator")





if not hasattr(torch._C, "_MemPool"):

                               

    torch._C.__dict__["_MemPool"] = _dummy_type("_MemPool")

    torch._C.__dict__["_cuda_beginAllocateToPool"] = _dummy_type(

        "_cuda_beginAllocateToPool"

    )

    torch._C.__dict__["_cuda_beginAllocateCurrentThreadToPool"] = _dummy_type(

        "_cuda_beginAllocateCurrentThreadToPool"

    )

    torch._C.__dict__["_cuda_endAllocateToPool"] = _dummy_type(

        "_cuda_endAllocateToPool"

    )

    torch._C.__dict__["_cuda_releasePool"] = _dummy_type("_cuda_releasePool")



from torch._C import (              

    _cuda_beginAllocateCurrentThreadToPool,

    _cuda_beginAllocateToPool,

    _cuda_CUDAAllocator,

    _cuda_endAllocateToPool,

    _cuda_releasePool,

    _MemPool,

)





def _host_allocator():

    _lazy_init()

    return torch._C._cuda_cudaHostAllocator()





@contextlib.contextmanager

def _free_mutex():

    torch._C._cuda_lock_mutex()

    try:

        yield

    finally:

        torch._C._cuda_unlock_mutex()





def caching_allocator_alloc(size, device: "Device" = None, stream=None):

    

    if device is None:

        device = torch.cuda.current_device()

    device = _get_device_index(device)

    if stream is None:

        stream = torch.cuda.current_stream(device)

    if isinstance(stream, torch.cuda.streams.Stream):

        stream = stream.cuda_stream

    if not isinstance(stream, int):

        raise TypeError(

            "Invalid type for stream argument, must be "

            "`torch.cuda.Stream` or `int` representing a pointer "

            "to a existing stream"

        )

    with torch.cuda.device(device):

        return torch._C._cuda_cudaCachingAllocator_raw_alloc(size, stream)





def caching_allocator_delete(mem_ptr):

    

    torch._C._cuda_cudaCachingAllocator_raw_delete(mem_ptr)





def caching_allocator_enable(value: bool = True) -> None:

    

    if is_initialized():

        torch._C._cuda_cudaCachingAllocator_enable(value)





def set_per_process_memory_fraction(fraction, device: "Device" = None) -> None:

    

    _lazy_init()

    if device is None:

        device = torch.cuda.current_device()

    device = _get_device_index(device)

    if not isinstance(fraction, float):

        raise TypeError("Invalid type for fraction argument, must be `float`")

    if fraction < 0 or fraction > 1:

        raise ValueError(f"Invalid fraction value: {fraction}. Allowed range: 0~1")



    torch._C._cuda_setMemoryFraction(fraction, device)





def get_per_process_memory_fraction(device: "Device" = None) -> float:

    

    _lazy_init()

    if device is None:

        device = torch.cuda.current_device()

    device = _get_device_index(device)

    return torch._C._cuda_getMemoryFraction(device)





def empty_cache() -> None:

    

    if is_initialized():

        torch._C._cuda_emptyCache()





def memory_stats(device: "Device" = None) -> dict[str, Any]:

    

    result = []



    def _recurse_add_to_result(prefix, obj):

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





def memory_stats_as_nested_dict(device: "Device" = None) -> dict[str, Any]:

    

    if not is_initialized():

        return {}

    device = _get_device_index(device, optional=True)

    return torch._C._cuda_memoryStats(device)





def reset_accumulated_memory_stats(device: "Device" = None) -> None:

    

    device = _get_device_index(device, optional=True)

    return torch._C._cuda_resetAccumulatedMemoryStats(device)





def reset_peak_memory_stats(device: "Device" = None) -> None:

    

    device = _get_device_index(device, optional=True)

    return torch._C._cuda_resetPeakMemoryStats(device)





def host_memory_stats() -> dict[str, Any]:

    

    result = []



    def _recurse_add_to_result(prefix, obj):

        if isinstance(obj, dict):

            if len(prefix) > 0:

                prefix += "."

            for k, v in obj.items():

                _recurse_add_to_result(prefix + k, v)

        else:

            result.append((prefix, obj))



    stats = host_memory_stats_as_nested_dict()

    _recurse_add_to_result("", stats)

    result.sort()



    return collections.OrderedDict(result)





def host_memory_stats_as_nested_dict() -> dict[str, Any]:

    

    if not is_initialized():

        return {}

    return torch._C._cuda_hostMemoryStats()





def reset_accumulated_host_memory_stats() -> None:

    

    return torch._C._cuda_resetAccumulatedHostMemoryStats()





def reset_peak_host_memory_stats() -> None:

    

    return torch._C._cuda_resetPeakHostMemoryStats()





def reset_max_memory_allocated(device: "Device" = None) -> None:

    

    warnings.warn(

        "torch.cuda.reset_max_memory_allocated now calls torch.cuda.reset_peak_memory_stats, "

        "which resets /all/ peak memory stats.",

        FutureWarning,

    )

    return reset_peak_memory_stats(device=device)





def reset_max_memory_cached(device: "Device" = None) -> None:

    

    warnings.warn(

        "torch.cuda.reset_max_memory_cached now calls torch.cuda.reset_peak_memory_stats, "

        "which resets /all/ peak memory stats.",

        FutureWarning,

    )

    return reset_peak_memory_stats(device=device)





def memory_allocated(device: "Device" = None) -> int:

    

    return memory_stats(device=device).get("allocated_bytes.all.current", 0)





def max_memory_allocated(device: "Device" = None) -> int:

    

    return memory_stats(device=device).get("allocated_bytes.all.peak", 0)





def memory_reserved(device: "Device" = None) -> int:

    

    return memory_stats(device=device).get("reserved_bytes.all.current", 0)





def max_memory_reserved(device: "Device" = None) -> int:

    

    return memory_stats(device=device).get("reserved_bytes.all.peak", 0)





@deprecated(

    "`torch.cuda.memory_cached` has been renamed to `torch.cuda.memory_reserved`",

    category=FutureWarning,

)

def memory_cached(device: "Device" = None) -> int:

    

    return memory_reserved(device=device)





@deprecated(

    "`torch.cuda.max_memory_cached` has been renamed to `torch.cuda.max_memory_reserved`",

    category=FutureWarning,

)

def max_memory_cached(device: "Device" = None) -> int:

    

    return max_memory_reserved(device=device)





def memory_snapshot(mempool_id=None):

    

    return torch._C._cuda_memorySnapshot(mempool_id)["segments"]





def memory_summary(device: "Device" = None, abbreviated: bool = False) -> str:

    

    device = _get_device_index(device, optional=True)

    stats = memory_stats(device=device)



    def _format_size(sz, pref_sz):

        prefixes = ["B  ", "KiB", "MiB", "GiB", "TiB", "PiB"]

        prefix = prefixes[0]

        for new_prefix in prefixes[1:]:

            if pref_sz < 768 * 1024:

                break

            prefix = new_prefix

            sz //= 1024

            pref_sz /= 1024

        return f"{sz:6d} {prefix}"



    def _format_count(cnt, pref_cnt):

        prefixes = [" ", "K", "M"]

        prefix = prefixes[0]

        for new_prefix in prefixes[1:]:

            if pref_cnt < 750 * 1000:

                break

            prefix = new_prefix

            cnt //= 1000

            pref_cnt /= 1000

        return f"{cnt:7d} {prefix} "



    metrics_to_display = [

        ("allocated_bytes", "Allocated memory", _format_size),

        ("active_bytes", "Active memory", _format_size),

        ("requested_bytes", "Requested memory", _format_size),

        ("reserved_bytes", "GPU reserved memory", _format_size),

        ("inactive_split_bytes", "Non-releasable memory", _format_size),

        ("allocation", "Allocations", _format_count),

        ("active", "Active allocs", _format_count),

        ("segment", "GPU reserved segments", _format_count),

        ("inactive_split", "Non-releasable allocs", _format_count),

    ]



    lines = []

    lines.append("=" * 75)

    lines.append(" {_:16} PyTorch CUDA memory summary, device ID {device:<17d} ")

    lines.append("-" * 75)

    lines.append(

        "  {_:9} CUDA OOMs: {num_ooms:<12d} | {_:6} cudaMalloc retries: {num_alloc_retries:<8d}  "

    )

    lines.append("=" * 75)

    lines.append(

        "        Metric         | Cur Usage  | Peak Usage | Tot Alloc  | Tot Freed  "

    )



    for metric_key, metric_name, formatter in metrics_to_display:

        lines.append("-" * 75)

        submetrics = [("all", metric_name)]

        if not abbreviated:

            submetrics.append(("large_pool", "      from large pool"))

            submetrics.append(("small_pool", "      from small pool"))



        current_prefval, peak_prefval, allocated_prefval, freed_prefval = (

            None,

            None,

            None,

            None,

        )



        for submetric_key, submetric_name in submetrics:

            prefix = metric_key + "." + submetric_key + "."



            current = stats[prefix + "current"]

            peak = stats[prefix + "peak"]

            allocated = stats[prefix + "allocated"]

            freed = stats[prefix + "freed"]



            if current_prefval is None:

                current_prefval = current

                peak_prefval = peak

                allocated_prefval = allocated

                freed_prefval = freed



            lines.append(

                f" {submetric_name:<21} | {formatter(current, current_prefval)} | {formatter(peak, peak_prefval)} | "

                f"{formatter(allocated, allocated_prefval)} | {formatter(freed, freed_prefval)} ",

            )



    metrics_to_display = [

        ("oversize_allocations", "Oversize allocations", _format_count),

        ("oversize_segments", "Oversize GPU segments", _format_count),

    ]



    for metric_key, metric_name, formatter in metrics_to_display:

        lines.append("-" * 75)



        prefix = metric_key + "."



        current = stats[prefix + "current"]

        peak = stats[prefix + "peak"]

        allocated = stats[prefix + "allocated"]

        freed = stats[prefix + "freed"]



        lines.append(

            f" {metric_name:<21} | {formatter(current, current)} | {formatter(peak, peak)} | "

            f"{formatter(allocated, allocated)} | {formatter(freed, freed)} ",

        )



    lines.append("=" * 75)



    fmt_dict = {"_": "", "device": device}

    for k, v in stats.items():

        fmt_dict[k.replace(".", "-")] = v

    return "|" + "|\n|".join(lines).format(**fmt_dict) + "|\n"





def list_gpu_processes(device: "Device" = None) -> str:

    

    if not torch.version.hip:

        try:

            import pynvml                        

        except ModuleNotFoundError:

            return "pynvml module not found, please install pynvml"

        from pynvml import NVMLError_DriverNotLoaded



        try:

            pynvml.nvmlInit()

        except NVMLError_DriverNotLoaded:

            return "cuda driver can't be loaded, is cuda enabled?"



        device = _get_nvml_device_index(device)

        handle = pynvml.nvmlDeviceGetHandleByIndex(device)

        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)

    else:

        try:

            import amdsmi                        

        except ModuleNotFoundError:

            return "amdsmi module not found, please install amdsmi"

        try:

            amdsmi.amdsmi_init()                              

        except amdsmi.AmdSmiException:                              

            return "amdsmi driver can't be loaded, is ROCm installed?"



        device = _get_amdsmi_device_index(device)



        try:

            handle = amdsmi.amdsmi_get_processor_handles()[device]                              

            procs = amdsmi.amdsmi_get_gpu_process_list(handle)                              

        except amdsmi.AmdSmiException:                              

            return "amdsmi cannot list processes from other users"



    lines = []

    lines.append(f"GPU:{device}")

    if len(procs) == 0:

        lines.append("no processes are running")

    for p in procs:

        if not torch.version.hip:

            mem = p.usedGpuMemory / (1024 * 1024)

            pid = p.pid

        else:

            try:

                proc_info = amdsmi.amdsmi_get_gpu_process_info(handle, p)                                    

            except AttributeError:

                                                                                                

                                                                                                  

                proc_info = p

            mem = proc_info["memory_usage"]["vram_mem"] / (1024 * 1024)

            pid = proc_info["pid"]

        lines.append(f"process {pid:>10d} uses {mem:>12.3f} MB GPU memory")

    return "\n".join(lines)





def mem_get_info(device: "Device" = None) -> tuple[int, int]:

    

    if device is None:

        device = torch.cuda.current_device()

                                                                                         

    device = _get_device_index(device, optional=True)

    return torch.cuda.cudart().cudaMemGetInfo(device)





def _record_memory_history_legacy(

    enabled: bool,

    record_context=True,

    trace_alloc_max_entries=1,

    trace_alloc_record_context=False,

    device: "Device" = None,

    record_context_cpp=False,

    clear_history=False,

    compile_context=False,

    global_record_annotations=False,

):

    _C._cuda_record_memory_history_legacy(                          

        enabled,

        record_context,

        trace_alloc_max_entries,

        trace_alloc_record_context,

        record_context_cpp,

        clear_history,

        compile_context,

        global_record_annotations,

    )





def _record_memory_history(

    enabled: Literal[None, "state", "all"] = "all", *args, **kwargs

) -> None:

    

    if isinstance(enabled, bool):

        return _record_memory_history_legacy(enabled, *args, **kwargs)

    else:

        return _record_memory_history_impl(enabled, *args, **kwargs)





def _record_memory_history_impl(

    enabled: Optional[str] = "all",

    context: Optional[str] = "all",

    stacks: str = "all",

    max_entries: int = sys.maxsize,

    device: "Device" = None,

    clear_history: bool = False,

    compile_context: bool = False,

    global_record_annotations: bool = False,

):

    _C._cuda_record_memory_history(                          

        enabled,

        context,

        stacks,

        max_entries,

        clear_history,

        compile_context,

        global_record_annotations,

    )





_record_memory_history.__signature__ = signature(_record_memory_history_impl)                              





def _snapshot(device: "Device" = None):

    

    return _C._cuda_memorySnapshot(None)





def _dump_snapshot(filename="dump_snapshot.pickle"):

    

    s = _snapshot()

    with open(filename, "wb") as f:

        pickle.dump(s, f)





def _save_segment_usage(filename="output.svg", snapshot=None):

    if snapshot is None:

        snapshot = _snapshot()

    with open(filename, "w") as f:

        f.write(_segments(snapshot))





def _save_memory_usage(filename="output.svg", snapshot=None):

    if snapshot is None:

        snapshot = _snapshot()

    with open(filename, "w") as f:

        f.write(_memory(snapshot))





def _set_allocator_settings(env: str):

    return torch._C._cuda_cudaCachingAllocator_set_allocator_settings(env)





def get_allocator_backend() -> str:

    

    return torch._C._cuda_getAllocatorBackend()





class _CUDAAllocator:

    



    def __init__(self, allocator: torch._C._cuda_CUDAAllocator):

        self._allocator = allocator



    def allocator(self):

        return self._allocator





class CUDAPluggableAllocator(_CUDAAllocator):

    



    def __init__(self, path_to_so_file: str, alloc_fn_name: str, free_fn_name: str):

        

        allocator = ctypes.CDLL(path_to_so_file)

        alloc_fn = ctypes.cast(getattr(allocator, alloc_fn_name), ctypes.c_void_p).value

        free_fn = ctypes.cast(getattr(allocator, free_fn_name), ctypes.c_void_p).value

        assert alloc_fn is not None

        assert free_fn is not None

        self._allocator = torch._C._cuda_customAllocator(alloc_fn, free_fn)





def change_current_allocator(allocator: _CUDAAllocator) -> None:

    

    torch._C._cuda_changeCurrentAllocator(allocator.allocator())





def _get_current_allocator() -> _CUDAAllocator:

    

    return _CUDAAllocator(torch._C._cuda_getAllocator())





class MemPool(_MemPool):

    



    def __init__(

        self,

        allocator: Optional[_cuda_CUDAAllocator] = None,

        use_on_oom: bool = False,

    ):

        super().__init__(allocator, True, use_on_oom)



    @property

    def id(self) -> tuple[int, int]:

        

        return super().id



    @property

    def allocator(self) -> Optional[_cuda_CUDAAllocator]:

        

        return super().allocator



    def use_count(self) -> int:

        

        return super().use_count()



    def snapshot(self):

        

        snapshot = torch.cuda.memory_snapshot(self.id)

        return snapshot





@contextlib.contextmanager

def use_mem_pool(pool: MemPool, device: "Device" = None):

    

    device_index = (

        torch.cuda.current_device() if device is None else _get_device_index(device)

    )

    _cuda_beginAllocateCurrentThreadToPool(device_index, pool.id)

    try:

        yield

    finally:

        _cuda_endAllocateToPool(device_index, pool.id)

        _cuda_releasePool(device_index, pool.id)

