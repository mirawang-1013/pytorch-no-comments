                          

r"""
This package introduces support for the XPU backend, specifically tailored for
Intel GPU optimization.

This package is lazily initialized, so you can always import it, and use
:func:`is_available()` to determine if your system supports XPU.
"""



import threading

import traceback

from functools import lru_cache

from typing import Any, Callable, Optional, Union



import torch

import torch._C

from torch import device as _device

from torch._utils import _dummy_type, _LazySeedTracker



from ._utils import _get_device_index

from .streams import Event, Stream





_initialized = False

_tls = threading.local()

_initialization_lock = threading.Lock()

_queued_calls: list[

    tuple[Callable[[], None], list[str]]

] = []                                                  

_is_in_bad_fork = getattr(torch._C, "_xpu_isInBadFork", lambda: False)

_device_t = Union[_device, str, int, None]

_lazy_seed_tracker = _LazySeedTracker()

default_generators: tuple[torch._C.Generator] = ()                            





def _is_compiled() -> bool:

    

    return torch._C._has_xpu





if _is_compiled():

    _XpuDeviceProperties = torch._C._XpuDeviceProperties

    _exchange_device = torch._C._xpu_exchangeDevice

    _maybe_exchange_device = torch._C._xpu_maybeExchangeDevice

else:

                                                      

    _XpuDeviceProperties = _dummy_type("_XpuDeviceProperties")                                  



    def _exchange_device(device: int) -> int:

        raise NotImplementedError("PyTorch was compiled without XPU support")



    def _maybe_exchange_device(device: int) -> int:

        raise NotImplementedError("PyTorch was compiled without XPU support")





@lru_cache(maxsize=1)

def device_count() -> int:

    

    if not _is_compiled():

        return 0

    return torch._C._xpu_getDeviceCount()





def is_available() -> bool:

    

                                 

    return device_count() > 0





def is_bf16_supported(including_emulation: bool = True) -> bool:

    

    if not is_available():

        return False

    return (

        including_emulation

        or torch.xpu.get_device_properties().has_bfloat16_conversions

    )





def is_initialized():

    

    return _initialized and not _is_in_bad_fork()





def _lazy_call(callable, **kwargs):

    if is_initialized():

        callable()

    else:

        global _lazy_seed_tracker

        if kwargs.get("seed_all", False):

            _lazy_seed_tracker.queue_seed_all(callable, traceback.format_stack())

        elif kwargs.get("seed", False):

            _lazy_seed_tracker.queue_seed(callable, traceback.format_stack())

        else:

                                                                    

            _queued_calls.append((callable, traceback.format_stack()))





def init():

    

    _lazy_init()





def _lazy_init():

    global _initialized, _queued_calls

    if is_initialized() or hasattr(_tls, "is_initializing"):

        return

    with _initialization_lock:

                                                                           

                                   

        if is_initialized():

            return

                                                           

        if _is_in_bad_fork():

            raise RuntimeError(

                "Cannot re-initialize XPU in forked subprocess. To use XPU with "

                "multiprocessing, you must use the 'spawn' start method"

            )

        if not _is_compiled():

            raise AssertionError("Torch not compiled with XPU enabled")

                                                                          

        torch._C._xpu_init()

                                                                                

                                                        

        _tls.is_initializing = True



        _queued_calls.extend(calls for calls in _lazy_seed_tracker.get_calls() if calls)



        try:

            for queued_call, orig_traceback in _queued_calls:

                try:

                    queued_call()

                except Exception as e:

                    msg = (

                        f"XPU call failed lazily at initialization with error: {str(e)}\n\n"

                        f"XPU call was originally invoked at:\n\n{''.join(orig_traceback)}"

                    )

                    raise Exception(msg) from e                

        finally:

            delattr(_tls, "is_initializing")

        _initialized = True





class _DeviceGuard:

    def __init__(self, index: int):

        self.idx = index

        self.prev_idx = -1



    def __enter__(self):

        self.prev_idx = torch.xpu._exchange_device(self.idx)



    def __exit__(self, type: Any, value: Any, traceback: Any):

        self.idx = torch.xpu._maybe_exchange_device(self.prev_idx)

        return False





class device:

    



    def __init__(self, device: Any):

        self.idx = _get_device_index(device, optional=True)

        self.prev_idx = -1



    def __enter__(self):

        self.prev_idx = torch.xpu._exchange_device(self.idx)



    def __exit__(self, type: Any, value: Any, traceback: Any):

        self.idx = torch.xpu._maybe_exchange_device(self.prev_idx)

        return False





class device_of(device):

    



    def __init__(self, obj):

        idx = obj.get_device() if obj.is_xpu else -1

        super().__init__(idx)





def set_device(device: _device_t) -> None:

    

    _lazy_init()

    device = _get_device_index(device)

    if device >= 0:

        torch._C._xpu_setDevice(device)





def get_device_name(device: Optional[_device_t] = None) -> str:

    

    return get_device_properties(device).name





@lru_cache(None)

def get_device_capability(device: Optional[_device_t] = None) -> dict[str, Any]:

    

    props = get_device_properties(device)

                                                                              

                                                                               

                                                                                                             

                          

                                                         

    return {

        prop: getattr(props, prop)

        for prop in dir(props)

        if not prop.startswith(("__", "_pybind11_"))

    }





def get_device_properties(device: Optional[_device_t] = None) -> _XpuDeviceProperties:

    

    _lazy_init()

    device = _get_device_index(device, optional=True)

    return _get_device_properties(device)                                            





def current_device() -> int:

    

    _lazy_init()

    return torch._C._xpu_getDevice()





def _get_device(device: Union[int, str, torch.device]) -> torch.device:

    

    if isinstance(device, str):

        device = torch.device(device)

    elif isinstance(device, int):

        device = torch.device("xpu", device)

    return device





class StreamContext:

    



    cur_stream: Optional["torch.xpu.Stream"]



    def __init__(self, stream: Optional["torch.xpu.Stream"]):

        self.stream = stream

        self.idx = _get_device_index(None, True)

        if self.idx is None:

            self.idx = -1



    def __enter__(self):

        cur_stream = self.stream

        if cur_stream is None or self.idx == -1:

            return

        self.src_prev_stream = torch.xpu.current_stream(None)



                                                                                               

        if self.src_prev_stream.device != cur_stream.device:

            with device(cur_stream.device):

                self.dst_prev_stream = torch.xpu.current_stream(cur_stream.device)

        torch.xpu.set_stream(cur_stream)



    def __exit__(self, type: Any, value: Any, traceback: Any):

        cur_stream = self.stream

        if cur_stream is None or self.idx == -1:

            return



                                                                        

        if self.src_prev_stream.device != cur_stream.device:

            torch.xpu.set_stream(self.dst_prev_stream)

        torch.xpu.set_stream(self.src_prev_stream)





def stream(stream: Optional["torch.xpu.Stream"]) -> StreamContext:

    

    return StreamContext(stream)





def _set_stream_by_id(stream_id, device_index, device_type):

    

    torch._C._xpu_setStream(

        stream_id=stream_id,

        device_index=device_index,

        device_type=device_type,

    )





def set_stream(stream: Stream):

    

    if stream is None:

        return

    _lazy_init()

    _set_stream_by_id(

        stream_id=stream.stream_id,

        device_index=stream.device_index,

        device_type=stream.device_type,

    )





def current_stream(device: Optional[_device_t] = None) -> Stream:

    

    _lazy_init()

    streamdata = torch._C._xpu_getCurrentStream(

        _get_device_index(device, optional=True)

    )

    return Stream(

        stream_id=streamdata[0], device_index=streamdata[1], device_type=streamdata[2]

    )





def get_stream_from_external(

    data_ptr: int, device: Optional[_device_t] = None

) -> Stream:

    

    _lazy_init()

    streamdata = torch._C._xpu_getStreamFromExternal(

        data_ptr, _get_device_index(device, optional=True)

    )

    return Stream(

        stream_id=streamdata[0], device_index=streamdata[1], device_type=streamdata[2]

    )





def synchronize(device: _device_t = None) -> None:

    

    _lazy_init()

    device = _get_device_index(device, optional=True)

    return torch._C._xpu_synchronize(device)





def get_arch_list() -> list[str]:

    

    if not _is_compiled():

        return []

    arch_flags = torch._C._xpu_getArchFlags()

    if arch_flags is None:

        return []

    return arch_flags.split()





def get_gencode_flags() -> str:

    

    arch_list = get_arch_list()

    if len(arch_list) == 0:

        return ""

    return f"-device {','.join(arch for arch in arch_list)}"





def _get_generator(device: torch.device) -> torch._C.Generator:

    

    idx = device.index

    if idx is None:

        idx = current_device()

    return torch.xpu.default_generators[idx]





def _set_rng_state_offset(

    offset: int, device: Union[int, str, torch.device] = "xpu"

) -> None:

    

    final_device = _get_device(device)



    def cb():

        default_generator = _get_generator(final_device)

        default_generator.set_offset(offset)



    _lazy_call(cb)





def _get_rng_state_offset(device: Union[int, str, torch.device] = "xpu") -> int:

    

    _lazy_init()

    final_device = _get_device(device)

    default_generator = _get_generator(final_device)

    return default_generator.get_offset()





                                      

from .memory import (

    empty_cache,

    max_memory_allocated,

    max_memory_reserved,

    mem_get_info,

    memory_allocated,

    memory_reserved,

    memory_stats,

    memory_stats_as_nested_dict,

    reset_accumulated_memory_stats,

    reset_peak_memory_stats,

)

from .random import (

    get_rng_state,

    get_rng_state_all,

    initial_seed,

    manual_seed,

    manual_seed_all,

    seed,

    seed_all,

    set_rng_state,

    set_rng_state_all,

)





__all__ = [

    "Event",

    "Stream",

    "StreamContext",

    "current_device",

    "current_stream",

    "default_generators",

    "device",

    "device_of",

    "device_count",

    "empty_cache",

    "get_arch_list",

    "get_device_capability",

    "get_device_name",

    "get_device_properties",

    "get_gencode_flags",

    "get_rng_state",

    "get_rng_state_all",

    "get_stream_from_external",

    "init",

    "initial_seed",

    "is_available",

    "is_bf16_supported",

    "is_initialized",

    "manual_seed",

    "manual_seed_all",

    "max_memory_allocated",

    "max_memory_reserved",

    "mem_get_info",

    "memory_allocated",

    "memory_reserved",

    "memory_stats",

    "memory_stats_as_nested_dict",

    "reset_accumulated_memory_stats",

    "reset_peak_memory_stats",

    "seed",

    "seed_all",

    "set_device",

    "set_rng_state",

    "set_rng_state_all",

    "set_stream",

    "stream",

    "streams",

    "synchronize",

]

