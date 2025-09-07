                          

r"""
This package enables an interface for accessing MTIA backend in python
"""



import threading

import warnings

from typing import Any, Callable, Optional, Union



import torch

from torch import device as _device, Tensor

from torch._utils import _dummy_type, _LazySeedTracker, classproperty

from torch.types import Device



from ._utils import _get_device_index





_device_t = Union[_device, str, int]



                                                        

Event = torch.Event

Stream = torch.Stream



_initialized = False

_queued_calls: list[

    tuple[Callable[[], None], list[str]]

] = []                                                  

_tls = threading.local()

_initialization_lock = threading.Lock()

_lazy_seed_tracker = _LazySeedTracker()





if hasattr(torch._C, "_mtia_exchangeDevice"):

    _exchange_device = torch._C._mtia_exchangeDevice

else:



    def _exchange_device(device: int) -> int:

        if device < 0:

            return -1

        raise RuntimeError("PyTorch was compiled without MTIA support")





if hasattr(torch._C, "_mtia_maybeExchangeDevice"):

    _maybe_exchange_device = torch._C._mtia_maybeExchangeDevice

else:



    def _maybe_exchange_device(device: int) -> int:

        if device < 0:

            return -1

        raise RuntimeError("PyTorch was compiled without MTIA support")





def init():

    _lazy_init()





def is_initialized():

    

    return _initialized and not _is_in_bad_fork()





def _is_in_bad_fork() -> bool:

    return torch._C._mtia_isInBadFork()





def _lazy_init() -> None:

    global _initialized, _queued_calls

    if is_initialized() or hasattr(_tls, "is_initializing"):

        return

    with _initialization_lock:

                                                                 

                                                                 

                                                                     

                                                                     

                                           

        if is_initialized():

            return

                                                                           

                                                                                  

                                                           

        if _is_in_bad_fork():

            raise RuntimeError(

                "Cannot re-initialize MTIA in forked subprocess. To use MTIA with "

                "multiprocessing, you must use the 'spawn' start method"

            )

        if not _is_compiled():

            raise AssertionError(

                "Torch not compiled with MTIA enabled. "

                "Ensure you have `import mtia.host_runtime.torch_mtia.dynamic_library` in your python "

                "src file and include `//mtia/host_runtime/torch_mtia:torch_mtia` as "

                "your target dependency!"

            )



        torch._C._mtia_init()

                                                                     

                                                                   

                                                          

        _tls.is_initializing = True



        _queued_calls.extend(calls for calls in _lazy_seed_tracker.get_calls() if calls)



        try:

            for queued_call, orig_traceback in _queued_calls:

                try:

                    queued_call()

                except Exception as e:

                    msg = (

                        f"MTIA call failed lazily at initialization with error: {str(e)}\n\n"

                        f"MTIA call was originally invoked at:\n\n{''.join(orig_traceback)}"

                    )

                    raise DeferredMtiaCallError(msg) from e

        finally:

            delattr(_tls, "is_initializing")

        _initialized = True





class DeferredMtiaCallError(Exception):

    pass





def _is_compiled() -> bool:

    

    return torch._C._mtia_isBuilt()





def is_available() -> bool:

    

    if not _is_compiled():

        return False

                                                                               

    return device_count() > 0





def synchronize(device: Optional[_device_t] = None) -> None:

    

    with torch.mtia.device(device):

        return torch._C._mtia_deviceSynchronize()





def device_count() -> int:

    

                                                                                      

    return torch._C._mtia_getDeviceCount()





def current_device() -> int:

    

    return torch._C._accelerator_hooks_get_current_device()





def current_stream(device: Optional[_device_t] = None) -> Stream:

    

    return torch._C._mtia_getCurrentStream(_get_device_index(device, optional=True))





def default_stream(device: Optional[_device_t] = None) -> Stream:

    

    return torch._C._mtia_getDefaultStream(_get_device_index(device, optional=True))





def record_memory_history(

    enabled: Optional[str] = "all", stacks: str = "python", max_entries: int = 0

) -> None:

    

    if not is_initialized():

        return

    torch._C._mtia_recordMemoryHistory(enabled, stacks, max_entries)





def snapshot() -> dict[str, Any]:

    



    return torch._C._mtia_memorySnapshot()





def attach_out_of_memory_observer(

    observer: Callable[[int, int, int, int], None],

) -> None:

    

    torch._C._mtia_attachOutOfMemoryObserver(observer)





def is_bf16_supported(including_emulation: bool = True):

    return True





def get_device_capability(device: Optional[_device_t] = None) -> tuple[int, int]:

    

    return torch._C._mtia_getDeviceCapability(_get_device_index(device, optional=True))





def empty_cache() -> None:

    

    return torch._C._mtia_emptyCache()





def set_stream(stream: Stream):

    

    if stream is None:

        return

    torch._C._mtia_setCurrentStream(stream)





def set_device(device: _device_t) -> None:

    

    device = _get_device_index(device)

    if device >= 0:

        torch._C._accelerator_hooks_set_current_device(device)





def get_device_properties(device: Optional[_device_t] = None) -> dict[str, Any]:

    

    return torch._C._mtia_getDeviceProperties(_get_device_index(device, optional=True))





class device:

    



    def __init__(self, device: Any):

        self.idx = _get_device_index(device, optional=True)

        self.prev_idx = -1



    def __enter__(self):

        self.prev_idx = torch._C._accelerator_hooks_maybe_exchange_device(self.idx)



    def __exit__(self, type: Any, value: Any, traceback: Any):

        self.idx = torch._C._accelerator_hooks_maybe_exchange_device(self.prev_idx)

        return False





class StreamContext:

    



    cur_stream: Optional["torch.mtia.Stream"]



    def __init__(self, stream: Optional["torch.mtia.Stream"]):

        self.cur_stream = None

        self.stream = stream

        self.idx = _get_device_index(None, True)

        if not torch.jit.is_scripting():

            if self.idx is None:

                self.idx = -1



        self.src_prev_stream = (

            None if not torch.jit.is_scripting() else torch.mtia.default_stream(None)

        )

        self.dst_prev_stream = (

            None if not torch.jit.is_scripting() else torch.mtia.default_stream(None)

        )



    def __enter__(self):

                                                       

        cur_stream = self.stream

                                                               

        if cur_stream is None or self.idx == -1:

            return

        self.src_prev_stream = torch.mtia.current_stream(None)



                                                          

                                              

        if self.src_prev_stream.device != cur_stream.device:

            with device(cur_stream.device):

                self.dst_prev_stream = torch.mtia.current_stream(cur_stream.device)

        torch.mtia.set_stream(cur_stream)



    def __exit__(self, type: Any, value: Any, traceback: Any):

                                                       

        cur_stream = self.stream

                                                               

        if cur_stream is None or self.idx == -1:

            return



                                                 

                                

        if self.src_prev_stream.device != cur_stream.device:                            

            torch.mtia.set_stream(self.dst_prev_stream)                          

        torch.mtia.set_stream(self.src_prev_stream)                          





def _set_stream_by_id(stream_id, device_index, device_type):

    

    torch._C._mtia_setStream(stream_id, device_index, device_type)





def stream(stream: Optional["torch.mtia.Stream"]) -> StreamContext:

    

    return StreamContext(stream)





def get_rng_state(device: Union[int, str, torch.device] = "mtia") -> Tensor:

    

    warnings.warn(

        "get_rng_state is not implemented in torch.mtia",

        UserWarning,

        stacklevel=2,

    )

    return torch.zeros([1], dtype=torch.uint8, device=device)





def set_rng_state(

    new_state: Tensor, device: Union[int, str, torch.device] = "mtia"

) -> None:

    

    warnings.warn(

        "set_rng_state is not implemented in torch.mtia",

        UserWarning,

        stacklevel=2,

    )





from .memory import *              





__all__ = [

    "init",

    "is_available",

    "is_initialized",

    "synchronize",

    "device_count",

    "current_device",

    "current_stream",

    "default_stream",

    "memory_stats",

    "max_memory_allocated",

    "memory_allocated",

    "reset_peak_memory_stats",

    "get_device_capability",

    "get_device_properties",

    "record_memory_history",

    "snapshot",

    "attach_out_of_memory_observer",

    "empty_cache",

    "set_device",

    "set_stream",

    "stream",

    "device",

    "set_rng_state",

    "get_rng_state",

    "is_bf16_supported",

]

