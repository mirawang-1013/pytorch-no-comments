                          

r"""
This package implements abstractions found in ``torch.cuda``
to facilitate writing device-agnostic code.
"""



from contextlib import AbstractContextManager

from typing import Any, Optional, Union



import torch



from .. import device as _device

from . import amp





__all__ = [

    "is_available",

    "is_initialized",

    "synchronize",

    "current_device",

    "current_stream",

    "stream",

    "set_device",

    "device_count",

    "Stream",

    "StreamContext",

    "Event",

]





def _is_avx2_supported() -> bool:

    

    return torch._C._cpu._is_avx2_supported()





def _is_avx512_supported() -> bool:

    

    return torch._C._cpu._is_avx512_supported()





def _is_avx512_bf16_supported() -> bool:

    

    return torch._C._cpu._is_avx512_bf16_supported()





def _is_vnni_supported() -> bool:

    

                                                                                           

    return torch._C._cpu._is_avx512_vnni_supported()





def _is_amx_tile_supported() -> bool:

    

    return torch._C._cpu._is_amx_tile_supported()





def _is_amx_fp16_supported() -> bool:

    

    return torch._C._cpu._is_amx_fp16_supported()





def _init_amx() -> bool:

    

    return torch._C._cpu._init_amx()





def is_available() -> bool:

    

    return True





def synchronize(device: torch.types.Device = None) -> None:

    





class Stream:

    



    def __init__(self, priority: int = -1) -> None:

        pass



    def wait_stream(self, stream) -> None:

        pass



    def record_event(self) -> None:

        pass



    def wait_event(self, event) -> None:

        pass





class Event:

    def query(self) -> bool:

        return True



    def record(self, stream=None) -> None:

        pass



    def synchronize(self) -> None:

        pass



    def wait(self, stream=None) -> None:

        pass





_default_cpu_stream = Stream()

_current_stream = _default_cpu_stream





def current_stream(device: torch.types.Device = None) -> Stream:

    

    return _current_stream





class StreamContext(AbstractContextManager):

    



    cur_stream: Optional[Stream]



    def __init__(self, stream):

        self.stream = stream

        self.prev_stream = _default_cpu_stream



    def __enter__(self):

        cur_stream = self.stream

        if cur_stream is None:

            return



        global _current_stream

        self.prev_stream = _current_stream

        _current_stream = cur_stream



    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:

        cur_stream = self.stream

        if cur_stream is None:

            return



        global _current_stream

        _current_stream = self.prev_stream





def stream(stream: Stream) -> AbstractContextManager:

    

    return StreamContext(stream)





def device_count() -> int:

    

    return 1





def set_device(device: torch.types.Device) -> None:

    





def current_device() -> str:

    

    return "cpu"





def is_initialized() -> bool:

    

    return True

