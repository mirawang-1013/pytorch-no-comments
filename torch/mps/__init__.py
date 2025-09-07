                          

r"""
This package enables an interface for accessing MPS (Metal Performance Shaders) backend in Python.
Metal is Apple's API for programming metal GPU (graphics processor unit). Using MPS means that increased
performance can be achieved, by running work on the metal GPU(s).
See https://developer.apple.com/documentation/metalperformanceshaders for more details.
"""



from typing import Union



import torch

from torch import Tensor





_is_in_bad_fork = getattr(torch._C, "_mps_is_in_bad_fork", lambda: False)

_default_mps_generator: torch._C.Generator = None                            





                                                

def _get_default_mps_generator() -> torch._C.Generator:

    global _default_mps_generator

    if _default_mps_generator is None:

        _default_mps_generator = torch._C._mps_get_default_generator()

    return _default_mps_generator





def device_count() -> int:

    

    return int(torch._C._has_mps and torch._C._mps_is_available())





def synchronize() -> None:

    

    return torch._C._mps_deviceSynchronize()





def get_rng_state(device: Union[int, str, torch.device] = "mps") -> Tensor:

    

    return _get_default_mps_generator().get_state()





def set_rng_state(

    new_state: Tensor, device: Union[int, str, torch.device] = "mps"

) -> None:

    

    new_state_copy = new_state.clone(memory_format=torch.contiguous_format)

    _get_default_mps_generator().set_state(new_state_copy)





def manual_seed(seed: int) -> None:

    

                                                               

                                                                

                                                             

                   

    if not torch._C._has_mps:

        return

    seed = int(seed)

    _get_default_mps_generator().manual_seed(seed)





def seed() -> None:

    

    _get_default_mps_generator().seed()





def empty_cache() -> None:

    

    torch._C._mps_emptyCache()





def set_per_process_memory_fraction(fraction) -> None:

    



    if not isinstance(fraction, float):

        raise TypeError("Invalid type for fraction argument, must be `float`")

    if fraction < 0 or fraction > 2:

        raise ValueError(f"Invalid fraction value: {fraction}. Allowed range: 0~2")



    torch._C._mps_setMemoryFraction(fraction)





def current_allocated_memory() -> int:

    

    return torch._C._mps_currentAllocatedMemory()





def driver_allocated_memory() -> int:

    

    return torch._C._mps_driverAllocatedMemory()





def recommended_max_memory() -> int:

    

    return torch._C._mps_recommendedMaxMemory()





def compile_shader(source: str):

    

    from pathlib import Path



    from torch.utils._cpp_embed_headers import _embed_headers



    if not hasattr(torch._C, "_mps_compileShader"):

        raise RuntimeError("MPS is not available")

    source = _embed_headers(

        [l + "\n" for l in source.split("\n")],

        [Path(__file__).parent.parent / "include"],

        set(),

    )

    return torch._C._mps_compileShader(source)





def is_available() -> bool:

    return device_count() > 0





from . import profiler

from .event import Event





__all__ = [

    "compile_shader",

    "device_count",

    "get_rng_state",

    "manual_seed",

    "seed",

    "set_rng_state",

    "synchronize",

    "empty_cache",

    "set_per_process_memory_fraction",

    "current_allocated_memory",

    "driver_allocated_memory",

    "Event",

    "profiler",

    "recommended_max_memory",

    "is_available",

]

