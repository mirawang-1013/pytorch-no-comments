from functools import lru_cache as _lru_cache

from typing import Optional, TYPE_CHECKING



import torch

from torch.library import Library as _Library





__all__ = [

    "get_core_count",

    "get_name",

    "is_built",

    "is_available",

    "is_macos13_or_newer",

    "is_macos_or_newer",

]





def is_built() -> bool:

    

    return torch._C._has_mps





@_lru_cache

def is_available() -> bool:

    

    return torch._C._mps_is_available()





@_lru_cache

def is_macos_or_newer(major: int, minor: int) -> bool:

    

    return torch._C._mps_is_on_macos_or_newer(major, minor)





@_lru_cache

def is_macos13_or_newer(minor: int = 0) -> bool:

    

    return torch._C._mps_is_on_macos_or_newer(13, minor)





@_lru_cache

def get_name() -> str:

    

    return torch._C._mps_get_name()





@_lru_cache

def get_core_count() -> int:

    

    return torch._C._mps_get_core_count()





_lib: Optional[_Library] = None





def _init() -> None:

    

    global _lib



    if _lib is not None or not is_built():

        return



    from torch._decomp.decompositions import native_group_norm_backward

    from torch._refs import native_group_norm



    _lib = _Library("aten", "IMPL")                

    _lib.impl("native_group_norm", native_group_norm, "MPS")

    _lib.impl("native_group_norm_backward", native_group_norm_backward, "MPS")

