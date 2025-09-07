                          

"""This module contains functions and classes that alter the behavior of torch.nn.functional.scaled_dot_product_attention"""



import contextlib

from collections.abc import Iterable

from typing import Union

from warnings import warn



import torch.backends.cuda

from torch._C import _SDPBackend as SDPBackend

from torch.backends.cuda import (

    can_use_efficient_attention,

    can_use_flash_attention,

    SDPAParams,

)





__all__: list[str] = ["SDPBackend", "sdpa_kernel", "WARN_FOR_UNFUSED_KERNELS"]



                       

                                                             

                                            

                                                                                       

                                                                                         

                          

                                                    

WARN_FOR_UNFUSED_KERNELS = False





                                 

                                                                                                             

SDPBackend = SDPBackend

r"""An enum-like class that contains the different backends for scaled dot product attention.
    This backend class is designed to be used with the sdpa_kernel context manager.

    The following Enums are available:
        - ERROR: An error occurred when trying to determine the backend.
        - MATH: The math backend for scaled dot product attention.
        - FLASH_ATTENTION: The flash attention backend for scaled dot product attention.
        - EFFICIENT_ATTENTION: The efficient attention backend for scaled dot product attention.
        - CUDNN_ATTENTION: The cuDNN backend for scaled dot product attention.
        - OVERRIDEABLE: The overridable backend for extension.

    See :func:`torch.nn.attention.sdpa_kernel` for more details.

    .. warning:: This class is in beta and subject to change.
"""

SDPBackend.__module__ = __name__

SDPBackend.__name__ = "SDPBackend"





def _raise_kernel_warnings(params: SDPAParams) -> None:

    

    if WARN_FOR_UNFUSED_KERNELS:

        if not can_use_efficient_attention(params):

            warn("Efficient attention can't be used because:")

            can_use_efficient_attention(params, True)

        if not can_use_flash_attention(params):

            warn("Flash attention can't be used because:")

            can_use_flash_attention(params, True)





_backend_names = {

    "cudnn": "CUDNN_ATTENTION",

    "flash": "FLASH_ATTENTION",

    "mem_efficient": "EFFICIENT_ATTENTION",

    "math": "MATH",

    "overrideable": "OVERRIDEABLE",

}





def _backend_from_string(name: str):

    return getattr(SDPBackend, name)





def _cur_sdpa_kernel_backends(with_priority: bool = False):

    backends = []

    for name, val in _backend_names.items():

        if getattr(torch._C, f"_get_{name}_sdp_enabled")():

            backends.append(getattr(SDPBackend, val))

    if with_priority:

        curr_priority = torch._C._get_sdp_priority_order()

        backends = sorted(

            backends, key=lambda backend: curr_priority.index(int(backend))

        )

    return backends





def _sdpa_kernel(backends: Iterable, set_priority: bool = False):

    for name, val in _backend_names.items():

        enabled = getattr(SDPBackend, val) in backends

        getattr(torch._C, f"_set_sdp_use_{name}")(enabled)

    if set_priority:

                                          

        user_priority = [int(backend) for backend in backends]

        previous_priority = torch._C._get_sdp_priority_order()

        for backend in previous_priority:

            if backend not in user_priority:

                user_priority.append(int(backend))

        torch._C._set_sdp_priority_order(user_priority)





@contextlib.contextmanager

def sdpa_kernel(

    backends: Union[list[SDPBackend], SDPBackend], set_priority: bool = False

):

    

    assert isinstance(backends, (list, SDPBackend)), (

        "Backend must be an instance of SDPBackend or a list of SDPBackend instances"

    )



    if isinstance(backends, SDPBackend):

        backends = [backends]



    backends = list(dict.fromkeys(backends))



    previous_backends = _cur_sdpa_kernel_backends(with_priority=set_priority)

    try:

        _sdpa_kernel(backends, set_priority)

        yield {}

    finally:

        _sdpa_kernel(previous_backends, set_priority)





                                                                        

@contextlib.contextmanager

def _sdpa_kernel_variadic(*backends: SDPBackend):

    with sdpa_kernel(list(backends)):

        yield





def _get_flash_version() -> str:

    

    return "2.5.7"

