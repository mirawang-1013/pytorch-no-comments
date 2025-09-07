                          

import contextlib

from typing import Union

from typing_extensions import deprecated



import torch





__all__ = [

    "is_built",

    "cuFFTPlanCacheAttrContextProp",

    "cuFFTPlanCache",

    "cuFFTPlanCacheManager",

    "cuBLASModule",

    "preferred_linalg_library",

    "preferred_blas_library",

    "preferred_rocm_fa_library",

    "cufft_plan_cache",

    "matmul",

    "SDPAParams",

    "enable_cudnn_sdp",

    "cudnn_sdp_enabled",

    "enable_flash_sdp",

    "flash_sdp_enabled",

    "enable_mem_efficient_sdp",

    "mem_efficient_sdp_enabled",

    "math_sdp_enabled",

    "enable_math_sdp",

    "allow_fp16_bf16_reduction_math_sdp",

    "fp16_bf16_reduction_math_sdp_allowed",

    "is_flash_attention_available",

    "can_use_flash_attention",

    "can_use_efficient_attention",

    "can_use_cudnn_attention",

    "sdp_kernel",

]





def is_built():

    

    return torch._C._has_cuda





class cuFFTPlanCacheAttrContextProp:

                                                                               

                                                                    

    def __init__(self, getter, setter):

        self.getter = getter

        self.setter = setter



    def __get__(self, obj, objtype):

        return self.getter(obj.device_index)



    def __set__(self, obj, val):

        if isinstance(self.setter, str):

            raise RuntimeError(self.setter)

        self.setter(obj.device_index, val)





class cuFFTPlanCache:

    



    def __init__(self, device_index):

        self.device_index = device_index



    size = cuFFTPlanCacheAttrContextProp(

        torch._cufft_get_plan_cache_size,

        ".size is a read-only property showing the number of plans currently in the "

        "cache. To change the cache capacity, set cufft_plan_cache.max_size.",

    )



    max_size = cuFFTPlanCacheAttrContextProp(

        torch._cufft_get_plan_cache_max_size, torch._cufft_set_plan_cache_max_size

    )



    def clear(self):

        return torch._cufft_clear_plan_cache(self.device_index)





class cuFFTPlanCacheManager:

    



    __initialized = False



    def __init__(self):

        self.caches = []

        self.__initialized = True



    def __getitem__(self, device):

        index = torch.cuda._utils._get_device_index(device)

        if index < 0 or index >= torch.cuda.device_count():

            raise RuntimeError(

                f"cufft_plan_cache: expected 0 <= device index < {torch.cuda.device_count()}, but got "

                f"device with index {index}"

            )

        if len(self.caches) == 0:

            self.caches.extend(

                cuFFTPlanCache(index) for index in range(torch.cuda.device_count())

            )

        return self.caches[index]



    def __getattr__(self, name):

        return getattr(self[torch.cuda.current_device()], name)



    def __setattr__(self, name, value):

        if self.__initialized:

            return setattr(self[torch.cuda.current_device()], name, value)

        else:

            return super().__setattr__(name, value)





class cuBLASModule:

    def __getattr__(self, name):

        if name == "allow_tf32":

            return torch._C._get_cublas_allow_tf32()

        elif name == "allow_fp16_reduced_precision_reduction":

            return torch._C._get_cublas_allow_fp16_reduced_precision_reduction()

        elif name == "allow_bf16_reduced_precision_reduction":

            return torch._C._get_cublas_allow_bf16_reduced_precision_reduction()

        elif name == "allow_fp16_accumulation":

            return torch._C._get_cublas_allow_fp16_accumulation()

        elif name == "fp32_precision":

            return torch._C._get_fp32_precision_getter("cuda", "matmul")

        raise AttributeError("Unknown attribute " + name)



    def __setattr__(self, name, value):

        if name == "allow_tf32":

            return torch._C._set_cublas_allow_tf32(value)

        elif name == "allow_fp16_reduced_precision_reduction":

            return torch._C._set_cublas_allow_fp16_reduced_precision_reduction(value)

        elif name == "allow_bf16_reduced_precision_reduction":

            return torch._C._set_cublas_allow_bf16_reduced_precision_reduction(value)

        elif name == "allow_fp16_accumulation":

            return torch._C._set_cublas_allow_fp16_accumulation(value)

        elif name == "fp32_precision":

            return torch._C._set_fp32_precision_setter("cuda", "matmul", value)

        raise AttributeError("Unknown attribute " + name)





_LinalgBackends = {

    "default": torch._C._LinalgBackend.Default,

    "cusolver": torch._C._LinalgBackend.Cusolver,

    "magma": torch._C._LinalgBackend.Magma,

}

_LinalgBackends_str = ", ".join(_LinalgBackends.keys())





def preferred_linalg_library(

    backend: Union[None, str, torch._C._LinalgBackend] = None,

) -> torch._C._LinalgBackend:

    

    if backend is None:

        pass

    elif isinstance(backend, str):

        if backend not in _LinalgBackends:

            raise RuntimeError(

                f"Unknown input value. Choose from: {_LinalgBackends_str}."

            )

        torch._C._set_linalg_preferred_backend(_LinalgBackends[backend])

    elif isinstance(backend, torch._C._LinalgBackend):

        torch._C._set_linalg_preferred_backend(backend)

    else:

        raise RuntimeError("Unknown input value type.")



    return torch._C._get_linalg_preferred_backend()





_BlasBackends = {

    "default": torch._C._BlasBackend.Default,

    "cublas": torch._C._BlasBackend.Cublas,

    "hipblas": torch._C._BlasBackend.Cublas,         

    "cublaslt": torch._C._BlasBackend.Cublaslt,

    "hipblaslt": torch._C._BlasBackend.Cublaslt,         

    "ck": torch._C._BlasBackend.Ck,

}

_BlasBackends_str = ", ".join(_BlasBackends.keys())





def preferred_blas_library(

    backend: Union[None, str, torch._C._BlasBackend] = None,

) -> torch._C._BlasBackend:

    

    if backend is None:

        pass

    elif isinstance(backend, str):

        if backend not in _BlasBackends:

            raise RuntimeError(

                f"Unknown input value. Choose from: {_BlasBackends_str}."

            )

        torch._C._set_blas_preferred_backend(_BlasBackends[backend])

    elif isinstance(backend, torch._C._BlasBackend):

        torch._C._set_blas_preferred_backend(backend)

    else:

        raise RuntimeError("Unknown input value type.")



    return torch._C._get_blas_preferred_backend()





_ROCmFABackends = {

    "default": torch._C._ROCmFABackend.Default,

    "aotriton": torch._C._ROCmFABackend.AOTriton,

    "ck": torch._C._ROCmFABackend.Ck,

}

_ROCmFABackends_str = ", ".join(_ROCmFABackends.keys())





from torch._C import _SDPAParams as SDPAParams, _SDPBackend as SDPBackend





def preferred_rocm_fa_library(

    backend: Union[None, str, torch._C._ROCmFABackend] = None,

) -> torch._C._ROCmFABackend:

    

    if backend is None:

        pass

    elif isinstance(backend, str):

        if backend not in _ROCmFABackends:

            raise RuntimeError(

                f"Unknown input value. Choose from: {_ROCmFABackends_str}."

            )

        torch._C._set_rocm_fa_preferred_backend(_ROCmFABackends[backend])

    elif isinstance(backend, torch._C._ROCmFABackend):

        torch._C._set_rocm_fa_preferred_backend(backend)

    else:

        raise ValueError(f"Unknown input value. Choose from: {_ROCmFABackends_str}.")



    return torch._C._get_rocm_fa_preferred_backend()





                              

SDPAParams.__module__ = "torch.backends.cuda"

SDPAParams.__name__ = "SDPAParams"





def flash_sdp_enabled():

    

    return torch._C._get_flash_sdp_enabled()





def enable_flash_sdp(enabled: bool):

    

    torch._C._set_sdp_use_flash(enabled)





def mem_efficient_sdp_enabled():

    

    return torch._C._get_mem_efficient_sdp_enabled()





def enable_mem_efficient_sdp(enabled: bool):

    

    torch._C._set_sdp_use_mem_efficient(enabled)





def math_sdp_enabled():

    

    return torch._C._get_math_sdp_enabled()





def enable_math_sdp(enabled: bool):

    

    torch._C._set_sdp_use_math(enabled)





def allow_fp16_bf16_reduction_math_sdp(enabled: bool):

    

    torch._C._set_math_sdp_allow_fp16_bf16_reduction(enabled)





def fp16_bf16_reduction_math_sdp_allowed():

    

    return torch._C._get_math_sdp_allow_fp16_bf16_reduction()





def is_flash_attention_available() -> bool:

    

    return torch._C._is_flash_attention_available()





def can_use_flash_attention(params: SDPAParams, debug: bool = False) -> bool:

    

    return torch._C._can_use_flash_attention(params, debug)





def can_use_efficient_attention(params: SDPAParams, debug: bool = False) -> bool:

    

    return torch._C._can_use_mem_efficient_attention(params, debug)





def can_use_cudnn_attention(params: SDPAParams, debug: bool = False) -> bool:

    

    return torch._C._can_use_cudnn_attention(params, debug)





def cudnn_sdp_enabled():

    

    return torch._C._get_cudnn_sdp_enabled()





def enable_cudnn_sdp(enabled: bool):

    

    torch._C._set_sdp_use_cudnn(enabled)





@contextlib.contextmanager

@deprecated(

    (

        "`torch.backends.cuda.sdp_kernel()` is deprecated. "

        "In the future, this context manager will be removed. "

        "Please see `torch.nn.attention.sdpa_kernel()` for the new context manager, "

        "with updated signature."

    ),

    category=FutureWarning,

)

def sdp_kernel(

    enable_flash: bool = True,

    enable_math: bool = True,

    enable_mem_efficient: bool = True,

    enable_cudnn: bool = True,

):

    

    from torch.nn.attention import sdpa_kernel



    backend_list = []

    if enable_flash:

        backend_list.append(SDPBackend.FLASH_ATTENTION)

    if enable_mem_efficient:

        backend_list.append(SDPBackend.EFFICIENT_ATTENTION)

    if enable_math:

        backend_list.append(SDPBackend.MATH)

    if enable_cudnn:

        backend_list.append(SDPBackend.CUDNN_ATTENTION)



    with sdpa_kernel(backend_list) as context:

        try:

            yield context

        finally:

            pass





cufft_plan_cache = cuFFTPlanCacheManager()

matmul = cuBLASModule()

