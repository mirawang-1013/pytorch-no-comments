                          

import collections

import functools

import warnings

from typing import Any, Optional



import torch

from torch.types import _dtype





try:

    import numpy as np



    HAS_NUMPY = True

except ModuleNotFoundError:

    HAS_NUMPY = False

    np = None                            



__all__ = [

    "autocast_decorator",

    "autocast",

    "is_autocast_available",

    "custom_fwd",

    "custom_bwd",

]





def is_autocast_available(device_type: str) -> bool:

    

    return torch._C._is_autocast_available(device_type)





def autocast_decorator(autocast_instance, func):

    @functools.wraps(func)

    def decorate_autocast(*args, **kwargs):

        with autocast_instance:

            return func(*args, **kwargs)



    decorate_autocast.__script_unsupported = (                              

        "@autocast() decorator is not supported in script mode"

    )

    return decorate_autocast





class autocast:

    



    def __init__(

        self,

        device_type: str,

        dtype: Optional[_dtype] = None,

        enabled: bool = True,

        cache_enabled: Optional[bool] = None,

    ):

        if not isinstance(device_type, str):

            raise ValueError(

                f"Expected `device_type` of type `str`, got: `{type(device_type)}`"

            )

        if dtype is None:

            dtype = torch.get_autocast_dtype(device_type)

        if torch._jit_internal.is_scripting():

            self._enabled = enabled

            self.device = device_type

            self.fast_dtype = dtype

            assert dtype is not None

            return

        self.device = device_type

        if not is_autocast_available(self.device):

            raise RuntimeError(

                f"User specified an unsupported autocast device_type '{self.device}'"

            )

        self.custom_backend_name = torch._C._get_privateuse1_backend_name()

        self.fast_dtype = torch.get_autocast_dtype(self.device)

        if self.device == self.custom_backend_name:

            necessary_funcs = [

                "get_amp_supported_dtype",

            ]

            message = f"Tried to use AMP with the `{self.custom_backend_name}` backend, but the backend has not "

            message += "registered a module or  the module miss some necessary funcs. The backend should register "

            message += "a module by `torch._register_device_module`, and the module must have these funcs: \n"

            message += "`get_amp_supported_dtype() -> List[torch.dtype]`. \n"



            assert hasattr(torch, self.custom_backend_name), message

            self.custom_device_mod = getattr(torch, self.custom_backend_name)

            for func in necessary_funcs:

                assert hasattr(self.custom_device_mod, func), (

                    message + f"But the func `{func}` is missing. \n"

                )



        self._cache_enabled = torch.is_autocast_cache_enabled()

        if (

            enabled

            and self.device == "cuda"

            and torch.cuda.amp.common.amp_definitely_not_available()

        ):

            warnings.warn(

                "User provided device_type of 'cuda', but CUDA is not available. Disabling"

            )

            enabled = False

        if dtype is not None:

            self.fast_dtype = dtype

        if cache_enabled is not None:

            self._cache_enabled = cache_enabled



        if self.device == "cpu":

            supported_dtype = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtype and enabled:

                error_message = "In CPU autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += "CPU Autocast only supports dtype of "

                error_message += (

                    ", ".join(str(dtype) for dtype in supported_dtype) + " currently."

                )

                warnings.warn(error_message)

                enabled = False

        elif self.device == "mtia":

            supported_dtype = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtype:

                error_message = "In MTIA autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += "MTIA Autocast only supports dtypes of torch.bfloat16 and torch.float16 currently."

                warnings.warn(error_message)

                enabled = False

        elif self.device == "maia":

            supported_dtype = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtype:

                error_message = "In MAIA autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += "MAIA Autocast only supports dtypes of torch.bfloat16 and torch.float16 currently."

                warnings.warn(error_message)

                enabled = False

        elif self.device == "xpu":

            supported_dtype = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtype:

                error_message = "In XPU autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += "XPU Autocast only supports dtypes of torch.bfloat16 and torch.float16 currently."

                warnings.warn(error_message)

                enabled = False

        elif self.device == "ipu":

            supported_dtypes = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtypes:

                error_message = "In IPU autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += "IPU Autocast only supports dtypes of torch.bfloat16 and torch.float16 currently."

                warnings.warn(error_message)

                enabled = False

        elif self.device == "hpu":

            supported_dtype = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtype:

                error_message = "In HPU autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += "HPU Autocast only supports dtypes of torch.bfloat16 and torch.float16 currently."

                warnings.warn(error_message)

                enabled = False

        elif self.device == self.custom_backend_name:

            supported_dtype = self.custom_device_mod.get_amp_supported_dtype()

            if self.fast_dtype not in supported_dtype:

                error_message = f"In {self.custom_backend_name} autocast, but the target dtype is not supported. "

                error_message += f"Disabling autocast.\n {self.custom_backend_name} Autocast only supports dtypes of "

                error_message += (

                    ", ".join(str(dtype) for dtype in supported_dtype) + " currently."

                )

                warnings.warn(error_message)

                enabled = False

        elif self.device == "cuda":

            if (

                enabled

                and self.fast_dtype == torch.bfloat16

                and not torch.cuda.is_bf16_supported()

            ):

                raise RuntimeError(

                    "Current CUDA Device does not support bfloat16. Please switch dtype to float16."

                )

        elif self.device == "mps":

            supported_dtype = [torch.bfloat16, torch.float16]

            if self.fast_dtype not in supported_dtype:

                error_message = (

                    "In MPS autocast, but the target dtype is not supported. Disabling autocast.\n"

                    "MPS Autocast only supports dtype of torch.bfloat16 and torch.float16 currently."

                )

                warnings.warn(error_message)

                enabled = False

            elif self.fast_dtype == torch.bfloat16:

                if not torch.backends.mps.is_macos_or_newer(14, 0):

                    error_message = (

                        "In MPS autocast, but the target dtype torch.bfloat16 is not supported "

                        "on macOS versions below 14. Disabling autocast."

                    )

                    warnings.warn(error_message)

                    enabled = False

        elif self.device == "xla":

            supported_dtype = [torch.float16, torch.bfloat16]

            if self.fast_dtype not in supported_dtype:

                error_message = "In XLA autocast, but the target dtype is not supported. Disabling autocast.\n"

                error_message += (

                    "XLA Autocast only supports dtype of torch.bfloat16 currently."

                )

                warnings.warn(error_message)

                enabled = False

        self._enabled = enabled



    def __enter__(self):

        if torch._jit_internal.is_scripting():

            assert self.fast_dtype is not None

            return self



        self.prev_cache_enabled = torch.is_autocast_cache_enabled()

        self.prev = torch.is_autocast_enabled(self.device)

        self.prev_fastdtype = torch.get_autocast_dtype(self.device)

        torch.set_autocast_enabled(self.device, self._enabled)

        torch.set_autocast_dtype(self.device, self.fast_dtype)                          

        torch.autocast_increment_nesting()

        torch.set_autocast_cache_enabled(self._cache_enabled)



                                                                              

                                                                                       

                                                         

        if torch._C._is_torch_function_mode_enabled():

            stacks = torch.overrides._get_current_function_mode_stack()

            for mode in stacks:

                if isinstance(

                    mode,

                    torch.fx.experimental.proxy_tensor.PreDispatchTorchFunctionMode,

                ):

                    args = (

                        self.device,

                        self.fast_dtype,

                        self._enabled,

                        self._cache_enabled,

                    )

                    mode.__torch_function__(torch.amp._enter_autocast, (), args)

                    return self



        return self



    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any):                          

        if torch._jit_internal.is_scripting():

            return



                                                                                                 

        if torch.autocast_decrement_nesting() == 0:

            torch.clear_autocast_cache()

        torch.set_autocast_enabled(self.device, self.prev)

        torch.set_autocast_dtype(self.device, self.prev_fastdtype)

        torch.set_autocast_cache_enabled(self.prev_cache_enabled)



                                                                              

                                                                                       

                                                         

        if torch._C._is_torch_function_mode_enabled():

            stacks = torch.overrides._get_current_function_mode_stack()

            for mode in stacks:

                if isinstance(

                    mode,

                    torch.fx.experimental.proxy_tensor.PreDispatchTorchFunctionMode,

                ):

                    mode.__torch_function__(torch.amp._exit_autocast, (), ())

                                                                                    

                                                                       

                    return False

        return False



    def __call__(self, func):

        if torch._jit_internal.is_scripting():

            return func

        return autocast_decorator(self, func)





                                                

                                                                 

                                                

def _enter_autocast(*vals):

                                                                                                         

    if torch._C._is_torch_function_mode_enabled():

        return torch.overrides.handle_torch_function(

            torch.amp._enter_autocast, [], *vals

        )

    mode = torch.amp.autocast(*vals)

    mode.__enter__()

    return mode





def _exit_autocast(mode):

    if torch._C._is_torch_function_mode_enabled():

        return torch.overrides.handle_torch_function(torch.amp._exit_autocast, [], mode)

    mode.__exit__(None, None, None)





                                                                                                         

                                         

def _cast(value, device_type: str, dtype: _dtype):

    if isinstance(value, torch.Tensor):

        is_eligible = (

            value.is_floating_point()

            and value.device.type == device_type

            and (value.dtype is not torch.float64)

        )

        return value.to(dtype) if is_eligible else value

    elif isinstance(value, (str, bytes)):

        return value

    elif HAS_NUMPY and isinstance(value, np.ndarray):

        return value

    elif isinstance(value, collections.abc.Mapping):

        return {

            _cast(k, device_type, dtype): _cast(v, device_type, dtype)

            for k, v in value.items()

        }

    elif isinstance(value, collections.abc.Iterable):

        iterable = (_cast(v, device_type, dtype) for v in value)

        if isinstance(value, (list, tuple)):

            return type(value)(iterable)

        else:

            return iterable

    else:

        return value





def custom_fwd(

    fwd=None,

    *,

    device_type: str,

    cast_inputs: Optional[_dtype] = None,

):

    

    if not isinstance(device_type, str):

        raise ValueError(

            f"Expected `device_type` of type `str`, got: `{type(device_type)}`"

        )

    if fwd is None:

        return functools.partial(

            custom_fwd, device_type=device_type, cast_inputs=cast_inputs

        )



    @functools.wraps(fwd)

    def decorate_fwd(*args, **kwargs):

        args[0]._dtype = torch.get_autocast_dtype(device_type)

        if cast_inputs is None:

            args[0]._fwd_used_autocast = torch.is_autocast_enabled(device_type)

            return fwd(*args, **kwargs)

        else:

            autocast_context = torch.is_autocast_enabled(device_type)

            args[0]._fwd_used_autocast = False

            if autocast_context:

                with autocast(device_type=device_type, enabled=False):

                    return fwd(

                        *_cast(args, device_type, cast_inputs),

                        **_cast(kwargs, device_type, cast_inputs),

                    )

            else:

                return fwd(*args, **kwargs)



    return decorate_fwd





                                                                                                

                                                                                              

                                     

def custom_bwd(bwd=None, *, device_type: str):

    



    if not isinstance(device_type, str):

        raise ValueError(

            f"Expected `device_type` of type `str`, got: `{type(device_type)}`"

        )

    if bwd is None:

        return functools.partial(custom_bwd, device_type=device_type)



    @functools.wraps(bwd)

    def decorate_bwd(*args, **kwargs):

        with autocast(

            device_type=device_type,

            enabled=args[0]._fwd_used_autocast,

            dtype=args[0]._dtype,

        ):

            return bwd(*args, **kwargs)



    return decorate_bwd

