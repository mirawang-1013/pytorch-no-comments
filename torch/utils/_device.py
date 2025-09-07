                          

import functools

from typing import Optional



import torch

from torch._C import _len_torch_function_stack

from torch.overrides import _pop_mode, _push_mode, TorchFunctionMode

from torch.utils._contextlib import context_decorator





CURRENT_DEVICE: Optional[torch.device] = None





@functools.lru_cache(1)

def _device_constructors():

    return {

                       

        torch.empty,

        torch.empty_permuted,

        torch.empty_strided,

        torch.empty_quantized,

        torch.ones,

        torch.arange,

        torch.bartlett_window,

        torch.blackman_window,

        torch.eye,

        torch.fft.fftfreq,

        torch.fft.rfftfreq,

        torch.full,

        torch.hamming_window,

        torch.hann_window,

        torch.kaiser_window,

        torch.linspace,

        torch.logspace,

        torch.nested.nested_tensor,

                                                               

                       

        torch.rand,

        torch.randn,

        torch.randint,

        torch.randperm,

        torch.range,

        torch.sparse_coo_tensor,

        torch.sparse_compressed_tensor,

        torch.sparse_csr_tensor,

        torch.sparse_csc_tensor,

        torch.sparse_bsr_tensor,

        torch.sparse_bsc_tensor,

        torch.tril_indices,

        torch.triu_indices,

        torch.zeros,

        torch.asarray,

                    

        torch.tensor,

        torch.as_tensor,

        torch.scalar_tensor,

    }





                                                               

class DeviceContext(TorchFunctionMode):

    def __init__(self, device):

        self.device = torch.device(device)



    def __enter__(self):

        global CURRENT_DEVICE

        self.old_device = CURRENT_DEVICE

        CURRENT_DEVICE = self.device

                                                              

                                                                 

                                                                         

                                  

        cur_stack = [_pop_mode() for _ in range(_len_torch_function_stack())]



        _push_mode(self)



        for mode in reversed(cur_stack):

            _push_mode(mode)



    def __exit__(self, exc_type, exc_val, exc_tb):

        global CURRENT_DEVICE

        CURRENT_DEVICE = self.old_device

        cur_stack = []

                                                                                    

                                                                                             

                                             

        for _ in range(_len_torch_function_stack() - 1):

            mode = _pop_mode()

            assert not isinstance(mode, DeviceContext)

            cur_stack.append(mode)



        if _len_torch_function_stack() > 0:

            mode = _pop_mode()

            assert isinstance(mode, DeviceContext)



        for mode in reversed(cur_stack):

            _push_mode(mode)



    def __torch_function__(self, func, types, args=(), kwargs=None):

        kwargs = kwargs or {}

        if func in _device_constructors() and kwargs.get("device") is None:

            kwargs["device"] = self.device

        return func(*args, **kwargs)





                                                               

def device_decorator(device, func):

    return context_decorator(lambda: device, func)





def set_device(device):

    

    return lambda func: device_decorator(torch.device(device), func)

