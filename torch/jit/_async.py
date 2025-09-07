                          

"""Async API.

This module contains the API for parallelism in TorchScript, notably:
    * torch.jit.fork
    * torch.jit.wait

This is not intended to be imported directly; please use the exposed
functionalities in `torch.jit`.
"""



import torch

from torch._jit_internal import Future

from torch.jit._builtins import _register_builtin

from torch.utils import set_module





set_module(Future, "torch.jit")





def fork(func, *args, **kwargs):

    

    return torch._C.fork(func, *args, **kwargs)





def wait(future):

    

    return torch._C.wait(future)





_register_builtin(wait, "aten::wait")

