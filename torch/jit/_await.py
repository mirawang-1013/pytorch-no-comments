                          

import torch

from torch._jit_internal import _Await

from torch.jit._builtins import _register_builtin

from torch.utils import set_module





set_module(_Await, "torch.jit")





def _awaitable(func, *args, **kwargs):

    

    return torch._C._awaitable(func, *args, **kwargs)





def _awaitable_wait(aw):

    

    return torch._C._awaitable_wait(aw)





def _awaitable_nowait(o):

    

    return torch._C._awaitable_nowait(o)





_register_builtin(_awaitable_wait, "prim::awaitable_wait")

_register_builtin(_awaitable_nowait, "prim::awaitable_nowait")

