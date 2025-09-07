



import functools

import warnings

from typing import Any, Callable, Optional, TYPE_CHECKING, TypeVar, Union

from typing_extensions import deprecated, ParamSpec



import torch

import torch.utils._pytree as pytree





try:

    import numpy as np

except ModuleNotFoundError:

    np = None                            



_P = ParamSpec("_P")

_R = TypeVar("_R")



if TYPE_CHECKING:

                                                

                                                        

    @deprecated(

        "`torch._dynamo.external_utils.is_compiling` is deprecated. Use `torch.compiler.is_compiling` instead.",

        category=FutureWarning,

    )

    def is_compiling() -> bool:

        return torch.compiler.is_compiling()



else:



    def is_compiling() -> bool:

        

                                                                                                    

                                                                                          

        return torch.compiler.is_compiling()





def wrap_inline(fn: Callable[_P, _R]) -> Callable[_P, _R]:

    



    @functools.wraps(fn)

    def inner(*args: _P.args, **kwargs: _P.kwargs) -> _R:

        return fn(*args, **kwargs)



    return inner





def call_hook(

    hook: Callable[..., Optional[torch.Tensor]], *args: Any, **kwargs: Any

) -> torch.Tensor:

    

    result = hook(*args)

    if result is None:

        return args[0]

    elif kwargs.get("hook_type") == "post_acc_grad_hook":

        raise RuntimeError("Tensor post accumulate grad hooks should return None.")

    return result





def wrap_numpy(f: Callable[_P, _R]) -> Callable[_P, _R]:

    

    if not np:

        return f



    @functools.wraps(f)

    def wrap(*args: _P.args, **kwargs: _P.kwargs) -> pytree.PyTree:

        args, kwargs = pytree.tree_map_only(

            torch.Tensor, lambda x: x.numpy(), (args, kwargs)

        )

        out = f(*args, **kwargs)

        return pytree.tree_map_only(np.ndarray, lambda x: torch.as_tensor(x), out)



    return wrap





class FakeBackwardCFunction:

    def __init__(

        self,

        real: torch.autograd.function.BackwardCFunction,

        saved_tensors: list[torch.Tensor],

    ) -> None:

        self.real = real

        self.saved_tensors = saved_tensors



    def __getattr__(self, name: str) -> Any:

        if name == "saved_variables":

            warnings.warn(

                "'saved_variables' is deprecated; use 'saved_tensors'",

                DeprecationWarning,

            )

            return self.saved_tensors



        return getattr(self.real, name)





def call_backward(

    backward_c_function: torch.autograd.function.BackwardCFunction,

    saved_tensors: list[torch.Tensor],

    *args: Any,

) -> Union[torch.Tensor, tuple[torch.Tensor, ...]]:

    fake = FakeBackwardCFunction(backward_c_function, saved_tensors)

    grads = fake._forward_cls.backward(fake, *args)                              



    if not isinstance(grads, tuple):

        grads = (grads,)



    return grads





def normalize_as_list(x: Any) -> list[Any]:

    if isinstance(x, tuple):

        return list(x)

    elif isinstance(x, list):

        return x

    return [x]





def untyped_storage_size(x: torch.Tensor) -> int:

    return x.untyped_storage().size()





class FakeCompiledAutogradEngine:

    @staticmethod

    def queue_callback(

        final_callbacks: list[Callable[[], None]], cb: Callable[[], None]

    ) -> None:

        final_callbacks.append(cb)



    @staticmethod

    def exec_final_callbacks(final_callbacks: list[Callable[[], None]]) -> None:

        i = 0

        while i < len(final_callbacks):

            cb = final_callbacks[i]

            cb()

            i += 1

        final_callbacks.clear()



    @staticmethod

    def _exec_final_callbacks_stub() -> None:

        pass





def call_hook_from_backward_state(

    *args: Any, bw_state: Any, hook_name: str, **kwargs: Any

) -> Any:

    return getattr(bw_state, hook_name)(*args, **kwargs)





def call_module_hooks_from_backward_state(

    _: Any, result: Any, *args: Any, bw_state: Any, hooks_name: str, module_name: str

) -> Any:

    module = getattr(bw_state, module_name)

    hooks = getattr(bw_state, hooks_name)

    for hook in hooks:

        new_result = hook(module, result, *args)

        if new_result is not None:

            result = new_result

    return result





                                                 

def get_nonrecursive_disable_wrapper(fn: Callable[_P, _R]) -> Callable[_P, _R]:

                                                  

                                                                               

    @functools.wraps(fn)

    def nonrecursive_disable_wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:

        return fn(*args, **kwargs)



    return nonrecursive_disable_wrapper





def wrap_dunder_call_ctx_manager(self: Any, func: Callable[_P, _R]) -> Callable[_P, _R]:

    



    @functools.wraps(func)

    def inner(*args: _P.args, **kwargs: _P.kwargs) -> _R:

        with self:

            return func(*args, **kwargs)



    return inner





                                                             

                                                                                              

def unwrap_maybe_dynamic_int(x: Union[torch.Tensor, int]) -> int:

    if isinstance(x, torch.Tensor):

                                                     

        return x.size(1)

    return x





def call_accumulate_grad(

    variable: torch.Tensor, grad: torch.Tensor, has_post_hooks: bool

) -> None:

    updated_grad = torch._dynamo.compiled_autograd.ops.AccumulateGrad(                              

        [grad], variable, variable.grad, has_post_hooks

    )

    variable.grad = updated_grad[0]





def wrap_inline_with_set_fullgraph(

    fn: Callable[_P, _R], fullgraph: bool

) -> Callable[_P, _R]:

                                                                        

                                

    if fullgraph:



        @functools.wraps(fn)

        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:

            with torch._dynamo.set_fullgraph(True):

                return fn(*args, **kwargs)



    else:



        @functools.wraps(fn)

        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:

            with torch._dynamo.set_fullgraph(False):

                return fn(*args, **kwargs)



    return wrapper

