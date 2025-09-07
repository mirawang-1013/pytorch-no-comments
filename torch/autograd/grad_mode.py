                          

from typing import Any, Union



import torch

from torch.utils._contextlib import (

    _DecoratorContextManager,

    _NoParamDecoratorContextManager,

    F,

)





__all__ = [

    "no_grad",

    "enable_grad",

    "set_grad_enabled",

    "inference_mode",

    "set_multithreading_enabled",

]





class no_grad(_NoParamDecoratorContextManager):

    



    def __init__(self) -> None:

        if not torch._jit_internal.is_scripting():

            super().__init__()

        self.prev = False



    def __enter__(self) -> None:

        self.prev = torch.is_grad_enabled()

        torch.set_grad_enabled(False)



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        torch.set_grad_enabled(self.prev)





class enable_grad(_NoParamDecoratorContextManager):

    



    def __enter__(self) -> None:

        self.prev = torch.is_grad_enabled()

        torch._C._set_grad_enabled(True)



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        torch._C._set_grad_enabled(self.prev)





class set_grad_enabled(_DecoratorContextManager):

    



    def __init__(self, mode: bool) -> None:

        self.prev = torch.is_grad_enabled()

        self.mode = mode

        torch._C._set_grad_enabled(mode)



    def __call__(self, orig_func: F) -> F:

        torch._C._set_grad_enabled(self.prev)

        return super().__call__(orig_func)



    def __enter__(self) -> None:

        torch._C._set_grad_enabled(self.mode)



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        torch._C._set_grad_enabled(self.prev)



    def __str__(self) -> str:

        return f"{torch.typename(self)}(mode={self.mode})"



    def __repr__(self) -> str:

        return str(self)



    def clone(self) -> "set_grad_enabled":

        

        return self.__class__(self.mode)





class inference_mode(_DecoratorContextManager):

    



    def __init__(self, mode: bool = True) -> None:

        if not torch._jit_internal.is_scripting():

            super().__init__()

        self.mode = mode



    def __new__(cls, mode=True):

        if isinstance(mode, bool):

            return super().__new__(cls)

        return cls()(mode)



    def __enter__(self) -> None:

        self._inference_mode_context = torch._C._InferenceMode(self.mode)

        self._inference_mode_context.__enter__()



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        self._inference_mode_context.__exit__(exc_type, exc_value, traceback)



    def clone(self) -> "inference_mode":

        

        return self.__class__(self.mode)





def _enter_inference_mode(mode):

    mode_context = torch._C._InferenceMode(mode)

    mode_context.__enter__()

    return mode_context





def _exit_inference_mode(mode):

    mode.__exit__(None, None, None)





class set_multithreading_enabled(_DecoratorContextManager):

    



    def __init__(self, mode: bool) -> None:

        self.prev = torch._C._is_multithreading_enabled()

        torch._C._set_multithreading_enabled(mode)

        self.mode = mode



    def __enter__(self) -> None:

        pass



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        torch._C._set_multithreading_enabled(self.prev)



    def clone(self) -> "set_multithreading_enabled":

        

        return self.__class__(self.mode)





class _force_original_view_tracking(_DecoratorContextManager):

    



    def __init__(self, mode: bool) -> None:

        self.prev = torch._C._is_view_replay_enabled()

        torch._C._set_view_replay_enabled(mode)

        self.mode = mode



    def __enter__(self) -> None:

        pass



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        torch._C._set_view_replay_enabled(self.prev)



    def clone(self):

        return self.__class__(self.mode)





class _unsafe_preserve_version_counter(_DecoratorContextManager):

    



    def __init__(self, tensors: Union[torch.Tensor, tuple[torch.Tensor, ...]]) -> None:

        self.tensors = (tensors,) if isinstance(tensors, torch.Tensor) else tensors

        assert isinstance(self.tensors, tuple)

        self.prev_versions = tuple(t._version for t in self.tensors)



    def __enter__(self) -> None:

        pass



    def __exit__(self, *args) -> None:

        torch._C._autograd._unsafe_set_version_counter(self.tensors, self.prev_versions)

