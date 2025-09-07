



from __future__ import annotations



import functools

from typing import Any, Callable, cast, TypeVar





_is_onnx_exporting = False



TCallable = TypeVar("TCallable", bound=Callable[..., Any])





def set_onnx_exporting_flag(func: TCallable) -> TCallable:

    @functools.wraps(func)

    def wrapper(*args: Any, **kwargs: Any) -> Any:

        global _is_onnx_exporting

        _is_onnx_exporting = True

        try:

            return func(*args, **kwargs)

        finally:

                                                          

            _is_onnx_exporting = False



    return cast(TCallable, wrapper)

