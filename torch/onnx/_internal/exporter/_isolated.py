



from __future__ import annotations



import multiprocessing

import os

import warnings

from typing import Any, Callable, TypeVar, TypeVarTuple, Union, Unpack

from typing_extensions import ParamSpec





_P = ParamSpec("_P")

_R = TypeVar("_R")

_Ts = TypeVarTuple("_Ts")



_IS_WINDOWS = os.name == "nt"





def _call_function_and_return_exception(

    func: Callable[[Unpack[_Ts]], _R], args: tuple[Unpack[_Ts]], kwargs: dict[str, Any]

) -> Union[_R, Exception]:

    



    try:

        return func(*args, **kwargs)

    except Exception as e:

        return e





def safe_call(func: Callable[_P, _R], *args: _P.args, **kwargs: _P.kwargs) -> _R:

    

    if _IS_WINDOWS:

                                                               

        warnings.warn(

            f"A new process is not created for {func} on Windows.", stacklevel=1

        )

        return func(*args, **kwargs)



    with multiprocessing.get_context("fork").Pool(1) as pool:

                                                                               

                                                                                            

                

        result = pool.apply_async(

            _call_function_and_return_exception, (func, args, kwargs)

        )

        result = result.get(timeout=5)

    if isinstance(result, Exception):

        raise result

    return result

