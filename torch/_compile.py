



import functools

from typing import Callable, Literal, Optional, overload, TypeVar, Union

from typing_extensions import ParamSpec





_T = TypeVar("_T")

_P = ParamSpec("_P")





@overload

def _disable_dynamo(

    fn: Callable[_P, _T], recursive: bool = True

) -> Callable[_P, _T]: ...





@overload

def _disable_dynamo(

    fn: Literal[None] = None, recursive: bool = True

) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]: ...





def _disable_dynamo(

    fn: Optional[Callable[_P, _T]] = None, recursive: bool = True

) -> Union[Callable[_P, _T], Callable[[Callable[_P, _T]], Callable[_P, _T]]]:

    

    if fn is not None:



        @functools.wraps(fn)

        def inner(*args: _P.args, **kwargs: _P.kwargs) -> _T:

                                                                                   

            disable_fn = getattr(fn, "__dynamo_disable", None)

            if disable_fn is None:

                import torch._dynamo



                                                                               

                                                      

                disable_fn = torch._dynamo.disable(fn, recursive, wrapping=False)

                fn.__dynamo_disable = disable_fn                              



            return disable_fn(*args, **kwargs)



        return inner

    else:

                                                                               

                                                                    

        return functools.partial(_disable_dynamo, recursive=recursive)

