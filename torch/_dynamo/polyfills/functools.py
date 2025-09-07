



import functools

from collections.abc import Iterable

from typing import Callable, TypeVar



from ..decorators import substitute_in_graph





__all__ = ["reduce"]





_T = TypeVar("_T")

_U = TypeVar("_U")





class _INITIAL_MISSING:

    pass





                                                                              

@substitute_in_graph(functools.reduce)

def reduce(

    function: Callable[[_U, _T], _U],

    iterable: Iterable[_T],

    initial: _U = _INITIAL_MISSING,                            

    /,

) -> _U:

    it = iter(iterable)



    value: _U

    if initial is _INITIAL_MISSING:

        try:

            value = next(it)                            

        except StopIteration:

            raise TypeError(

                "reduce() of empty iterable with no initial value",

            ) from None

    else:

        value = initial



    for element in it:

        value = function(value, element)



    return value

