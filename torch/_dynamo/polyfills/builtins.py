



from __future__ import annotations



import builtins

import functools

import operator

from typing import Callable, TYPE_CHECKING, TypeVar



from ..decorators import substitute_in_graph





if TYPE_CHECKING:

    from collections.abc import Iterable





__all__ = [

    "all",

    "any",

    "enumerate",

    "sum",

]





_T = TypeVar("_T")





@substitute_in_graph(builtins.all, can_constant_fold_through=True)

def all(iterable: Iterable[object], /) -> bool:

    for elem in iterable:

        if not elem:

            return False

    return True





@substitute_in_graph(builtins.any, can_constant_fold_through=True)

def any(iterable: Iterable[object], /) -> bool:

    for elem in iterable:

        if elem:

            return True

    return False





@substitute_in_graph(builtins.enumerate, is_embedded_type=True)                          

def enumerate(iterable: Iterable[_T], start: int = 0) -> Iterable[tuple[int, _T]]:

    if not isinstance(start, int):

        raise TypeError(

            f"{type(start).__name__!r} object cannot be interpreted as an integer"

        )



    for x in iterable:

        yield start, x

        start += 1





@substitute_in_graph(builtins.sum, can_constant_fold_through=True)                          

def sum(iterable: Iterable[_T], /, start: _T = 0) -> _T:                            

    return functools.reduce(operator.add, iterable, start)





class _CallableIterator:

    def __init__(self, fn, sentinel):                                

        self.fn = fn

        self.sentinel = sentinel



    def __iter__(self):                                

        return self



    def __next__(self):                                

                                                                              

                                                 

        r = self.fn()



                                                                                  

        if r == self.sentinel:

            raise StopIteration



                                               

        return r





class _SENTINEL_MISSING:

    pass





                                                           

def iter_(fn_or_iterable, sentinel=_SENTINEL_MISSING, /):                                

                                                                                  

                                                                                   

                    

    if sentinel is _SENTINEL_MISSING:

        iterable = fn_or_iterable

        if hasattr(iterable, "__iter__"):

            iterator = iterable.__iter__()

            if hasattr(iterator, "__next__"):

                return iterator

            else:

                raise TypeError(f"'{type(iterator)}' object is not iterable")

        if hasattr(iterable, "__getitem__"):

                                                                           

            def sequence_protocol(iterable):                                

                i = 0

                while True:

                    try:

                        yield iterable.__getitem__(i)

                        i += 1

                    except IndexError:

                        break



            return sequence_protocol(iterable)

        raise TypeError(f"'{type(iterable)}' object is not iterable")

    else:

                                                                           

                          

        fn = fn_or_iterable



        if not isinstance(fn, Callable):                          

            raise TypeError("iter(v, w): v must be a callable")



        return _CallableIterator(fn, sentinel)

