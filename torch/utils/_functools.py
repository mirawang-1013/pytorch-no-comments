import functools

from typing import Callable, TypeVar

from typing_extensions import Concatenate, ParamSpec





_P = ParamSpec("_P")

_T = TypeVar("_T")

_C = TypeVar("_C")



                                                     

_cache_sentinel = object()





def cache_method(

    f: Callable[Concatenate[_C, _P], _T],

) -> Callable[Concatenate[_C, _P], _T]:

    

    cache_name = "_cache_method_" + f.__name__



    @functools.wraps(f)

    def wrap(self: _C, *args: _P.args, **kwargs: _P.kwargs) -> _T:

        assert not kwargs

        if not (cache := getattr(self, cache_name, None)):

            cache = {}

            setattr(self, cache_name, cache)

        cached_value = cache.get(args, _cache_sentinel)

        if cached_value is not _cache_sentinel:

            return cached_value

        value = f(self, *args, **kwargs)

        cache[args] = value

        return value



    return wrap

