                      



from collections.abc import Iterator

from typing import Callable, TypeVar

from typing_extensions import Self





                                                  

                      

 

                                                                       

                                                         



_T = TypeVar("_T")



__all__ = ["CyclingIterator"]





class CyclingIterator(Iterator[_T]):

    



    def __init__(

        self,

        n: int,

        generator_fn: Callable[[int], Iterator[_T]],

        start_epoch: int = 0,

    ):

        self._n = n

        self._epoch = start_epoch

        self._generator_fn = generator_fn

        self._iter = generator_fn(self._epoch)



    def __iter__(self) -> Self:

        return self



    def __next__(self) -> _T:

        try:

            return next(self._iter)

        except StopIteration as eod:                      

            if self._epoch < self._n - 1:

                self._epoch += 1

                self._iter = self._generator_fn(self._epoch)

                return self.__next__()

            else:

                raise eod

