import copy

import warnings

from collections.abc import Iterable, Iterator, Sized

from typing import TypeVar



from torch.utils.data.datapipes.datapipe import IterDataPipe





_T = TypeVar("_T")



__all__ = ["IterableWrapperIterDataPipe"]





class IterableWrapperIterDataPipe(IterDataPipe[_T]):

    



    def __init__(self, iterable: Iterable[_T], deepcopy: bool = True) -> None:

        self.iterable = iterable

        self.deepcopy = deepcopy



    def __iter__(self) -> Iterator[_T]:

        source_data = self.iterable

        if self.deepcopy:

            try:

                source_data = copy.deepcopy(self.iterable)

                                                           

                                                                    

                                                                 

                                   

            except TypeError:

                warnings.warn(

                    "The input iterable can not be deepcopied, "

                    "please be aware of in-place modification would affect source data."

                )

        yield from source_data



    def __len__(self) -> int:

        if isinstance(self.iterable, Sized):

            return len(self.iterable)

        raise TypeError(f"{type(self).__name__} instance doesn't have valid length")

