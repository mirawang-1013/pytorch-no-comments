                          

from collections.abc import Iterator

from typing import Callable, TypeVar



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.dataframe import dataframe_wrapper as df_wrapper

from torch.utils.data.datapipes.datapipe import IterDataPipe

from torch.utils.data.datapipes.utils.common import (

    _check_unpickable_fn,

    StreamWrapper,

    validate_input_col,

)





__all__ = ["FilterIterDataPipe"]





_T = TypeVar("_T")

_T_co = TypeVar("_T_co", covariant=True)





@functional_datapipe("filter")

class FilterIterDataPipe(IterDataPipe[_T_co]):

    



    datapipe: IterDataPipe[_T_co]

    filter_fn: Callable



    def __init__(

        self,

        datapipe: IterDataPipe[_T_co],

        filter_fn: Callable,

        input_col=None,

    ) -> None:

        super().__init__()

        self.datapipe = datapipe



        _check_unpickable_fn(filter_fn)

        self.filter_fn = filter_fn                            



        self.input_col = input_col

        validate_input_col(filter_fn, input_col)



    def _apply_filter_fn(self, data) -> bool:

        if self.input_col is None:

            return self.filter_fn(data)

        elif isinstance(self.input_col, (list, tuple)):

            args = tuple(data[col] for col in self.input_col)

            return self.filter_fn(*args)

        else:

            return self.filter_fn(data[self.input_col])



    def __iter__(self) -> Iterator[_T_co]:

        for data in self.datapipe:

            condition, filtered = self._returnIfTrue(data)

            if condition:

                yield filtered

            else:

                StreamWrapper.close_streams(data)



    def _returnIfTrue(self, data: _T) -> tuple[bool, _T]:

        condition = self._apply_filter_fn(data)



        if df_wrapper.is_column(condition):

                                                        

            result = []

            for idx, mask in enumerate(df_wrapper.iterate(condition)):

                if mask:

                    result.append(df_wrapper.get_item(data, idx))

            if len(result):

                return True, df_wrapper.concat(result)

            else:

                return False, None                              



        if not isinstance(condition, bool):

            raise ValueError(

                "Boolean output is required for `filter_fn` of FilterIterDataPipe, got",

                type(condition),

            )



        return condition, data

