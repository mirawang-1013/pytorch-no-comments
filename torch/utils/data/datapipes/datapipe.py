import functools

import pickle

from collections.abc import Iterable, Iterator

from typing import Callable, Optional, TypeVar



from torch.utils._import_utils import import_dill

from torch.utils.data.datapipes._hook_iterator import _SnapshotState

from torch.utils.data.datapipes._typing import _DataPipeMeta, _IterDataPipeMeta

from torch.utils.data.datapipes.utils.common import (

    _deprecation_warning,

    _iter_deprecated_functional_names,

    _map_deprecated_functional_names,

)

from torch.utils.data.dataset import Dataset, IterableDataset





dill = import_dill()

HAS_DILL = dill is not None



__all__ = [

    "DataChunk",

    "DFIterDataPipe",

    "IterDataPipe",

    "MapDataPipe",

]





_T = TypeVar("_T")

_T_co = TypeVar("_T_co", covariant=True)



UNTRACABLE_DATAFRAME_PIPES = [

    "batch",                            

    "groupby",                            

    "_dataframes_as_tuples",                    

    "trace_as_dataframe",                                     

]





class DataChunk(list[_T]):

    def __init__(self, items: Iterable[_T]) -> None:

        items = list(items)

        super().__init__(items)

        self.items = items



    def as_str(self, indent: str = "") -> str:

        return indent + "[" + ", ".join(str(i) for i in iter(self)) + "]"



    def __iter__(self) -> Iterator[_T]:

        yield from super().__iter__()



    def raw_iterator(self) -> Iterator[_T]:

        yield from self.items





class IterDataPipe(IterableDataset[_T_co], metaclass=_IterDataPipeMeta):

    



    functions: dict[str, Callable] = {}

    reduce_ex_hook: Optional[Callable] = None

    getstate_hook: Optional[Callable] = None

    str_hook: Optional[Callable] = None

    repr_hook: Optional[Callable] = None

    _valid_iterator_id: Optional[int] = None

    _number_of_samples_yielded: int = 0

    _snapshot_state: _SnapshotState = _SnapshotState.NotStarted

    _fast_forward_iterator: Optional[Iterator] = None



    def __iter__(self) -> Iterator[_T_co]:

        return self



    def __getattr__(self, attribute_name):

        if attribute_name in IterDataPipe.functions:

            if attribute_name in _iter_deprecated_functional_names:

                kwargs = _iter_deprecated_functional_names[attribute_name]

                _deprecation_warning(**kwargs)

            f = IterDataPipe.functions[attribute_name]

            function = functools.partial(f, self)

            functools.update_wrapper(wrapper=function, wrapped=f, assigned=("__doc__",))

            return function

        else:

            raise AttributeError(

                f"'{self.__class__.__name__}' object has no attribute '{attribute_name}"

            )



    @classmethod

    def register_function(cls, function_name, function):

        cls.functions[function_name] = function



    @classmethod

    def register_datapipe_as_function(

        cls, function_name, cls_to_register, enable_df_api_tracing=False

    ):

        if function_name in cls.functions:

            raise Exception(                

                f"Unable to add DataPipe function name {function_name} as it is already taken"

            )



        def class_function(cls, enable_df_api_tracing, source_dp, *args, **kwargs):

            result_pipe = cls(source_dp, *args, **kwargs)

            if isinstance(result_pipe, IterDataPipe):

                if enable_df_api_tracing or isinstance(source_dp, DFIterDataPipe):

                    if function_name not in UNTRACABLE_DATAFRAME_PIPES:

                        result_pipe = result_pipe.trace_as_dataframe()



            return result_pipe



        function = functools.partial(

            class_function, cls_to_register, enable_df_api_tracing

        )

        functools.update_wrapper(

            wrapper=function, wrapped=cls_to_register, assigned=("__doc__",)

        )

        cls.functions[function_name] = function



    def __getstate__(self):

        

        state = self.__dict__

        if IterDataPipe.getstate_hook is not None:

            return IterDataPipe.getstate_hook(state)

        return state



    def __reduce_ex__(self, *args, **kwargs):

        if IterDataPipe.reduce_ex_hook is not None:

            try:

                return IterDataPipe.reduce_ex_hook(self)

            except NotImplementedError:

                pass

        return super().__reduce_ex__(*args, **kwargs)



    @classmethod

    def set_getstate_hook(cls, hook_fn):

        if IterDataPipe.getstate_hook is not None and hook_fn is not None:

            raise RuntimeError("Attempt to override existing getstate_hook")

        IterDataPipe.getstate_hook = hook_fn



    @classmethod

    def set_reduce_ex_hook(cls, hook_fn):

        if IterDataPipe.reduce_ex_hook is not None and hook_fn is not None:

            raise RuntimeError("Attempt to override existing reduce_ex_hook")

        IterDataPipe.reduce_ex_hook = hook_fn



    def __repr__(self):

        if self.repr_hook is not None:

            return self.repr_hook(self)

                                                                                                      

        return str(self.__class__.__qualname__)



    def __str__(self):

        if self.str_hook is not None:

            return self.str_hook(self)

                                                                                                      

        return str(self.__class__.__qualname__)



    def __dir__(self):

                                                               

        return list(super().__dir__()) + list(self.functions.keys())



    def reset(self) -> None:

        





class DFIterDataPipe(IterDataPipe):

    def _is_dfpipe(self):

        return True





class MapDataPipe(Dataset[_T_co], metaclass=_DataPipeMeta):

    



    functions: dict[str, Callable] = {}

    reduce_ex_hook: Optional[Callable] = None

    getstate_hook: Optional[Callable] = None

    str_hook: Optional[Callable] = None

    repr_hook: Optional[Callable] = None



    def __getattr__(self, attribute_name):

        if attribute_name in MapDataPipe.functions:

            if attribute_name in _map_deprecated_functional_names:

                kwargs = _map_deprecated_functional_names[attribute_name]

                _deprecation_warning(**kwargs)

            f = MapDataPipe.functions[attribute_name]

            function = functools.partial(f, self)

            functools.update_wrapper(wrapper=function, wrapped=f, assigned=("__doc__",))

            return function

        else:

            raise AttributeError(

                f"'{self.__class__.__name__}' object has no attribute '{attribute_name}"

            )



    @classmethod

    def register_function(cls, function_name, function):

        cls.functions[function_name] = function



    @classmethod

    def register_datapipe_as_function(cls, function_name, cls_to_register):

        if function_name in cls.functions:

            raise Exception(                

                f"Unable to add DataPipe function name {function_name} as it is already taken"

            )



        def class_function(cls, source_dp, *args, **kwargs):

            result_pipe = cls(source_dp, *args, **kwargs)

            return result_pipe



        function = functools.partial(class_function, cls_to_register)

        functools.update_wrapper(

            wrapper=function, wrapped=cls_to_register, assigned=("__doc__",)

        )

        cls.functions[function_name] = function



    def __getstate__(self):

        

        state = self.__dict__

        if MapDataPipe.getstate_hook is not None:

            return MapDataPipe.getstate_hook(state)

        return state



    def __reduce_ex__(self, *args, **kwargs):

        if MapDataPipe.reduce_ex_hook is not None:

            try:

                return MapDataPipe.reduce_ex_hook(self)

            except NotImplementedError:

                pass

        return super().__reduce_ex__(*args, **kwargs)



    @classmethod

    def set_getstate_hook(cls, hook_fn):

        if MapDataPipe.getstate_hook is not None and hook_fn is not None:

            raise RuntimeError("Attempt to override existing getstate_hook")

        MapDataPipe.getstate_hook = hook_fn



    @classmethod

    def set_reduce_ex_hook(cls, hook_fn):

        if MapDataPipe.reduce_ex_hook is not None and hook_fn is not None:

            raise RuntimeError("Attempt to override existing reduce_ex_hook")

        MapDataPipe.reduce_ex_hook = hook_fn



    def __repr__(self):

        if self.repr_hook is not None:

            return self.repr_hook(self)

                                                                                                     

        return str(self.__class__.__qualname__)



    def __str__(self):

        if self.str_hook is not None:

            return self.str_hook(self)

                                                                                                     

        return str(self.__class__.__qualname__)



    def __dir__(self):

                                                               

        return list(super().__dir__()) + list(self.functions.keys())





class _DataPipeSerializationWrapper:

    def __init__(self, datapipe):

        self._datapipe = datapipe



    def __getstate__(self):

        use_dill = False

        try:

            value = pickle.dumps(self._datapipe)

        except Exception:

            if HAS_DILL:

                value = dill.dumps(self._datapipe)

                use_dill = True

            else:

                raise

        return (value, use_dill)



    def __setstate__(self, state):

        value, use_dill = state

        if use_dill:

            self._datapipe = dill.loads(value)

        else:

            self._datapipe = pickle.loads(value)



    def __len__(self):

        try:

            return len(self._datapipe)

        except Exception as e:

            raise TypeError(

                f"{type(self).__name__} instance doesn't have valid length"

            ) from e





class _IterDataPipeSerializationWrapper(_DataPipeSerializationWrapper, IterDataPipe):

    def __init__(self, datapipe: IterDataPipe[_T_co]):

        super().__init__(datapipe)

        self._datapipe_iter: Optional[Iterator[_T_co]] = None



    def __iter__(self) -> "_IterDataPipeSerializationWrapper":

        self._datapipe_iter = iter(self._datapipe)

        return self



    def __next__(self) -> _T_co:                          

        assert self._datapipe_iter is not None

        return next(self._datapipe_iter)





class _MapDataPipeSerializationWrapper(_DataPipeSerializationWrapper, MapDataPipe):

    def __getitem__(self, idx):

        return self._datapipe[idx]

