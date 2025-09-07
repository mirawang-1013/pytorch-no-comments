                          

import copy as copymodule

import warnings

from abc import ABC, abstractmethod

from collections import deque

from collections.abc import Iterator, Sized

from typing import Any, Callable, Literal, Optional, TypeVar



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes._hook_iterator import _SnapshotState

from torch.utils.data.datapipes.datapipe import IterDataPipe

from torch.utils.data.datapipes.utils.common import _check_unpickable_fn, StreamWrapper





__all__ = [

    "ConcaterIterDataPipe",

    "DemultiplexerIterDataPipe",

    "ForkerIterDataPipe",

    "MultiplexerIterDataPipe",

    "ZipperIterDataPipe",

]





_T_co = TypeVar("_T_co", covariant=True)





@functional_datapipe("concat")

class ConcaterIterDataPipe(IterDataPipe):

    



    datapipes: tuple[IterDataPipe]



    def __init__(self, *datapipes: IterDataPipe):

        if len(datapipes) == 0:

            raise ValueError("Expected at least one DataPipe, but got nothing")

        if not all(isinstance(dp, IterDataPipe) for dp in datapipes):

            raise TypeError("Expected all inputs to be `IterDataPipe`")

        self.datapipes = datapipes                            



    def __iter__(self) -> Iterator:

        for dp in self.datapipes:

            yield from dp



    def __len__(self) -> int:

        if all(isinstance(dp, Sized) for dp in self.datapipes):

            return sum(len(dp) for dp in self.datapipes)

        else:

            raise TypeError(f"{type(self).__name__} instance doesn't have valid length")





@functional_datapipe("fork")

class ForkerIterDataPipe(IterDataPipe):

    



    def __new__(

        cls,

        datapipe: IterDataPipe,

        num_instances: int,

        buffer_size: int = 1000,

        copy: Optional[Literal["shallow", "deep"]] = None,

    ):

        if num_instances < 1:

            raise ValueError(

                f"Expected `num_instances` larger than 0, but {num_instances} is found"

            )

        if num_instances == 1:

            return datapipe

        container = _ForkerIterDataPipe(datapipe, num_instances, buffer_size, copy)                          

        return [_ChildDataPipe(container, i) for i in range(num_instances)]





class _ContainerTemplate(ABC):

    



    @abstractmethod

    def get_next_element_by_instance(self, instance_id: int): ...



    @abstractmethod

    def is_every_instance_exhausted(self) -> bool: ...



    @abstractmethod

    def reset(self) -> None: ...



    @abstractmethod

    def get_length_by_instance(self, instance_id: int):

        





def _no_op(x):

    return x





class _ForkerIterDataPipe(IterDataPipe, _ContainerTemplate):

    



    def __init__(

        self,

        datapipe: IterDataPipe,

        num_instances: int,

        buffer_size: int = 1000,

        copy: Optional[Literal["shallow", "deep"]] = None,

    ):

        self.main_datapipe = datapipe

        self._datapipe_iterator: Optional[Iterator[Any]] = None

        self.num_instances = num_instances

        self.buffer: deque = deque()

        self.buffer_size = buffer_size

        if self.buffer_size < 0:

            warnings.warn(

                "Unlimited buffer size is set for `fork`, "

                "please be aware of OOM at random places",

                UserWarning,

            )

        if copy is None:

            self.copy_fn = _no_op

        elif copy == "shallow":

            self.copy_fn = copymodule.copy

        elif copy == "deep":

            self.copy_fn = copymodule.deepcopy

        else:

            raise ValueError(

                f"Unknown copy method `{copy}` requested, choose one of None, `shallow` or `deep`."

            )



        self.child_pointers: list[int] = [

            0

        ] * num_instances                                                   

        self.slowest_ptr = 0                                          

        self.leading_ptr = 0                                          

        self.end_ptr: Optional[int] = None                           

        self._child_stop: list[bool] = [True for _ in range(num_instances)]



    def __len__(self):

        return len(self.main_datapipe)



    def get_next_element_by_instance(self, instance_id: int):

        if self._datapipe_iterator is None and self._child_stop[instance_id]:

            self._datapipe_iterator = iter(self.main_datapipe)

            self._snapshot_state = _SnapshotState.Iterating

            for i in range(self.num_instances):

                self._child_stop[i] = False

        try:

            while not self._child_stop[instance_id]:

                self.child_pointers[instance_id] += 1

                if (

                    self.end_ptr is not None

                    and self.child_pointers[instance_id] == self.end_ptr

                ):

                    self._child_stop[instance_id] = True

                    break

                            

                if self.buffer and self.child_pointers[instance_id] <= self.leading_ptr:

                    idx = self.child_pointers[instance_id] - self.slowest_ptr - 1

                    return_val = self.buffer[idx]

                else:                                           

                    self.leading_ptr = self.child_pointers[instance_id]

                    try:

                        return_val = next(self._datapipe_iterator)                          

                        self.buffer.append(return_val)

                    except StopIteration:

                        self._child_stop[instance_id] = True

                        self._datapipe_iterator = None

                        self.end_ptr = self.leading_ptr

                        continue

                if self.child_pointers[instance_id] == self.slowest_ptr + 1:

                    new_min = min(

                        self.child_pointers

                    )                                              

                    if self.slowest_ptr < new_min:

                        self.slowest_ptr = new_min

                        self.buffer.popleft()

                if (

                    self.buffer_size >= 0

                    and self.leading_ptr > self.buffer_size + self.slowest_ptr

                ):

                    raise BufferError(

                        "ForkerIterDataPipe buffer overflow,"

                        + f"buffer size {self.buffer_size} is insufficient."

                    )



                yield self.copy_fn(return_val)                                    

        finally:

            self._child_stop[instance_id] = True

                                                                             

            if all(self._child_stop):

                self._datapipe_iterator = None

                self._cleanup()



    def is_every_instance_exhausted(self) -> bool:

        return self.end_ptr is not None and all(self._child_stop)



    def get_length_by_instance(self, instance_id: int) -> int:

        return len(self.main_datapipe)



    def reset(self) -> None:

        self._datapipe_iterator = None

        self.buffer = deque()

        self.child_pointers = [0] * self.num_instances

        self.slowest_ptr = 0

        self.leading_ptr = 0

        self.end_ptr = None

        self._child_stop = [True for _ in range(self.num_instances)]



    def __getstate__(self):

        state = (

            self.main_datapipe,

            self.num_instances,

            self.buffer_size,

            self.copy_fn,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        )

        if IterDataPipe.getstate_hook is not None:

            return IterDataPipe.getstate_hook(state)

        return state



    def __setstate__(self, state):

        (

            self.main_datapipe,

            self.num_instances,

            self.buffer_size,

            self.copy_fn,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        ) = state

        self._datapipe_iterator = None

        self.buffer = deque()

        self.child_pointers = [0] * self.num_instances

        self.slowest_ptr = 0

        self.leading_ptr = 0

        self.end_ptr = None

        self._child_stop = [True for _ in range(self.num_instances)]



    def _cleanup(self):

        while self.buffer:

            d = self.buffer.popleft()

            StreamWrapper.close_streams(d)



    def __del__(self):

        self._cleanup()





class _ChildDataPipe(IterDataPipe):

    



    _is_child_datapipe: bool = True



    def __init__(self, main_datapipe: IterDataPipe, instance_id: int):

        assert isinstance(main_datapipe, _ContainerTemplate)



        self.main_datapipe: IterDataPipe = main_datapipe

        self.instance_id = instance_id



    def __iter__(self):

                                                                                                       

                                                                                                              

        return self.main_datapipe.get_next_element_by_instance(self.instance_id)



    def __len__(self):

        return self.main_datapipe.get_length_by_instance(self.instance_id)



                                                               

    def _set_main_datapipe_valid_iterator_id(self) -> int:

        

                                                     

        if self.main_datapipe._valid_iterator_id is None:

            self.main_datapipe._valid_iterator_id = 0                              

                                                                                 

                                                     

        elif self.main_datapipe._valid_iterator_id == self._valid_iterator_id:                          

            self.main_datapipe._valid_iterator_id += 1                              

                                                                                              

            if not self.main_datapipe.is_every_instance_exhausted():

                warnings.warn(

                    "Some child DataPipes are not exhausted when __iter__ is called. We are resetting "

                    "the buffer and each child DataPipe will read from the start again.",

                    UserWarning,

                )

            self.main_datapipe.reset()

                                                                                                      

                                                                     

        self._valid_iterator_id = self.main_datapipe._valid_iterator_id

        return self._valid_iterator_id



                                                               

    def _check_valid_iterator_id(self, iterator_id) -> bool:

        

        return (

            iterator_id == self._valid_iterator_id

            and iterator_id == self.main_datapipe._valid_iterator_id

        )





@functional_datapipe("demux")

class DemultiplexerIterDataPipe(IterDataPipe):

    



    def __new__(

        cls,

        datapipe: IterDataPipe,

        num_instances: int,

        classifier_fn: Callable[[_T_co], Optional[int]],

        drop_none: bool = False,

        buffer_size: int = 1000,

    ):

        if num_instances < 1:

            raise ValueError(

                f"Expected `num_instances` larger than 0, but {num_instances} is found"

            )



        _check_unpickable_fn(classifier_fn)



                                                                   

                                                                  

                                                                          

        container = _DemultiplexerIterDataPipe(

            datapipe, num_instances, classifier_fn, drop_none, buffer_size

        )                          

        return [_ChildDataPipe(container, i) for i in range(num_instances)]





class _DemultiplexerIterDataPipe(IterDataPipe, _ContainerTemplate):

    



    def __init__(

        self,

        datapipe: IterDataPipe[_T_co],

        num_instances: int,

        classifier_fn: Callable[[_T_co], Optional[int]],

        drop_none: bool,

        buffer_size: int,

    ):

        self.main_datapipe = datapipe

        self._datapipe_iterator: Optional[Iterator[Any]] = None

        self.num_instances = num_instances

        self.buffer_size = buffer_size

        if self.buffer_size < 0:

            warnings.warn(

                "Unlimited buffer size is set for `demux`, "

                "please be aware of OOM at random places",

                UserWarning,

            )

        self.current_buffer_usage = 0

        self.child_buffers: list[deque[_T_co]] = [deque() for _ in range(num_instances)]

        self.classifier_fn = classifier_fn

        self.drop_none = drop_none

        self.main_datapipe_exhausted = False

        self._child_stop: list[bool] = [True for _ in range(num_instances)]



    def _find_next(self, instance_id: int) -> _T_co:                          

        while True:

            if self.main_datapipe_exhausted or self._child_stop[instance_id]:

                raise StopIteration

            if self._datapipe_iterator is None:

                raise ValueError(

                    "_datapipe_iterator has not been set, likely because this private method is called directly "

                    "without invoking get_next_element_by_instance() first."

                )

            value = next(self._datapipe_iterator)

            classification = self.classifier_fn(value)

            if classification is None and self.drop_none:

                StreamWrapper.close_streams(value)

                continue

            if (

                classification is None

                or classification >= self.num_instances

                or classification < 0

            ):

                raise ValueError(

                    f"Output of the classification fn should be between 0 and {self.num_instances - 1}. "

                    + f"{classification} is returned."

                )

            if classification == instance_id:

                return value

            self.child_buffers[classification].append(value)

            self.current_buffer_usage += 1

            if self.buffer_size >= 0 and self.current_buffer_usage > self.buffer_size:

                raise BufferError(

                    f"DemultiplexerIterDataPipe buffer overflow, buffer size {self.buffer_size} is insufficient."

                )



    def get_next_element_by_instance(self, instance_id: int):

        if self._datapipe_iterator is None and self._child_stop[instance_id]:

            self._datapipe_iterator = iter(self.main_datapipe)

            self._snapshot_state = (

                _SnapshotState.Iterating

            )                                                         

            self.main_datapipe_exhausted = False

            for i in range(self.num_instances):

                self._child_stop[i] = False



        try:

            while not self._child_stop[instance_id]:

                if self.child_buffers[instance_id]:

                    self.current_buffer_usage -= 1

                    yield self.child_buffers[instance_id].popleft()

                else:

                    try:

                        yield self._find_next(instance_id)

                    except StopIteration:

                        self._child_stop[instance_id] = True

                        self.main_datapipe_exhausted = True

                        self._datapipe_iterator = None

        finally:

            self._child_stop[instance_id] = True

                                                                              

            if all(self._child_stop):

                self._datapipe_iterator = None

            if self.child_buffers[instance_id]:

                self._cleanup(instance_id)



    def is_every_instance_exhausted(self) -> bool:

        return self.main_datapipe_exhausted and all(self._child_stop)



    def get_length_by_instance(self, instance_id: int) -> int:

        raise TypeError



    def reset(self) -> None:

        self._datapipe_iterator = None

        self.current_buffer_usage = 0

        self.child_buffers = [deque() for _ in range(self.num_instances)]

        self._child_stop = [True for _ in range(self.num_instances)]

        self.main_datapipe_exhausted = False



    def __getstate__(self):

        state = (

            self.main_datapipe,

            self.num_instances,

            self.buffer_size,

            self.classifier_fn,

            self.drop_none,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        )

        if IterDataPipe.getstate_hook is not None:

            return IterDataPipe.getstate_hook(state)

        return state



    def __setstate__(self, state):

        (

            self.main_datapipe,

            self.num_instances,

            self.buffer_size,

            self.classifier_fn,

            self.drop_none,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        ) = state

        self._datapipe_iterator = None

        self.current_buffer_usage = 0

        self.child_buffers = [deque() for _ in range(self.num_instances)]

        self._child_stop = [True for _ in range(self.num_instances)]

        self.main_datapipe_exhausted = False



    def _cleanup(self, instance_id: Optional[int] = None):

        ids = (

            range(self.num_instances)

            if instance_id is None

            else [

                instance_id,

            ]

        )

        for i in ids:

            q = self.child_buffers[i]

            while q:

                d = q.popleft()

                StreamWrapper.close_streams(d)



    def __del__(self):

        self._cleanup()





@functional_datapipe("mux")

class MultiplexerIterDataPipe(IterDataPipe):

    



    def __init__(self, *datapipes):

        self.datapipes = datapipes

        self.buffer: list = []                                                                    



    def __iter__(self):

        iterators = [iter(x) for x in self.datapipes]

        while len(iterators):

            for it in iterators:

                try:

                    value = next(it)

                    self.buffer.append(value)

                except StopIteration:

                    self.buffer.clear()

                    return

            yield from self.buffer

            self.buffer.clear()



    def __len__(self):

        if all(isinstance(dp, Sized) for dp in self.datapipes):

            return min(len(dp) for dp in self.datapipes) * len(self.datapipes)

        else:

            raise TypeError(f"{type(self).__name__} instance doesn't have valid length")



    def reset(self) -> None:

        self.buffer = []



    def __getstate__(self):

        state = (

            self.datapipes,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        )

        if IterDataPipe.getstate_hook is not None:

            return IterDataPipe.getstate_hook(state)

        return state



    def __setstate__(self, state):

        (

            self.datapipes,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        ) = state

        self.buffer = []



    def __del__(self):

        self.buffer.clear()





@functional_datapipe("zip")

class ZipperIterDataPipe(IterDataPipe[tuple[_T_co]]):

    



    datapipes: tuple[IterDataPipe]



    def __init__(self, *datapipes: IterDataPipe):

        if not all(isinstance(dp, IterDataPipe) for dp in datapipes):

            raise TypeError(

                "All inputs are required to be `IterDataPipe` for `ZipIterDataPipe`."

            )

        super().__init__()

        self.datapipes = datapipes                            



    def __iter__(self) -> Iterator[tuple[_T_co]]:

        iterators = [iter(datapipe) for datapipe in self.datapipes]

        yield from zip(*iterators)



    def __len__(self) -> int:

        if all(isinstance(dp, Sized) for dp in self.datapipes):

            return min(len(dp) for dp in self.datapipes)

        else:

            raise TypeError(f"{type(self).__name__} instance doesn't have valid length")

