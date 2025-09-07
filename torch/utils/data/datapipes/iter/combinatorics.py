                          

import random

from collections.abc import Iterator, Sized

from typing import Optional, TypeVar



import torch

from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.datapipe import IterDataPipe

from torch.utils.data.sampler import Sampler, SequentialSampler





__all__ = [

    "SamplerIterDataPipe",

    "ShufflerIterDataPipe",

]





_T_co = TypeVar("_T_co", covariant=True)





class SamplerIterDataPipe(IterDataPipe[_T_co]):

    



    datapipe: IterDataPipe

    sampler: Sampler



    def __init__(

        self,

        datapipe: IterDataPipe,

        sampler: type[Sampler] = SequentialSampler,

        sampler_args: Optional[tuple] = None,

        sampler_kwargs: Optional[dict] = None,

    ) -> None:

        assert isinstance(datapipe, Sized), (

            "Sampler class requires input datapipe implemented `__len__`"

        )

        super().__init__()

        self.datapipe = datapipe

        self.sampler_args = () if sampler_args is None else sampler_args

        self.sampler_kwargs = {} if sampler_kwargs is None else sampler_kwargs

                                                             

        self.sampler = sampler(

            *self.sampler_args, data_source=self.datapipe, **self.sampler_kwargs

        )                      



    def __iter__(self) -> Iterator[_T_co]:

        return iter(self.sampler)



    def __len__(self) -> int:

                                            

        if isinstance(self.sampler, Sized):

            return len(self.sampler)

        raise TypeError(f"{type(self).__name__} instance doesn't have valid length")





@functional_datapipe("shuffle")

class ShufflerIterDataPipe(IterDataPipe[_T_co]):

    



    datapipe: IterDataPipe[_T_co]

    buffer_size: int

    _buffer: list[_T_co]

    _enabled: bool

    _seed: Optional[int]

    _rng: random.Random



    def __init__(

        self,

        datapipe: IterDataPipe[_T_co],

        *,

        buffer_size: int = 10000,

        unbatch_level: int = 0,

    ) -> None:

        super().__init__()

                                        

                                                                                                 

        self._buffer: list[_T_co] = []

        assert buffer_size > 0, "buffer_size should be larger than 0"

        if unbatch_level == 0:

            self.datapipe = datapipe

        else:

            self.datapipe = datapipe.unbatch(unbatch_level=unbatch_level)

        self.buffer_size = buffer_size

        self._enabled = True

        self._seed = None

        self._rng = random.Random()



    def set_shuffle(self, shuffle=True):

        self._enabled = shuffle

        return self



    def set_seed(self, seed: int):

        self._seed = seed

        return self



    def __iter__(self) -> Iterator[_T_co]:

        if not self._enabled:

            yield from self.datapipe

        else:

            for x in self.datapipe:

                if len(self._buffer) == self.buffer_size:

                    idx = self._rng.randint(0, len(self._buffer) - 1)

                    val, self._buffer[idx] = self._buffer[idx], x

                    yield val

                else:

                    self._buffer.append(x)

            while self._buffer:

                idx = self._rng.randint(0, len(self._buffer) - 1)

                yield self._buffer.pop(idx)



    def __len__(self) -> int:

        if isinstance(self.datapipe, Sized):

            return len(self.datapipe)

        raise TypeError(f"{type(self).__name__} instance doesn't have valid length")



    def reset(self) -> None:

        self._buffer = []

        if self._enabled:

            if self._seed is None:

                self._seed = int(torch.empty((), dtype=torch.int64).random_().item())

            self._rng.seed(self._seed)

            self._seed = None



    def __getstate__(self):

        state = (

            self.datapipe,

            self.buffer_size,

            self._enabled,

            self._seed,

            self._buffer,

            self._rng.getstate(),

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        )

        if IterDataPipe.getstate_hook is not None:

            return IterDataPipe.getstate_hook(state)

        return state



    def __setstate__(self, state):

        (

            self.datapipe,

            self.buffer_size,

            self._enabled,

            self._seed,

            self._buffer,

            rng_state,

            self._valid_iterator_id,

            self._number_of_samples_yielded,

        ) = state

        self._rng = random.Random()

        self._rng.setstate(rng_state)



    def __del__(self):

        self._buffer.clear()

