                          

import itertools

from collections.abc import Iterable, Iterator, Sequence, Sized

from typing import Generic, Optional, TypeVar, Union



import torch





                                                  

                                    

                                                                              

                                                          





__all__ = [

    "BatchSampler",

    "RandomSampler",

    "Sampler",

    "SequentialSampler",

    "SubsetRandomSampler",

    "WeightedRandomSampler",

]





_T_co = TypeVar("_T_co", covariant=True)





class Sampler(Generic[_T_co]):

    



    def __init__(self, data_source: Optional[Sized] = None) -> None:

        if data_source is not None:

            import warnings



            warnings.warn(

                "`data_source` argument is not used and will be removed in 2.2.0."

                "You may still have custom implementation that utilizes it."

            )



    def __iter__(self) -> Iterator[_T_co]:

        raise NotImplementedError



                                                                        

     

                                                                                

                                                                            

                                                                              

                                                                            

                                        

     

                                  

                                                  

                                                                                      

     

                                      

                                                                             

                                                                               

                                                                                

                                                                               

                                                                   

     

                                                  

     

                                              

     

                                                                                

                                                    

                                                                  





class SequentialSampler(Sampler[int]):

    



    data_source: Sized



    def __init__(self, data_source: Sized) -> None:

        self.data_source = data_source



    def __iter__(self) -> Iterator[int]:

        return iter(range(len(self.data_source)))



    def __len__(self) -> int:

        return len(self.data_source)





class RandomSampler(Sampler[int]):

    



    data_source: Sized

    replacement: bool



    def __init__(

        self,

        data_source: Sized,

        replacement: bool = False,

        num_samples: Optional[int] = None,

        generator=None,

    ) -> None:

        self.data_source = data_source

        self.replacement = replacement

        self._num_samples = num_samples

        self.generator = generator



        if not isinstance(self.replacement, bool):

            raise TypeError(

                f"replacement should be a boolean value, but got replacement={self.replacement}"

            )



        if not isinstance(self.num_samples, int) or self.num_samples <= 0:

            raise ValueError(

                f"num_samples should be a positive integer value, but got num_samples={self.num_samples}"

            )



    @property

    def num_samples(self) -> int:

                                              

        if self._num_samples is None:

            return len(self.data_source)

        return self._num_samples



    def __iter__(self) -> Iterator[int]:

        n = len(self.data_source)

        if self.generator is None:

            seed = int(torch.empty((), dtype=torch.int64).random_().item())

            generator = torch.Generator()

            generator.manual_seed(seed)

        else:

            generator = self.generator



        if self.replacement:

            for _ in range(self.num_samples // 32):

                yield from torch.randint(

                    high=n, size=(32,), dtype=torch.int64, generator=generator

                ).tolist()

            yield from torch.randint(

                high=n,

                size=(self.num_samples % 32,),

                dtype=torch.int64,

                generator=generator,

            ).tolist()

        else:

            for _ in range(self.num_samples // n):

                yield from torch.randperm(n, generator=generator).tolist()

            yield from torch.randperm(n, generator=generator).tolist()[

                : self.num_samples % n

            ]



    def __len__(self) -> int:

        return self.num_samples





class SubsetRandomSampler(Sampler[int]):

    



    indices: Sequence[int]



    def __init__(self, indices: Sequence[int], generator=None) -> None:

        self.indices = indices

        self.generator = generator



    def __iter__(self) -> Iterator[int]:

        for i in torch.randperm(len(self.indices), generator=self.generator).tolist():

            yield self.indices[i]



    def __len__(self) -> int:

        return len(self.indices)





class WeightedRandomSampler(Sampler[int]):

    



    weights: torch.Tensor

    num_samples: int

    replacement: bool



    def __init__(

        self,

        weights: Sequence[float],

        num_samples: int,

        replacement: bool = True,

        generator=None,

    ) -> None:

        if (

            not isinstance(num_samples, int)

            or isinstance(num_samples, bool)

            or num_samples <= 0

        ):

            raise ValueError(

                f"num_samples should be a positive integer value, but got num_samples={num_samples}"

            )

        if not isinstance(replacement, bool):

            raise ValueError(

                f"replacement should be a boolean value, but got replacement={replacement}"

            )



        weights_tensor = torch.as_tensor(weights, dtype=torch.double)

        if len(weights_tensor.shape) != 1:

            raise ValueError(

                "weights should be a 1d sequence but given "

                f"weights have shape {tuple(weights_tensor.shape)}"

            )



        self.weights = weights_tensor

        self.num_samples = num_samples

        self.replacement = replacement

        self.generator = generator



    def __iter__(self) -> Iterator[int]:

        rand_tensor = torch.multinomial(

            self.weights, self.num_samples, self.replacement, generator=self.generator

        )

        yield from iter(rand_tensor.tolist())



    def __len__(self) -> int:

        return self.num_samples





class BatchSampler(Sampler[list[int]]):

    



    def __init__(

        self,

        sampler: Union[Sampler[int], Iterable[int]],

        batch_size: int,

        drop_last: bool,

    ) -> None:

                                                                                

                                                                                 

                     

        if (

            not isinstance(batch_size, int)

            or isinstance(batch_size, bool)

            or batch_size <= 0

        ):

            raise ValueError(

                f"batch_size should be a positive integer value, but got batch_size={batch_size}"

            )

        if not isinstance(drop_last, bool):

            raise ValueError(

                f"drop_last should be a boolean value, but got drop_last={drop_last}"

            )

        self.sampler = sampler

        self.batch_size = batch_size

        self.drop_last = drop_last



    def __iter__(self) -> Iterator[list[int]]:

        sampler_iter = iter(self.sampler)

        if self.drop_last:

                                                             

            args = [sampler_iter] * self.batch_size

            for batch_droplast in zip(*args):

                yield [*batch_droplast]

        else:

            batch = [*itertools.islice(sampler_iter, self.batch_size)]

            while batch:

                yield batch

                batch = [*itertools.islice(sampler_iter, self.batch_size)]



    def __len__(self) -> int:

                                                                    

                                                                               

                               

                                                                                                  

        if self.drop_last:

            return len(self.sampler) // self.batch_size                          

        else:

            return (len(self.sampler) + self.batch_size - 1) // self.batch_size                          

