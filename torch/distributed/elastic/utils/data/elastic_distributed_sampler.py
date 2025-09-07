                      



                                                  

                      

 

                                                                       

                                                         



import math

from collections.abc import Iterator, Sized

from typing import cast, Optional, TypeVar



import torch

from torch.utils.data import Dataset

from torch.utils.data.distributed import DistributedSampler





T = TypeVar("T")



__all__ = ["ElasticDistributedSampler"]





class ElasticDistributedSampler(DistributedSampler[T]):

    



    def __init__(

        self,

        dataset: Dataset[T],

        num_replicas: Optional[int] = None,

        rank: Optional[int] = None,

        start_index: int = 0,

    ):

        super().__init__(dataset=dataset, num_replicas=num_replicas, rank=rank)

        if not isinstance(dataset, Sized):

            raise TypeError("Dataset must be an instance of collections.abc.Sized")



                                

        sized_dataset = cast(Sized, dataset)



        if start_index >= len(sized_dataset):

            raise ValueError(

                f"Start index {start_index} should be less than dataset size {len(sized_dataset)}"

            )



        self.start_index = start_index

        sized_dataset = cast(Sized, self.dataset)

        self.num_samples = int(

            math.ceil(float(len(sized_dataset) - self.start_index) / self.num_replicas)

        )

        self.total_size = self.num_samples * self.num_replicas



    def __iter__(self) -> Iterator[T]:

                                                  

        g = torch.Generator()

        g.manual_seed(self.epoch)

        sized_dataset = cast(Sized, self.dataset)

        indices = (

            torch.randperm(len(sized_dataset) - self.start_index, generator=g)

            .add(self.start_index)

            .tolist()

        )



                                                       

        indices += indices[: (self.total_size - len(indices))]

        assert len(indices) == self.total_size



                   

        indices = indices[self.rank : self.total_size : self.num_replicas]

        assert len(indices) == self.num_samples



        return iter(indices)



    def __len__(self) -> int:

        return self.num_samples

