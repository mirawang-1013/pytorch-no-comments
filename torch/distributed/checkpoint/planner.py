import abc

import io

import operator

from dataclasses import dataclass

from enum import auto, Enum

from functools import reduce

from typing import Any, Optional, Union



import torch

from torch.distributed.checkpoint.metadata import (

    ChunkStorageMetadata,

    Metadata,

    MetadataIndex,

    STATE_DICT_TYPE,

    StorageMeta,

    TensorProperties,

)





__all__ = [

    "WriteItemType",

    "LoadItemType",

    "BytesIOWriteData",

    "TensorWriteData",

    "WriteItem",

    "ReadItem",

    "SavePlan",

    "LoadPlan",

    "SavePlanner",

    "LoadPlanner",

]





class WriteItemType(Enum):

    TENSOR = auto()

    SHARD = auto()

    BYTE_IO = auto()





class LoadItemType(Enum):

    TENSOR = auto()

    BYTE_IO = auto()





@dataclass(frozen=True)

class BytesIOWriteData:

    nbytes: int





@dataclass(frozen=True)

class TensorWriteData:

    chunk: ChunkStorageMetadata

    properties: TensorProperties

    size: torch.Size





@dataclass(frozen=True)

class WriteItem:

    



    index: MetadataIndex

    type: WriteItemType



                                         

    bytes_io_data: Optional[BytesIOWriteData] = None



                                          

    tensor_data: Optional[TensorWriteData] = None



    def tensor_storage_size(self) -> Optional[int]:

        

        if self.tensor_data is None:

            return None



        numels = reduce(operator.mul, self.tensor_data.size, 1)

        dtype_size = torch._utils._element_size(self.tensor_data.properties.dtype)

        return numels * dtype_size





@dataclass(frozen=True)

class ReadItem:

               

    type: LoadItemType



                               

    dest_index: MetadataIndex

                                     

    dest_offsets: torch.Size



                               

    storage_index: MetadataIndex

                                     

    storage_offsets: torch.Size



                                   

    lengths: torch.Size





@dataclass(frozen=True)

class SavePlan:

    items: list[WriteItem]

    storage_data: Any = None

    planner_data: Any = None

                                                    

                                                 

    usable: bool = True





@dataclass

class LoadPlan:

    items: list[ReadItem]

    storage_data: Any = None

    planner_data: Any = None





class SavePlanner(abc.ABC):

    



                                                                           

                               

    _cached_save_plan: dict[str, SavePlan] = {}

                                           

                                                                            

                                                                

                                                                        

                               

                               

    _cached_final_save_plan: dict[str, SavePlan] = {}

                                                           

                                                        

                                     

    _cached_all_plans: dict[str, list[SavePlan]] = {}

                                                                     

                                     

    _cached_global_plan: dict[str, list[SavePlan]] = {}

                                                                                      

                                     

    _cached_metadata: dict[str, Metadata] = {}



    @abc.abstractmethod

    def set_up_planner(

        self,

        state_dict: STATE_DICT_TYPE,

        storage_meta: Optional[StorageMeta] = None,

        is_coordinator: bool = False,

    ) -> None:

        



    @abc.abstractmethod

    def create_local_plan(self) -> SavePlan:

        



    @abc.abstractmethod

    def create_global_plan(

        self, all_plans: list[SavePlan]

    ) -> tuple[list[SavePlan], Metadata]:

        



    @abc.abstractmethod

    def finish_plan(self, new_plan: SavePlan) -> SavePlan:

        



    @abc.abstractmethod

    def resolve_data(self, write_item: WriteItem) -> Union[torch.Tensor, io.BytesIO]:

        





class LoadPlanner:

    



    @abc.abstractmethod

    def set_up_planner(

        self,

        state_dict: STATE_DICT_TYPE,

        metadata: Optional[Metadata] = None,

        is_coordinator: bool = False,

    ) -> None:

        



    @abc.abstractmethod

    def create_local_plan(self) -> LoadPlan:

        



    @abc.abstractmethod

    def create_global_plan(self, global_plan: list[LoadPlan]) -> list[LoadPlan]:

        



    @abc.abstractmethod

    def finish_plan(self, central_plan: LoadPlan) -> LoadPlan:

        



    @abc.abstractmethod

    def load_bytes(self, read_item: ReadItem, value: io.BytesIO) -> None:

        



    def resolve_bytes(self, read_item: ReadItem) -> io.BytesIO:

        

        raise NotImplementedError("LoadPlanner.resolve_bytes is not implemented")



    @abc.abstractmethod

    def resolve_tensor(self, read_item: ReadItem) -> torch.Tensor:

        



    @abc.abstractmethod

    def commit_tensor(self, read_item: ReadItem, tensor: torch.Tensor) -> None:

        

