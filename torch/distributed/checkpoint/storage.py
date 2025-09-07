import abc

import os

from dataclasses import dataclass

from typing import Any, Optional, Union



from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex, StorageMeta

from torch.distributed.checkpoint.planner import (

    LoadPlan,

    LoadPlanner,

    SavePlan,

    SavePlanner,

)

from torch.futures import Future





__all__ = ["WriteResult", "StorageWriter", "StorageReader"]





@dataclass(frozen=True)

class WriteResult:

    index: MetadataIndex



    size_in_bytes: int

    storage_data: Any





class StorageWriter(abc.ABC):

    



    @abc.abstractmethod

    def reset(self, checkpoint_id: Union[str, os.PathLike, None] = None) -> None:

        

        ...



    @abc.abstractmethod

    def set_up_storage_writer(

        self, is_coordinator: bool, *args: Any, **kwargs: Any

    ) -> None:

        



    @abc.abstractmethod

    def prepare_local_plan(self, plan: SavePlan) -> SavePlan:

        



    @abc.abstractmethod

    def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:

        



    @abc.abstractmethod

    def write_data(

        self, plan: SavePlan, planner: SavePlanner

    ) -> Future[list[WriteResult]]:

        



    @abc.abstractmethod

    def finish(self, metadata: Metadata, results: list[list[WriteResult]]) -> None:

        



    @classmethod

    @abc.abstractmethod

    def validate_checkpoint_id(cls, checkpoint_id: Union[str, os.PathLike]) -> bool:

        

        ...



    def storage_meta(self) -> Optional[StorageMeta]:

        

        return None





class StorageReader(abc.ABC):

    



    @abc.abstractmethod

    def reset(self, checkpoint_id: Union[str, os.PathLike, None] = None) -> None:

        

        ...



    @abc.abstractmethod

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:

        



    @abc.abstractmethod

    def set_up_storage_reader(

        self, metadata: Metadata, is_coordinator: bool, *args: Any, **kwargs: Any

    ) -> None:

        



    @abc.abstractmethod

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:

        



    @abc.abstractmethod

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:

        



    @abc.abstractmethod

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:

        



    @classmethod

    @abc.abstractmethod

    def validate_checkpoint_id(cls, checkpoint_id: Union[str, os.PathLike]) -> bool:

        

        ...

