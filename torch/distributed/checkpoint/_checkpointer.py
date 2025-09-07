from concurrent.futures import Future

from typing import Any, Optional



import torch.distributed as dist

import torch.distributed.checkpoint.state_dict_loader as loader

import torch.distributed.checkpoint.state_dict_saver as saver

from torch.distributed.checkpoint.metadata import Metadata, STATE_DICT_TYPE

from torch.distributed.checkpoint.storage import (

    LoadPlanner,

    SavePlanner,

    StorageReader,

    StorageWriter,

)





__all__: list[str] = []





class _Checkpointer:

    



    def __init__(

        self,

        storage_writer: StorageWriter,

        storage_reader: StorageReader,

        *,

        process_group: Optional[dist.ProcessGroup] = None,

        coordinator_rank: int = 0,

        no_dist: bool = False,

        load_planner: Optional[LoadPlanner] = None,

        save_planner: Optional[SavePlanner] = None,

    ):

        

        self.storage_writer = storage_writer

        self.storage_reader = storage_reader

        self.process_group = process_group

        self.coordinator_rank = coordinator_rank

        self.no_dist = no_dist

        self.load_planner = load_planner

        self.save_planner = save_planner



    def save(

        self,

        state_dict: STATE_DICT_TYPE,

    ) -> Metadata:

        

        return saver.save(

            state_dict,

            self.storage_writer,

            process_group=self.process_group,

            coordinator_rank=self.coordinator_rank,

            no_dist=self.no_dist,

            planner=self.save_planner,

        )



    def async_save(

        self,

        state_dict: STATE_DICT_TYPE,

    ) -> Future:

        

        response = saver.async_save(

            state_dict,

            storage_writer=self.storage_writer,

            process_group=self.process_group,

            planner=self.save_planner,

        )

        assert isinstance(response, Future)

        return response



    def load(self, state_dict: dict[str, Any]) -> None:

        

        loader.load(

            state_dict,

            storage_reader=self.storage_reader,

            process_group=self.process_group,

            planner=self.load_planner,

        )

