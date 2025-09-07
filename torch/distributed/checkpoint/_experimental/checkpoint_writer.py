



import abc

import logging

import os

from concurrent.futures import Future

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Optional



import torch



from .barriers import Barrier

from .types import RankInfo, STATE_DICT





logger = logging.getLogger(__name__)





class WriterHook(abc.ABC):

    



    @abc.abstractmethod

    def pre_commit(self, path: str, **kwargs: dict[str, Any]) -> None:

        



    @abc.abstractmethod

    def post_commit(self, path: str, **kwargs: dict[str, Any]) -> None:

        





@dataclass

class CheckpointWriterConfig:

    



    write_barrier_timeout_secs: int = 600





class CheckpointWriter:

    



    def __init__(

        self,

        config: CheckpointWriterConfig,

        rank_info: RankInfo,

        barrier: Optional[Barrier] = None,

        commit_hook: Optional[WriterHook] = None,

    ):

        



        self._config = config

        self._rank_info = rank_info

        self._commit_hook = commit_hook

        self._barrier = barrier



    def write(

        self,

        path: str,

        state_dict: STATE_DICT,

        **kwargs: dict[str, Any],

    ) -> Optional[Future[None]]:

        

        logger.debug(

            "Writing checkpoint to %s for rank %s",

            path,

            self._rank_info.global_rank,

        )

        dir_path = Path(path)

        full_path = dir_path / f"checkpoint_{self._rank_info.global_rank}.pt"

        os.makedirs(

            os.path.dirname(full_path),

            exist_ok=True,

        )

        torch.save(state_dict, full_path)

        logger.debug("Successfully saved checkpoint file to %s", full_path)



                                              

        commit_hook = self._commit_hook

        if commit_hook is not None:

            logger.debug("Executing pre-commit hook for %s", path)

            commit_hook.pre_commit(path, **kwargs)



                                                                      

        barrier = self._barrier

        if barrier is not None:

            logger.info(

                "Waiting for all ranks at barrier with timeout %ss",

                self._config.write_barrier_timeout_secs,

            )

            barrier.execute_barrier()

            logger.info("All ranks passed barrier")

        else:

            logger.info("No barrier configured, skipping synchronization")



                                          

        if commit_hook is not None:

            logger.debug("Executing commit hook for %s", path)

            commit_hook.post_commit(path, **kwargs)



        logger.info(

            "Successfully wrote checkpoint to %s for rank %s",

            path,

            self._rank_info.global_rank,

        )

        return None



    def close(self) -> None:

        

        logger.debug("Closing checkpoint writer")

