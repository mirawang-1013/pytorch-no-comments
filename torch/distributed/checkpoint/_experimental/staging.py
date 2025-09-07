



import abc

from concurrent.futures import Future, ThreadPoolExecutor

from dataclasses import dataclass

from typing import Any, TypeVar, Union



import torch

from torch.distributed.checkpoint._state_dict_stager import StateDictStager



from .types import STATE_DICT





T = TypeVar("T")





class CheckpointStager(abc.ABC):

    



    @abc.abstractmethod

    def stage(

        self,

        state_dict: STATE_DICT,

        **kwargs: Any,

    ) -> Union[STATE_DICT, Future[STATE_DICT]]:

        



    @abc.abstractmethod

    def close(self) -> None:

        





@dataclass

class CheckpointStagerConfig:

    



    use_pinned_memory: bool = True

    use_shared_memory: bool = True

    use_async_staging: bool = True

    use_non_blocking_copy: bool = True





class DefaultStager(CheckpointStager):

    



    def __init__(

        self,

        config: CheckpointStagerConfig = CheckpointStagerConfig(),

    ):

        self._config = config

        self._state_dict_stager = StateDictStager(

            pin_memory=config.use_pinned_memory, share_memory=config.use_shared_memory

        )

        self._staging_executor = None

        self._staging_stream = None



        if self._config.use_async_staging:

            self._staging_executor = ThreadPoolExecutor(max_workers=1)

            if torch.accelerator.is_available():

                                                                                            

                                                                                         

                                                                                      

                              

                self._staging_stream = torch.Stream()



        if self._config.use_non_blocking_copy:

            assert torch.accelerator.is_available(), (

                "Non-blocking copy requires that the current accelerator is available."

            )



    def stage(

        self,

        state_dict: STATE_DICT,

        **kwargs: Any,

    ) -> Union[STATE_DICT, Future[STATE_DICT]]:

        if self._config.use_async_staging:

            assert self._staging_executor is not None, (

                "Staging executor should be initialized for async staging"

            )

            return self._staging_executor.submit(

                self._stage,

                state_dict,

                **kwargs,

            )

        else:

            return self._stage(state_dict, **kwargs)



    def _stage(self, state_dict: STATE_DICT, **kwargs: Any) -> STATE_DICT:

        state_dict = self._state_dict_stager.stage(

            state_dict, non_blocking=self._config.use_non_blocking_copy, **kwargs

        )



        if self._config.use_non_blocking_copy:

            assert self._staging_stream or not self._config.use_async_staging, (

                "Non-blocking copy in a background thread for async staging needs staging_stream to be initialized."

            )



                                                             

            self._staging_stream.synchronize() if self._staging_stream else torch.accelerator.synchronize()



        return state_dict



    def close(self) -> None:

        

        if self._staging_executor:

            self._staging_executor.shutdown(wait=True)



        self._state_dict_stager.close()

