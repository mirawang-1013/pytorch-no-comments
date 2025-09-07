import abc

import logging

from concurrent.futures import Future

from typing import Any, Optional, TypeVar



from .checkpoint_process import CheckpointProcess

from .checkpoint_reader import CheckpointReader

from .checkpoint_writer import CheckpointWriter

from .staging import CheckpointStager

from .types import STATE_DICT

from .utils import wrap_future





logger = logging.getLogger(__name__)



LOG_INTERVAL = 60

T = TypeVar("T")





class Checkpointer(abc.ABC):

    



    @abc.abstractmethod

    def save(

        self,

        path: str,

        state_dict: STATE_DICT,

        **kwargs: dict[str, Any],

    ) -> Optional[tuple[Future, Future]]:

        



    @abc.abstractmethod

    def load(

        self,

        path: str,

        state_dict: Optional[STATE_DICT] = None,

        *,

        default_map_location: Any = None,

        strict: bool = False,

        **kwargs: dict[str, Any],

    ) -> STATE_DICT:

        



    @abc.abstractmethod

    def close(self) -> None:

        





class SyncCheckpointer(Checkpointer):

    



    def __init__(

        self,

        writer: CheckpointWriter,

        reader: CheckpointReader,

    ):

        

        self._writer = writer

        self._reader = reader



    def save(

        self,

        path: str,

        state_dict: STATE_DICT,

        **kwargs: dict[str, Any],

    ) -> Optional[tuple[Future, Future]]:

        

        logger.debug("Saving checkpoint synchronously to %s", path)

        self._writer.write(path, state_dict, **kwargs)

        return None



    def load(

        self,

        path: str,

        state_dict: Optional[STATE_DICT] = None,

        *,

        default_map_location: Any = None,

        strict: bool = False,

        **kwargs: dict[str, Any],

    ) -> STATE_DICT:

        

        logger.info("Loading checkpoint from %s", path)



        loaded_state_dict, missing_keys = self._reader.read(

            path=path,

            state_dict=state_dict,

            map_location=default_map_location,

            **kwargs,

        )

        if strict and missing_keys is not None and missing_keys != []:

            raise RuntimeError(f"Checkpoint at {path} is missing keys: {missing_keys}")

        return loaded_state_dict



    def close(self) -> None:

        

        self._writer.close()

        logger.info("SyncCheckpointer closed")





class AsyncCheckpointer(Checkpointer):

    



    def __init__(

        self,

        checkpoint_stager: CheckpointStager,

        checkpoint_process: CheckpointProcess,

        reader: CheckpointReader,

    ):

        

        self._reader = reader

        self._checkpoint_stager = checkpoint_stager

        self._checkpoint_process = checkpoint_process

        self._write_future: Optional[Future[Any]] = None



    def save(

        self,

        path: str,

        state_dict: STATE_DICT,

        **kwargs: Any,

    ) -> Optional[tuple[Future, Future]]:

        

        logger.info(

            "Initiating checkpoint save to %s. Will wait for prev checkpoints to complete.",

            path,

        )

                                                                                   

        if self._write_future is not None:

            self._write_future.result()



        logger.debug("Starting state dictionary staging")

        staging_result = self._checkpoint_stager.stage(

            state_dict=state_dict,

            **kwargs,

        )



        logger.debug("Starting checkpoint write to %s", path)

        self._write_future = self._checkpoint_process.write(

            staging_result, path, **kwargs

        )

        logger.info("Checkpoint save to %s initiated", path)



                                                               

        if self._write_future is not None:

            return wrap_future(staging_result), self._write_future

        else:

                                                                               

            raise RuntimeError("Write future is unexpectedly None")



    def load(

        self,

        path: str,

        state_dict: Optional[STATE_DICT] = None,

        *,

        default_map_location: Any = None,

        strict: bool = False,

        **kwargs: Any,

    ) -> STATE_DICT:

        

        logger.info("Loading checkpoint from %s", path)



        loaded_state_dict, missing_keys = self._reader.read(

            path=path,

            state_dict=state_dict,

            map_location=default_map_location,

            **kwargs,

        )

        if strict and missing_keys is not None and missing_keys != []:

            raise RuntimeError(f"Checkpoint at {path} is missing keys: {missing_keys}")

        return loaded_state_dict



    def close(self) -> None:

        

        self._checkpoint_stager.close()

        self._checkpoint_process.close()

        logger.info("AsyncCheckpointer closed")

