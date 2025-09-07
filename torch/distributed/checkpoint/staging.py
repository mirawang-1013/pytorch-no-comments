import os

import tempfile

from concurrent.futures import Future, ThreadPoolExecutor

from contextlib import nullcontext

from dataclasses import dataclass

from datetime import timedelta

from typing import Any, cast, Optional, Union

from typing_extensions import deprecated, Protocol, runtime_checkable



import torch

import torch.distributed as dist

from torch.distributed import ProcessGroup

from torch.distributed._state_dict_utils import _copy_state_dict, _create_cpu_state_dict

from torch.distributed.checkpoint._pg_transport import PGTransport

from torch.distributed.checkpoint._state_dict_stager import StateDictStager

from torch.distributed.checkpoint.metadata import STATE_DICT_TYPE





__all__ = ["AsyncStager", "BlockingAsyncStager", "DefaultStager", "StagingOptions"]



"""
Experimental staging module for PyTorch Distributed Checkpointing.
This module provides advanced staging capabilities for checkpoints including:
- Asynchronous staging using ThreadPoolExecutor
- Pinned memory allocation for faster CPU-GPU transfers
- Shared memory support for multi-process scenarios
- Non-blocking CUDA operations with stream synchronization
- Caching of frequently used storages for efficient memory management
- Automatic resource cleanup and memory management
Classes:
    AsyncStager: Protocol defining the staging interface
    StagingOptions: Configuration dataclass for staging behavior
    DefaultStager: Default implementation with comprehensive staging features
    BlockingAsyncStager: Implementation of AsyncStager which stages the state_dict
    on CPU RAM and blocks until the copy is complete. Please use DefaultStager instead.
"""





@runtime_checkable

class AsyncStager(Protocol):

    



                                                                     

    _synchronize_after_execute: bool = True



    @property

    def should_synchronize_after_execute(self) -> bool:

        

        return self._synchronize_after_execute



    def stage(

        self, state_dict: STATE_DICT_TYPE

    ) -> Union[Future[STATE_DICT_TYPE], STATE_DICT_TYPE]:

        

        raise NotImplementedError(

            f"{self.__class__.__name__} must implement stage method"

        )



    @deprecated(

        "`synchronize_staging` is deprecated and will be removed in future versions."

        "Please use staging_future from AsyncSaveResponse instead.",

        category=FutureWarning,

    )

    def synchronize_staging(self) -> None:

        



    def close(self) -> None:

        





@dataclass

class StagingOptions:

    



    use_pinned_memory: bool = True

    use_shared_memory: bool = True

    use_async_staging: bool = True

    use_non_blocking_copy: bool = True





class DefaultStager(AsyncStager):

    



    def __init__(

        self,

        config: StagingOptions = StagingOptions(),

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



        self._staging_future: Optional[Future[STATE_DICT_TYPE]] = None



    def stage(

        self,

        state_dict: STATE_DICT_TYPE,

        **kwargs: Any,

    ) -> Union[STATE_DICT_TYPE, Future[STATE_DICT_TYPE]]:

        

        if self._config.use_async_staging:

            assert self._staging_executor is not None

            self._staging_future = self._staging_executor.submit(

                self._stage,

                state_dict,

                **kwargs,

            )

            return self._staging_future

        else:

            return self._stage(state_dict, **kwargs)



    def _stage(self, state_dict: STATE_DICT_TYPE, **kwargs: Any) -> STATE_DICT_TYPE:

        if self._config.use_non_blocking_copy:

            assert self._staging_stream or not self._config.use_async_staging, (

                "Non-blocking copy in a background thread for async staging needs staging_stream to be initialized."

            )

            with (

                self._staging_stream

                if self._staging_stream is not None

                else nullcontext()

            ):

                state_dict = self._state_dict_stager.stage(

                    state_dict, non_blocking=self._config.use_non_blocking_copy

                )

                                                             

            self._staging_stream.synchronize() if self._staging_stream else torch.accelerator.synchronize()

        else:

            state_dict = self._state_dict_stager.stage(state_dict, non_blocking=False)

        return state_dict



    def close(self) -> None:

        

        if self._staging_executor:

            self._staging_executor.shutdown(wait=True)



    def synchronize_staging(self) -> None:

        

        if self._staging_future is not None:

            self._staging_future.result()





class BlockingAsyncStager(AsyncStager):

    



                                                                     

    _synchronize_after_execute: bool = False



    def __init__(

        self,

        cache_staged_state_dict: bool = False,

        type_check: bool = False,

    ):

        

        self.cache_staged_state_dict = cache_staged_state_dict

        self.type_check = type_check

        self.state_dict_cache: Optional[STATE_DICT_TYPE] = None



    def stage(self, state_dict: STATE_DICT_TYPE) -> STATE_DICT_TYPE:

        



        if not self.cache_staged_state_dict:

            staged_state_dict = _create_cpu_state_dict(state_dict)

            _copy_state_dict(state_dict, staged_state_dict, type_check=self.type_check)

            return staged_state_dict



        if self.state_dict_cache is None:

            self.state_dict_cache = _create_cpu_state_dict(state_dict, pin_memory=True)

        return _copy_state_dict(state_dict, self.state_dict_cache)



    def synchronize_staging(self) -> None:

        



    def close(self) -> None:

        pass





class _ReplicationStager(AsyncStager):

    



    _synchronize_after_execute: bool = False



    def __init__(

        self,

        pg: ProcessGroup,

        timeout: timedelta = timedelta(minutes=30),

        device: torch.device = torch.device("cpu"),

        storage_dir: Optional[str] = None,

    ):

        self._pg = pg

        self._timeout = timeout

        self._device = device

        self._transport = PGTransport(pg, timeout, device, None)



                                                                       

        if storage_dir is None:

            self._storage_dir = tempfile.mkdtemp(prefix="replication_stager_")

        else:

            self._storage_dir = storage_dir

        os.makedirs(self._storage_dir, exist_ok=True)



    def stage(

        self, state_dict: STATE_DICT_TYPE

    ) -> Union[Future[STATE_DICT_TYPE], STATE_DICT_TYPE]:

        

        if not dist.is_initialized():

            return state_dict



        world_size = dist.get_world_size()



        current_rank = dist.get_rank()



                                                        

                                                      

        offset = world_size // 2

        partner_rank = (current_rank + offset) % world_size



                                                              

                                                                               

        if current_rank < partner_rank:

                                      

            self._transport.send_checkpoint([partner_rank], state_dict)

            received_state_dict = self._transport.recv_checkpoint(partner_rank)

        else:

                                      

            received_state_dict = self._transport.recv_checkpoint(partner_rank)

            self._transport.send_checkpoint([partner_rank], state_dict)



                                                                    

        received_state_dict = cast(STATE_DICT_TYPE, received_state_dict)

        self._persist_state_dict(received_state_dict, current_rank, partner_rank)



        return received_state_dict



    def _persist_state_dict(

        self, state_dict: STATE_DICT_TYPE, current_rank: int, partner_rank: int

    ) -> None:

        

        final_path = self._get_persisted_path(current_rank, partner_rank)

        temp_path = final_path + ".tmp"



        try:

                                                            

            os.makedirs(os.path.dirname(final_path), exist_ok=True)



                                                            

            with open(temp_path, "wb") as f:

                torch.save(state_dict, f)

                                                         

                f.flush()

                                                         

                os.fsync(f.fileno())



                                             

            os.rename(temp_path, final_path)

        except Exception as e:

                                             

            try:

                if os.path.exists(temp_path):

                    os.remove(temp_path)

            except Exception:

                pass                         

                                                               

            raise RuntimeError(

                f"Failed to persist state_dict from rank {partner_rank} to rank {current_rank}: {e}"

            ) from e



    def _get_persisted_path(self, current_rank: int, partner_rank: int) -> str:

        

        filename = f"rank_{current_rank}_replica_partner_{partner_rank}.pt"

        return os.path.join(self._storage_dir, filename)



    def synchronize_staging(self) -> None:

        



    def close(self) -> None:

        

