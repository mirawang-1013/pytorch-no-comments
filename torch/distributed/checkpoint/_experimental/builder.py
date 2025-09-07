



from typing import Any, Callable, Optional



import torch.distributed as dist



from .barriers import create_barrier_from_config

from .checkpoint_process import CheckpointProcess

from .checkpoint_reader import CheckpointReader

from .checkpoint_writer import CheckpointWriter, CheckpointWriterConfig, WriterHook

from .checkpointer import AsyncCheckpointer, SyncCheckpointer

from .config import CheckpointerConfig

from .staging import DefaultStager

from .types import RankInfo





def _get_default_rank_info() -> RankInfo:

    

    if dist.is_initialized():

        return RankInfo(

            global_world_size=dist.get_world_size(),

            global_rank=dist.get_rank(),

        )

    else:

                              

        return RankInfo(global_world_size=1, global_rank=0)





def default_subprocess_init_fn(*_: Any) -> None:

    





def default_writer_init_fn(rank_info: RankInfo) -> CheckpointWriter:

    

    return CheckpointWriter(

        config=CheckpointWriterConfig(),

        rank_info=rank_info,

    )





def make_sync_checkpointer(

    config: CheckpointerConfig = CheckpointerConfig(),

    rank_info: Optional[RankInfo] = None,

    commit_hook: Optional[WriterHook] = None,

) -> SyncCheckpointer:

    

    if rank_info is None:

        rank_info = _get_default_rank_info()



    reader = CheckpointReader(

        rank_info=rank_info,

    )



    barrier = create_barrier_from_config(config.barrier_config)



    writer = CheckpointWriter(

        config=config.writer_config,

        rank_info=rank_info,

        barrier=barrier,

        commit_hook=commit_hook,

    )



    return SyncCheckpointer(

        writer=writer,

        reader=reader,

    )





def make_async_checkpointer(

    config: CheckpointerConfig = CheckpointerConfig(),

    rank_info: Optional[RankInfo] = None,

    subprocess_init_fn: Callable[..., None] = default_subprocess_init_fn,

    subprocess_init_args: tuple[Any, ...] = (),

    checkpoint_writer_init_fn: Callable[..., CheckpointWriter] = default_writer_init_fn,

    checkpoint_writer_init_args: Optional[dict[str, Any]] = None,

) -> AsyncCheckpointer:

    

    if rank_info is None:

        rank_info = _get_default_rank_info()



    reader = CheckpointReader(

        rank_info=rank_info,

    )



    checkpoint_stager = DefaultStager(

        config=config.staging_config,

    )



    checkpoint_writer_init_args = checkpoint_writer_init_args or {}



    checkpoint_process = CheckpointProcess(

        rank_info=rank_info,

        config=config.process_config,

        subprocess_init_fn=subprocess_init_fn,

        subprocess_init_args=subprocess_init_args,

        checkpoint_writer_init_fn=checkpoint_writer_init_fn,

        checkpoint_writer_init_args=checkpoint_writer_init_args,

    )



    return AsyncCheckpointer(

        checkpoint_stager=checkpoint_stager,

        checkpoint_process=checkpoint_process,

        reader=reader,

    )

