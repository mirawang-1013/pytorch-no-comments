



import abc

import logging

from collections import Counter

from dataclasses import dataclass, field

from datetime import timedelta

from typing import Any, Optional



import torch.distributed as dist

import torch.distributed.elastic.utils.store as store_util





logger = logging.getLogger()





                           

BARRIER_REGISTRY: dict[str, type] = {}





def register_barrier(barrier_class: type) -> type:

    

    if hasattr(barrier_class, "barrier_type"):

        BARRIER_REGISTRY[barrier_class.barrier_type] = barrier_class

    return barrier_class





@dataclass

class BarrierConfig:

    



    barrier_type: Optional[str] = None

    barrier_args: dict[str, Any] = field(default_factory=dict)





def create_barrier_from_config(

    barrier_config: BarrierConfig,

) -> Optional["Barrier"]:

    

    if barrier_config.barrier_type is None:

        return None



    if barrier_config.barrier_type not in BARRIER_REGISTRY:

        raise ValueError(

            f"Unknown barrier type: {barrier_config.barrier_type}. "

            f"Available types: {list(BARRIER_REGISTRY.keys())}"

        )



    barrier_class = BARRIER_REGISTRY[barrier_config.barrier_type]

    return barrier_class(**barrier_config.barrier_args)





class Barrier(abc.ABC):

    



    @abc.abstractmethod

    def __init__(self, **kwargs: dict[str, Any]):

        

                                                             



    @abc.abstractmethod

    def execute_barrier(self) -> None:

        





@register_barrier

class DistBarrier(Barrier):

    



    barrier_type = "dist_barrier"



    def __init__(

        self,

    ) -> None:

        

        assert dist.is_initialized(), (

            "DistBarrier requires an initialized process group."

        )



    def execute_barrier(self) -> None:

        

                                                                

                                                                 

        dist.barrier()





@register_barrier

class TCPStoreBarrier(Barrier):

    



    barrier_type = "tcp_store"



    def __init__(

        self,

        global_rank: int,

        global_world_size: int,

        barrier_prefix: str,

        timeout_barrier_init_secs: int,

        use_checkpoint_barrier_tcpstore_libuv: bool,

        tcpstore_port: int,

        master_address: str,

        timeout_secs: int,

    ):

        

        logger.info(

            "Initializing TCPStore master_address=%s tcpstore_port=%s rank=%s "

            "world_size=%s barrier_prefix=%s timeout_barrier_init_secs=%s "

            "use_checkpoint_barrier_tcpstore_libuv=%s timeout_secs=%s",

            master_address,

            tcpstore_port,

            global_rank,

            global_world_size,

            barrier_prefix,

            timeout_barrier_init_secs,

            use_checkpoint_barrier_tcpstore_libuv,

            timeout_secs,

        )



                                                                                

        self._tcp_store_barrier_seq: Counter = Counter()

        self._barrier_prefix = barrier_prefix



                                                          

        self._global_rank = global_rank

        self._global_world_size = global_world_size

        self._timeout_secs = timeout_secs



                                                              

        self._tcp_store = dist.TCPStore(

            master_address,

            int(tcpstore_port),

            world_size=self._global_world_size,

            timeout=timedelta(seconds=timeout_barrier_init_secs),

            is_master=(self._global_rank == 0),

        )



    def execute_barrier(self) -> None:

        

        barrier_prefix = self._barrier_prefix



        logger.info(

            "Executing barrier barrier_prefix=%s timeout_secs=%s",

            barrier_prefix,

            self._timeout_secs,

        )



        def _rank_key(rank: int) -> str:

            return f"rank{rank}"



                                                            

        self._tcp_store.set(

            _rank_key(self._global_rank),

            str(self._tcp_store_barrier_seq[barrier_prefix]),

        )



                                                                             

        store_util.barrier(

            store=self._tcp_store,

            world_size=self._global_world_size,

            key_prefix=(

                barrier_prefix + str(self._tcp_store_barrier_seq[barrier_prefix])

            ),

        )

        self._tcp_store_barrier_seq[barrier_prefix] += 1

