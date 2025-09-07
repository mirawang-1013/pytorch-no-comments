



from typing import Optional



import torch.distributed as dist



from . import config





_COMPILE_PG: Optional[dist.ProcessGroup] = None

_GUARD_PG: Optional[dist.ProcessGroup] = None





def get_compile_pg() -> Optional[dist.ProcessGroup]:

    if (

        config.enable_compiler_collectives

        and dist.is_available()

        and dist.is_initialized()

    ):

        global _COMPILE_PG

        if _COMPILE_PG is None:

                                                     

            _COMPILE_PG = dist.distributed_c10d._new_group_with_tag(

                pg_tag="pt2_compile_pg"

            )

        return _COMPILE_PG



    return None





                                                                            

                      

def get_guard_pg() -> Optional[dist.ProcessGroup]:

    if dist.is_available() and dist.is_initialized():

        global _GUARD_PG

        if _GUARD_PG is None:

            _GUARD_PG = dist.distributed_c10d._new_group_with_tag(pg_tag="pt2_guard_pg")

        return _GUARD_PG



    return None

