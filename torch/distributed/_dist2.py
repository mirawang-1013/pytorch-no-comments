



from collections.abc import Generator

from contextlib import contextmanager

from datetime import timedelta

from typing import Protocol, Union



import torch

from torch._C._distributed_c10d import (

    _current_process_group,

    _set_process_group,

    ProcessGroup,

    ReduceOp,

    Store,

)

from torch.distributed.rendezvous import rendezvous





_BACKENDS: dict[str, "ProcessGroupFactory"] = {}



__all__ = [

    "ProcessGroup",

    "ReduceOp",

    "ProcessGroupFactory",

    "register_backend",

    "new_group",

    "current_process_group",

    "process_group",

]





class ProcessGroupFactory(Protocol):

    



    def __call__(

        self,

        store: Store,

        rank: int,

        world_size: int,

        timeout: timedelta,

        device: torch.device,

        **kwargs: object,

    ) -> ProcessGroup: ...





def register_backend(name: str, func: ProcessGroupFactory) -> None:

    

    if name in _BACKENDS:

        raise ValueError(f"Backend {name} already registered")



    _BACKENDS[name] = func





def _gloo_factory(

    store: Store,

    rank: int,

    world_size: int,

    timeout: timedelta,

    device: torch.device,

    **kwargs: object,

) -> ProcessGroup:

    from torch.distributed import ProcessGroupGloo



    assert len(kwargs) == 0, "Gloo backend received unexpected kwargs"



    backend_class = ProcessGroupGloo(store, rank, world_size, timeout)

    backend_class._set_sequence_number_for_group()



    pg = ProcessGroup(store, rank, world_size)

    pg._set_default_backend(ProcessGroup.BackendType.GLOO)



                      

    pg._register_backend(device, ProcessGroup.BackendType.GLOO, backend_class)

    pg._register_backend(

        torch.device("cpu"), ProcessGroup.BackendType.GLOO, backend_class

    )

    if torch.cuda.is_available():

        pg._register_backend(

            torch.device("cuda"), ProcessGroup.BackendType.GLOO, backend_class

        )

    return pg





def _nccl_factory(

    store: Store,

    rank: int,

    world_size: int,

    timeout: timedelta,

    device: torch.device,

    **kwargs: object,

) -> ProcessGroup:

    from torch.distributed import ProcessGroupNCCL



    opts = ProcessGroupNCCL.Options()

    opts._timeout = timeout

    for k, v in kwargs.items():

        if not hasattr(opts, k):

            raise KeyError(f"Unknown option {k}")

        setattr(opts, k, v)



    backend_class = ProcessGroupNCCL(store, rank, world_size, opts)

    backend_class._set_sequence_number_for_group()

    backend_class.eager_connect_single_device(device)



    pg = ProcessGroup(store, rank, world_size)

    pg._set_default_backend(ProcessGroup.BackendType.NCCL)

    pg._register_backend(device, ProcessGroup.BackendType.NCCL, backend_class)



    return pg





register_backend("gloo", _gloo_factory)

register_backend("nccl", _nccl_factory)





def new_group(

    backend: str,

    timeout: timedelta,

    device: Union[str, torch.device],

    **kwargs: object,

) -> ProcessGroup:

    

    if backend not in _BACKENDS:

        raise ValueError(f"Backend {backend} not registered")



    device = torch.device(device)



    store, rank, world_size = next(iter(rendezvous("env://")))

    store.set_timeout(timeout)



    return _BACKENDS[backend](store, rank, world_size, timeout, device, **kwargs)





def current_process_group() -> ProcessGroup:

    

    return _current_process_group()





@contextmanager

def process_group(pg: ProcessGroup) -> Generator[None, None, None]:

    

    prev_pg = current_process_group()



    _set_process_group(pg)

    try:

        yield

    finally:

        _set_process_group(prev_pg)

