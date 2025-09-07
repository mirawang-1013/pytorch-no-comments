import logging

import pickle

import time

from collections.abc import Generator

from contextlib import contextmanager

from dataclasses import dataclass

from datetime import timedelta

from typing import Callable, cast, Optional, TypeVar, Union



import torch

from torch.distributed import ProcessGroup, Work

from torch.distributed._shard.sharded_tensor import (

    Shard as ShardedTensorShard,

    ShardedTensor,

    ShardMetadata,

)

from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata

from torch.distributed.tensor import _DTensorSpec, DTensor

from torch.utils._pytree import (

    KeyPath,

    tree_flatten_with_path,

    tree_unflatten,

    TreeSpec,

)





logger: logging.Logger = logging.getLogger(__name__)



T = TypeVar("T")





@dataclass

class _TensorMeta:

    



    shape: torch.Size

    dtype: torch.dtype

    storage_offset: int

    stride: tuple[int, ...]

    nbytes: int





@dataclass

class _DTensorMeta:

    



    local: _TensorMeta

    spec: _DTensorSpec





@dataclass

class _ShardedTensorMeta:

    



    local_shards_meta: list[_TensorMeta]

    local_shards_shard_metadata: list[

        ShardMetadata

    ]                                                

    sharded_tensor_metadata: ShardedTensorMetadata





@dataclass

class _StateDictMeta:

    



    treespec: TreeSpec

    paths: list[KeyPath]

    non_tensor_leaves: list[

        Union[object, _TensorMeta, _DTensorMeta, _ShardedTensorMeta]

    ]





@contextmanager

def _timeit(name: str) -> Generator[None, None, None]:

    start = time.perf_counter()

    yield

    dur = time.perf_counter() - start

    logger.info("%s took %ss", name, dur)





def _prepare_tensor(tensor: torch.Tensor) -> tuple[torch.Tensor, _TensorMeta]:

    return (

        _cast_tensor(tensor, torch.uint8),

        _TensorMeta(

            shape=tensor.shape,

            dtype=tensor.dtype,

            storage_offset=cast(int, tensor.storage_offset()),

            stride=tensor.stride(),

            nbytes=tensor.untyped_storage().nbytes(),

        ),

    )





def _prepare_state_dict(

    state_dict: object,

    device: torch.device,

) -> tuple[_StateDictMeta, list[torch.Tensor]]:

    leaves: list[tuple[KeyPath, object]]

    leaves, treespec = tree_flatten_with_path(state_dict)



    paths: list[KeyPath] = []

    non_tensor_leaves: list[

        Union[object, _TensorMeta, _DTensorMeta, _ShardedTensorMeta]

    ] = []

    tensors: list[torch.Tensor] = []

    for key_path, v in leaves:

        paths.append(key_path)



        if isinstance(v, DTensor):

            tensor, tensor_meta = _prepare_tensor(v._local_tensor)



            tensors.append(tensor)



            non_tensor_leaves.append(

                _DTensorMeta(

                    local=tensor_meta,

                    spec=v._spec,

                )

            )

        elif isinstance(v, ShardedTensor):

                                                                 

            local_shards = v.local_shards()



                                                   

            local_shards_meta = []

            local_shards_shard_metadata = []

            for shard in local_shards:

                tensor, tensor_meta = _prepare_tensor(shard.tensor)

                tensors.append(tensor)

                local_shards_meta.append(tensor_meta)

                local_shards_shard_metadata.append(shard.metadata)



            non_tensor_leaves.append(

                _ShardedTensorMeta(

                    local_shards_meta=local_shards_meta,

                    local_shards_shard_metadata=local_shards_shard_metadata,

                    sharded_tensor_metadata=v.metadata(),                     

                )

            )

        elif isinstance(v, torch.Tensor):

            tensor, tensor_meta = _prepare_tensor(v)

            tensors.append(tensor)

            non_tensor_leaves.append(tensor_meta)

        else:

            non_tensor_leaves.append(v)



    return (

        _StateDictMeta(

            treespec=treespec,

            paths=paths,

            non_tensor_leaves=non_tensor_leaves,

        ),

        tensors,

    )





def _cast_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:

    

    assert type(tensor) is torch.Tensor, (

        f"can only cast standard tensors not {type(tensor)}"

    )

    storage = tensor.untyped_storage()

    ret = torch.tensor(storage, dtype=dtype, device=tensor.device)

    assert ret.untyped_storage() is storage, "storage should be the same"

    return ret





class PGTransport:

    



    def __init__(

        self,

        pg: ProcessGroup,

        timeout: timedelta,

        device: torch.device,

        state_dict: Optional[Callable[[], object]] = None,

    ) -> None:

        self._work: list[Work] = []

        self._pg = pg

        self._timeout = timeout

        self._device = device

        self._state_dict = state_dict



    def send_checkpoint(self, dst_ranks: list[int], state_dict: object) -> None:

        

        with _timeit("preparing state_dict"):

            meta, tensors = _prepare_state_dict(state_dict, device=self._device)



        work = []



        with _timeit("send meta"):

            buf = pickle.dumps(meta)

            len_t = torch.tensor([len(buf)], dtype=torch.int64, device=self._device)

            buf_t = torch.frombuffer(buf, dtype=torch.uint8).to(self._device)

            for dst_rank in dst_ranks:

                work.append(self._pg.send([len_t], dst_rank, tag=1))

                work.append(self._pg.send([buf_t], dst_rank, tag=2))



        with _timeit("send tensors"):

            for i, t in enumerate(tensors):

                original_device = t.device

                t = t.to(self._device)

                for dst_rank in dst_ranks:

                    work.append(self._pg.send([t], dst_rank, tag=3 + i))



                                                                                

                                                   

                if original_device == torch.device("cpu"):

                    for w in work:

                        w.wait()

                    work = []



            for w in work:

                w.wait()



    def recv_checkpoint(self, src_rank: int) -> object:

        

        state_dict = self._state_dict() if self._state_dict else {}

        state_dict_leaves, _ = tree_flatten_with_path(state_dict)



        dst_tensors: dict[KeyPath, object] = dict(state_dict_leaves)



        len_t = torch.zeros(1, dtype=torch.int64, device=self._device)

        self._pg.recv([len_t], src_rank, tag=1).wait()

        length = cast(int, len_t.item())



        buf = torch.empty(length, dtype=torch.uint8, device=self._device)

        self._pg.recv([buf], src_rank, tag=2).wait()



        meta: _StateDictMeta = pickle.loads(buf.cpu().numpy().tobytes())



        i: int = 0

        works: list[Work] = []



        def recv(path: KeyPath, v: _TensorMeta) -> torch.Tensor:

            nonlocal i



            inplace = dst_tensors.get(path)

            if (

                isinstance(inplace, torch.Tensor)

                and inplace.device.type == self._device.type

            ):

                if isinstance(inplace, DTensor):

                    inplace = inplace._local_tensor

                t = _cast_tensor(inplace, torch.uint8)

                assert t.nbytes == v.nbytes, (

                    "inplace tensor storage must be the same size"

                )

            else:

                t = torch.empty(v.nbytes, dtype=torch.uint8, device=self._device)



            work = self._pg.recv([t], src_rank, tag=3 + i)

            i += 1



            if inplace is None:

                                                                          

                work.wait()

                t = t.cpu()

            else:

                works.append(work)



            return torch.as_strided(

                t.view(v.dtype),

                size=v.shape,

                stride=v.stride,

                storage_offset=v.storage_offset,

            )



        values: list[object] = []

        for path, v in zip(meta.paths, meta.non_tensor_leaves):

            if isinstance(v, _TensorMeta):

                values.append(recv(path, v))

            elif isinstance(v, _DTensorMeta):

                tensor = recv(path, v.local)

                values.append(DTensor(tensor, v.spec, requires_grad=False))

            elif isinstance(v, _ShardedTensorMeta):

                                                               

                local_shards = []

                current_rank = self._pg.rank()



                                                                    

                for j, shard_meta in enumerate(v.local_shards_meta):

                    tensor = recv(path, shard_meta)



                                                                                        

                                                                                 

                    original_shard_metadata = v.local_shards_shard_metadata[j]

                    updated_shard_metadata = ShardMetadata(

                        shard_offsets=original_shard_metadata.shard_offsets,

                        shard_sizes=original_shard_metadata.shard_sizes,

                        placement=f"rank:{current_rank}/{tensor.device.type}",

                    )



                    local_shard = ShardedTensorShard(

                        tensor=tensor, metadata=updated_shard_metadata

                    )

                    local_shards.append(local_shard)



                                                                    

                sharded_tensor = (

                    ShardedTensor._init_from_local_shards_and_global_metadata(

                        local_shards=local_shards,

                        sharded_tensor_metadata=v.sharded_tensor_metadata,

                    )

                )

                values.append(sharded_tensor)

            else:

                values.append(v)



        for work in works:

            work.wait()



        return tree_unflatten(values, meta.treespec)

