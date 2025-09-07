                          

from dataclasses import dataclass

from typing import cast, Optional, TYPE_CHECKING, Union



import torch

import torch.distributed as dist

import torch.distributed._shard.sharded_tensor.metadata as sharded_tensor_meta

import torch.distributed.distributed_c10d as distributed_c10d

from torch.distributed._shard._utils import narrow_tensor

from torch.distributed._shard.metadata import ShardMetadata

from torch.distributed._shard.sharded_tensor.shard import Shard

from torch.distributed._shard.sharded_tensor.utils import (

    _parse_and_validate_remote_device,

)



from ._internals import get_chunked_dim_size, get_split_size

from .api import ShardingSpec





if TYPE_CHECKING:

                                                                  

                                                   

    from torch.distributed._shard.sharded_tensor import ShardedTensor





@dataclass

class ChunkShardingSpec(ShardingSpec):

    



    ShardingDim = Union[int, str]



    dim: ShardingDim

    placements: list[Union[torch.distributed._remote_device, str]]



    def __post_init__(self):

        self._verify_dim(self.dim)

        for i, remote_device in enumerate(self.placements):

            if not isinstance(remote_device, torch.distributed._remote_device):

                self.placements[i] = torch.distributed._remote_device(remote_device)



    @staticmethod

    def _verify_dim(dim):

                                     

                                       

        if isinstance(dim, str):

            raise NotImplementedError(

                "ChunkShardingSpec does not support named dimension yet!"

            )



        if not isinstance(dim, int):

            raise ValueError(f"Sharding dim needs to be an integer, found: {dim}")



    def build_metadata(

        self,

        tensor_sizes: torch.Size,

        tensor_properties: sharded_tensor_meta.TensorProperties,

    ) -> sharded_tensor_meta.ShardedTensorMetadata:

        tensor_num_dim = len(tensor_sizes)



        self._verify_dim(self.dim)

        if self.dim >= tensor_num_dim or self.dim < -tensor_num_dim:                          

            raise ValueError(f"Invalid sharding dim: {self.dim}")



        shards_metadata = []

        sharding_dim_size = tensor_sizes[self.dim]                       

        chunks = len(self.placements)

        split_size = get_split_size(sharding_dim_size, chunks)

        for idx, placement in enumerate(self.placements):

                                                              

            chunked_dim_size = get_chunked_dim_size(sharding_dim_size, split_size, idx)

            shard_size = list(tensor_sizes)

            current_offsets = [0] * tensor_num_dim

            current_offsets[self.dim] = split_size * idx                       

            shard_size[self.dim] = chunked_dim_size                       



            shard_metadata = ShardMetadata(

                shard_offsets=current_offsets,

                shard_sizes=shard_size,

                placement=placement,

            )

            shards_metadata.append(shard_metadata)



        return sharded_tensor_meta.ShardedTensorMetadata(

            shards_metadata, tensor_sizes, tensor_properties

        )



    def shard(

        self, tensor: torch.Tensor, src_rank: int = 0, process_group=None

    ) -> "ShardedTensor":

        

                                                       

        from torch.distributed._shard.sharded_tensor import ShardedTensor



        tensor_properties = sharded_tensor_meta.TensorProperties(

            dtype=tensor.dtype,

            layout=tensor.layout,

            requires_grad=tensor.requires_grad,

            memory_format=torch.contiguous_format,

            pin_memory=tensor.is_pinned(),

        )

        current_rank = dist.get_rank(process_group)

        current_global_rank = dist.get_rank()

        tensor_meta = self.build_metadata(tensor.size(), tensor_properties)

        local_shards = []

        local_tensor = None

        local_metadata = None



        tensors_to_scatter = cast(

            list[Optional[torch.Tensor]],

            [None] * dist.get_world_size(process_group),

        )



        sharding_dim_size = tensor.size()[self.dim]                       

        chunks = len(self.placements)

        split_size = get_split_size(sharding_dim_size, chunks)

        scatter_shape = list(tensor.size())

        scatter_shape[self.dim] = split_size                       



        for shard_meta in tensor_meta.shards_metadata:

            remote_global_rank, device = _parse_and_validate_remote_device(

                process_group, shard_meta.placement

            )

            if current_rank == src_rank:

                                                                               

                                                                                

                                                      

                narrowed_tensor = narrow_tensor(tensor, shard_meta)

                if shard_meta.shard_sizes[self.dim] < split_size:                       

                                                                              

                                                                                

                                                                               

                                          

                    tensor_to_scatter = (

                        narrowed_tensor.detach().clone().resize_(scatter_shape)

                    )

                else:

                    tensor_to_scatter = narrowed_tensor.detach().clone(

                        memory_format=torch.contiguous_format

                    )



                tensors_to_scatter[

                    dist.get_group_rank(process_group, remote_global_rank)

                ] = tensor_to_scatter



            if current_global_rank == remote_global_rank:

                local_tensor = torch.empty(

                    scatter_shape,

                    dtype=tensor.dtype,

                    layout=tensor.layout,

                    device=device,

                )

                local_metadata = shard_meta



                                                                                       

                                             

        assert local_tensor is not None

        assert local_metadata is not None



                                                   

                                                  

        src_for_scatter = src_rank

        if (

            process_group is not None

            and process_group is not distributed_c10d._get_default_group()

        ):

            src_for_scatter = distributed_c10d.get_global_rank(

                process_group, src_for_scatter

            )



        tensors_to_scatter_: Optional[list[torch.Tensor]] = None

        if current_rank == src_rank:

            tensors_to_scatter_ = []

            for t in tensors_to_scatter:

                assert isinstance(t, torch.Tensor)

                tensors_to_scatter_.append(t)



        dist.scatter(

            local_tensor,

            scatter_list=tensors_to_scatter_,

            src=src_for_scatter,

            group=process_group,

        )



        if list(local_tensor.size()) != local_metadata.shard_sizes:

                                                                                    

            local_tensor = local_tensor.resize_(local_metadata.shard_sizes).detach()



                                            

        local_tensor.requires_grad = tensor.requires_grad



        local_shards.append(Shard(tensor=local_tensor, metadata=local_metadata))



        st = ShardedTensor._init_from_local_shards_and_global_metadata(

            local_shards, tensor_meta, process_group=process_group

        )



                                    

        st._sharding_spec = self



        return st

