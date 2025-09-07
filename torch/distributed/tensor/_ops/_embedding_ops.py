                          

                                                   

                                                     

from dataclasses import dataclass, field

from typing import cast, Optional



import torch

import torch.distributed._functional_collectives as funcol

from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor._op_schema import (

    OpSchema,

    OpStrategy,

    PlacementList,

    StrategyType,

)

from torch.distributed.tensor._ops.utils import (

    expand_to_full_mesh_op_strategy,

    register_op_strategy,

)

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





aten = torch.ops.aten





@dataclass

class MaskBuffer:

    data: Optional[torch.Tensor] = None

                                                                                             

    refcount: int = 0



    def materialize_mask(self, mask):

        if self.refcount == 0:

            self.data = mask

        else:

            assert self.data is not None

            if not torch.equal(self.data, mask):

                raise RuntimeError(

                    "MaskBuffer has been materialized with conflicting data"

                )

        self.refcount += 1



    def release_mask(self):

        if self.refcount == 0 or self.data is None:

            raise RuntimeError("MaskBuffer has not been materialized")

        self.refcount -= 1

        if self.refcount == 0:

            self.data = None



    def apply_mask(self, tensor):

        if self.refcount == 0 or self.data is None:

            raise RuntimeError("MaskBuffer has not been materialized")



                                                                                 

                                                                                   

                                                                                          

                                                                          

        if tensor.ndim == self.data.ndim:

            tensor[self.data] = 0.0

        else:

            tensor[self.data, :] = 0.0





@dataclass(frozen=True)

class _MaskPartial(Partial):

    



    mask_buffer: MaskBuffer = field(default_factory=MaskBuffer)



                                                                          

    offset_shape: Optional[torch.Size] = None

    offset_dim: int = 0



    def _partition_value(

        self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int

    ) -> torch.Tensor:

                                                                     

        num_chunks = mesh.size(mesh_dim)

                                                              

        assert self.offset_shape is not None, (

            "offset_shape needs to be set for _MaskPartial"

        )

        local_shard_size, local_offset_on_dim = Shard._local_shard_size_and_offset(

            self.offset_shape[self.offset_dim],

            num_chunks,

            mesh.get_local_rank(mesh_dim),

        )

                                                                            

                                                                               

                                                          

        mask = (tensor < local_offset_on_dim) | (

            tensor >= local_offset_on_dim + local_shard_size

        )

                               

        masked_tensor = tensor.clone() - local_offset_on_dim

        masked_tensor[mask] = 0

                                                              

        self.mask_buffer.materialize_mask(mask)

        return masked_tensor



    def _reduce_value(

        self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int

    ) -> torch.Tensor:

                                                                              

        assert self.mask_buffer.data is not None



                                                             

        self.mask_buffer.apply_mask(tensor)



                               

        self.mask_buffer.release_mask()



                               

        return funcol.all_reduce(

            tensor, reduceOp=self.reduce_op, group=(mesh, mesh_dim)

        )



    def _reduce_shard_value(

        self,

        tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        shard_spec: Placement,

    ) -> torch.Tensor:

                                                                              

        assert self.mask_buffer.data is not None



                                                             

        self.mask_buffer.apply_mask(tensor)



                               

        self.mask_buffer.release_mask()



                                                     

        shard_spec = cast(Shard, shard_spec)

        return shard_spec._reduce_shard_tensor(tensor, mesh, self.reduce_op, mesh_dim)



    def __eq__(self, other: object) -> bool:

        if not isinstance(other, _MaskPartial):

            return False



                                                                                         

                                                                                                 

        if self.mask_buffer.data is not None or other.mask_buffer.data is not None:

            return False



        return (

            self.reduce_op == other.reduce_op

            and self.offset_shape == other.offset_shape

            and self.offset_dim == other.offset_dim

        )



    def __hash__(self) -> int:

        return 1 + hash(

            (

                self.reduce_op,

                self.offset_shape,

                self.offset_dim,

            )

        )



    def __repr__(self) -> str:

        

        return f"_MaskPartial(offset_shape={self.offset_shape}, offset_dim={self.offset_dim})"



    def __str__(self) -> str:

        

        return "MaskP"





@register_op_strategy(aten.embedding.default)

def embedding_strategy(op_schema: OpSchema) -> StrategyType:

    

    weight_strategy = cast(OpStrategy, op_schema.args_schema[0])

    indices_strategy = cast(OpStrategy, op_schema.args_schema[1])

    mesh = op_schema.get_mesh_from_args()



    weight_shape = weight_strategy.shape

    indices_shape = indices_strategy.shape

    output_emd_dim = len(indices_shape)



    single_mesh_dim_strategies = []



                                                                         

                                                              

    all_replicate: PlacementList = [Replicate()] * 3

    single_mesh_dim_strategies.append(all_replicate)



                                                                                        

    colwise_sharding: PlacementList = [Shard(output_emd_dim), Shard(1), Replicate()]

    single_mesh_dim_strategies.append(colwise_sharding)



                                                                                                           

    embedding_partial_placement = _MaskPartial(offset_shape=weight_shape, offset_dim=0)



                                                                                                             

                                                            

    rowwise_sharding: PlacementList = [

        embedding_partial_placement,

        Shard(0),

        embedding_partial_placement,

    ]

    single_mesh_dim_strategies.append(rowwise_sharding)



                                                                                             

    for input_dim in range(len(indices_shape)):

        batch_sharding: PlacementList = [

            Shard(input_dim),

            Replicate(),

            Shard(input_dim),

        ]

        single_mesh_dim_strategies.append(batch_sharding)



    return expand_to_full_mesh_op_strategy(mesh, op_schema, single_mesh_dim_strategies)





@register_op_strategy(aten.embedding_dense_backward.default)

def embedding_dense_backward_strategy(op_schema: OpSchema) -> StrategyType:

    

    grad_out_strategy = cast(OpStrategy, op_schema.args_schema[0])

    indices_strategy = cast(OpStrategy, op_schema.args_schema[1])

    mesh = op_schema.get_mesh_from_args()



    grad_out_shape = grad_out_strategy.shape

    indices_shape = indices_strategy.shape

    grad_out_ndim = len(grad_out_shape)



    single_mesh_dim_strategies = []



                                                                         

                                                              

    all_replicate: PlacementList = [Replicate()] * 3

    single_mesh_dim_strategies.append(all_replicate)



                                                                             

                               

    colwise_sharding: PlacementList = [Shard(1), Shard(grad_out_ndim - 1), Replicate()]

    single_mesh_dim_strategies.append(colwise_sharding)



                                                                              

                                                    

    for input_dim in range(len(indices_shape)):

        batch_sharding: PlacementList = [Partial(), Shard(input_dim), Shard(input_dim)]

        single_mesh_dim_strategies.append(batch_sharding)



                                                                 

    partial_sharding: PlacementList = [Partial(), Partial(), Replicate()]

    single_mesh_dim_strategies.append(partial_sharding)



    return expand_to_full_mesh_op_strategy(mesh, op_schema, single_mesh_dim_strategies)

