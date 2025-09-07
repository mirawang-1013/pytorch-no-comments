from dataclasses import dataclass

from typing import Any, cast, NamedTuple, Optional



import torch

from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





class TensorMeta(NamedTuple):

                                                     

                                                    

                           

    shape: torch.Size

    stride: tuple[int, ...]

    dtype: torch.dtype





                                             

@dataclass

class DTensorSpec:

    mesh: DeviceMesh

    placements: tuple[Placement, ...]



                                                              

    tensor_meta: Optional[TensorMeta] = None



    def __post_init__(self) -> None:

        if not isinstance(self.placements, tuple):

            self.placements = tuple(self.placements)

        self._hash: Optional[int] = None



    def __setattr__(self, attr: str, value: Any) -> None:

        super().__setattr__(attr, value)

                                                                              

                                                                           

        if hasattr(self, "_hash") and attr in ("mesh", "placements", "tensor_meta"):

            self._hash = None

                                                                              

                                                                              

                                                                                     

        if attr == "tensor_meta" and value is not None:

            from torch.fx.passes.shape_prop import TensorMetadata



                                                  

                                                                                                                  

                                                                        

            assert isinstance(value, (TensorMeta, TensorMetadata)), value



    def _hash_impl(self) -> int:

                                                                                   

                                                                                   

                           

                                                                                  

                         

        if self.tensor_meta is not None:

            return hash(

                (

                    self.mesh,

                    self.placements,

                    self.tensor_meta.shape,

                    self.tensor_meta.stride,

                    self.tensor_meta.dtype,

                )

            )

        return hash((self.mesh, self.placements))



    def __hash__(self) -> int:

                                                                          

                                                                           

                                                                               

                                                                      

        if self._hash is None:

            self._hash = self._hash_impl()

        return self._hash



    def __eq__(self, other: object, /) -> bool:

        if not (

            isinstance(other, DTensorSpec)

            and self.mesh == other.mesh

            and self.placements == other.placements

        ):

            return False

        if self.tensor_meta is None or other.tensor_meta is None:

            return self.tensor_meta == other.tensor_meta



        return (

            self.tensor_meta.shape == other.tensor_meta.shape                            

            and self.tensor_meta.stride == other.tensor_meta.stride                            

            and self.tensor_meta.dtype == other.tensor_meta.dtype                            

        )



    def __str__(self) -> str:

        

        if len(self.placements) == 1:

            placement_str = str(self.placements[0])

        else:

            placement_str = str(self.placements)



        if self.tensor_meta is not None:

            tensor_shape = str(tuple(self.tensor_meta.shape))

        else:

            tensor_shape = "unknown shape"



        return f"Spec({placement_str} on {tensor_shape})"



    @property

    def shape(self) -> torch.Size:

        if self.tensor_meta is None:

            raise ValueError("tensor_meta is not set")

        return self.tensor_meta.shape



    @property

    def stride(self) -> tuple[int, ...]:

        if self.tensor_meta is None:

            raise ValueError("tensor_meta is not set")

        return self.tensor_meta.stride



    @property

    def ndim(self) -> int:

        if self.tensor_meta is None:

            raise ValueError("tensor_meta is not set")

        return len(self.tensor_meta.shape)



    @property

    def num_shards(self) -> int:

        num_shards = 1

        for i, placement in enumerate(self.placements):

            if placement.is_shard():

                num_shards *= self.mesh.size(i)

        return num_shards



    @property

    def device_mesh(self) -> DeviceMesh:

                                                       

                                                      

        return self.mesh



    @property

    def dim_map(self) -> list[int]:

        

                                              

                                                            

                                                             

        r = [-1] * self.ndim

        for i, placement in enumerate(self.placements):

            if placement.is_shard():

                shard_dim = cast(Shard, placement).dim

                if r[shard_dim] > -1:

                    raise ValueError(

                        f"Tensor dim {shard_dim} is already sharded on mesh dim {r[shard_dim]},"

                        " DTensor operator implementation does not support things like hybrid"

                        " sharding strategies yet (i.e. [Shard(0), Shard(0)])"

                    )

                r[shard_dim] = i

        return r



    @property

    def num_shards_map(self) -> list[int]:

        

        r = [1] * self.ndim

        for i, placement in enumerate(self.placements):

            if placement.is_shard():

                shard_dim = cast(Shard, placement).dim

                r[shard_dim] *= self.mesh.size(i)



        return r



    @property

    def sums(self) -> list[int]:

        

        return [

            idx

            for idx, placement in enumerate(self.placements)

            if placement.is_partial()

        ]



    @classmethod

    def from_dim_map(

        cls,

        mesh: DeviceMesh,

        dim_map: list[int],

        sums: list[int],

        tensor_meta: Optional[TensorMeta] = None,

    ) -> "DTensorSpec":

        

                                                  

        placements: list[Placement] = [Replicate() for _ in range(mesh.ndim)]



                                                         

        for s in sums:

            placements[s] = Partial()



        for i, m in enumerate(dim_map):

            if m >= 0:

                placement = placements[m]

                if placement.is_shard():

                    placement = cast(Shard, placement)

                    raise RuntimeError(

                        f"DeviceMesh dimension can't be mapped to two dimension of the same tensor: {i} and {placement.dim}"

                    )

                elif placement.is_partial():

                    raise RuntimeError(

                        f"DeviceMesh dimension {m} cannot be both shard and partial!"

                    )

                placements[m] = Shard(i)



        return cls(mesh, tuple(placements), tensor_meta=tensor_meta)



    def is_replicated(self) -> bool:

        

        return all(placement.is_replicate() for placement in self.placements)



    def is_sharded(self) -> bool:

        

        return any(placement.is_shard() for placement in self.placements)



    def shallow_copy_with_tensor_meta(

        self, tensor_meta: Optional[TensorMeta]

    ) -> "DTensorSpec":

        

        assert tensor_meta is not None, "shallow copy with no tensor_meta!"

        return DTensorSpec(

            self.mesh,

            self.placements,

            tensor_meta=tensor_meta,

        )

