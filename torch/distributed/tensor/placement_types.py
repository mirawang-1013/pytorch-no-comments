                          

                                                   



from dataclasses import dataclass

from typing import cast, Optional



import torch

import torch.distributed._functional_collectives as funcol

from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor._collective_utils import (

    fill_empty_tensor_to_shards,

    mesh_broadcast,

    mesh_scatter,

    pad_tensor,

    shard_dim_alltoall,

    unpad_tensor,

)





__all__ = ["Placement", "Shard", "Replicate", "Partial"]





class Placement:

    



                                                   

    def is_shard(self, dim: Optional[int] = None) -> bool:

        is_shard_instance = isinstance(self, Shard)

        if dim is not None and is_shard_instance:

            return cast(Shard, self).dim == dim

        else:

            return is_shard_instance



    def is_replicate(self) -> bool:

        return isinstance(self, Replicate)



    def is_partial(self, reduce_op: Optional[str] = None) -> bool:

        if reduce_op is None:

            return isinstance(self, Partial)

        return isinstance(self, Partial) and self.reduce_op == reduce_op





@dataclass(frozen=True)

class Shard(Placement):

    



    dim: int



    def _split_tensor(

        self,

        tensor: torch.Tensor,

        num_chunks: int,

        *,

        with_padding: bool = True,

        contiguous: bool = True,

    ) -> tuple[list[torch.Tensor], list[int]]:

        

        assert self.dim <= tensor.ndim, (

            f"Sharding dim {self.dim} greater than tensor ndim {tensor.ndim}"

        )



                                                         

        tensor_list = list(torch.chunk(tensor, num_chunks, dim=self.dim))

        tensor_list = fill_empty_tensor_to_shards(

            tensor_list, self.dim, num_chunks - len(tensor_list)

        )



                                                                                 

        full_chunk_size = (tensor.size(self.dim) + num_chunks - 1) // num_chunks



        shard_list: list[torch.Tensor] = []

        pad_sizes: list[int] = []

        for shard in tensor_list:

            if with_padding:

                pad_size = full_chunk_size - shard.size(self.dim)

                shard = pad_tensor(shard, self.dim, pad_size)

                pad_sizes.append(pad_size)

            if contiguous:

                shard = shard.contiguous()

            shard_list.append(shard)

        return shard_list, pad_sizes



    @staticmethod

    def _local_shard_size_and_offset(

        curr_local_size: int,

        num_chunks: int,

        rank: int,

    ) -> tuple[int, int]:

        

                                                            

        if curr_local_size % num_chunks == 0:

            full_chunk_size = curr_local_size // num_chunks

            return full_chunk_size, full_chunk_size * rank



                              

        full_chunk_size = (curr_local_size + num_chunks - 1) // num_chunks

        shard_starting_idx = full_chunk_size * rank



        if curr_local_size < shard_starting_idx:

            return 0, curr_local_size

        else:

            local_shard_size = (

                min(curr_local_size, shard_starting_idx + full_chunk_size)

                - shard_starting_idx

            )

            return local_shard_size, shard_starting_idx



    def _shard_tensor(

        self,

        tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        src_data_rank: Optional[int] = 0,

    ) -> torch.Tensor:

        

        my_coordinate = mesh.get_coordinate()

        num_chunks = mesh.size(mesh_dim=mesh_dim)



        if my_coordinate is None:

                                                                           

            return tensor.new_empty(0, requires_grad=tensor.requires_grad)



        mesh_dim_local_rank = my_coordinate[mesh_dim]



        if src_data_rank is None:

                                                                          

                                          

            scatter_list, _ = self._split_tensor(

                tensor, num_chunks, with_padding=False, contiguous=True

            )



            return scatter_list[mesh_dim_local_rank]



        scatter_list, pad_sizes = self._split_tensor(

            tensor, num_chunks, with_padding=True, contiguous=True

        )

        output = torch.empty_like(scatter_list[mesh_dim_local_rank])



                                                                                   

        mesh_scatter(

            output, scatter_list, mesh, mesh_dim=mesh_dim, group_src=src_data_rank

        )



                                                                     

        if pad_sizes[mesh_dim_local_rank] > 0:

            output = unpad_tensor(output, self.dim, pad_sizes[mesh_dim_local_rank])

                                                                              

            output = output.contiguous()

        return output



    def _reduce_shard_tensor(

        self,

        tensor: torch.Tensor,

        mesh: DeviceMesh,

        reduce_op: str,

        mesh_dim: int,

    ) -> torch.Tensor:

        

        my_coordinate = mesh.get_coordinate()

        num_chunks = mesh.size(mesh_dim=mesh_dim)



        if my_coordinate is None:

                                                                         

                                             

            return tensor



        is_padded = tensor.size(self.dim) % num_chunks != 0

        if is_padded:

            scattered_list, pad_sizes = self._split_tensor(

                tensor, num_chunks, with_padding=True, contiguous=True

            )

            tensor = torch.cat(scattered_list, dim=self.dim)

        elif not tensor.is_contiguous():

            tensor = tensor.contiguous()



        output = funcol.reduce_scatter_tensor(

            tensor, reduce_op, scatter_dim=self.dim, group=(mesh, mesh_dim)

        )



        if is_padded:

            output = unpad_tensor(output, self.dim, pad_sizes[my_coordinate[mesh_dim]])                                    

        return output



    def _to_replicate_tensor(

        self,

        local_tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        current_logical_shape: list[int],

    ) -> torch.Tensor:

        

        num_chunks = mesh.size(mesh_dim=mesh_dim)



        logical_dim_size = current_logical_shape[self.dim]

        is_padded = logical_dim_size % num_chunks != 0



        if is_padded:

            full_chunk_size = (logical_dim_size + num_chunks - 1) // num_chunks

            pad_size = full_chunk_size - local_tensor.size(self.dim)

            local_tensor = pad_tensor(local_tensor, self.dim, pad_size)



        if not local_tensor.is_contiguous():

            local_tensor = local_tensor.contiguous()



        result = funcol.all_gather_tensor(

            local_tensor,

            gather_dim=self.dim,

            group=(mesh, mesh_dim),

        )

        if is_padded:

            unpad_size = full_chunk_size * num_chunks - logical_dim_size                                    

            result = unpad_tensor(result, self.dim, unpad_size)

        return result



    def _replicate_to_shard(

        self,

        local_tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        shard_index: int,

    ) -> torch.Tensor:

        

        num_chunks = mesh.size(mesh_dim=mesh_dim)

        shards, _ = self._split_tensor(

            local_tensor,

            num_chunks,

            with_padding=False,

            contiguous=False,

        )

        return shards[shard_index].clone()



    def _to_new_shard_dim(

        self,

        local_tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        current_logical_shape: list[int],

        new_shard_dim: int,

    ) -> torch.Tensor:

        

        my_coordinate = mesh.get_coordinate()

        if my_coordinate is None:

                                                                         

                                             

            return local_tensor



        num_chunks = mesh.size(mesh_dim=mesh_dim)



        old_dim_logical_size = current_logical_shape[self.dim]

        new_dim_logical_size = current_logical_shape[new_shard_dim]

        old_dim_padding = old_dim_logical_size % num_chunks != 0

        new_dim_padding = new_dim_logical_size % num_chunks != 0

        if old_dim_padding:

            old_dim_full_chunk_size = (

                old_dim_logical_size + num_chunks - 1

            ) // num_chunks

            old_dim_pad_size = old_dim_full_chunk_size - local_tensor.size(self.dim)

            local_tensor = pad_tensor(local_tensor, self.dim, old_dim_pad_size)

        if new_dim_padding:

            new_dim_full_chunk_size = (

                new_dim_logical_size + num_chunks - 1

            ) // num_chunks

            new_dim_pad_size = new_dim_full_chunk_size * num_chunks - local_tensor.size(

                new_shard_dim

            )

            local_tensor = pad_tensor(local_tensor, new_shard_dim, new_dim_pad_size)



        if not local_tensor.is_contiguous():

            local_tensor = local_tensor.contiguous()



        new_tensor = shard_dim_alltoall(

            local_tensor, self.dim, new_shard_dim, mesh, mesh_dim

        )



        if old_dim_padding:

            old_dim_unpad_size = (

                old_dim_full_chunk_size * num_chunks - current_logical_shape[self.dim]                                    

            )

            new_tensor = unpad_tensor(new_tensor, self.dim, old_dim_unpad_size)                                    



        if new_dim_padding:

            local_shard_size_on_new_dim = self._local_shard_size_and_offset(

                new_dim_logical_size, num_chunks, my_coordinate[mesh_dim]

            )[0]

            new_dim_unpad_size = new_dim_full_chunk_size - local_shard_size_on_new_dim                                    

            new_tensor = unpad_tensor(new_tensor, new_shard_dim, new_dim_unpad_size)                                    



        return new_tensor



    def __eq__(self, other: object) -> bool:

        if not isinstance(other, Shard):

            return False

        return self.dim == other.dim



    def __hash__(self) -> int:

        return hash(self.dim)



    def __repr__(self) -> str:

        

        return f"Shard(dim={self.dim})"



    def __str__(self) -> str:

        

        return f"S({self.dim})"





                                             

kw_only_dataclass = dict(kw_only=True) if "kw_only" in dataclass.__kwdefaults__ else {}





@dataclass(frozen=True, **kw_only_dataclass)

class _StridedShard(Shard):

    



    split_factor: int



    def __eq__(self, other: object) -> bool:

        if isinstance(other, _StridedShard):

            return self.dim == other.dim and self.split_factor == other.split_factor

        elif isinstance(other, Shard):

                                                                            

                                                                            

                                                                               

            return self.dim == other.dim

        return False



    def __hash__(self) -> int:

        return hash((self.dim, self.split_factor))



    def __repr__(self) -> str:

        

        return f"_StridedShard(dim={self.dim}, sf={self.split_factor})"



    def __str__(self) -> str:

        

        return f"_S({self.dim}, {self.split_factor})"



    def _split_tensor(

        self,

        tensor: torch.Tensor,

        num_chunks: int,

        *,

        with_padding: bool = True,

        contiguous: bool = True,

    ) -> tuple[list[torch.Tensor], list[int]]:

        assert self.dim <= tensor.ndim, (

            f"Sharding dim {self.dim} greater than tensor ndim {tensor.ndim}"

        )



                                                                                               

                                                                                                                    

                                                                                          

        total_split = num_chunks * self.split_factor



        tensor_list = list(torch.chunk(tensor, total_split, dim=self.dim))

        tensor_list = fill_empty_tensor_to_shards(

            tensor_list, self.dim, total_split - len(tensor_list)

        )



                                                                                 

        full_chunk_size = (tensor.size(self.dim) + total_split - 1) // total_split



        shard_list: list[torch.Tensor] = []

        pad_sizes: list[int] = []

        for i in range(num_chunks):

            shard = torch.cat(

                [tensor_list[i + j * num_chunks] for j in range(self.split_factor)],

                dim=self.dim,

            )

            if with_padding:

                pad_size = full_chunk_size * self.split_factor - shard.size(self.dim)

                shard = pad_tensor(shard, self.dim, pad_size)

                pad_sizes.append(pad_size)

            if contiguous:

                shard = shard.contiguous()

            shard_list.append(shard)

        return shard_list, pad_sizes



    def _to_replicate_tensor(

        self,

        local_tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        current_logical_shape: list[int],

    ) -> torch.Tensor:

        

        num_chunks = mesh.size(mesh_dim=mesh_dim)

        logical_dim_size = current_logical_shape[self.dim]

        full_chunk_size = (logical_dim_size + num_chunks - 1) // num_chunks

        local_pad_size = full_chunk_size - local_tensor.size(self.dim)



        local_tensor = pad_tensor(local_tensor, self.dim, local_pad_size)



        if not local_tensor.is_contiguous():

            local_tensor = local_tensor.contiguous()



        result = funcol.all_gather_tensor(

            local_tensor,

            gather_dim=self.dim,

            group=(mesh, mesh_dim),

        )

        if isinstance(result, funcol.AsyncCollectiveTensor):

            result = result.wait()



        if result.shape[self.dim] > logical_dim_size:

            result = unpad_tensor(

                result, self.dim, result.shape[self.dim] - logical_dim_size

            )



                                                                    

        outer_shards = torch.chunk(result, num_chunks, dim=self.dim)

                                                                                                            

        inner_shards: list[torch.Tensor] = []

        for p in outer_shards:

            inner_shards.extend(torch.chunk(p, self.split_factor, dim=self.dim))

                                                         

        reordered_shards = []

        for i in range(self.split_factor):

            reordered_shards.extend(inner_shards[i :: self.split_factor])

        return torch.cat(reordered_shards, dim=self.dim).contiguous()





@dataclass(frozen=True)

class Replicate(Placement):

    



    def __eq__(self, other: object) -> bool:

        return isinstance(other, Replicate)



    def __hash__(self) -> int:

                                               

        return -1



    def __repr__(self) -> str:

        

        return "Replicate()"



    def __str__(self) -> str:

        

        return "R"



    def _replicate_tensor(

        self,

        tensor: torch.Tensor,

        mesh: DeviceMesh,

        mesh_dim: int,

        src_data_rank: Optional[int] = 0,

    ) -> torch.Tensor:

        

        my_coordinate = mesh.get_coordinate()

        if my_coordinate is None:

                                                                           

            return tensor.new_empty(0, requires_grad=tensor.requires_grad)



        tensor = tensor.contiguous()



        if src_data_rank is not None:

                                                                                         

            mesh_broadcast(tensor, mesh, mesh_dim=mesh_dim, group_src=src_data_rank)

        return tensor





@dataclass(frozen=True)

class Partial(Placement):

    



    reduce_op: str = "sum"



    def _reduce_value(

        self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int

    ) -> torch.Tensor:

                                        

                                                                             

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

                                        

                                                                                             

        shard_spec = cast(Shard, shard_spec)

        return shard_spec._reduce_shard_tensor(tensor, mesh, self.reduce_op, mesh_dim)



    def _partition_value(

        self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int

    ) -> torch.Tensor:

                                        

                                                                                            



                                                                      

                                                                                 

                                                                                         

                                                                                  

                             

        assert self.reduce_op == "sum", "only support replicate to PartialSUM for now!"

        num_chunks = mesh.size(mesh_dim=mesh_dim)

        return tensor / num_chunks



    def __eq__(self, other: object) -> bool:

        if not isinstance(other, Partial):

            return False

        return self.reduce_op == other.reduce_op



    def __hash__(self) -> int:

        return 1 + hash(self.reduce_op)



    def __repr__(self) -> str:

        

        return f"Partial({self.reduce_op})"



    def __str__(self) -> str:

        

        return "P"





                                                         

_Partial = Partial

