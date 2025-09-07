                          

"""
The following example demonstrates how to represent torchrec's embedding
sharding with the DTensor API.
"""



import argparse

import os

from functools import cached_property

from typing import TYPE_CHECKING



import torch

from torch.distributed.checkpoint.metadata import (

    ChunkStorageMetadata,

    TensorProperties,

    TensorStorageMetadata,

)

from torch.distributed.tensor import (

    DeviceMesh,

    DTensor,

    init_device_mesh,

    Replicate,

    Shard,

)

from torch.distributed.tensor.debug import visualize_sharding





if TYPE_CHECKING:

    from torch.distributed.tensor.placement_types import Placement





def get_device_type():

    return (

        "cuda"

        if torch.cuda.is_available() and torch.cuda.device_count() >= 4

        else "cpu"

    )





aten = torch.ops.aten

supported_ops = [aten.view.default, aten._to_copy.default]





                                                                            

                                        

class LocalShardsWrapper(torch.Tensor):

    local_shards: list[torch.Tensor]

    storage_meta: TensorStorageMetadata



    @staticmethod

    def __new__(

        cls, local_shards: list[torch.Tensor], offsets: list[torch.Size]

    ) -> "LocalShardsWrapper":

        assert len(local_shards) > 0

        assert len(local_shards) == len(offsets)

        assert local_shards[0].ndim == 2

                                                                                   

        cat_tensor_shape = list(local_shards[0].shape)

        if len(local_shards) > 1:                        

            for shard_size in [s.shape for s in local_shards[1:]]:

                cat_tensor_shape[1] += shard_size[1]



                                                                                     

                                                                                      

                                                               

        wrapper_properties = TensorProperties.create_from_tensor(local_shards[0])

        wrapper_shape = torch.Size(cat_tensor_shape)

        chunks_meta = [

            ChunkStorageMetadata(o, s.shape) for s, o in zip(local_shards, offsets)

        ]



        r = torch.Tensor._make_wrapper_subclass(

            cls,

            wrapper_shape,

        )

        r.shards = local_shards

        r.storage_meta = TensorStorageMetadata(

            properties=wrapper_properties,

            size=wrapper_shape,

            chunks=chunks_meta,

        )



        return r



                                                                          

    @classmethod

    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):                          

        kwargs = kwargs or {}



                                                                                       

        if func in supported_ops:

            res_shards_list = [

                func(shard, *args[1:], **kwargs) for shard in args[0].shards

            ]

            return LocalShardsWrapper(res_shards_list, args[0].shard_offsets)

        else:

            raise NotImplementedError(

                f"{func} is not supported for LocalShardsWrapper!"

            )



    @property

    def shards(self) -> list[torch.Tensor]:

        return self.local_shards



    @shards.setter

    def shards(self, local_shards: list[torch.Tensor]):

        self.local_shards = local_shards



    @cached_property

    def shard_sizes(self) -> list[torch.Size]:

        return [chunk.sizes for chunk in self.storage_meta.chunks]



    @cached_property

    def shard_offsets(self) -> list[torch.Size]:

        return [chunk.offsets for chunk in self.storage_meta.chunks]





def run_torchrec_row_wise_even_sharding_example(rank, world_size):

                                     

                                                                           

                                                                                   

                                                                                     

              



                                                         

                                                       

    device_type = get_device_type()

    device = torch.device(device_type)

    device_mesh = init_device_mesh(device_type=device_type, mesh_shape=(world_size,))



                                                        

    num_embeddings = 8

    embedding_dim = 16

                  

    local_shard_shape = torch.Size(

        [num_embeddings // world_size, embedding_dim]                            

    )

                   

    local_shard_offset = torch.Size((rank * 2, embedding_dim))

            

    local_tensor = torch.randn(local_shard_shape, device=device)

                                           

                                     

    local_shards_wrapper = LocalShardsWrapper(

        local_shards=[local_tensor],

        offsets=[local_shard_offset],

    )



                                                                               

                                                    

                        

                                                                  

                                                                      

                                                                         

                                                                      

     

                                                                        



                                                                                     

                                                                                       

                        

    row_wise_sharding_placements: list[Placement] = [Shard(0)]



                                           

    dtensor = DTensor.from_local(

        local_shards_wrapper, device_mesh, row_wise_sharding_placements, run_check=False

    )



                                    

    visualize_sharding(dtensor, header="Row-wise even sharding example in DTensor")



                                                                               

                                                    

                        

                                                                

                                                                         

                                                           



                                               

    dtensor_local_shards = dtensor.to_local()

    assert isinstance(dtensor_local_shards, LocalShardsWrapper)

    shard_tensor = dtensor_local_shards.shards[0]

    assert torch.equal(shard_tensor, local_tensor)

    assert dtensor_local_shards.shard_sizes[0] == local_shard_shape                

    assert dtensor_local_shards.shard_offsets[0] == local_shard_offset                 





def run_torchrec_row_wise_uneven_sharding_example(rank, world_size):

                                       

                                                                             

                                                                                   

                                                                                    

                 

                           

                           

                           

                           



                                                         

                                                       

    device_type = get_device_type()

    device = torch.device(device_type)

    device_mesh = init_device_mesh(device_type=device_type, mesh_shape=(world_size,))



                                                        

    num_embeddings = 8

    embedding_dim = 16

    emb_table_shape = torch.Size([num_embeddings, embedding_dim])

                  

    local_shard_shape = (

        torch.Size([1, embedding_dim])

        if rank % 2 == 0

        else torch.Size([3, embedding_dim])

    )

                   

    local_shard_offset = torch.Size((rank // 2 * 4 + rank % 2 * 1, embedding_dim))

            

    local_tensor = torch.randn(local_shard_shape, device=device)

                  

                                           

                                     

    local_shards_wrapper = LocalShardsWrapper(

        local_shards=[local_tensor],

        offsets=[local_shard_offset],

    )



                                                                               

                                                    

                                                              

    row_wise_sharding_placements: list[Placement] = [Shard(0)]



                                                                                

                                                                              

                                                                        

                                                       

    dtensor = DTensor.from_local(

        local_shards_wrapper,                           

        device_mesh,              

        row_wise_sharding_placements,                   

        run_check=False,

        shape=emb_table_shape,                                        

        stride=(embedding_dim, 1),

    )

                                                                                     

                                                                          

    visualize_sharding(dtensor, header="Row-wise uneven sharding example in DTensor")

                                                                     

    assert dtensor.shape == emb_table_shape

    assert dtensor.stride() == (embedding_dim, 1)



                                                                               

                                                    

                                                                  

    dtensor_local_shards = dtensor.to_local()

    assert isinstance(dtensor_local_shards, LocalShardsWrapper)

    shard_tensor = dtensor_local_shards.shards[0]

    assert torch.equal(shard_tensor, local_tensor)

    assert dtensor_local_shards.shard_sizes[0] == local_shard_shape                

    assert dtensor_local_shards.shard_offsets[0] == local_shard_offset                 





def run_torchrec_table_wise_sharding_example(rank, world_size):

                         

                                                                       

                                                                                   

                                                                                        

                                 



    device_type = get_device_type()

    device = torch.device(device_type)

                                                                                     

                    

    init_device_mesh(device_type=device_type, mesh_shape=(world_size,))



                                                        

    num_embeddings = 8

    embedding_dim = 16

    emb_table_shape = torch.Size([num_embeddings, embedding_dim])



                                                                               

                                                                              

                           

    table_to_shards = {}                                           

    table_to_local_tensor = {}                                            

                                                                 

                                                                     

                                    

    for i in range(world_size):

                

        local_tensor = (

            torch.randn(*emb_table_shape, device=device)

            if rank == i

            else torch.empty(0, device=device)

        )

        table_to_local_tensor[i] = local_tensor

                       

        local_shard_offset = torch.Size((0, 0))

                                          

        local_shards_wrapper = (

            LocalShardsWrapper(

                local_shards=[local_tensor],

                offsets=[local_shard_offset],

            )

            if rank == i

            else local_tensor

        )

        table_to_shards[i] = local_shards_wrapper



                                                                               

                                                    

    table_to_dtensor = {}                                                          

    table_wise_sharding_placements = [Replicate()]                       



    for table_id, local_shards in table_to_shards.items():

                                                                         

                                                                          

                                                                                  

        device_submesh = DeviceMesh(

            device_type=device_type,

            mesh=torch.tensor(

                [table_id], dtype=torch.int64

            ),                                                     

        )

                                                                     

                                                                                    

                                                                                  

                                                                            

        dtensor = DTensor.from_local(

            local_shards,

            device_submesh,

            table_wise_sharding_placements,

            run_check=False,

            shape=emb_table_shape,                                        

            stride=(embedding_dim, 1),

        )

        table_to_dtensor[table_id] = dtensor



                                 

    for table_id, dtensor in table_to_dtensor.items():

        visualize_sharding(

            dtensor,

            header=f"Table-wise sharding example in DTensor for Table {table_id}",

        )

                                                                         

        assert dtensor.shape == emb_table_shape

        assert dtensor.stride() == (embedding_dim, 1)



                                                                               

                                                    

    for table_id, local_tensor in table_to_local_tensor.items():

                                                                                      

                                                             

        dtensor_local_shards = table_to_dtensor[table_id].to_local()

        if rank == table_id:

            assert isinstance(dtensor_local_shards, LocalShardsWrapper)

            shard_tensor = dtensor_local_shards.shards[0]

            assert torch.equal(shard_tensor, local_tensor)                 

            assert (

                dtensor_local_shards.shard_sizes[0] == emb_table_shape

            )                

            assert dtensor_local_shards.shard_offsets[0] == torch.Size(

                (0, 0)

            )                 

        else:

            assert dtensor_local_shards.numel() == 0





def run_example(rank, world_size, example_name):

                                       

    name_to_example_code = {

        "row-wise-even": run_torchrec_row_wise_even_sharding_example,

        "row-wise-uneven": run_torchrec_row_wise_uneven_sharding_example,

        "table-wise": run_torchrec_table_wise_sharding_example,

    }

    if example_name not in name_to_example_code:

        print(f"example for {example_name} does not exist!")

        return



                        

    example_func = name_to_example_code[example_name]



                     

    torch.manual_seed(0)



                     

    example_func(rank, world_size)





if __name__ == "__main__":

                                                                                   

    rank = int(os.environ["RANK"])

    world_size = int(os.environ["WORLD_SIZE"])

    assert world_size == 4                                   

                         

    parser = argparse.ArgumentParser(

        description="torchrec sharding examples",

        formatter_class=argparse.RawTextHelpFormatter,

    )

    example_prompt = (

        "choose one sharding example from below:\n"

        "\t1. row-wise-even;\n"

        "\t2. row-wise-uneven\n"

        "\t3. table-wise\n"

        "e.g. you want to try the row-wise even sharding example, please input 'row-wise-even'\n"

    )

    parser.add_argument("-e", "--example", help=example_prompt, required=True)

    args = parser.parse_args()

    run_example(rank, world_size, args.example)

