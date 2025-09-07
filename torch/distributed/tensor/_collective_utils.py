                          

import logging

import math

from dataclasses import dataclass

from functools import lru_cache

from typing import Optional



import torch

import torch.distributed._functional_collectives as funcol

import torch.distributed.tensor._dtensor_spec as dtensor_spec

from torch._C._distributed_c10d import _resolve_process_group

from torch._logging import warning_once

from torch.distributed.device_mesh import _mesh_resources, DeviceMesh

from torch.distributed.distributed_c10d import (

    _get_group_size_by_name,

    broadcast,

    get_group_rank,

    get_rank,

    ProcessGroup,

    scatter,

    Work,

)





logger = logging.getLogger(__name__)





@torch.library.register_fake("_dtensor::shard_dim_alltoall")

def _shard_dim_alltoall_meta(input, gather_dim, shard_dim, group_name):

    group_size = _get_group_size_by_name(group_name)

    stacked_list = [torch.empty_like(input) for _ in range(group_size)]

    group = _resolve_process_group(group_name)

    group_rank = get_group_rank(group, get_rank())



    return (

        torch.cat(stacked_list, dim=gather_dim)

        .chunk(group_size, dim=shard_dim)[group_rank]

        .contiguous()

    )





def shard_dim_alltoall(input, gather_dim, shard_dim, mesh, mesh_dim):

    if mesh.device_type == "cpu":

                                                                              

        warning_once(

            logger,

            "CPU process group does not support alltoall yet, falling back with allgather + chunk!",

        )

        out = funcol.all_gather_tensor(input, gather_dim, (mesh, mesh_dim))

        if isinstance(out, funcol.AsyncCollectiveTensor):

                                                                                                         

            out = out.wait()

        out = torch.chunk(out, mesh.size(mesh_dim), dim=shard_dim)[

            mesh.get_local_rank(mesh_dim)

        ]

        return out.contiguous()



    group_name = funcol._resolve_group_name((mesh, mesh_dim))

                                                  

    return torch.ops._dtensor.shard_dim_alltoall(

        input, gather_dim, shard_dim, group_name

    )





def mesh_scatter(

    output: torch.Tensor,

    scatter_list: list[torch.Tensor],

    mesh: DeviceMesh,

    mesh_dim: int = 0,

    async_op: bool = False,

    *,

    group_src: int = 0,

) -> Optional[Work]:

    

                                                     

                                                       

                                                       

                                               

    if output.is_meta:

        return None

    dim_group = mesh.get_group(mesh_dim)

    assert isinstance(dim_group, ProcessGroup)



    if group_src == get_rank(dim_group):

        fut = scatter(

            output,

            scatter_list=scatter_list,

            group=dim_group,

            async_op=async_op,

            group_src=group_src,

        )

    else:

        fut = scatter(

            output,

            scatter_list=None,

            group=dim_group,

            async_op=async_op,

            group_src=group_src,

        )



    return fut





def mesh_broadcast(

    tensor: torch.Tensor,

    mesh: DeviceMesh,

    mesh_dim: int = 0,

    async_op: bool = False,

    *,

    group_src: int = 0,

) -> Optional[Work]:

    

                                                     

                                                       

                                                       

                                               

    if tensor.is_meta:

        return None

    dim_group = mesh.get_group(mesh_dim)

    assert isinstance(dim_group, ProcessGroup)



    return broadcast(tensor, group=dim_group, async_op=async_op, group_src=group_src)





def pad_tensor(tensor: torch.Tensor, pad_dim: int, pad_size: int) -> torch.Tensor:

    if pad_size == 0:

        return tensor

    pad = [0, 0] * (tensor.ndim - pad_dim)

    pad[-1] = pad_size

    return torch.nn.functional.pad(tensor, pad)





def unpad_tensor(tensor: torch.Tensor, pad_dim: int, pad_size: int) -> torch.Tensor:

    if pad_size == 0:

        return tensor

    return tensor.narrow(

        pad_dim,

        start=0,

        length=tensor.size(pad_dim) - pad_size,

    )





def fill_empty_tensor_to_shards(

    shards: list[torch.Tensor], shard_dim: int, num_empty_tensors: int

) -> list[torch.Tensor]:

    if num_empty_tensors == 0:

        return shards

    tensor_size = list(shards[0].size())

    tensor_size[shard_dim] = 0

    tensor = shards[0].new_zeros(tensor_size)

    shards.extend(tensor for _ in range(num_empty_tensors))

    return shards





def check_tensor_meta(

    local_tensor, check_shape_stride=False

) -> Optional["dtensor_spec.TensorMeta"]:

    local_metadata = {

        "dtype": local_tensor.dtype,

        "requires_grad": local_tensor.requires_grad,

    }



    if check_shape_stride:

        local_metadata.update(

            {"shape": local_tensor.shape, "stride": local_tensor.stride()}

        )



    gathered_metadata = [None for _ in range(torch.distributed.get_world_size())]

    torch.distributed.all_gather_object(gathered_metadata, local_metadata)



                                                  

    if not all(meta == local_metadata for meta in gathered_metadata):

        raise ValueError(

            "Inconsistent tensor metadata (including shape and stride) across ranks."

        )

    return None





def spec_to_bytes(spec: "dtensor_spec.DTensorSpec") -> int:

    assert spec.tensor_meta is not None, "spec should have tensor meta defined!"

    return spec.tensor_meta.dtype.itemsize * math.prod(spec.shape)





@dataclass

class MeshTopoInfo:

    



    mesh: DeviceMesh

    mesh_dim_devices: list[int]

    mesh_dim_bandwidth: list[float]

    mesh_dim_latency: list[float]



    @staticmethod

    @lru_cache(None)

    def build_from_mesh(mesh: DeviceMesh) -> "MeshTopoInfo":

                                                                                     

                                                                

                                                                       

                                                   

                                                                 

        num_devices_per_host = _mesh_resources.num_devices_per_host(mesh.device_type)

                                               

        base_bw = 87.7

        mesh_dim_bandwidth = [base_bw] * mesh.ndim

                                                          

        mesh_dim_latency = [0.6] * mesh.ndim

        mesh_dim_devices = [1] * mesh.ndim



        total_num_devices = 1

        for mesh_dim in reversed(range(mesh.ndim)):

            num_devices = mesh.size(mesh_dim)

            mesh_dim_devices[mesh_dim] = num_devices

            total_num_devices *= num_devices

            if total_num_devices > num_devices_per_host:

                                                                                    

                                                                            

                                                                            

                                                   

                mesh_dim_bandwidth[mesh_dim] *= 0.22

                                                        

                mesh_dim_latency[mesh_dim] = 2.7



        return MeshTopoInfo(

            mesh, mesh_dim_devices, mesh_dim_bandwidth, mesh_dim_latency

        )





def allgather_cost(bytes_gb: float, mesh_topo: MeshTopoInfo, mesh_dim: int) -> float:

    num_devices_on_mesh_dim = mesh_topo.mesh_dim_devices[mesh_dim]

    mesh_dim_bandwidth = mesh_topo.mesh_dim_bandwidth[mesh_dim]

    num_hops = num_devices_on_mesh_dim - 1

                                 

    latency = 6.6 + num_hops * mesh_topo.mesh_dim_latency[mesh_dim]      

    bw = (bytes_gb * num_hops / num_devices_on_mesh_dim) / mesh_dim_bandwidth     

    return latency + bw * 1e6                 





def allreduce_cost(bytes_gb: float, mesh_topo: MeshTopoInfo, mesh_dim: int) -> float:

    num_devices_on_mesh_dim = mesh_topo.mesh_dim_devices[mesh_dim]

    mesh_dim_bandwidth = mesh_topo.mesh_dim_bandwidth[mesh_dim]

                                                                             

    num_hops = 2 * (num_devices_on_mesh_dim - 1)



    latency = 6.6 + num_hops * mesh_topo.mesh_dim_latency[mesh_dim]

    bw = (bytes_gb * num_hops / num_devices_on_mesh_dim) / mesh_dim_bandwidth

    return latency + bw * 1e6





def reduce_scatter_cost(

    bytes_gb: float,

    mesh_topo: MeshTopoInfo,

    mesh_dim: int,

) -> float:

    num_devices_on_mesh_dim = mesh_topo.mesh_dim_devices[mesh_dim]

    mesh_dim_bandwidth = mesh_topo.mesh_dim_bandwidth[mesh_dim]

    num_hops = num_devices_on_mesh_dim - 1

                                 

    latency = 6.6 + num_hops * mesh_topo.mesh_dim_latency[mesh_dim]

    bw = (bytes_gb * num_hops / num_devices_on_mesh_dim) / mesh_dim_bandwidth

    return latency + bw * 1e6





def redistribute_cost(

    current_spec: "dtensor_spec.DTensorSpec",

    target_spec: "dtensor_spec.DTensorSpec",

) -> float:

    

    if current_spec.mesh != target_spec.mesh:

                                                   

                                                                                    

        return float("inf")



    if current_spec.is_replicated():

                    

                                                                    

        return 0.0



    mesh_topo = MeshTopoInfo.build_from_mesh(current_spec.mesh)

    cost = 0.0

    comm_bytes_gb = (

        spec_to_bytes(current_spec) / current_spec.num_shards / 1024 / 1024 / 1024

    )

                                                           

                              

                                    

    for i, (current, target) in enumerate(

        zip(current_spec.placements, target_spec.placements)

    ):

        if current == target:

            continue



        num_devices_on_mesh_dim = mesh_topo.mesh_dim_devices[i]

        if current.is_shard() and target.is_replicate():

                                               

            comm_bytes_gb *= num_devices_on_mesh_dim

                                        

            cost += allgather_cost(comm_bytes_gb, mesh_topo, i)

        elif current.is_shard() and target.is_shard():

                                                                                     

                                        

            cost += allgather_cost(comm_bytes_gb, mesh_topo, i) + 1.0

        elif current.is_partial() and target.is_replicate():

                                        

            cost += allreduce_cost(comm_bytes_gb, mesh_topo, i)

        elif current.is_partial() and target.is_shard():

                                             

            cost += reduce_scatter_cost(comm_bytes_gb, mesh_topo, i)

                                                                                 

            comm_bytes_gb /= num_devices_on_mesh_dim

        elif current.is_shard() and target.is_partial():

                                                                       

                               

            return float("inf")



    return cost

