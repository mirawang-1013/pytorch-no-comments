from collections import defaultdict

from collections.abc import Sequence

from typing import cast, Optional



import torch

import torch.distributed._functional_collectives as funcol

import torch.distributed.tensor._api as dtensor

from torch._prims_common import ShapeType

from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor._dtensor_spec import DTensorSpec

from torch.distributed.tensor.placement_types import (

    _StridedShard,

    Partial,

    Placement,

    Replicate,

    Shard,

)





def _explicit_order_placements(

    mesh_shape: ShapeType, placements: Sequence[Placement]

) -> Sequence[tuple[int, Placement]]:

    

    if not len(placements) == len(mesh_shape):

        raise RuntimeError(

            "Expected one placement per mesh dim, "

            f"but found {len(placements)} placements and {len(mesh_shape)} mesh dims."

        )

    ordered = []

    deferred_strided_placements = defaultdict(list)

    strided_part_ended_for_dim = set()

    for mesh_dim, p in enumerate(placements):

        if isinstance(p, _StridedShard):

                                                                                              

            deferred_strided_placements[p.dim].append((mesh_dim, p))



        else:

            ordered.append((mesh_dim, p))

            if isinstance(p, Shard):

                if p.dim in strided_part_ended_for_dim:

                    raise NotImplementedError(

                        f"Strided sharding does not allow Shard() to appear after "

                        f"the strided part has ended. {p} at mesh dim {mesh_dim} in "

                        f"{placements} violates this assumption."

                    )



                if p.dim in deferred_strided_placements:

                    strided_part_ended_for_dim.add(p.dim)

                    strided_placements = deferred_strided_placements.pop(p.dim)

                    aggregate_size = mesh_shape[mesh_dim]

                    while len(strided_placements) > 0:

                        strided_mesh_dim, strided = strided_placements.pop()

                        if not strided.split_factor == aggregate_size:

                            raise RuntimeError(

                                f"Can only convert _StridedShard to ordered Shard if split_factor({strided.split_factor})"

                                f" == aggregate mesh size ({aggregate_size})"

                            )

                        aggregate_size *= mesh_shape[strided_mesh_dim]

                        ordered.append((strided_mesh_dim, Shard(p.dim)))



    return ordered





def compute_local_shape_and_global_offset(

    global_shape: ShapeType, mesh: DeviceMesh, placements: Sequence[Placement]

) -> tuple[tuple[int, ...], tuple[int, ...]]:

    

    return _compute_local_shape_and_global_offset(

        global_shape, mesh.shape, mesh.get_coordinate(), placements

    )





                                                                                       

def _compute_local_shape_and_global_offset(

    global_shape: ShapeType,

    mesh_shape: ShapeType,

    my_coordinate: Optional[list[int]],

    placements: Sequence[Placement],

) -> tuple[tuple[int, ...], tuple[int, ...]]:

    ordered_placements = _explicit_order_placements(mesh_shape, placements)



    if my_coordinate is None:

                                                      

        return ((0,), ())

    else:

        local_shape = list(global_shape)

        global_offset = [0] * len(global_shape)

        for mesh_dim, placement in ordered_placements:

            mesh_dim_size = mesh_shape[mesh_dim]

            if isinstance(placement, Shard):

                shard_dim = placement.dim

                local_offset = [0] * len(global_shape)

                assert shard_dim < len(local_shape), (

                    f"Sharding dim {shard_dim} greater than tensor ndim {len(local_shape)}"

                )

                shard_size, shard_offset = placement._local_shard_size_and_offset(

                    local_shape[shard_dim],

                    mesh_dim_size,

                    my_coordinate[mesh_dim],

                )



                local_shape[shard_dim] = shard_size

                local_offset[shard_dim] = shard_offset

                if shard_size == 0:

                                                                                                    

                                                                                                            

                                                                                                

                    global_offset[shard_dim] = global_shape[shard_dim]

                else:

                                                                                                                    

                                                                                                  

                                                                                                                    

                                                                                                                                    

                    if global_offset[shard_dim] <= local_offset[shard_dim]:

                        global_offset[shard_dim] = local_offset[shard_dim]

                    else:

                        global_offset[shard_dim] += local_offset[shard_dim]



                                                                                

                                                                                       

                                                                                   

                                                                                   

                                                                                

                                                                    

                                                                                  

                                                                                  

                                                                  

                                                                                   

                                                                                  

                                                                                  

                                                                                

                                                          

                                                                                    

                                                                                    

                                                                                  

                                                                              

                                                                                       

                                                                                       

                                                 

                                                               

                                                                        

        return tuple(local_shape), tuple(global_offset)





def compute_global_tensor_info(

    tensor: torch.Tensor, mesh: DeviceMesh, placements: Sequence[Placement]

) -> tuple[list[int], list[int]]:

    

    tensor_shape = list(tensor.size())

    tensor_stride = list(tensor.stride())

    for idx, placement in enumerate(placements):

        mesh_dim_size = mesh.size(idx)

        if placement.is_shard():

            shard_placement = cast(Shard, placement)

            if shard_placement.dim < 0:

                raise AssertionError(

                    "Shard placements should have negative dims normalized in "

                    f"the user-facing APIs: {shard_placement}"

                )

            shard_dim = shard_placement.dim



            assert shard_dim < tensor.ndim, (

                f"Sharding dim {shard_dim} greater than tensor ndim {tensor.ndim} for placement number {idx}."

            )



            local_dim_size = tensor_shape[shard_dim]

            tensor_shape[shard_dim] = local_dim_size * mesh_dim_size



                                                                            

                                                 

            for i in range(len(tensor_stride)):

                if i != shard_dim and tensor_stride[i] >= tensor_stride[shard_dim]:

                                                          

                    tensor_stride[i] = tensor_stride[i] * mesh_dim_size

        elif not isinstance(placement, (Replicate, Partial)):

            raise RuntimeError(f"placement type {type(placement)} not supported!")

    return tensor_shape, tensor_stride





def compute_global_tensor_shape(

    shape: torch.Size, mesh: DeviceMesh, placements: Sequence[Placement]

) -> torch.Size:

    

    if len(placements) != 1:

        raise NotImplementedError(

            "compute_global_tensor_shape only supports 1 placement for now."

        )



    if len(placements) != mesh.ndim:

        raise RuntimeError(

            "Expected one placement per mesh dim, "

            f"but found {len(placements)} placements and {mesh.ndim} mesh dims."

        )



    if isinstance(placements[0], Replicate):

        return shape

    elif isinstance(placements[0], Shard):

        local_shape = torch.tensor(list(shape), device=mesh.device_type)

        gathered_shaped_tensors = [

            torch.empty_like(local_shape, device=local_shape.device)

            for _ in range(mesh.size())

        ]

        funcol.all_gather_inplace(gathered_shaped_tensors, local_shape, mesh)

        sharded_dim_sum = 0

        shard_dim = placements[0].dim

        other_dims = [d for d in range(mesh.ndim) if d != shard_dim]

        for shape_tensor in gathered_shaped_tensors:

            if not torch.equal(local_shape[other_dims], shape_tensor[other_dims]):

                raise RuntimeError(

                    "Non-sharded dimensions should have identical size across ranks."

                )

            shape_tensor_list = shape_tensor.tolist()

            sharded_dim_sum += shape_tensor_list[shard_dim]

        global_shape = list(shape)

        global_shape[placements[0].dim] = sharded_dim_sum

        return torch.Size(global_shape)

    else:

        raise NotImplementedError(

            f"Placement type {type(placements[0])} not supported."

        )





def try_find_mesh_from_args(

    op_call: torch._ops.OpOverload, args: Sequence[object]

) -> DeviceMesh:

    

    for arg in args:

        if isinstance(arg, (dtensor.DTensor, DTensorSpec)):

            return arg.device_mesh

        elif (

            isinstance(arg, (list, tuple))

            and len(arg) > 0

            and isinstance(arg[0], (dtensor.DTensor, DTensorSpec))

        ):

            return arg[0].device_mesh



    raise ValueError(f"Cannot find device mesh from args for op : {op_call}.")





def compute_local_stride(

    global_stride: ShapeType, mesh: DeviceMesh, placements: Sequence[Placement]

) -> tuple[int, ...]:

    

    stride_divisors = [1] * len(global_stride)

    for mesh_idx, p in enumerate(placements):

        if p.is_shard():

            i = cast(Shard, p).dim

                                                                       

                                                                        

                                   

            for j in range(len(global_stride)):

                if global_stride[j] > global_stride[i]:

                    stride_divisors[j] *= mesh.size(mesh_idx)

    return tuple(

        global_stride[i] // stride_divisors[i] for i in range(len(global_stride))

    )





def normalize_to_torch_size(size) -> torch.Size:                                

    

    if isinstance(size, torch.Size):

        return size



    if isinstance(size, int):

        torch_size = [size]

    elif len(size) == 1 and isinstance(size[0], Sequence):

        torch_size = list(size[0])

    else:

        torch_size = list(size)

    return torch.Size(torch_size)

