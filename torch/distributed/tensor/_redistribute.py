                          

                                                   

import logging

from functools import cache

from typing import cast, NamedTuple, Optional



import torch

import torch.distributed._functional_collectives as funcol

import torch.distributed.tensor._api as dtensor

from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from torch.distributed.tensor.device_mesh import DeviceMesh

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





logger = logging.getLogger(__name__)





class _TransformInfo(NamedTuple):

    mesh_dim: int

    src_dst_placements: tuple[Placement, Placement]

                                          

    logical_shape: list[int]





def _gen_transform_infos_non_cached(

    src_spec: DTensorSpec,

    dst_spec: DTensorSpec,

) -> list[_TransformInfo]:

    

    transform_infos: list[_TransformInfo] = []



    device_mesh = src_spec.device_mesh

    my_coordinate = device_mesh.get_coordinate()

    assert my_coordinate is not None



                                                                        

                                                                        

    initial_logical_shape = list(src_spec.shape)

    mesh_dims_to_logical_shape = [initial_logical_shape]



    if device_mesh.ndim == 1:

                                                                              

        transform_infos.append(

            _TransformInfo(

                mesh_dim=0,

                src_dst_placements=(src_spec.placements[0], dst_spec.placements[0]),

                logical_shape=initial_logical_shape,

            )

        )

        return transform_infos



                                                           

                                                                 

                                                                                    

    for i, src in enumerate(src_spec.placements):

        current_logical_shape = mesh_dims_to_logical_shape[i]

        if isinstance(src, Shard):

            if i < device_mesh.ndim - 1:

                                                                        

                mesh_dim_size = device_mesh.size(mesh_dim=i)

                local_shard_size, _ = src._local_shard_size_and_offset(

                    current_logical_shape[src.dim],

                    mesh_dim_size,

                    my_coordinate[i],

                )

                new_logical_shape = list(current_logical_shape)

                new_logical_shape[src.dim] = local_shard_size

                mesh_dims_to_logical_shape.append(new_logical_shape)

        else:

            mesh_dims_to_logical_shape.append(current_logical_shape)



                                                                             

                                                                         

    current_placements = list(src_spec.placements)

    target_placements = list(dst_spec.placements)



    if src_spec.num_shards > 1:

                                                                                                        

                                                                                    

                                                                                   

                                                                                      

        for mesh_dim in reversed(range(len(current_placements))):

            current = current_placements[mesh_dim]

            target = target_placements[mesh_dim]

                                                                                                      

                                      

            if isinstance(target, Shard):

                                                                                                             

                shard_dim = target.dim

                current_mesh_sharding, target_mesh_sharding = [], []

                for i, (s, p) in enumerate(zip(current_placements, target_placements)):

                    if i >= mesh_dim:

                        break

                    if s.is_shard(shard_dim):

                        current_mesh_sharding.append(i)

                    if p.is_shard(shard_dim):

                        target_mesh_sharding.append(i)



                if current_mesh_sharding != target_mesh_sharding:

                                                                                                                

                                                                                                                  

                    target = Replicate()



            if current != target:

                transform_infos.append(

                    _TransformInfo(

                        mesh_dim=mesh_dim,

                        src_dst_placements=(current, target),

                        logical_shape=mesh_dims_to_logical_shape[mesh_dim],

                    )

                )

                current_placements[mesh_dim] = target



                                                                                         

                                                                                             

                                        

    for mesh_dim, (current, target) in enumerate(

        zip(current_placements, target_placements)

    ):

        if current != target:

            transform_infos.append(

                _TransformInfo(

                    mesh_dim=mesh_dim,

                    src_dst_placements=(current, target),

                    logical_shape=mesh_dims_to_logical_shape[mesh_dim],

                )

            )

            current_placements[mesh_dim] = target



    return transform_infos





@cache

def _gen_transform_infos(

    src_spec: DTensorSpec,

    dst_spec: DTensorSpec,

) -> list[_TransformInfo]:

    return _gen_transform_infos_non_cached(src_spec, dst_spec)





def redistribute_local_tensor(

    local_tensor: torch.Tensor,

    current_spec: DTensorSpec,

    target_spec: DTensorSpec,

    *,

    async_op: bool = False,

    is_backward: bool = False,

) -> torch.Tensor:

    



    if current_spec.mesh != target_spec.mesh:

                                                                                           

        raise NotImplementedError("Cross device mesh comm not supported yet!")



    new_local_tensor = local_tensor

    device_mesh = current_spec.mesh



    my_coordinate = device_mesh.get_coordinate()



    if my_coordinate is None:

                                                                                           

                                         

        return local_tensor



    has_symints = any(isinstance(s, torch.SymInt) for s in current_spec.shape) or any(

        isinstance(s, torch.SymInt) for s in target_spec.shape

    )

    if has_symints:

        transform_infos = _gen_transform_infos_non_cached(current_spec, target_spec)

    else:

        transform_infos = _gen_transform_infos(current_spec, target_spec)



    for transform_info in transform_infos:

        i = transform_info.mesh_dim

        current, target = transform_info.src_dst_placements

        device_mesh.size(mesh_dim=i)



        if current == target:

                                                           

            new_local_tensor = local_tensor

            continue



        logger.debug("redistribute from %s to %s on mesh dim %s", current, target, i)



        if target.is_replicate():

                                         

            if current.is_partial():

                partial_spec = cast(Partial, current)

                new_local_tensor = partial_spec._reduce_value(

                    local_tensor, device_mesh, i

                )

            elif current.is_shard():

                current_placement = cast(Shard, current)

                new_local_tensor = current_placement._to_replicate_tensor(

                    local_tensor, device_mesh, i, transform_info.logical_shape

                )

            else:

                raise RuntimeError(

                    f"redistribute from {current} to {target} not supported yet"

                )

        elif target.is_shard():

                                     

            target_placement = cast(Shard, target)

            if current.is_partial():

                partial_spec = cast(Partial, current)

                new_local_tensor = partial_spec._reduce_shard_value(

                    local_tensor, device_mesh, i, target_placement

                )

            elif current.is_replicate():

                                                                                  

                new_local_tensor = target_placement._replicate_to_shard(

                    local_tensor, device_mesh, i, my_coordinate[i]

                )

            else:

                assert current.is_shard(), (

                    f"Current placement should be shard but found {current}"

                )

                shard_spec = cast(Shard, current)

                if shard_spec.dim != target_placement.dim:

                    new_local_tensor = shard_spec._to_new_shard_dim(

                        local_tensor,

                        device_mesh,

                        i,

                        transform_info.logical_shape,

                        target_placement.dim,

                    )

        elif target.is_partial():

            if current.is_replicate():

                partial_spec = cast(Partial, target)

                                                                                           

                                                                                      

                                                                                    

                                                                                         

                                                                                          

                                                                                           

                                                  

                new_local_tensor = (

                    partial_spec._partition_value(local_tensor, device_mesh, i)

                    if not is_backward

                    else local_tensor

                )

            elif current.is_shard():

                if not is_backward:

                    raise RuntimeError(

                        f"redistribute from {current} to {target} not supported yet"

                    )

                                                                                               

                current_placement = cast(Shard, current)

                new_local_tensor = current_placement._to_replicate_tensor(

                    local_tensor, device_mesh, i, transform_info.logical_shape

                )

            else:

                                                            

                new_local_tensor = local_tensor



        local_tensor = new_local_tensor



    if not async_op and isinstance(new_local_tensor, funcol.AsyncCollectiveTensor):

        new_local_tensor = new_local_tensor.wait()



    return new_local_tensor





class Redistribute(torch.autograd.Function):

    @staticmethod

    def forward(                          

                                                     

        ctx,

        input: "dtensor.DTensor",

        device_mesh: DeviceMesh,

        placements: tuple[Placement, ...],

        async_op: bool = False,

        forward_dtype: Optional[torch.dtype] = None,

        backward_dtype: Optional[torch.dtype] = None,

    ):

        ctx.async_op = async_op

        ctx.backward_dtype = backward_dtype

        ctx.original_dtype = input._local_tensor.dtype



        if forward_dtype is not None and forward_dtype != input._local_tensor.dtype:

            local_tensor = input._local_tensor.to(dtype=forward_dtype)

            current_spec = DTensorSpec(

                mesh=device_mesh,

                placements=input._spec.placements,

                tensor_meta=TensorMeta(

                    shape=input.shape,

                    stride=input.stride(),

                    dtype=forward_dtype,

                ),

            )

        else:

            local_tensor = input._local_tensor

            current_spec = input._spec



        ctx.current_spec = current_spec



        if current_spec.placements != placements:

            target_spec = DTensorSpec(

                device_mesh, placements, tensor_meta=current_spec.tensor_meta

            )



            output = redistribute_local_tensor(

                local_tensor, current_spec, target_spec, async_op=async_op

            )

        else:

                                                                   

            output = local_tensor

            target_spec = current_spec



        return dtensor.DTensor(

            output,

            target_spec,

            requires_grad=input.requires_grad,

        )



    @staticmethod

    def backward(ctx, grad_output: "dtensor.DTensor"):                          

        previous_spec = ctx.current_spec

        async_op = ctx.async_op

        backward_dtype = ctx.backward_dtype or ctx.original_dtype



        if backward_dtype != grad_output._local_tensor.dtype:

            local_tensor = grad_output._local_tensor.to(dtype=backward_dtype)

            current_spec = DTensorSpec(

                mesh=grad_output._spec.device_mesh,

                placements=grad_output._spec.placements,

                tensor_meta=TensorMeta(

                    shape=grad_output.shape,

                    stride=grad_output.stride(),

                    dtype=backward_dtype,

                ),

            )

            previous_spec = DTensorSpec(

                mesh=previous_spec.device_mesh,

                placements=previous_spec.placements,

                tensor_meta=current_spec.tensor_meta,

            )

        else:

            local_tensor = grad_output._local_tensor

            current_spec = grad_output._spec



        output = redistribute_local_tensor(

            local_tensor,

            current_spec,

            previous_spec,

            async_op=async_op,

            is_backward=True,

        )



        if output.dtype != ctx.original_dtype:

            output = output.to(ctx.original_dtype)



                                                                      

        normalized_placements: list[Placement] = []

        for previous_placement in previous_spec.placements:

            if previous_placement.is_partial():

                                                                                    

                normalized_placements.append(Replicate())

            else:

                normalized_placements.append(previous_placement)



        spec = DTensorSpec(

            previous_spec.device_mesh,

            tuple(normalized_placements),

            tensor_meta=TensorMeta(

                shape=grad_output.shape,

                stride=grad_output.stride(),

                dtype=output.dtype,

            ),

        )

        output_dtensor = dtensor.DTensor(

            output,

            spec,

            requires_grad=grad_output.requires_grad,

        )



        return (

            output_dtensor,

            None,

            None,

            None,

            None,

            None,

        )

