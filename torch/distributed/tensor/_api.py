                                

                          

                                                   

import inspect

import warnings

from collections.abc import Sequence

from typing import Any, Callable, cast, Optional

from typing_extensions import deprecated



import torch

import torch.distributed.tensor._dispatch as op_dispatch

import torch.distributed.tensor._random as random

import torch.nn as nn

from torch._export.wrappers import mark_subclass_constructor_exportable_experimental

from torch.distributed.device_mesh import _mesh_resources, DeviceMesh

from torch.distributed.tensor._collective_utils import check_tensor_meta, mesh_broadcast

from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from torch.distributed.tensor._redistribute import (

    Redistribute,

    redistribute_local_tensor,

)

from torch.distributed.tensor._utils import (

    compute_global_tensor_info,

    compute_local_shape_and_global_offset,

    normalize_to_torch_size,

)

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





__all__ = [

    "DTensor",

    "distribute_tensor",

    "distribute_module",

    "ones",

    "empty",

    "full",

    "rand",

    "randn",

    "zeros",

]



aten = torch.ops.aten





                                                  

 

                                                                   

                                                                   

                                                             

                                                               

 

                                                                 

                                                

                                                                                   

 

                                                               

                                                             

 

                                  

                                                                           

                                                         

 

                                                    

 

class _ToTorchTensor(torch.autograd.Function):

    @staticmethod

    def forward(                          

        ctx,

        input: "DTensor",

        grad_placements: Optional[Sequence[Placement]],

    ):

        ctx.dtensor_spec = input._spec

        ctx.grad_placements = grad_placements

        local_tensor = input._local_tensor



                                                                            

                                                                          

                                                             

        return local_tensor.view_as(local_tensor)



    @staticmethod

    def backward(ctx, grad_output: torch.Tensor):                          

        dtensor_spec = ctx.dtensor_spec

        mesh = dtensor_spec.mesh

        grad_placements = ctx.grad_placements

        dtensor_meta = dtensor_spec.tensor_meta



        _, tensor_stride = compute_global_tensor_info(

            grad_output, mesh, dtensor_spec.placements

        )

        tensor_stride = tuple(tensor_stride)

        grad_placements = grad_placements or dtensor_spec.placements

        grad_spec = DTensorSpec(

            mesh,

            grad_placements,

            tensor_meta=TensorMeta(

                shape=dtensor_meta.shape,

                stride=tensor_stride,

                dtype=dtensor_meta.dtype,

            ),

        )



        return (

            DTensor(

                grad_output,

                grad_spec,

                requires_grad=grad_output.requires_grad,

            ),

            None,

        )





class _FromTorchTensor(torch.autograd.Function):

    @staticmethod

    def forward(                          

        ctx,                                                

        input: torch.Tensor,

        device_mesh: DeviceMesh,

        placements: tuple[Placement, ...],

        run_check: bool,

        shape: Optional[torch.Size] = None,

        stride: Optional[tuple[int, ...]] = None,

    ) -> "DTensor":

        ctx.previous_placement = placements

        ctx.previous_device_mesh = device_mesh



        if shape and stride:

            tensor_shape, tensor_stride = shape, stride

        elif not shape and not stride:

                                                                                   

                                                                                   

                          

            global_shape, global_stride = compute_global_tensor_info(

                input, device_mesh, placements

            )

            tensor_shape, tensor_stride = torch.Size(global_shape), tuple(global_stride)

        else:

            raise RuntimeError(

                f"Found shape:{shape}, stride:{stride}.",

                "Please pass both shape and stride at the same time.",

            )



        if device_mesh.get_coordinate() is None:

                                                                            

                                                            

            input = input.new_empty(0, requires_grad=input.requires_grad)

        elif run_check:

                                                                                   

                                                                     

            check_shape_stride = not shape and not stride

            check_tensor_meta(input, check_shape_stride=check_shape_stride)

                                                               

                                            

            for idx, placement in enumerate(placements):

                if placement.is_replicate():

                                                          

                                                         

                    input = input.contiguous()

                    mesh_broadcast(input, device_mesh, mesh_dim=idx)



        dist_spec = DTensorSpec(

            device_mesh,

            placements,

            tensor_meta=TensorMeta(

                tensor_shape,

                tensor_stride,

                input.dtype,

            ),

        )



                                                                                

        dist_tensor = DTensor(

            input.view_as(input),

            dist_spec,

                                                                  

                                  

            requires_grad=input.requires_grad,

        )

        return dist_tensor



    @staticmethod

    def backward(ctx, grad_output: "DTensor"):                          

        previous_placement = ctx.previous_placement

        previous_device_mesh = ctx.previous_device_mesh



                                                                  

                                                                  

                                  

        if grad_output.placements != previous_placement:

            current_spec = grad_output._spec

            target_spec = DTensorSpec(

                previous_device_mesh,

                previous_placement,

                tensor_meta=grad_output._spec.tensor_meta,

            )

            local_tensor = grad_output._local_tensor

            output = redistribute_local_tensor(

                local_tensor, current_spec, target_spec, is_backward=True

            )

                                                                          

                                                                            

            return output, None, None, None, None, None



                                                               

                                         

        return grad_output.to_local(), None, None, None, None, None





class DTensor(torch.Tensor):

    



    _local_tensor: torch.Tensor

    _spec: DTensorSpec

    __slots__ = ["_local_tensor", "_spec"]



                                                                                      

    _op_dispatcher: op_dispatch.OpDispatcher = op_dispatch.OpDispatcher()



    @staticmethod

    @torch._disable_dynamo

    def __new__(

        cls,

        local_tensor: torch.Tensor,

        spec: DTensorSpec,

        *,

        requires_grad: bool,

    ) -> "DTensor":

        

        if local_tensor.requires_grad and not requires_grad:

            warnings.warn(

                "To construct DTensor from torch.Tensor, it's recommended to "

                "use local_tensor.detach() and make requires_grad consistent."

            )



                                                                      

                                                            

        assert spec.tensor_meta is not None, "TensorMeta should not be None!"

        extra_dispatch_keys = torch._C.DispatchKeySet.from_raw_repr(0)

        if torch._C._dispatch_keys(local_tensor).has(torch._C.DispatchKey.Conjugate):

            extra_dispatch_keys = extra_dispatch_keys.add(

                torch._C.DispatchKey.Conjugate

            )

        if torch._C._dispatch_keys(local_tensor).has(torch._C.DispatchKey.Negative):

            extra_dispatch_keys = extra_dispatch_keys.add(torch._C.DispatchKey.Negative)

        r = torch.Tensor._make_wrapper_subclass(

            cls,

            spec.tensor_meta.shape,

            strides=spec.tensor_meta.stride,

            dtype=local_tensor.dtype,

            device=local_tensor.device,

            layout=local_tensor.layout,

            requires_grad=requires_grad,

            _extra_dispatch_keys=extra_dispatch_keys,

        )



        r._spec = spec

        r._local_tensor = local_tensor

        return r



    @torch._disable_dynamo

    @mark_subclass_constructor_exportable_experimental

    def __init__(self, *args, **kwargs):

        super().__init__()



                                                                                      

                                                   

    def __repr__(self):                          

                                                                          

        return f"DTensor(local_tensor={self._local_tensor}, device_mesh={self._spec.mesh}, placements={self._spec.placements})"



    def __tensor_flatten__(self):

        

        return ["_local_tensor"], (self._spec, self.requires_grad)



    @staticmethod

    def __tensor_unflatten__(inner_tensors, flatten_spec, outer_size, outer_stride):

        assert flatten_spec is not None, (

            "Expecting spec to be not None from `__tensor_flatten__` return value!"

        )

        local_tensor = inner_tensors["_local_tensor"]

        spec, requires_grad = flatten_spec

        unflatten_tensor_meta = TensorMeta(

            shape=outer_size,

            stride=outer_stride,

            dtype=spec.tensor_meta.dtype,

        )

        unflatten_spec = DTensorSpec(

            spec.mesh,

            spec.placements,

            tensor_meta=unflatten_tensor_meta,

        )

        return DTensor(

            local_tensor,

            unflatten_spec,

            requires_grad=requires_grad,

        )



    def __coerce_tangent_metadata__(self):

        if not any(isinstance(p, Partial) for p in self.placements):

            return self

        placements = [

            Replicate() if isinstance(p, Partial) else p for p in self.placements

        ]

        return self.redistribute(device_mesh=self.device_mesh, placements=placements)



    def __coerce_same_metadata_as_tangent__(self, flatten_spec, expected_type=None):

        if expected_type is not None:

            return None



        (spec, _) = flatten_spec                              

        return self.redistribute(

            device_mesh=self.device_mesh,

            placements=spec.placements,

        )



    @classmethod

    @torch._disable_dynamo

                                                   

                                                 

    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):                          

        return DTensor._op_dispatcher.dispatch(

            func,

            args,

            kwargs or {},

        )



    @staticmethod

    def from_local(

        local_tensor: torch.Tensor,

        device_mesh: Optional[DeviceMesh] = None,

        placements: Optional[Sequence[Placement]] = None,

        *,

        run_check: bool = False,

        shape: Optional[torch.Size] = None,

        stride: Optional[tuple[int, ...]] = None,

    ) -> "DTensor":

        

                                                                           

                                                            

                                                                          

                                                                          

                               

        device_mesh = device_mesh or _mesh_resources.get_current_mesh()

        device_type = device_mesh.device_type



                                                                                      

        if device_type != local_tensor.device.type and not local_tensor.is_meta:

            local_tensor = local_tensor.to(device_type)



                                                               

        if placements is None:

            placements = [Replicate() for _ in range(device_mesh.ndim)]

        else:

            placements = list(placements)

            for idx, placement in enumerate(placements):

                                                    

                if placement.is_shard():

                    placement = cast(Shard, placement)

                    if placement.dim < 0:

                        placements[idx] = Shard(placement.dim + local_tensor.ndim)



                                                                                           

                                                                                            

                                                        

        return _FromTorchTensor.apply(                                  

            local_tensor,

            device_mesh,

            tuple(placements),

            run_check,

            shape,

            stride,

        )



    def to_local(

        self, *, grad_placements: Optional[Sequence[Placement]] = None

    ) -> torch.Tensor:

        

        if not torch.is_grad_enabled():

            return self._local_tensor



        if grad_placements is not None and not isinstance(grad_placements, tuple):

            grad_placements = tuple(grad_placements)

        return _ToTorchTensor.apply(

            self, grad_placements

        )                                  



    def redistribute(

        self,

        device_mesh: Optional[DeviceMesh] = None,

        placements: Optional[Sequence[Placement]] = None,

        *,

        async_op: bool = False,

        forward_dtype: Optional[torch.dtype] = None,

        backward_dtype: Optional[torch.dtype] = None,

    ) -> "DTensor":

        

                                                                 

                                                              

                                                              



                                                                      

        device_mesh = device_mesh or self.device_mesh

                                                     

        if placements is None:

            raise RuntimeError("placements is needed for redistribute!")



        placements = list(placements)

        for i, placement in enumerate(placements):

            if placement.is_partial():

                raise RuntimeError(

                    "Can not redistribute to Partial, redistributing to Partial is for internal use only!"

                )

            elif isinstance(placement, Shard) and placement.dim < 0:

                                                    

                placements[i] = Shard(placement.dim + self.ndim)

        placements = tuple(placements)



                                                                  

        return Redistribute.apply(

            self, device_mesh, placements, async_op, forward_dtype, backward_dtype

        )



    def full_tensor(

        self, *, grad_placements: Optional[Sequence[Placement]] = None

    ) -> torch.Tensor:

        



        redist_res = self.redistribute(

            placements=[Replicate()] * self.device_mesh.ndim, async_op=False

        )

        return _ToTorchTensor.apply(redist_res, grad_placements)



    @property

    def device_mesh(self) -> DeviceMesh:

        

        return self._spec.mesh



    @property

    def placements(self) -> tuple[Placement, ...]:

        

        return self._spec.placements



    def __create_write_items__(self, fqn: str, object: Any):

        from torch.distributed.checkpoint.planner_helpers import (

            _create_write_items_for_dtensor,

        )



        if hasattr(self._local_tensor, "__create_write_items__"):

            return self._local_tensor.__create_write_items__(fqn, object)                              

        elif isinstance(self._local_tensor, torch.Tensor):

            return [_create_write_items_for_dtensor(fqn, object)]

        else:

            raise RuntimeError("Unsupported tensor type!")



    def __create_chunk_list__(self):

        

        from torch.distributed.checkpoint.planner_helpers import (

            _create_chunk_from_dtensor,

        )



        if hasattr(self._local_tensor, "__create_chunk_list__"):

            return self._local_tensor.__create_chunk_list__()                              

        elif isinstance(self._local_tensor, torch.Tensor):

            return [_create_chunk_from_dtensor(self)]

        else:

            raise RuntimeError("Unsupported tensor type!")



    def __get_tensor_shard__(self, index):

        if hasattr(self._local_tensor, "__get_tensor_shard__"):

            return self._local_tensor.__get_tensor_shard__(index)                              

        elif isinstance(self._local_tensor, torch.Tensor):

            return self.to_local()

        else:

            raise RuntimeError("Unsupported tensor type!")





def distribute_tensor(

    tensor: torch.Tensor,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

    *,

    src_data_rank: Optional[int] = 0,

) -> DTensor:

    



    torch._C._log_api_usage_once("torch.dtensor.distribute_tensor")



                                                          

    device_mesh = device_mesh or _mesh_resources.get_current_mesh()

    device_type = device_mesh.device_type

    if device_type == "xla":

        try:

                                                                       

                                           

            from torch_xla.distributed.spmd import (                       

                xla_distribute_tensor,

            )



            return xla_distribute_tensor(tensor, device_mesh, placements)                             

        except ImportError as e:

            msg = "To use DTensor API with xla, you must install the torch_xla package!"

            raise ImportError(msg) from e



    if not tensor.is_leaf:

        raise RuntimeError(

            "`distribute_tensor` should be used to distribute leaf tensors! but found non-leaf tensor!"

        )



                                                                                     

    if device_type != tensor.device.type and not tensor.is_meta:

        tensor = tensor.to(device_type)



                                                           

    if placements is None:

        placements = [Replicate() for _ in range(device_mesh.ndim)]



    if len(placements) != device_mesh.ndim:

        raise ValueError(

            f"`placements` must have the same length as `device_mesh.ndim`! "

            f"Found placements length: {len(placements)}, and device_mesh.ndim: {device_mesh.ndim}."

        )

    if isinstance(tensor, DTensor):

                                                               

                                                                                      

                                                                   

                                                             

        if tensor.device_mesh != device_mesh:

            raise ValueError(

                f"Cannot distribute a DTensor with device mesh {tensor.device_mesh} "

                f"to a different device mesh {device_mesh}."

            )

        if tensor.placements != tuple(placements):

            raise ValueError(

                f"Cannot distribute a DTensor with placements {tensor.placements} "

                f"to a different placements {placements}. do you want to call "

                f"`redistribute` instead?"

            )

        return tensor



    local_tensor = tensor.detach()



                                         

                                                        

    placements = list(placements)

    for idx, placement in enumerate(placements):

        if placement.is_shard():

            placement = cast(Shard, placement)

            if placement.dim < 0:

                                               

                placement = Shard(placement.dim + tensor.ndim)

                placements[idx] = placement

            local_tensor = placement._shard_tensor(

                local_tensor, device_mesh, idx, src_data_rank

            )

        elif placement.is_replicate():

            placement = cast(Replicate, placement)

            local_tensor = placement._replicate_tensor(

                local_tensor, device_mesh, idx, src_data_rank

            )

        else:

            raise RuntimeError(

                f"Trying to distribute tensor with unsupported placements {placement} on device mesh dimension {idx}!"

            )

    placements = tuple(placements)



    assert local_tensor is not None, "distributing a tensor should not be None"

                                                                            

                                                                               

    spec = DTensorSpec(

        mesh=device_mesh,

        placements=placements,

        tensor_meta=TensorMeta(

            shape=tensor.size(),

            stride=tensor.stride(),

            dtype=tensor.dtype,

        ),

    )

    return DTensor(

        local_tensor.requires_grad_(tensor.requires_grad),

        spec,

        requires_grad=tensor.requires_grad,

    )





@deprecated("Please use `distribute_tensor` with `src_data_rank=None` instead.")

def _shard_tensor(

    full_tensor: torch.Tensor,

    placements: Sequence[Shard],

    device_mesh: Optional[DeviceMesh] = None,

) -> "DTensor":

    

    return distribute_tensor(full_tensor, device_mesh, placements, src_data_rank=None)





def distribute_module(

    module: nn.Module,

    device_mesh: Optional[DeviceMesh] = None,

    partition_fn: Optional[Callable[[str, nn.Module, DeviceMesh], None]] = None,

    input_fn: Optional[Callable[[nn.Module, Any, DeviceMesh], None]] = None,

    output_fn: Optional[Callable[[nn.Module, Any, DeviceMesh], None]] = None,

) -> nn.Module:

    



    torch._C._log_api_usage_once("torch.dtensor.distribute_module")



    already_distributed = getattr(module, "_distribute_module_applied", False)

    if already_distributed:

        raise RuntimeError(

            "distribute_module should only be called once on a module, "

            "but it has already been called on this module!"

        )



    device_mesh = device_mesh or _mesh_resources.get_current_mesh()

    device_type = device_mesh.device_type

    if device_type == "xla":

        try:

                                                                                      

                                                                                              

                                                        

            from torch_xla.distributed.spmd import (                       

                xla_distribute_module,

            )



            return xla_distribute_module(

                module, device_mesh, partition_fn, input_fn, output_fn

            )                             

        except ImportError as e:

            msg = "To use DTensor API with xla, you must install the torch_xla package!"

            raise ImportError(msg) from e



    def replicate_module_params_buffers(m: nn.Module, mesh: DeviceMesh) -> None:

                                                                     

                                                                      

                                                                      

                                                                

                                                                    

                                                                    

                         

        full_replicate = [Replicate()] * mesh.ndim

        for key, param in m._parameters.items():

            if param is not None and not isinstance(param, DTensor):

                m.register_parameter(

                    key,

                    nn.Parameter(distribute_tensor(param.data, mesh, full_replicate)),

                )

        for key, buffer in m._buffers.items():

            if buffer is not None and not isinstance(buffer, DTensor):

                m._buffers[key] = distribute_tensor(buffer, mesh, full_replicate)



    if partition_fn is None:

                                                                

                                   

        for name, submod in module.named_modules():

            replicate_module_params_buffers(submod, device_mesh)

    else:

                                           

        for name, submod in module.named_modules():

            partition_fn(name, submod, device_mesh)

            replicate_module_params_buffers(submod, device_mesh)



                                                  

    if input_fn is not None:

                                      

        num_args = len(inspect.signature(input_fn).parameters)

        if num_args == 2:

                                                           

            warnings.warn(

                "Deprecating input_fn that takes two arguments (inputs, device_mesh), "

                "please use input_fn that takes in (module, inputs, device_mesh) instead!",

                FutureWarning,

                stacklevel=2,

            )

            module.register_forward_pre_hook(

                lambda _, inputs: input_fn(inputs, device_mesh)                          

            )

        elif num_args == 3:

                                                           

            module.register_forward_pre_hook(

                lambda mod, inputs: input_fn(mod, inputs, device_mesh)

            )

        else:

            raise ValueError(

                f"input_fn should take in 3 arguments, but got {num_args} arguments!"

            )

                                               

    if output_fn is not None:

        num_args = len(inspect.signature(output_fn).parameters)

        if num_args == 2:

                                                             

            warnings.warn(

                "Deprecating output_fn that takes two arguments (inputs, device_mesh), "

                "please use output_fn that takes in (module, inputs, device_mesh) instead!",

                FutureWarning,

                stacklevel=2,

            )

            module.register_forward_hook(

                lambda mod, inputs, outputs: output_fn(outputs, device_mesh)                          

            )

        elif num_args == 3:

            module.register_forward_hook(

                lambda mod, inputs, outputs: output_fn(mod, outputs, device_mesh)

            )

        else:

            raise ValueError(

                f"output_fn should take in 3 arguments, but got {num_args} arguments!"

            )



    module._distribute_module_applied = True                            

    return module





                                                                                              

                                                                                              

                                                                                                

                                            





def _dtensor_init_helper(                                

    init_op,

    size: torch.Size,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

    **kwargs,

) -> DTensor:

                                                             

    device_mesh = device_mesh or _mesh_resources.get_current_mesh()

    kwargs["device"] = device_mesh.device_type



                                                           

    placements = placements or tuple(Replicate() for _ in range(device_mesh.ndim))



                                          

    assert device_mesh.ndim == len(placements), (

        "mesh dimension does not match the length of placements"

    )



    assert kwargs["layout"] == torch.strided, "layout value not supported!"

    torch_stride = torch._prims_common.make_contiguous_strides_for(size)



                            

    local_shape, _ = compute_local_shape_and_global_offset(

        size, device_mesh, placements

    )



                                 

    if init_op == torch.full:

        fill_value = kwargs.pop("fill_value", 0)

        local_tensor = init_op(local_shape, fill_value, **kwargs)

    elif init_op == torch.rand or init_op == torch.randn:

                                                     

        dtype = kwargs.get("dtype", torch.get_default_dtype())



        tensor_meta = TensorMeta(size, (0,), dtype)

        spec = DTensorSpec(device_mesh, tuple(placements), tensor_meta=tensor_meta)



        if random.is_rng_supported_mesh(device_mesh) and not random._rng_tracker:

            random._rng_tracker = random.OffsetBasedRNGTracker(device_mesh)



        assert random._rng_tracker is not None

        with random._rng_tracker._distribute_region(spec):

            local_tensor = init_op(local_shape, **kwargs)

    else:

        local_tensor = init_op(local_shape, **kwargs)



    spec = DTensorSpec(

        device_mesh,

        tuple(placements),

        tensor_meta=TensorMeta(

            size,

            torch_stride,

            local_tensor.dtype,

        ),

    )



    return DTensor(

        local_tensor,

        spec,

        requires_grad=kwargs["requires_grad"],

    )





def ones(                                

    *size,

    dtype: Optional[torch.dtype] = None,

    layout: torch.layout = torch.strided,

    requires_grad: bool = False,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

) -> DTensor:

    

    torch_size = normalize_to_torch_size(size)



    return _dtensor_init_helper(

        torch.ones,

        torch_size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        device_mesh=device_mesh,

        placements=placements,

    )





def empty(                                

    *size,

    dtype: Optional[torch.dtype] = None,

    layout: torch.layout = torch.strided,

    requires_grad: bool = False,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

) -> DTensor:

    

    torch_size = normalize_to_torch_size(size)



    return _dtensor_init_helper(

        torch.empty,

        torch_size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        device_mesh=device_mesh,

        placements=placements,

    )





def full(                                

    size,

    fill_value,

    *,

    dtype: Optional[torch.dtype] = None,

    layout: torch.layout = torch.strided,

    requires_grad: bool = False,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

) -> DTensor:

    

    torch_size = normalize_to_torch_size(size)



    return _dtensor_init_helper(

        torch.full,

        torch_size,

        fill_value=fill_value,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        device_mesh=device_mesh,

        placements=placements,

    )





def rand(                                

    *size,

    requires_grad: bool = False,

    dtype: Optional[torch.dtype] = None,

    layout: torch.layout = torch.strided,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

) -> DTensor:

    

    torch_size = normalize_to_torch_size(size)



    return _dtensor_init_helper(

        torch.rand,

        torch_size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        device_mesh=device_mesh,

        placements=placements,

    )





def randn(                                

    *size,

    requires_grad: bool = False,

    dtype: Optional[torch.dtype] = None,

    layout: torch.layout = torch.strided,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

) -> DTensor:

    

    torch_size = normalize_to_torch_size(size)



    return _dtensor_init_helper(

        torch.randn,

        torch_size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        device_mesh=device_mesh,

        placements=placements,

    )





def zeros(                                

    *size,

    requires_grad: bool = False,

    dtype: Optional[torch.dtype] = None,

    layout: torch.layout = torch.strided,

    device_mesh: Optional[DeviceMesh] = None,

    placements: Optional[Sequence[Placement]] = None,

) -> DTensor:

    

    torch_size = normalize_to_torch_size(size)



    return _dtensor_init_helper(

        torch.zeros,

        torch_size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        device_mesh=device_mesh,

        placements=placements,

    )

