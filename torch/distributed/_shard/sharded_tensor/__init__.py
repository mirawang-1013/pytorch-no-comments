                          

import functools

from typing import TYPE_CHECKING



import torch

from torch.distributed._shard.op_registry_utils import _decorator_func



from .api import (

    _CUSTOM_SHARDED_OPS,

    _SHARDED_OPS,

    Shard,

    ShardedTensor,

    ShardedTensorBase,

    ShardedTensorMetadata,

    TensorProperties,

)

from .metadata import ShardMetadata              





if TYPE_CHECKING:

    from torch.distributed._shard.sharding_spec import ShardingSpec

else:

    ShardingSpec = "ShardingSpec"





def empty(

    sharding_spec: ShardingSpec,

    *size,

    dtype=None,

    layout=torch.strided,

    requires_grad=False,

    pin_memory=False,

    memory_format=torch.contiguous_format,

    process_group=None,

    init_rrefs=False,

) -> ShardedTensor:

    

    return ShardedTensor(

        sharding_spec,

        *size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        pin_memory=pin_memory,

        memory_format=memory_format,

        process_group=process_group,

        init_rrefs=init_rrefs,

    )





def ones(

    sharding_spec: ShardingSpec,

    *size,

    dtype=None,

    layout=torch.strided,

    requires_grad=False,

    pin_memory=False,

    memory_format=torch.contiguous_format,

    process_group=None,

    init_rrefs=False,

) -> ShardedTensor:

    

    return full(

        sharding_spec,

        size,

        fill_value=1,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        pin_memory=pin_memory,

        memory_format=memory_format,

        process_group=process_group,

        init_rrefs=init_rrefs,

    )





def zeros(

    sharding_spec: ShardingSpec,

    *size,

    dtype=None,

    layout=torch.strided,

    requires_grad=False,

    pin_memory=False,

    memory_format=torch.contiguous_format,

    process_group=None,

    init_rrefs=False,

) -> ShardedTensor:

    

    return full(

        sharding_spec,

        size,

        fill_value=0,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        pin_memory=pin_memory,

        memory_format=memory_format,

        process_group=process_group,

        init_rrefs=init_rrefs,

    )





def full(

    sharding_spec: ShardingSpec,

    size,

    fill_value,

    *,

    dtype=None,

    layout=torch.strided,

    requires_grad=False,

    pin_memory=False,

    memory_format=torch.contiguous_format,

    process_group=None,

    init_rrefs=False,

) -> ShardedTensor:

    

    sharded_tensor = ShardedTensor(

        sharding_spec,

        *size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        pin_memory=pin_memory,

        memory_format=memory_format,

        process_group=process_group,

        init_rrefs=init_rrefs,

    )

    torch.nn.init.constant_(sharded_tensor, fill_value)                          

    return sharded_tensor





def rand(

    sharding_spec: ShardingSpec,

    *size,

    dtype=None,

    layout=torch.strided,

    requires_grad=False,

    pin_memory=False,

    memory_format=torch.contiguous_format,

    process_group=None,

    init_rrefs=False,

) -> ShardedTensor:

    

    sharded_tensor = ShardedTensor(

        sharding_spec,

        *size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        pin_memory=pin_memory,

        memory_format=memory_format,

        process_group=process_group,

        init_rrefs=init_rrefs,

    )

    torch.nn.init.uniform_(sharded_tensor, 0, 1)                          

    return sharded_tensor





def randn(

    sharding_spec: ShardingSpec,

    *size,

    dtype=None,

    layout=torch.strided,

    requires_grad=False,

    pin_memory=False,

    memory_format=torch.contiguous_format,

    process_group=None,

    init_rrefs=False,

) -> ShardedTensor:

    

    sharded_tensor = ShardedTensor(

        sharding_spec,

        *size,

        dtype=dtype,

        layout=layout,

        requires_grad=requires_grad,

        pin_memory=pin_memory,

        memory_format=memory_format,

        process_group=process_group,

        init_rrefs=init_rrefs,

    )

    torch.nn.init.normal_(sharded_tensor, 0, 1)                          

    return sharded_tensor





def init_from_local_shards(

    local_shards: list[Shard], *global_size, process_group=None, init_rrefs=False

) -> ShardedTensor:

    

    return ShardedTensor._init_from_local_shards(

        local_shards, *global_size, process_group=process_group, init_rrefs=init_rrefs

    )





def state_dict_hook(module, destination, prefix, local_metadata):

    

    for submodule_name, submodule in module.named_modules():

        for attr_name, attr in submodule.__dict__.items():

            if isinstance(attr, ShardedTensor):

                mod_prefix = prefix + submodule_name

                key = mod_prefix + ("." if mod_prefix else "") + attr_name

                destination[key] = attr





def pre_load_state_dict_hook(

    module,

    state_dict,

    prefix,

    local_metadata,

    strict,

    missing_keys,

    unexpected_keys,

    error_msgs,

):

    

    for submodule_name, submodule in module.named_modules():

        for attr_name in submodule.__dict__.keys():

            mod_prefix = prefix + submodule_name

            key = mod_prefix + ("." if mod_prefix else "") + attr_name

            if key in state_dict:

                if isinstance(state_dict[key], ShardedTensor):

                    setattr(submodule, attr_name, state_dict[key])





def custom_sharded_op_impl(func):

    

    return functools.partial(_decorator_func, op=func, op_table=_CUSTOM_SHARDED_OPS)





def _sharded_op_impl(func):

    

    return functools.partial(_decorator_func, op=func, op_table=_SHARDED_OPS)





                                

from ._ops import *              

