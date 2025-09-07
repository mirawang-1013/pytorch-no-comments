                          

from contextlib import contextmanager

from typing import Optional



import torch

import torch.distributed as dist

import torch.nn as nn

from torch.distributed import distributed_c10d

from torch.distributed._shard.sharded_tensor import ShardedTensor



from .sharder import Sharder

from .sharding_plan import ShardingPlan

from .sharding_spec import ChunkShardingSpec, ShardingSpec





def _shard_tensor(

    tensor: torch.Tensor, sharding_spec: ShardingSpec, src_rank=0, process_group=None

) -> ShardedTensor:

    

    if not tensor.is_contiguous():

        raise ValueError("input tensor is not a contiguous Tensor")



    pg = (

        process_group

        if process_group is not None

        else distributed_c10d._get_default_group()

    )

    world_size = dist.get_world_size(pg)

    current_rank = dist.get_rank(pg)



                                                                    

    gathered_list = [None] * world_size

    dist.all_gather_object(gathered_list, (src_rank, sharding_spec), group=pg)



    for idx, entry in enumerate(gathered_list):

        if src_rank != entry[0]:                       

            raise ValueError(

                f"src_rank={src_rank} on rank: {current_rank} does not "                       

                f"match with src_rank={entry[0]} on rank: {idx}"                       

            )

        if sharding_spec != entry[1]:                       

            raise ValueError(

                f"sharding_spec={sharding_spec} on rank: {current_rank} does not "                       

                f"match with sharding_spec={entry[1]} on rank: {idx}"                       

            )



    st = sharding_spec.shard(tensor, src_rank=src_rank, process_group=pg)



    return st





def shard_parameter(

    module: torch.nn.Module,

    param_name: str,

    sharding_spec: ShardingSpec,

    src_rank=0,

    process_group=None,

):

    

                                    

    if not hasattr(module, param_name):

        raise AttributeError(f"{module._get_name()} has no attribute `{param_name}`")



    tensor = getattr(module, param_name)

    if not isinstance(tensor, torch.Tensor):

        raise ValueError(

            f"Expected {type(module).__name__}.{param_name} to be a Tensor, but found {type(tensor).__name__}"

        )



    if not tensor.is_contiguous():

        raise ValueError(f"param: {param_name} is not a contiguous Tensor")



    st = _shard_tensor(tensor, sharding_spec, src_rank, process_group)



                                       

    module.register_parameter(param_name, nn.Parameter(st))





                                                               

_CURRENT_PROCESS_GROUP: Optional[dist.ProcessGroup] = None





@contextmanager

def load_with_process_group(process_group):

    

    global _CURRENT_PROCESS_GROUP

    if _CURRENT_PROCESS_GROUP is not None:

        raise RuntimeError(

            'ProcessGroup already set by previous "load_with_process_group" '

            "context manager"

        )

    _CURRENT_PROCESS_GROUP = process_group

    try:

        yield process_group

    finally:

        _CURRENT_PROCESS_GROUP = None





def _get_current_process_group():

    

    global _CURRENT_PROCESS_GROUP

    if _CURRENT_PROCESS_GROUP is None:

        return distributed_c10d._get_default_group()

    else:

        return _CURRENT_PROCESS_GROUP





def _reshard_output(

    module: torch.nn.Module, resharding_spec: ShardingSpec

) -> torch.nn.Module:

    



    def hook_func(_module, _input, output):

        if isinstance(output, ShardedTensor):

            return output.reshard(resharding_spec)

        return output



    module.register_forward_hook(hook_func)

    return module





def _collect_local_shard(module: torch.nn.Module) -> torch.nn.Module:

    



    def hook_func(_module, _input, output):

        if isinstance(output, ShardedTensor):

            local_tensor = output.local_tensor()

                                                                                        

            sharding_spec = output._sharding_spec

            if (

                isinstance(sharding_spec, ChunkShardingSpec)

                and local_tensor.size(sharding_spec.dim) == 1                                        

            ):

                local_tensor = local_tensor.squeeze(

                    output._sharding_spec.dim                              

                )

            return local_tensor



    module.register_forward_hook(hook_func)

    return module





def shard_module(module: nn.Module, plan: ShardingPlan, src_rank=0, process_group=None):

    

                                                                                   

                                                                                

    sharder_paths = []

    for name, spec in plan.plan.items():

        if isinstance(spec, Sharder):

            sharder_paths.append(name)



                                                       

    for name, spec in plan.plan.items():

        if isinstance(spec, ShardingSpec):

                                                                  

            module_path, _, param_name = name.rpartition(".")



            for sharder_path in sharder_paths:

                if module_path.startswith(sharder_path):

                    raise RuntimeError(

                        f"ShardingPlan is in-valid, trying to shard a parameter: {name},"

                        f" but there's already a Sharder entry for module {sharder_path},"

                        f" parameter sharding should not conflict with the submodule tree"

                        f" that a Sharder is working with!"

                    )



            mod = module.get_submodule(module_path)

            shard_parameter(

                mod, param_name, spec, src_rank=src_rank, process_group=process_group

            )

        elif isinstance(spec, Sharder):

            parent_mod_path, _, _mod_name = name.rpartition(".")

            if name == "":

                raise KeyError("Module path must not be empty for custom sharder!")

            mod = module.get_submodule(name)

            parent_mod = module.get_submodule(parent_mod_path)

            sharded_mod = spec.shard(mod)

                                                         

            parent_mod.mod_name = sharded_mod

        else:

            raise TypeError(

                f"Only `ShardingSpec` and `Sharder` are supported to shard '{name}'"

            )



                                                                            

    if plan.output_plan is not None:

        for module_path, output_spec in plan.output_plan.items():

            if isinstance(output_spec, ShardingSpec):

                mod = module.get_submodule(module_path)

                _reshard_output(mod, output_spec)

            else:

                raise TypeError(

                    f"Only `ShardingSpec` is supported as output_plan for '{module_path}'"

                )

                                                                         

                                                                            

                                                       

    if plan.return_local_tensor is not None:

        for module_path in plan.return_local_tensor:

            mod = module.get_submodule(module_path)

            _collect_local_shard(mod)

