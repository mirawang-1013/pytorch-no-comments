                          

import copy

import functools

import logging

import warnings

from collections.abc import Iterable, Iterator, Sequence

from contextlib import ExitStack

from dataclasses import dataclass, field

from itertools import chain

from typing import Any, cast, NamedTuple, no_type_check, Optional, TYPE_CHECKING, Union



import torch

import torch.distributed as dist

import torch.distributed.fsdp._traversal_utils as traversal_utils

import torch.nn as nn

from torch.distributed._state_dict_utils import _gather_state_dict

from torch.distributed.distributed_c10d import _get_pg_default_device

from torch.distributed.fsdp._common_utils import (

    _apply_to_modules,

    _FSDPState,

    _get_module_fsdp_state_if_fully_sharded_module,

    _get_param_to_fqns,

    _module_handle,

    _named_parameters_with_duplicates,

    clean_tensor_name,

)

from torch.distributed.fsdp._debug_utils import SimpleProfiler

from torch.distributed.fsdp._flat_param import FlatParameter, FlatParamHandle

from torch.distributed.fsdp._fsdp_extensions import (

    _ext_chunk_dtensor,

    _ext_chunk_tensor,

)

from torch.distributed.fsdp._runtime_utils import (

    _lazy_init,

    _reset_flat_param_grad_info_if_needed,

)

from torch.distributed.fsdp.api import (

    ShardingStrategy,

    StateDictSettings,

    StateDictType,

)

from torch.distributed.tensor import DTensor, Replicate

from torch.utils._pytree import tree_map_only





if TYPE_CHECKING:

    from torch.distributed._shard.sharded_tensor import ShardedTensor





logger = logging.getLogger(__name__)





@dataclass

class FSDPParamInfo:

    state: _FSDPState

    handle: FlatParamHandle

    param_indices: dict[str, int]

    param_requires_grad: list[bool]





def sorted_items(dictionary: dict[str, Any]) -> Iterator[tuple[str, Any]]:

    keys = sorted(dictionary.keys())

    for k in keys:

        yield k, dictionary[k]





@dataclass

class _ConsolidatedOptimState:

    



    tensor_state: dict[str, torch.Tensor] = field(default_factory=dict)

    zero_dim_tensor_state: dict[str, torch.Tensor] = field(default_factory=dict)

    non_tensor_state: dict[str, Any] = field(default_factory=dict)





class _PosDimTensorInfo(NamedTuple):

    



    shape: torch.Size

    dtype: torch.dtype





class _OptimStateKey(NamedTuple):

    



    unflat_param_names: tuple[str, ...]

    is_fsdp_managed: bool





def _unflatten_optim_state(

    fsdp_param_info: FSDPParamInfo,

    flat_param_state: dict[str, Any],

    to_save: bool,

    shard_state: bool,

    cpu_offload: bool,

) -> list[dict[str, Any]]:

    

    assert not shard_state or to_save, (

        "If ``shard_state`` is True, ``to_save`` has to be True."

    )

    consolidated_state = _communicate_optim_state(

        fsdp_param_info,

        flat_param_state,

    )

    if to_save:

        unflat_param_state = _unflatten_communicated_optim_state(

            fsdp_param_info,

            consolidated_state,

            shard_state,

        )

        for optim_state in unflat_param_state:

                                                                                           

            if cpu_offload:

                for key in list(optim_state.keys()):

                    state = optim_state[key]

                    if not isinstance(state, torch.Tensor):

                        continue

                    optim_state[key] = state.cpu()

        return unflat_param_state

    else:

        return []





def _is_zero_dim_tensor(x: Any) -> bool:

    return torch.is_tensor(x) and x.dim() == 0





def _communicate_optim_state(

    fsdp_param_info: FSDPParamInfo,

    flat_param_state: dict[str, Any],

) -> _ConsolidatedOptimState:

    

    fsdp_state = fsdp_param_info.state

    flat_param = fsdp_param_info.handle.flat_param

    state = _ConsolidatedOptimState()

    tensor_state, zero_dim_tensor_state, non_tensor_state = (

        state.tensor_state,

        state.zero_dim_tensor_state,

        state.non_tensor_state,

    )



    for state_name, value in sorted_items(flat_param_state):

                                                                   

        if torch.is_tensor(value) and value.dim() > 0:

                                                                  

                                                                              

                                             

            if (

                fsdp_state.world_size == 1

                or fsdp_state.sharding_strategy == ShardingStrategy.NO_SHARD

            ):

                tensor_state[state_name] = value

                continue

            assert fsdp_state.compute_device is not None, (

                "compute_device has not been initialized"

            )

            if value.device.type != fsdp_state.compute_device.type:

                value = value.to(fsdp_state.compute_device)

                                                                   

                                                              

            buffer_size = flat_param._full_param_padded.size()                              

            tensor_buffer = value.new_zeros(*buffer_size)

            dist.all_gather_into_tensor(

                tensor_buffer, value, group=fsdp_state.process_group

            )

            fsdp_state._device_handle.synchronize()

            unpadded_numel = cast(

                nn.Parameter, flat_param._unpadded_unsharded_size

            ).numel()

            tensor_state[state_name] = tensor_buffer[:unpadded_numel]

                                                                            

                        

        else:

            if _is_zero_dim_tensor(value):

                zero_dim_tensor_state[state_name] = value.detach().clone()

            else:

                non_tensor_state[state_name] = value

    return state





def _unflatten_communicated_optim_state(

    fsdp_param_info: FSDPParamInfo,

    state: _ConsolidatedOptimState,

    shard_state: bool,

) -> list[dict[str, Any]]:

    

    fsdp_state = fsdp_param_info.state

    handle = fsdp_param_info.handle

    flat_param = handle.flat_param

    unflat_param_state: list[dict[str, Any]] = []

    flat_param_views: dict[str, Iterator] = {}

    num_unflat_params = flat_param._num_params

    tensor_state, zero_dim_tensor_state, non_tensor_state = (

        state.tensor_state,

        state.zero_dim_tensor_state,

        state.non_tensor_state,

    )



    for _ in range(num_unflat_params):

        unflat_state_param = {}

                                                                   

        for state_name, flat_tensor in sorted_items(tensor_state):

            views_generated = state_name in flat_param_views

            if not views_generated:

                views = handle._get_unflat_views(flat_tensor)

                flat_param_views[state_name] = views

            else:

                views = flat_param_views[state_name]

            optim_state: Union[torch.Tensor, ShardedTensor, DTensor] = next(views)

            if shard_state:

                osd_config = fsdp_state._optim_state_dict_config

                if getattr(osd_config, "_use_dtensor", False):

                    assert fsdp_state._device_mesh is not None

                    optim_state = _ext_chunk_dtensor(

                        optim_state,

                        fsdp_state.rank,

                        fsdp_state._device_mesh,

                        fsdp_state._fsdp_extension,

                    )

                else:

                    assert fsdp_state.process_group is not None

                    optim_state = _ext_chunk_tensor(

                        optim_state,

                        fsdp_state.rank,

                        fsdp_state.world_size,

                        fsdp_state._device_handle.device_count(),

                        fsdp_state.process_group,

                        fsdp_state._fsdp_extension,

                    )

            unflat_state_param[state_name] = optim_state



                                                                       

        unflat_state_param.update(sorted_items(zero_dim_tensor_state))

                                                            

        unflat_state_param.update(sorted_items(non_tensor_state))

        unflat_param_state.append(unflat_state_param)

    return unflat_param_state





def _broadcast_processed_state(

    fsdp_state: _FSDPState,

    optim_state: dict[str, Any],

    group: Optional[dist.ProcessGroup],

) -> dict[str, Any]:

    objects: list[Any] = [None]

    if dist.get_rank(group) == 0:

        objects[0] = tree_map_only(

            torch.Tensor,

            lambda v: v.cpu() if v.dim() == 0 else _PosDimTensorInfo(v.shape, v.dtype),                            

            optim_state,

        )

    dist.broadcast_object_list(objects, src=0, group=group)

    if dist.get_rank(group) == 0:

        return optim_state

    else:

        return objects[0]





def _broadcast_state(

    fsdp_state: _FSDPState, state: Any, group: Optional[dist.ProcessGroup]

) -> Any:

    if dist.get_rank(group) == 0:

        if not isinstance(state, torch.Tensor) or state.dim() == 0:

            return state

        tensor = state.to(fsdp_state.compute_device)

    else:

        if isinstance(state, torch.Tensor):

            assert state.dim() == 0, (

                "For non-zero ranks, a tensor state should have zero dimension, "

                "but got the state with shape {state.shape()}."

            )

            return state

        elif not isinstance(state, _PosDimTensorInfo):

            return state

        tensor = torch.zeros(

            state.shape, dtype=state.dtype, device=fsdp_state.compute_device

        )

    dist.broadcast(tensor, src=0, group=group)

    return tensor





def _shard_orig_param_state(

    fsdp_param_info: FSDPParamInfo,

    fqn: str,

    optim_state: dict[str, Any],

) -> dict[str, Any]:

    

    if not optim_state:

        return {}

    fsdp_state = fsdp_param_info.state

    flat_param = fsdp_param_info.handle.flat_param

    param_idx = fsdp_param_info.param_indices[fqn]

    shard_param_info = flat_param._shard_param_infos[param_idx]                              

    optim_state = _gather_state_dict(

        optim_state, pg=fsdp_state.process_group, device=fsdp_state.compute_device

    )

    if not shard_param_info.in_shard:

        return {}

                                  

    new_optim_state: dict[str, Any] = {}

    intra_param_start_idx = shard_param_info.intra_param_start_idx

    intra_param_end_idx = shard_param_info.intra_param_end_idx

    for state_name, value in optim_state.items():

        if (

            torch.is_tensor(value)

            and value.dim() > 0

            and fsdp_state.sharding_strategy != ShardingStrategy.NO_SHARD

        ):

            value = value.flatten()[

                intra_param_start_idx : intra_param_end_idx                          

                + 1

            ].clone()

        new_optim_state[state_name] = value

    return new_optim_state





def _flatten_optim_state_dict(

    optim_state_dict: dict[str, Any],

    model: nn.Module,

    use_orig_params: bool = False,

    optim: Optional[torch.optim.Optimizer] = None,

    rank0_only: bool = False,

    group: Optional[dist.ProcessGroup] = None,

) -> dict[str, Any]:

    

    SimpleProfiler.reset()



    unflat_osd = optim_state_dict

    if "state" not in unflat_osd and not rank0_only:

        raise ValueError(

            '`optim_state_dict` must have the keys "state"'

            "to be a valid optimizer state dict"

        )

    param_to_fqns = _get_param_to_fqns(model)

    fqn_to_fsdp_param_info = _get_fqn_to_fsdp_param_info(model)

    fsdp_state = next(iter(fqn_to_fsdp_param_info.values())).state



                                                                           

    if rank0_only:

        unflat_osd = _broadcast_processed_state(fsdp_state, unflat_osd, group=group)



                                

    flat_osd_state: dict[Union[_OptimStateKey, str], Any] = {}

    unflat_osd_state = unflat_osd["state"]

    all_state_keys = set(unflat_osd_state.keys())



    for param, fqns in param_to_fqns.items():

        fqn = fqns[0]

        if fqn not in unflat_osd_state:

            continue

        all_state_keys.difference_update(fqns)



        if rank0_only:

            for fqn in fqns:

                if not unflat_osd_state[fqn]:

                    continue

                for state_name in unflat_osd_state[fqn].keys():

                    unflat_osd_state[fqn][state_name] = _broadcast_state(

                        fsdp_state, unflat_osd_state[fqn][state_name], group=group

                    )

            fqn = fqns[0]

        if fqn in fqn_to_fsdp_param_info:

            fsdp_param_info = fqn_to_fsdp_param_info[fqn]

            if use_orig_params:

                with SimpleProfiler.profile(SimpleProfiler.Type.RESHARDING):

                    flat_state = _shard_orig_param_state(

                        fsdp_param_info,

                        fqn,

                        unflat_osd_state[fqn],

                    )

            else:

                flat_state = _flatten_optim_state(

                    fsdp_param_info,

                    unflat_osd_state,

                    fqns,

                )

            key = _OptimStateKey(tuple(fqns), True)

                                                                

                                                                              

                                

            if flat_state:

                flat_osd_state[key] = flat_state

            elif use_orig_params:

                assert len(fqns) == 1, (

                    f"use_orig_params is True but there are multiple FQNs, {fqns}."

                )

                if optim is not None:                                          

                    state = optim.state.get(param, None)                               

                    if state is not None:

                        flat_osd_state[key] = copy.deepcopy(state)

                    else:

                        warnings.warn(

                            f"optim_state[{key}] is not on rank{fsdp_state.rank}."

                        )



            else:

                raise RuntimeError(

                    f"The state of {key} is empty. This should happen when "

                    "use_orig_params=True."

                )

        else:                                              

            assert len(fqns) == 1

            key = _OptimStateKey(tuple(fqns), False)

            flat_osd_state[key] = copy.copy(unflat_osd_state[fqn])



        if rank0_only:

            for fqn in fqns:

                if not unflat_osd_state[fqn]:

                    continue

                for state_name, param_state in list(unflat_osd_state[fqn].items()):

                    if fsdp_state.rank > 0:

                                                                                      

                        del unflat_osd_state[fqn][state_name]

                    else:

                                                                                     

                                                  

                        unflat_osd_state[fqn][state_name] = param_state.cpu()



                                                                                

    for key in all_state_keys:

        user_state = unflat_osd_state[key]

        if isinstance(user_state, torch.Tensor) and rank0_only and use_orig_params:

            user_state = _broadcast_state(fsdp_state, user_state, group=group)

        flat_osd_state[key] = copy.copy(user_state)



    SimpleProfiler.dump_and_reset("FSDP _flatten_optim_state_dict() profiling: ")

                                                                      

                                                            

                                                       

    if "param_groups" in unflat_osd:

        flat_osd_param_groups = copy.deepcopy(unflat_osd["param_groups"])

        return {"state": flat_osd_state, "param_groups": flat_osd_param_groups}

    else:

        return {"state": flat_osd_state}





def _flatten_optim_state(

    fsdp_param_info: FSDPParamInfo,

    unflat_osd_state: dict[str, dict[str, Any]],

    unflat_param_names: list[str],

) -> dict[str, Any]:

    

    fsdp_state = fsdp_param_info.state

    handle = fsdp_param_info.handle

    flat_param = handle.flat_param

    num_unflat_params = len(unflat_param_names)

    assert num_unflat_params > 0, (

        "Expects at least one unflattened parameter corresponding to the flat parameter"

    )

    unflat_param_shapes = flat_param._shapes

    num_unflat_param_shapes = len(unflat_param_shapes)

    assert num_unflat_params == num_unflat_param_shapes, (

        f"Expects {num_unflat_params} shapes but got {num_unflat_param_shapes}"

    )



                                                                    

    has_state = [

        bool(unflat_param_name in unflat_osd_state)

        for unflat_param_name in unflat_param_names

    ]

                                                                               

                                                                         

    if not any(has_state):

        return {}                                

                                                                        

             

    unflat_param_states = [

        _gather_state_dict(

            unflat_osd_state[unflat_param_name],

            pg=fsdp_state.process_group,

            device=fsdp_state.compute_device,

        )

        if unflat_param_name in unflat_osd_state

        else None

        for unflat_param_name in unflat_param_names

    ]

                                                                     

    state_names = None

    for unflat_param_state in unflat_param_states:

        if unflat_param_state is None:

            continue

        if state_names is None:

            state_names = set(unflat_param_state.keys())

        else:

            if state_names != set(unflat_param_state.keys()):

                raise ValueError(

                    "Differing optimizer state names for the unflattened "

                    f"parameters: {unflat_param_names}"

                )

    assert state_names is not None



                       

    flat_state: dict[str, Optional[torch.Tensor]] = {}

    for state_name in state_names:

        state_values = [

            unflat_param_state[state_name] if unflat_param_state is not None else None

            for unflat_param_state in unflat_param_states

        ]

        non_none_state_values = [v for v in state_values if v is not None]

                                                      

        if not non_none_state_values:

            flat_state[state_name] = None

            continue

        are_pos_dim_tensors = are_zero_dim_tensors = are_non_tensors = True

        for v in non_none_state_values:

            are_pos_dim_tensors &= torch.is_tensor(v) and v.dim() > 0

            are_zero_dim_tensors &= _is_zero_dim_tensor(v)

            are_non_tensors &= not torch.is_tensor(v)

        types = {type(v) for v in non_none_state_values}

        if len(types) != 1 or not (

            are_pos_dim_tensors or are_zero_dim_tensors or are_non_tensors

        ):

            raise ValueError(

                f"Differing optimizer state types for state {state_name}, "

                f"values {non_none_state_values}, and unflattened parameter "

                f"names {unflat_param_names}"

            )

        if are_pos_dim_tensors:

            flat_tensor = _flatten_tensor_optim_state(

                state_name,

                state_values,                          

                unflat_param_names,

                unflat_param_shapes,

                handle,

            )

                                                                           

                   

            if (

                fsdp_state.world_size != 1

                and fsdp_state.sharding_strategy != ShardingStrategy.NO_SHARD

            ):

                sharded_flat_tensor, _ = FlatParamHandle._get_shard(

                    flat_tensor,

                    fsdp_state.rank,

                    fsdp_state.world_size,

                )

            else:

                sharded_flat_tensor = flat_tensor

            flat_state[state_name] = sharded_flat_tensor

        elif are_zero_dim_tensors:

            flat_state[state_name] = _flatten_zero_dim_tensor_optim_state(

                state_name,

                state_values,                          

                unflat_param_names,

            )

        else:

            assert are_non_tensors

            flat_state[state_name] = _flatten_non_tensor_optim_state(

                state_name,

                state_values,

                unflat_param_names,

            )



    return flat_state





def _flatten_tensor_optim_state(

    state_name: str,

    pos_dim_tensors: list[torch.Tensor],

    unflat_param_names: list[str],

    unflat_param_shapes: Sequence[torch.Size],

    handle: FlatParamHandle,

) -> torch.Tensor:

    

    flat_param = handle.flat_param

    non_none_tensors = [t for t in pos_dim_tensors if t is not None]

                                                    

    dtypes = {t.dtype for t in non_none_tensors}

    if len(dtypes) != 1:

        raise ValueError(

            "All unflattened parameters comprising a single flat "

            "parameter must have positive-dimension tensor state with the "

            f"same dtype but got dtypes {dtypes} for state {state_name} and "

            f"unflattened parameter names {unflat_param_names}"

        )

    dtype = next(iter(dtypes))

                                                                

    for tensor, shape in zip(pos_dim_tensors, unflat_param_shapes):

        if tensor is None and len(shape) == 0:

            raise ValueError("Flattening a zero-dimension parameter is not supported")

        elif tensor is not None and tensor.shape != shape:

            raise ValueError(

                "Tensor optimizer state does not have same shape as its "

                f"parameter: {tensor.shape} {shape}"

            )

                                                                          

                                                                  

                                                                            

                

    cpu_device = torch.device("cpu")

    tensors_to_flatten = [

        torch.flatten(state_value.to(cpu_device))

        if state_value is not None

        else torch.flatten(

            torch.zeros(

                size=shape,

                dtype=dtype,

                device=cpu_device,

            )

        )

        for state_value, shape in zip(pos_dim_tensors, unflat_param_shapes)

    ]

    flat_tensor = handle.flatten_tensors(tensors_to_flatten, handle._aligned_numel)

    flat_param_shape = flat_param._unpadded_unsharded_size                              

    assert flat_tensor.shape == flat_param_shape, (

        f"tensor optim state: {flat_tensor.shape} flat parameter: {flat_param_shape}"

    )

    return flat_tensor





def _flatten_zero_dim_tensor_optim_state(

    state_name: str,

    zero_dim_tensors: list[torch.Tensor],

    unflat_param_names: list[str],

) -> torch.Tensor:

    

    non_none_tensors = [t for t in zero_dim_tensors if t is not None]

                                                    

    values_set = {t.item() if t is not None else None for t in zero_dim_tensors}

    dtypes = {t.dtype if t is not None else None for t in zero_dim_tensors}

    if (

        len(non_none_tensors) != len(zero_dim_tensors)

        or len(values_set) != 1

        or len(dtypes) != 1

    ):

        raise ValueError(

            "All unflattened parameters comprising a single flat "

            "parameter must have scalar state with the same value and dtype "

            f"but got values {values_set} and dtypes {dtypes} for state "

            f"{state_name} and unflattened parameter names "

            f"{unflat_param_names}"

        )

    value = next(iter(values_set))

    dtype = next(iter(dtypes))

    return torch.tensor(value, dtype=dtype, device=torch.device("cpu"))





def _flatten_non_tensor_optim_state(

    state_name: str,

    non_tensors: list[Any],

    unflat_param_names: list[str],

) -> Any:

    

    non_none_non_tensors = [nt for nt in non_tensors if nt is not None]

                                                                      

    non_tensor_set = set(non_tensors)

    if len(non_none_non_tensors) != len(non_tensors) or len(non_tensor_set) != 1:

        raise ValueError(

            "All unflattened parameters comprising a single flat "

            "parameter must have scalar state with the same value and dtype "

            f"but got values {non_tensor_set} for state {state_name} and  "

            f"unflattened parameter names {unflat_param_names}"

        )

    non_tensor = next(iter(non_tensor_set))

    return non_tensor





def _rekey_sharded_optim_state_dict(

    sharded_osd: dict[str, Any],

    model: nn.Module,

    optim: torch.optim.Optimizer,

    optim_input: Optional[

        Union[

            list[dict[str, Any]],

            Iterable[nn.Parameter],

        ]

    ],

    using_optim_input: bool,

    is_named_optimizer: bool = False,

) -> dict[str, Any]:

    

    param_to_fqns = _get_param_to_fqns(model)

    flat_param_to_fqn = _get_flat_param_to_fqn(model)

    param_to_param_key: dict[nn.Parameter, Union[int, str]] = cast(

        dict[nn.Parameter, Union[int, str]],

        (

            _get_param_to_param_id_from_optim_input(model, optim_input)

            if using_optim_input

            else _get_param_to_param_key(

                optim, model, is_named_optimizer, param_to_fqns, flat_param_to_fqn

            )

        ),

    )

                                                             

                                                                              

                             

    assert len(param_to_param_key) <= len(param_to_fqns)



    unflat_param_names_to_flat_param_key: dict[

        tuple[str, ...], Union[int, str]

    ] = {}               

    unflat_param_name_to_flat_param_key: dict[

        str, Union[int, str]

    ] = {}                      

    for param, unflat_param_names in param_to_fqns.items():

        if param not in param_to_param_key:

                                                            

            continue

        flat_param_key = param_to_param_key[param]

        unflat_param_names_to_flat_param_key[tuple(unflat_param_names)] = flat_param_key

        for unflat_param_name in unflat_param_names:

            unflat_param_name_to_flat_param_key[unflat_param_name] = flat_param_key



    sharded_osd_state = sharded_osd["state"]

    rekeyed_osd_state: dict[Union[str, int], Any] = {}

    for key, param_state in sharded_osd_state.items():

        if isinstance(key, str):

            rekeyed_osd_state[key] = param_state

            continue

        flat_param_key = unflat_param_names_to_flat_param_key.get(

            key.unflat_param_names, key.unflat_param_names

        )

        rekeyed_osd_state[flat_param_key] = param_state



                                                           

    if "param_groups" in sharded_osd:

        rekeyed_osd_param_groups: list[dict[str, Any]] = []

        for unflat_param_group in sharded_osd["param_groups"]:

            flat_param_group = copy.deepcopy(unflat_param_group)

            flat_param_keys = sorted(

                {

                    unflat_param_name_to_flat_param_key[unflat_param_name]

                    for unflat_param_name in unflat_param_group["params"]

                }

            )

            flat_param_group["params"] = flat_param_keys

            rekeyed_osd_param_groups.append(flat_param_group)

        return {"state": rekeyed_osd_state, "param_groups": rekeyed_osd_param_groups}

    else:

        return {"state": rekeyed_osd_state}





def _get_param_id_to_param_from_optim_input(

    model: nn.Module,

    optim_input: Optional[

        Union[

            list[dict[str, Any]],

            Iterable[nn.Parameter],

        ]

    ] = None,

) -> dict[int, nn.Parameter]:

    

                                                                               

                                       

    if optim_input is None:

        return dict(enumerate(model.parameters()))

    try:

        params = cast(list[nn.Parameter], list(optim_input))

    except TypeError as e:

        raise TypeError(

            "Optimizer input should be an iterable of Tensors or dicts, "

            f"but got {optim_input}"

        ) from e

    if len(params) == 0:

        raise ValueError("Optimizer input should not be empty")



                                                                         

    all_tensors = True

    all_dicts = True

    for param in params:

        all_tensors &= isinstance(param, torch.Tensor)

        all_dicts &= isinstance(param, dict)

    if not all_tensors and not all_dicts:

        raise TypeError("Optimizer input should be an iterable of Tensors or dicts")

    if all_tensors:

        return dict(enumerate(params))

    assert all_dicts

    param_id_to_param: list[nn.Parameter] = []

    for param_group in params:

        has_params_key = "params" in param_group                          

        assert has_params_key, (

            'A parameter group should map "params" to a list of the '

            "parameters in the group"

        )

                                                                        

                 

        param_id_to_param.extend(param_group["params"])                       

    return dict(enumerate(param_id_to_param))





def _get_flat_param_to_fqn(model: torch.nn.Module) -> dict[FlatParameter, str]:

    



    def module_fn(module, prefix, tree_level, flat_param_to_fqn):

        for param_name, param in _named_parameters_with_duplicates(

            module, recurse=False

        ):

            if not isinstance(param, FlatParameter):

                continue

            fqn = clean_tensor_name(prefix + param_name)

            flat_param_to_fqn[param] = fqn



    def return_fn(flat_param_to_fqn):

        return flat_param_to_fqn



    flat_param_to_fqn_ret: dict[FlatParameter, str] = {}

    return _apply_to_modules(

        model,

        module_fn,

        return_fn,

        [fqn for fqn, _ in _named_parameters_with_duplicates(model)],

        flat_param_to_fqn_ret,

    )





def _get_param_key_to_param(

    optim: torch.optim.Optimizer,

    model: Optional[nn.Module] = None,

    is_named_optimizer: bool = False,

    param_to_fqns: Optional[dict[nn.Parameter, list[str]]] = None,

    flat_param_to_fqn: Optional[dict[FlatParameter, str]] = None,

) -> dict[Union[int, str], nn.Parameter]:

    

    clean_fqn_to_curr_fqn: dict[str, str] = {}

    if is_named_optimizer:

        assert param_to_fqns is not None and flat_param_to_fqn is not None, (

            "The optimizer is a NamedOptimizer, `param_to_fqns` must not be None."

        )

        assert model is not None

        for key, _ in _named_parameters_with_duplicates(model):

            clean_fqn_to_curr_fqn[clean_tensor_name(key)] = key



    param_key_to_param: dict[Union[str, int], nn.Parameter] = {}

    pid = 0

    for param_group in optim.param_groups:

        if is_named_optimizer:

            for param in param_group["params"]:

                assert flat_param_to_fqn is not None

                if param in flat_param_to_fqn:

                                        

                    key = flat_param_to_fqn[param]

                else:

                    assert param_to_fqns is not None

                                          

                    assert len(param_to_fqns[param]) == 1

                    key = param_to_fqns[param][0]

                try:

                    key = clean_fqn_to_curr_fqn[key]

                except KeyError as e:

                    raise KeyError(

                        f"Can't find {key} from {list(clean_fqn_to_curr_fqn.keys())}."

                    ) from e

                param_key_to_param[key] = param

        else:

            for param in param_group["params"]:

                param_key_to_param[pid] = param

                pid += 1



    return param_key_to_param





def _get_param_to_param_key(

    optim: torch.optim.Optimizer,

    model: Optional[nn.Module] = None,

    is_named_optimizer: bool = False,

    param_to_fqns: Optional[dict[nn.Parameter, list[str]]] = None,

    flat_param_to_fqn: Optional[dict[FlatParameter, str]] = None,

) -> dict[nn.Parameter, Union[int, str]]:

    

    param_id_to_param = _get_param_key_to_param(

        optim, model, is_named_optimizer, param_to_fqns, flat_param_to_fqn

    )

    return {param: param_id for param_id, param in param_id_to_param.items()}





def _get_param_to_param_id_from_optim_input(

    model: nn.Module,

    optim_input: Optional[

        Union[

            list[dict[str, Any]],

            Iterable[nn.Parameter],

        ]

    ] = None,

) -> dict[nn.Parameter, int]:

    

    param_id_to_param = _get_param_id_to_param_from_optim_input(model, optim_input)

    return {param: param_id for param_id, param in param_id_to_param.items()}





def _check_missing_keys_on_rank(

    r0_optim_state_keys: list[_OptimStateKey],

    optim_state_key_to_param_key: dict[_OptimStateKey, Union[str, int]],

    param_key_to_param: dict[Union[str, int], nn.Parameter],

    group: Optional[dist.ProcessGroup],

) -> None:

                                                                        

                        

    missing_keys: list[_OptimStateKey] = []

    for r0_optim_state_key in r0_optim_state_keys:

        if r0_optim_state_key not in optim_state_key_to_param_key:

                                                                         

                              

            missing_keys.append(r0_optim_state_key)

            continue

        param_key = optim_state_key_to_param_key[r0_optim_state_key]

        if isinstance(param_key, int):

            assert param_key >= 0 and param_key < len(param_key_to_param), (

                "Check the `param_key_to_param` construction"

            )

                                                                          

    device = _get_pg_default_device(group)

    num_missing = torch.tensor([len(missing_keys)], dtype=torch.int32, device=device)

    dist.all_reduce(num_missing, group=group)

    if num_missing.item() > 0:

        obj_list = [None for _ in range(dist.get_world_size(group))]

        dist.all_gather_object(obj_list, missing_keys, group=group)

        error_msg = (

            "FSDP currently requires each rank to have at least the "

            "optimizer states needed by rank 0's optimizer but some ranks "

            "are missing some of those states"

        )

        for rank, keys in enumerate(obj_list):

            keys = cast(list[_OptimStateKey], keys)

            if len(keys) > 0:

                error_msg += (

                    f"\nRank {rank} is missing states for the parameters: "

                    f"{[key.unflat_param_names for key in keys]}"

                )

        raise RuntimeError(error_msg)





def _map_param_key_to_optim_keys(

    optim_state_dict: dict[str, Any],

    group: Optional[dist.ProcessGroup],

    param_key_to_param: dict[Union[int, str], nn.Parameter],

    param_to_fqns: dict[nn.Parameter, list[str]],

    fqn_to_fsdp_param_info: dict[str, FSDPParamInfo],

    merge_keys: bool = False,

) -> tuple[list[_OptimStateKey], dict[_OptimStateKey, Union[int, str]]]:

    

    rank = dist.get_rank(group)

    optim_state_key_to_param_key: dict[_OptimStateKey, Union[int, str]] = {}         

    all_optim_state_keys: list[_OptimStateKey] = []



    for param_key, param in param_key_to_param.items():

                                                                         

                                                                  

        if param_key not in optim_state_dict["state"]:

            continue

        fqns = param_to_fqns[param]

        is_fsdp_managed = isinstance(param, FlatParameter)

        if is_fsdp_managed:

            assert fqns[0] in fqn_to_fsdp_param_info, (

                fqns[0],

                list(fqn_to_fsdp_param_info.keys()),

            )

        is_fsdp_managed = fqns[0] in fqn_to_fsdp_param_info

        optim_state_key = _OptimStateKey(

            unflat_param_names=tuple(fqns),

            is_fsdp_managed=is_fsdp_managed,

        )

        if rank == 0 or merge_keys:

            all_optim_state_keys.append(optim_state_key)

        optim_state_key_to_param_key[optim_state_key] = param_key



    if merge_keys:

        all_keys: list[list[_OptimStateKey]] = [

            [] for _ in range(dist.get_world_size(group))

        ]

        dist.all_gather_object(all_keys, all_optim_state_keys, group=group)

        merge_all_optim_state_keys = [*chain.from_iterable(all_keys)]

        all_optim_state_keys = sorted(set(merge_all_optim_state_keys))

    else:

        key_obj_list: list[Optional[list[_OptimStateKey]]] = (

            [all_optim_state_keys] if rank == 0 else [None]

        )

        dist.broadcast_object_list(key_obj_list, src=0, group=group)

        assert key_obj_list[0] is not None

        all_optim_state_keys = key_obj_list[0]

        _check_missing_keys_on_rank(

            all_optim_state_keys,

            optim_state_key_to_param_key,

            param_key_to_param,

            group,

        )



    return all_optim_state_keys, optim_state_key_to_param_key





def _unflatten_param_groups(

    state_dict: dict[str, Any],

    param_key_to_param: dict[Union[int, str], nn.Parameter],

    param_to_fqns: dict[nn.Parameter, list[str]],

) -> list[dict[str, Any]]:

    param_groups: list[dict[str, Any]] = []

    for flat_param_group in state_dict["param_groups"]:

        unflat_param_group = copy.deepcopy(flat_param_group)

        param_group_params = [

            param_key_to_param[flat_param_key]

            for flat_param_key in flat_param_group["params"]

        ]

        nested_unflat_param_names = [

            param_to_fqns[param] for param in param_group_params

        ]

        unflat_param_group["params"] = [

            *chain.from_iterable(nested_unflat_param_names)

        ]                             

        param_groups.append(unflat_param_group)

    return param_groups





def _is_named_optimizer(optim_state_dict: dict[str, Any]) -> bool:

    

    state = optim_state_dict.get("state", None)

    if not state:

                                                                       

                                                  

        return False

    try:

        key = next(iter(state.keys()))

    except Exception as e:

        raise Exception(optim_state_dict) from e                

    return isinstance(key, str)





@dataclass

class StateInfo:

                                                                        

    tensors: dict[str, _PosDimTensorInfo]

    scalar_tensors: dict[str, torch.Tensor]

    non_tensors: dict[str, Any]





def _allgather_state_info(

    fsdp_state: _FSDPState,

    input_states: dict[str, Any],

) -> list[dict[str, StateInfo]]:

    



    processed_state_dict: dict[str, StateInfo] = {}

    gathered_state_info: list[dict[str, StateInfo]] = [

        {} for _ in range(fsdp_state.world_size)

    ]



    for fqn, optim_state in input_states.items():

                                                                                    

        processed_state = StateInfo({}, {}, {})

        for state_name, value in sorted_items(optim_state):

            if torch.is_tensor(value):

                if value.dim() == 0:

                                                   

                    processed_state.scalar_tensors[state_name] = value.cpu()

                else:

                    processed_state.tensors[state_name] = _PosDimTensorInfo(

                        value.shape, value.dtype

                    )

            else:

                processed_state.non_tensors[state_name] = value

        processed_state_dict[fqn] = processed_state

    dist.all_gather_object(

        gathered_state_info,

        processed_state_dict,

        group=fsdp_state.process_group,

    )

    return gathered_state_info





def _convert_all_state_info(

    fsdp_param_info: FSDPParamInfo,

    gathered_state_info: list[dict[str, StateInfo]],

    input_states: dict[str, Any],

    output_states: dict[str, dict[str, Any]],

) -> tuple[Optional[torch.dtype], dict[str, list[Optional[torch.Tensor]]]]:

    



    state_buffers: dict[str, list[Optional[torch.Tensor]]] = {}



    for fqn, gathered_state in output_states.items():

        state_info = [s[fqn] for s in gathered_state_info]

        all_tensor_states = sorted(

            {n for state in state_info for n in state.tensors.keys()}

        )

        empty_ranks: set[int] = set()

        dtype: Optional[torch.dtype] = None

                                                                          

                              

        for state_name in all_tensor_states:

            numels = []

            _empty_ranks: set[int] = set()

            for rank, object_state in enumerate(state_info):

                numels.append(0)

                info = object_state.tensors.get(state_name, None)

                if info is not None:

                    numels[-1] = info.shape.numel()

                    if not dtype:

                        dtype = info.dtype

                    else:

                        assert dtype == info.dtype

                if numels[-1] == 0:

                    _empty_ranks.add(rank)



            assert not empty_ranks or empty_ranks == _empty_ranks

            empty_ranks = _empty_ranks

            if state_name not in state_buffers:

                state_buffers[state_name] = [

                    None for _ in fsdp_param_info.param_indices

                ]

            local_state = input_states[fqn].get(state_name, None)

                                                                             

                                                                               

                               

            if local_state is not None:

                local_state = local_state.to(fsdp_param_info.state.compute_device)

            state_buffers[state_name][fsdp_param_info.param_indices[fqn]] = local_state



                                                                          

                                                                             

                                         

        for rank, object_state in enumerate(state_info):

            if rank in empty_ranks:

                continue

            for name, non_tensor_value in object_state.non_tensors.items():

                curr_non_tensor_value = gathered_state.get(name, None)

                assert (

                    curr_non_tensor_value is None

                    or curr_non_tensor_value == non_tensor_value

                ), (

                    f"Rank {rank} has different values for {name}: {non_tensor_value}."

                    + f" Other ranks: {curr_non_tensor_value}"

                )

                gathered_state[name] = non_tensor_value



            for name, scalar_tensor_value in object_state.scalar_tensors.items():

                curr_scalar_tensor_value = gathered_state.get(name, None)

                assert curr_scalar_tensor_value is None or torch.equal(

                    scalar_tensor_value, curr_scalar_tensor_value

                ), (

                    f"Rank {rank} has different values for {name}: {scalar_tensor_value}."

                    + f" Other ranks: {curr_scalar_tensor_value}"

                )

                gathered_state[name] = scalar_tensor_value



    return dtype, state_buffers                                    





def _unflatten_orig_param_states(

    fsdp_param_info: FSDPParamInfo,

    output_states: dict[str, dict[str, Any]],

    state_name: str,

    shard_state: bool,

    to_save: bool,

    cpu_offload: bool,

) -> None:

    

    if not to_save:

        return

    flat_param = fsdp_param_info.handle.flat_param

    fsdp_state = fsdp_param_info.state

    for fqn, gathered_state in output_states.items():

        value = gathered_state[state_name]

        param_idx = fsdp_param_info.param_indices[fqn]



                                                                               

        if isinstance(value, DTensor):

            placement = value.placements[0]

                                                                                                

                                                                                            

            if placement != Replicate():

                placement_dim = placement.dim                              

                value.redistribute(placements=(Replicate(),))

                reshape_size = list(flat_param._shapes[param_idx])

                reshape_size[placement_dim] *= value.device_mesh.size(0)

                reshape_size = torch.Size(reshape_size)

                value = value.reshape(reshape_size)

                                                                               

            else:

                value = value.reshape(flat_param._shapes[param_idx])

        else:

                                                                                         

            value = value.reshape(flat_param._shapes[param_idx])



        if shard_state:

            osd_config = fsdp_state._optim_state_dict_config

            if getattr(osd_config, "_use_dtensor", False):

                assert fsdp_state._device_mesh is not None

                value = _ext_chunk_dtensor(

                    value,

                    fsdp_state.rank,

                    fsdp_state._device_mesh,

                    fsdp_state._fsdp_extension,

                )

            else:

                assert fsdp_state.process_group is not None

                value = _ext_chunk_tensor(

                    value,

                    fsdp_state.rank,

                    fsdp_state.world_size,

                    fsdp_state._device_handle.device_count(),

                    fsdp_state.process_group,

                    fsdp_state._fsdp_extension,

                )

        elif not cpu_offload:

            with SimpleProfiler.profile("clone"):

                value = value.detach().clone()



        if cpu_offload:

            with SimpleProfiler.profile(SimpleProfiler.Type.D2H):

                value = value.cpu()

        gathered_state[state_name] = value





def _allgather_orig_param_states(

    fsdp_param_info: FSDPParamInfo,

    gathered_state_info: list[dict[str, StateInfo]],

    input_states: dict[str, Any],

    shard_state: bool,

    to_save: bool,

    cpu_offload: bool,

) -> dict[str, dict[str, Any]]:

    

    fsdp_state = fsdp_param_info.state

    if fsdp_state.rank == 0 and dist.get_debug_level() == dist.DebugLevel.DETAIL:

        logger.info(

            "Memory Summary before calling to _allgather_orig_param_states %s",

            fsdp_state._device_handle.memory_summary(),

        )



    output_states: dict[str, dict[str, Any]] = {fqn: {} for fqn in input_states.keys()}



    dtype, state_buffers = _convert_all_state_info(

        fsdp_param_info, gathered_state_info, input_states, output_states

    )



    if len(state_buffers) == 0:

        return output_states



    has_state_params: list[bool] = [

        True if fqn in output_states else False

        for fqn, idx in fsdp_param_info.param_indices.items()

    ]



                                                                                   

                                                                                

                                

                                                                                

                                                                                 

                                       

                                                                                

                            

    flat_param = fsdp_param_info.handle.flat_param

    empty_func = functools.partial(

        torch.empty, dtype=dtype, device=fsdp_state.compute_device

    )

    gathered_tensor = empty_func(flat_param._padded_unsharded_size)

                                                                      

    fsdp_state._device_handle.synchronize()

    for state_name, buffers in state_buffers.items():

        local_buffers: list[torch.Tensor] = []

        begin = fsdp_state.rank * flat_param._sharded_size.numel()

                           

        end = begin + flat_param._sharded_size.numel() - 1

                                                                            

        mem_offset, param_idx = 0, 0

        for numel, is_padding in zip(

            flat_param._numels_with_padding, flat_param._is_padding_mask

        ):

            frozen_and_no_state = not is_padding and (

                not fsdp_param_info.param_requires_grad[param_idx]

                and not has_state_params[param_idx]

            )



            if is_padding or frozen_and_no_state:

                                                                                

                                                                            

                                                                    



                padding_begin, padding_end = mem_offset, mem_offset + numel - 1

                if padding_begin <= begin <= padding_end:

                                                                                 

                                                                                

                    padding_len = (

                        padding_end - begin + 1

                        if end >= padding_end

                        else end - begin + 1

                    )

                elif padding_begin <= end <= padding_end:

                                                                               

                                                                                

                    padding_len = (

                        end - padding_begin + 1

                        if begin <= padding_begin

                        else end - begin + 1

                    )

                elif begin < padding_begin <= padding_end < end:

                                                                             

                            

                    padding_len = numel

                else:

                    padding_len = 0

                if padding_len:

                    local_buffers.append(empty_func(padding_len))



            if not is_padding:

                                                                             

                                                                              

                                                                            



                                                                                 

                                                                               

                                                                               

                                       

                                                                            

                                                                             

                                                                           

                                     

                if buffers[param_idx] is not None:

                    local_buffers.append(cast(torch.Tensor, buffers[param_idx]))

                param_idx += 1



            mem_offset += numel



        shard_numel_padded = flat_param._sharded_size.numel() - (

            sum(t.numel() for t in local_buffers)

        )



        assert flat_param._shard_numel_padded == shard_numel_padded, (

            "Manually calculated _sharded_numel_padded is incorrect. "

            f"_shard_numel_padded={flat_param._shard_numel_padded}, "

            f"shard_numel_padded={shard_numel_padded}, "

            f"_sharded_size.numel={flat_param._sharded_size.numel()}, "

            f"_numels_with_padding={flat_param._numels_with_padding}, "

            f"begin={begin}, end={end},"

        )

        if shard_numel_padded > 0:

                                       

            local_buffers.append(empty_func(shard_numel_padded))

        local_shard = torch.cat(local_buffers)

        assert local_shard.numel() * fsdp_state.world_size == gathered_tensor.numel(), (

            "The size of local shard times the world size should equal to the "

            "gathered tensor size. The inconsistency may be from a bug of "

            "FlatParameter's metadata or the reconstruction logic in optimizer "

            "state dict."

        )

        fsdp_state._device_handle.synchronize()

        with SimpleProfiler.profile(SimpleProfiler.Type.ALLGATHER):

            dist.all_gather_into_tensor(

                gathered_tensor, local_shard, group=fsdp_state.process_group

            )

                                                                              

            fsdp_state._device_handle.synchronize()



        unpadded_tensor = gathered_tensor[: flat_param._unpadded_unsharded_size.numel()]

        flat_param_handle = fsdp_param_info.handle

        orig_states = flat_param_handle._get_unflat_views_aligned(unpadded_tensor)

        assert len(orig_states) == len(fsdp_param_info.param_indices), (

            "The number of parameters from FlatParameter is not consistent to "

            "the number of states used by optimizer state dict reconstruction "

            "logic."

        )

        for fqn, idx in fsdp_param_info.param_indices.items():

            if fsdp_param_info.param_requires_grad[idx] or fqn in output_states:

                output_states[fqn][state_name] = orig_states[idx]



        _unflatten_orig_param_states(

            fsdp_param_info,

            output_states,

            state_name,

            shard_state,

            to_save,

            cpu_offload,

        )



    del gathered_tensor

    return output_states





def _gather_all_orig_param_state(

    fsdp_param_info: FSDPParamInfo,

    input_states: dict[str, Any],

    shard_state: bool,

    to_save: bool,

    cpu_offload: bool,

) -> dict[str, Any]:

    

    fsdp_state = fsdp_param_info.state

    if (

        fsdp_state.world_size == 1

        or fsdp_state.sharding_strategy == ShardingStrategy.NO_SHARD

    ):

        return input_states if to_save else {}



    with SimpleProfiler.profile(SimpleProfiler.Type.RESHARDING):

        with SimpleProfiler.profile(SimpleProfiler.Type.ALLGATHER_OBJ):

            gathered_state_info = _allgather_state_info(fsdp_state, input_states)

        output_states = _allgather_orig_param_states(

            fsdp_param_info,

            gathered_state_info,

            input_states,

            shard_state,

            to_save,

            cpu_offload,

        )

    if to_save:

        for key, idx in fsdp_param_info.param_indices.items():

            if key in output_states:

                continue

            if not fsdp_param_info.param_requires_grad[idx]:

                continue



            raise RuntimeError(

                f"{key} is not in the output state. "

                "The FSDPParamInfo has the param keys "

                f"{sorted(fsdp_param_info.param_indices.keys())} while "

                "the output_states has the param keys "

                f"{sorted(output_states.keys())}."

            )

        return output_states

    else:

        return {}





def _convert_state_with_orig_params(

    all_optim_state_keys: list[_OptimStateKey],

    optim_state_key_to_param_key: dict[_OptimStateKey, Union[int, str]],

    fqn_to_fsdp_param_info: dict[str, FSDPParamInfo],

    optim_state_dict: dict[Union[str, int], Any],

    to_save: bool,

    shard_state: bool,

    cpu_offload: bool = True,

) -> dict[str, Any]:

    fsdp_osd_state: dict[str, Any] = {}

                                                                                 

                                                                                

                                                                                 

                                                           

    all_states: dict[int, dict[str, Any]] = {}

                                                                               

                  

    for optim_state_key in all_optim_state_keys:

        param_key: Union[str, int, None] = optim_state_key_to_param_key.get(

            optim_state_key, None

        )



        if param_key is None and not optim_state_key.is_fsdp_managed:

            continue



        if optim_state_key.is_fsdp_managed:

            fqn = optim_state_key.unflat_param_names[0]

            fsdp_param_info = fqn_to_fsdp_param_info.get(fqn, None)

            if fsdp_param_info is None:

                                                                            

                                                                         

                              



                                                                          

                                        

                continue

            state = {} if param_key is None else optim_state_dict[param_key]

            if id(fsdp_param_info) not in all_states:

                all_states[id(fsdp_param_info)] = {}

            all_states[id(fsdp_param_info)][fqn] = state



        elif to_save:

            assert len(optim_state_key.unflat_param_names) == 1

            unflat_param_name = optim_state_key.unflat_param_names[0]

            with SimpleProfiler.profile("none_fsdp_managed_copy"):

                param_key = cast(Union[str, int], param_key)

                fsdp_osd_state[unflat_param_name] = copy.copy(

                    optim_state_dict[param_key]

                )

                if cpu_offload:

                    for state_name, value in sorted_items(

                        fsdp_osd_state[unflat_param_name]

                    ):

                        if not torch.is_tensor(value):

                            continue

                        fsdp_osd_state[unflat_param_name][state_name] = value.cpu()



                                                                               

                                                         

    for _all_states in all_states.values():

        fqn = next(iter(_all_states.keys()))

        fsdp_param_info = fqn_to_fsdp_param_info[fqn]

        assert len(fsdp_param_info.param_requires_grad) > 0, (

            "With use_orig_params, FSDPParamInfo should have requires_grad "

            "information. However, the length is zero."

        )

        for key, idx in fsdp_param_info.param_indices.items():

            if key in _all_states:

                continue

            if not fsdp_param_info.param_requires_grad[idx]:

                continue

            raise RuntimeError(

                f"{key} is not in the optimizer state. "

                "The FSDPParamInfo has the param keys "

                f"{sorted(fsdp_param_info.param_indices.keys())} while "

                "the optimizer has the param keys "

                f"{sorted(_all_states.keys())}."

            )

        fsdp_osd_state.update(

            _gather_all_orig_param_state(

                fsdp_param_info,

                _all_states,

                shard_state,

                to_save,

                cpu_offload,

            )

        )



    return fsdp_osd_state





def _convert_state_with_flat_params(

    all_optim_state_keys: list[_OptimStateKey],

    optim_state_key_to_param_key: dict[_OptimStateKey, Union[int, str]],

    fqn_to_fsdp_param_info: dict[str, FSDPParamInfo],

    optim_state_dict: dict[Union[str, int], Any],

    to_save: bool,

    shard_state: bool,

    cpu_offload: bool = True,

) -> dict[str, Any]:

    fsdp_osd_state: dict[str, Any] = {}

                                                                               

                  

    for optim_state_key in all_optim_state_keys:

        param_key: Union[str, int, None] = optim_state_key_to_param_key.get(

            optim_state_key, None

        )



        assert param_key is not None, (

            "If use_orig_params is False, we must be able to find the "

            f"corresponding param id. {optim_state_key} {param_key}"

        )



        if optim_state_key.is_fsdp_managed:

                                                                             

                                                                               

                                                       

            fqn = optim_state_key.unflat_param_names[0]

            fsdp_param_info = fqn_to_fsdp_param_info[fqn]

            unflat_state = _unflatten_optim_state(

                fsdp_param_info,

                optim_state_dict[param_key],

                to_save,

                shard_state,

                cpu_offload,

            )

            if to_save:

                assert len(unflat_state) == len(optim_state_key.unflat_param_names)

                fsdp_osd_state.update(

                    zip(

                        optim_state_key.unflat_param_names,

                        unflat_state,

                    )

                )

        elif to_save:

            assert len(optim_state_key.unflat_param_names) == 1

            unflat_param_name = optim_state_key.unflat_param_names[0]

            fsdp_osd_state[unflat_param_name] = copy.copy(optim_state_dict[param_key])

            if cpu_offload:

                for state_name, value in sorted_items(

                    fsdp_osd_state[unflat_param_name]

                ):

                    if not torch.is_tensor(value):

                        continue

                    fsdp_osd_state[unflat_param_name][state_name] = value.cpu()



    return fsdp_osd_state





@torch.no_grad()

def _optim_state_dict(

    model: nn.Module,

    optim: torch.optim.Optimizer,

    optim_state_dict: dict[str, Any],

    optim_input: Optional[

        Union[

            list[dict[str, Any]],

            Iterable[nn.Parameter],

        ]

    ],

    rank0_only: bool,

    shard_state: bool,

    group: Optional[dist.ProcessGroup],

    using_optim_input: bool,

    use_orig_params: bool = False,

    cpu_offload: bool = True,

) -> dict[str, Any]:

    

    SimpleProfiler.reset()

    cm = ExitStack()

    cm.enter_context(SimpleProfiler.profile(SimpleProfiler.Type.ALL))

    _reset_flat_param_grad_info_if_needed(traversal_utils._get_fsdp_handles(model))

    to_save = not rank0_only or dist.get_rank(group) == 0 or shard_state



    with SimpleProfiler.profile("preprocessing"):

        param_to_fqns = _get_param_to_fqns(model)

        flat_param_to_fqn = _get_flat_param_to_fqn(model)

        is_named_optimizer = _is_named_optimizer(optim_state_dict)



        param_key_to_param = cast(

            dict[Union[int, str], nn.Parameter],

            (

                _get_param_id_to_param_from_optim_input(model, optim_input)

                if using_optim_input

                else _get_param_key_to_param(

                    optim, model, is_named_optimizer, param_to_fqns, flat_param_to_fqn

                )

            ),

        )

        fqn_to_fsdp_param_info = _get_fqn_to_fsdp_param_info(model)



    with SimpleProfiler.profile("preprocessing_with_comm"):

        (

            all_optim_state_keys,

            optim_state_key_to_param_key,

        ) = _map_param_key_to_optim_keys(

            optim_state_dict,

            group,

            param_key_to_param,

            param_to_fqns,

            fqn_to_fsdp_param_info,

            merge_keys=use_orig_params,

        )



    with SimpleProfiler.profile("state_converting"):

        convert_fn = (

            _convert_state_with_orig_params

            if use_orig_params

            else _convert_state_with_flat_params

        )

        fsdp_osd_state = convert_fn(

            all_optim_state_keys,

            optim_state_key_to_param_key,

            fqn_to_fsdp_param_info,

            optim_state_dict["state"],

            to_save,

            shard_state,

            cpu_offload,

        )



                                                                                    

                                 

    if not to_save:

        return {}



    fsdp_osd: dict[str, Any] = {"state": fsdp_osd_state}



    flat_param_fqns = set(flat_param_to_fqn.values())

    for key, value in optim_state_dict["state"].items():

        if key in fsdp_osd_state:

            continue

        if key in flat_param_fqns:

            continue

        if key in param_key_to_param:

            continue

                                                                            

                                                                  

                                 

        warnings.warn(

            f"Found a optim state, {key}, that FSDP cannot process. FSDP "

            "will directly copy everything to the returned state_dict. In "

            "most cases, this is a user-defined state that is not "

            "associated with any particular parameter. Another possible "

            "case is this state is managed by TorchRec. Otherwise, there may "

            " be a mismatched assumption of optim_state_dict of this mode."

        )

        fsdp_osd_state[key] = value



    if "param_groups" in optim_state_dict:

        fsdp_osd["param_groups"] = _unflatten_param_groups(

            optim_state_dict, param_key_to_param, param_to_fqns

        )



    cm.close()

    SimpleProfiler.dump_and_reset("FSDP _optim_state_dict() profiling: ")



    return fsdp_osd





def _get_fqn_to_fsdp_param_info(model: nn.Module) -> dict[str, FSDPParamInfo]:

    



    def module_fn(module, prefix, tree_level, fqn_to_param_info):

        fsdp_state = _get_module_fsdp_state_if_fully_sharded_module(module)

        if fsdp_state is None:

            return

        _lazy_init(fsdp_state, module)

        handle = _module_handle(fsdp_state, module)

        if not handle:

            return

        flat_param = handle.flat_param

        fsdp_param_info = FSDPParamInfo(fsdp_state, handle, {}, [])

                                                                        

                  

        for idx, local_fqn in enumerate(flat_param._fqns):

            fqn = clean_tensor_name(prefix + local_fqn)

            if fqn in fqn_to_param_info:

                assert fqn_to_param_info[fqn].handle.flat_param is flat_param, fqn

            fqn_to_param_info[fqn] = fsdp_param_info

            fsdp_param_info.param_indices[fqn] = idx

            if flat_param._params is not None:

                fsdp_param_info.param_requires_grad.append(

                    flat_param._params[idx].requires_grad

                )



    def return_fn(fqn_to_param_info):

        return fqn_to_param_info



    fqn_to_param_info: dict[str, FSDPParamInfo] = {}

                                                                             

                                                                          

                                                    

    return _apply_to_modules(

        model,

        module_fn,

        return_fn,

        [fqn for fqn, _ in _named_parameters_with_duplicates(model)],

        fqn_to_param_info,

    )





@no_type_check

def _set_optim_use_dtensor(

    fsdp_state: _FSDPState,

    state_dict_settings: StateDictSettings,

) -> None:

                                                                                   

                                                                                       

                                          

    if getattr(fsdp_state, "_device_mesh", None):

        state_dict_type = state_dict_settings.state_dict_type

        if state_dict_type == StateDictType.LOCAL_STATE_DICT:

            raise RuntimeError(

                "Found state_dict_type LOCAL_STATE_DICT.",

                "DeviceMesh is not compatible with LOCAL_STATE_DICT.",

                "Please set state_dict_type to SHARDED_STATE_DICT to get DTensor state_dict.",

            )

        else:

            state_dict_settings.optim_state_dict_config._use_dtensor = True

