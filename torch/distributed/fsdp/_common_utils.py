                          

"""
This file includes private common utilities for FSDP.
"""



import logging

import traceback

import warnings

import weakref

from collections.abc import Generator, Iterable

from enum import auto, Enum

from functools import partial

from itertools import chain

from typing import Any, Callable, cast, no_type_check, Optional, TYPE_CHECKING



import torch

import torch.distributed as dist

import torch.distributed.fsdp._flat_param as flat_param_file

import torch.nn as nn

from torch.distributed._composable_state import _get_module_state, _State

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (

    _CHECKPOINT_PREFIX,

)

from torch.distributed.utils import _apply_to_tensors

from torch.utils._mode_utils import no_dispatch



from .api import (

    FullOptimStateDictConfig,

    FullStateDictConfig,

    OptimStateDictConfig,

    ShardingStrategy,

    StateDictConfig,

    StateDictType,

)





if TYPE_CHECKING:

    from torch.distributed.device_mesh import DeviceMesh

    from torch.distributed.fsdp._fsdp_extensions import FSDPExtensions



    from ._flat_param import FlatParamHandle



FSDP_WRAPPED_MODULE = "_fsdp_wrapped_module"

FSDP_PREFIX = FSDP_WRAPPED_MODULE + "."

FSDP_FLATTENED = "_fsdp_flattened"



                                                                             

                                                                        

                                       

                                                                               

                                                                               

                                                                               

                                                          

_MODULE_TO_INP_DTYPE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()





class _FSDPDeviceHandle:

    



    def __init__(self, device: torch.device, backend: Any = None):

        if backend is None:

            try:

                self.__backend = getattr(torch, device.type)

                self.__device = device

            except AttributeError as exc:

                raise AttributeError(

                    f"Device '{device}' does not have a corresponding backend registered as 'torch.{device.type}'."

                ) from exc

        else:

            self.__backend = backend



    @classmethod

    def from_device(cls, device: torch.device) -> "_FSDPDeviceHandle":

        

        if device.type == "cuda":

            return cast(_FSDPDeviceHandle, torch.cuda)

        elif device.type == "mtia":

            return cast(_FSDPDeviceHandle, torch.mtia)

        return cls(device)



    def __getattr__(self, name: str, /) -> Any:

        try:

            return getattr(self.__backend, name)

        except AttributeError as exc:

            raise AttributeError(

                f"Custom backend '{self.__device.type}' not implement 'torch.{self.__device.type}.{name}'"

            ) from exc





class _UninitializedDeviceHandle(_FSDPDeviceHandle):

    def __init__(self) -> None:

        pass



    def __getattribute__(self, name: str, /) -> Any:

        raise RuntimeError("Trying to use an uninitialized device handle.")





class _FSDPState(_State):

    def __init__(self) -> None:

                                                                          

                           

        self._ignored_modules: set[nn.Module] = set()

        self._ignored_params: set[nn.Parameter] = set()

                                                             

        self._ignored_buffer_names: set[str] = set()

        self.process_group: Optional[dist.ProcessGroup] = None

        self.rank: int = -1

        self.world_size: int = -1

        self._device_mesh: Optional[DeviceMesh] = None

        self.sharding_strategy = ShardingStrategy.FULL_SHARD

        self._use_orig_params: bool = False

        self.training_state = TrainingState.IDLE

        self._unshard_params_ctx: dict[nn.Module, Generator] = {}

        self._state_dict_type: StateDictType = StateDictType.FULL_STATE_DICT

        self._state_dict_config: StateDictConfig = FullStateDictConfig()

        self._optim_state_dict_config: OptimStateDictConfig = FullOptimStateDictConfig()

        self._is_root: Optional[bool] = None

        self._handle: Optional[flat_param_file.FlatParamHandle] = None

        self._fully_sharded_module_to_handle: dict[

            nn.Module, Optional[flat_param_file.FlatParamHandle]

        ] = {}

        self.compute_device: Optional[torch.device] = None

        self._gradient_predivide_factor: int = 0

        self._gradient_postdivide_factor: int = 0

        self._comm_hook: Optional[Callable] = None

        self._comm_hook_state: Optional[Any] = None

        self._unshard_event: Optional[torch.Event] = None

                                                                  

                                                                       

        self._device_handle: _FSDPDeviceHandle = _UninitializedDeviceHandle()

                                                                       

                                                                       

        self._all_fsdp_states: list[_FSDPState] = []

        self._all_handles: list[flat_param_file.FlatParamHandle] = []

        self._fsdp_extension: Optional[FSDPExtensions] = None





def _get_module_fsdp_state(module: nn.Module) -> Optional[_FSDPState]:

    state = _get_module_state(module)

    if state is None or not isinstance(state, _FSDPState):

        return None

    return state





def _get_module_fsdp_state_if_fully_sharded_module(

    module: nn.Module,

) -> Optional[_FSDPState]:

    state = _get_module_fsdp_state(module)

    if state is None:

        return None

    if state == module:                                         

        return state

    if module in state._fully_sharded_module_to_handle:                     

        return state

    return None





class TrainingState(Enum):

    



    IDLE = auto()

    FORWARD_BACKWARD = auto()

    SUMMON_FULL_PARAMS = auto()





class HandleTrainingState(Enum):

    



    IDLE = auto()

    FORWARD = auto()

    BACKWARD_PRE = auto()

    BACKWARD_POST = auto()

    SUMMON_FULL_PARAMS = auto()





def _is_composable(state: _FSDPState):

                                                                          

    return not isinstance(state, nn.Module)





@no_type_check

def _module_handle(state: _FSDPState, module: nn.Module) -> Optional["FlatParamHandle"]:

    

    if _is_composable(state):

                                                                        

                                                                         

        if state._handle is None:

            return None

        assert module in state._fully_sharded_module_to_handle, (

            f"Expects a fully sharded module but got {module} on rank {state.rank}"

        )

        return state._fully_sharded_module_to_handle[module]

    else:

                                                                               

        return module._handle





@no_type_check

def _has_fsdp_params(state: _FSDPState, module: nn.Module) -> bool:

    

    return _module_handle(state, module) is not None





def _get_sharding_strategy(handle):

    

    return handle._sharding_strategy if handle else None





def clean_tensor_name(tensor_name: str) -> str:

    

    tensor_name = tensor_name.replace(FSDP_PREFIX, "")

                                                                              

                                                                              

                      

    tensor_name = tensor_name.replace(_CHECKPOINT_PREFIX, "")

    return tensor_name





def _set_fsdp_flattened(tensor: torch.Tensor) -> None:

    

    setattr(tensor, FSDP_FLATTENED, True)





def _is_fsdp_flattened(tensor: torch.Tensor) -> bool:

    

    return getattr(tensor, FSDP_FLATTENED, False)





def _named_parameters_with_duplicates(

    module: nn.Module, **kwargs: Any

) -> list[tuple[str, nn.Parameter]]:

    

    assert "remove_duplicate" not in kwargs, (

        "_named_parameters_with_duplicates cannot be used with `remove_duplicate` argument."

    )

    kwargs["remove_duplicate"] = False

    try:

        ret = list(module.named_parameters(**kwargs))

    except AssertionError:

        kwargs.pop("remove_duplicate")

        ret = list(module.named_parameters(**kwargs))

    return ret





def _get_param_to_fqns(

    model: torch.nn.Module,

    dedup_shared_params: bool = True,

) -> dict[nn.Parameter, list[str]]:

    



    def module_fn(module, prefix, tree_level, param_to_fqns):

        for param_name, param in _named_parameters_with_duplicates(

            module, recurse=False

        ):

            local_fqns = (

                param._fqns

                if isinstance(param, flat_param_file.FlatParameter)

                else [param_name]

            )                          

            global_fqns = [

                clean_tensor_name(prefix + name) for name in local_fqns

            ]                                                                 

            is_shared_param = param in param_to_fqns

            if not is_shared_param:

                param_to_fqns[param] = global_fqns

            else:

                if isinstance(param, flat_param_file.FlatParameter):

                                                                            

                                                                      

                                                                                

                                                                                

                                                                               

                                                       

                                                                        

                                                                                   

                                                                        

                     

                                                                              

                    warnings.warn(

                        "FlatParameter is being traversed more than once. "

                        "This case should only happen when using "

                        "DistributedModelParallel with FullyShardedDataParallel."

                    )

                    param_to_fqns[param] = global_fqns

                elif not dedup_shared_params:

                    param_to_fqns[param].extend(global_fqns)



    def return_fn(param_to_fqns):

        return param_to_fqns



    param_to_unflat_param_names: dict[torch.nn.Parameter, list[str]] = {}

    return _apply_to_modules(

        model,

        module_fn,

        return_fn,

        [key for key, _ in _named_parameters_with_duplicates(model)],

        param_to_unflat_param_names,

    )





@no_type_check

def _log_post_backward_hook(

    state: _FSDPState, handle: "FlatParamHandle", logger: logging.Logger

) -> None:

                                                                                   

                                                                                       

                                                                                        

    if state._use_orig_params and handle._debug_level == dist.DebugLevel.INFO:

        param_fqns = _get_handle_fqns_from_root(state, handle)

        logger.warning("FSDP firing post-backward hooks for parameters %s", param_fqns)





@no_type_check

def _get_handle_fqns_from_root(

    state: _FSDPState, handle: "FlatParamHandle"

) -> Optional[list[str]]:

    if handle is None:

        return None

    param_to_fqn = state._exec_order_data.param_to_fqn

    handle_params = handle.flat_param._params                                      

    param_fqns = [*chain.from_iterable(param_to_fqn[p] for p in handle_params)]

    return param_fqns





def _apply_to_modules(

    root_module: torch.nn.Module,

    module_fn: Callable,

    return_fn: Callable,

    filter_fqns: Optional[list[str]] = None,

    *args,

    **kwargs,

):

    



    def f(module: torch.nn.Module, prefix: str, tree_level: int, *args, **kwargs):

                                                                             

        module_fn(module, prefix, tree_level, *args, **kwargs)

        for submodule_name, submodule in module.named_children():

            if submodule is None:

                continue

            new_prefix = prefix + submodule_name + "."

            new_tree_level = tree_level + 1

            if filter_fqns is not None:

                for fqn in filter_fqns:

                    if fqn.startswith(new_prefix):

                        break

                else:

                                                                             

                                                                             

                                                                     

                                                                              

                                                                              

                           

                    if (

                        submodule_name == "_fsdp_wrapped_module"

                        or submodule_name == "_dmp_wrapped_module"

                    ):

                        new_prefix = prefix

                    elif submodule_name == "module":

                        new_prefix = prefix

            f(submodule, new_prefix, new_tree_level, *args, **kwargs)



    f(root_module, "", 0, *args, **kwargs)

    return return_fn(*args, **kwargs)





@no_type_check

def _assert_in_training_states(

    state: _FSDPState,

    training_states: list[TrainingState],

) -> None:

    

                                                                         

                                                           

    if state.training_state not in training_states:

        msg = (

            f"expected to be in states {training_states} but current state is "

            f"{state.training_state}"

        )

                                                                               

        if state.rank == 0:

            if isinstance(state, nn.Module):

                print(f"Asserting FSDP instance is: {state}")

            print(f"ERROR: {msg}")

            traceback.print_stack()

        raise ValueError(msg)





def _get_root_modules(modules: set[nn.Module]) -> set[nn.Module]:

    

    root_modules: set[nn.Module] = set()

    module_to_submodules = {module: set(module.modules()) for module in modules}

    for candidate_module in modules:

        is_root_module = True

        for module, submodules in module_to_submodules.items():

            is_child_module = (

                candidate_module is not module and candidate_module in submodules

            )

            if is_child_module:

                is_root_module = False

                break

        if is_root_module:

            root_modules.add(candidate_module)

    return root_modules





def _override_module_mixed_precision(

    root: torch.nn.Module,

    module_classes_to_override: Iterable[type[nn.Module]],

    wrap_override_dict: dict[str, Any] = {"mixed_precision": None},              

) -> set[type[nn.Module]]:

    module_classes_to_override = tuple(set(module_classes_to_override))

                                                            

    overridden_module_classes: set[type[nn.Module]] = set()

    for mod in root.modules():

        if isinstance(mod, module_classes_to_override):

            overridden_module_classes.add(type(mod))

            mod._wrap_overrides = wrap_override_dict                            

                                                                               

                                                                              

                                                                             

                                                                            

                                                                            

                                                  



            def cast_fn(

                dtype: torch.dtype, module: nn.Module, x: torch.Tensor

            ) -> torch.Tensor:

                if not torch.is_floating_point(x) or x.dtype == dtype:

                    return x

                _MODULE_TO_INP_DTYPE[module] = x.dtype

                return x.to(dtype)



            def forward_pre_hook(module, args):

                return _apply_to_tensors(partial(cast_fn, torch.float32, module), args)



            def forward_post_hook(module, args, output):

                                                                               

                                                                               

                                   

                if module in _MODULE_TO_INP_DTYPE:

                    old_dtype = _MODULE_TO_INP_DTYPE[module]

                    return _apply_to_tensors(

                        partial(cast_fn, old_dtype, module), output

                    )



                                                                                

                              

            mod.register_forward_pre_hook(forward_pre_hook, prepend=False)

            mod.register_forward_hook(forward_post_hook, prepend=False)

    return overridden_module_classes





def _no_dispatch_record_stream(tensor: torch.Tensor, stream: torch.Stream) -> None:

                                                                     

    if tensor.device.type not in [

        "cuda",

        "mtia",

        "xpu",

        torch._C._get_privateuse1_backend_name(),

    ]:

        return



    if torch.distributed._functional_collectives.is_torchdynamo_compiling():

        return

                       

                                                                                              

                                                                                                       

                                               

                                                                                                           

                                                                                                           

                                                                                        

        tensor.record_stream(stream)

    else:

        with no_dispatch():

            tensor.record_stream(stream)

