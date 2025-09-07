from copy import deepcopy

from enum import auto, Enum

from functools import partial, wraps

from typing import Any, Callable, NamedTuple, Optional, TypeVar, Union

from typing_extensions import ParamSpec, TypeVarTuple, Unpack



import torch

import torch.distributed._tools.fake_collectives

from torch import nn, optim

from torch._guards import active_fake_mode

from torch.distributed._tools.mem_tracker import _RefType, _State, MemTracker

from torch.distributed.fsdp import FSDPModule

from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from torch.utils._python_dispatch import TorchDispatchMode

from torch.utils._pytree import tree_map_only

from torch.utils.weak import WeakIdKeyDictionary, weakref





_TOTAL_KEY = "Total"



__all__ = ["FSDPMemTracker"]



_P = ParamSpec("_P")

_R = TypeVar("_R")

_Ts = TypeVarTuple("_Ts")



c10d = torch.ops.c10d





class _FSDPRefType(_RefType):

    



    SHARDED_PARAM = "Sharded Param"

    UNSHARDED_PARAM = "Unsharded Param"

    BUFFER = "Buffer"

    SHARDED_GRAD = "Sharded Grad"

    UNSHARDED_GRAD = "Unsharded Grad"

    ACT = "Activation"

    TEMP = "Temp"

    ALL_GATHER = "All Gather"

    REDUCE_SCATTER = "Reduce Scatter"

    OPT = "OptState"

    INP = "Inputs"





class _SavedFSDPMethods(NamedTuple):

    pre_backward: Callable

    post_backward: Callable





class _FSDPModState(_State):

    



    BEF_PRE_FW = "Before Pre-Forward"

    AFT_PRE_FW = "After Pre-Forward"

    BEF_POST_FW = "Before Post-Forward"

    AFT_POST_FW = "After Post-Forward"

    BEF_PRE_BW = "Before Pre-Backward"

    AFT_PRE_BW = "After Pre-Backward"

    BEF_POST_BW = "Before Post-Backward"

    AFT_POST_BW = "After Post-Backward"

    PRE_FW_AC = "Pre-Forward AC"

    POST_FW_AC = "Post-Forward AC"

    PEAK_FW = "Peak Forward"

    PEAK_BW = "Peak Backward"





class _FSDPModMemStats:

    



    def __init__(self, mod_fqn: str) -> None:

        self.mod_fqn = mod_fqn

        self.local_peak: dict[torch.device, int] = {}

        self.snapshots: dict[

            _FSDPModState, list[dict[torch.device, dict[str, int]]]

        ] = {}





class _FSDPState(Enum):

    PRE_FW = auto()

    FW = auto()

    POST_FW = auto()

    PRE_BW = auto()

    BW = auto()

    POST_BW = auto()





class FSDPMemTracker(MemTracker):

    



    def __init__(

        self,

        mod: torch.nn.Module,

        optm: Optional[torch.optim.Optimizer] = None,

    ) -> None:

        super().__init__()

        assert isinstance(mod, FSDPModule), "FSDPMemTracker only supports FSDP modules"

        self._root_mod = mod

        self._optm = optm

        self._fsdp_mod_to_saved_methods: WeakIdKeyDictionary = WeakIdKeyDictionary()

        self._fsdp_state: _FSDPState = _FSDPState.PRE_FW

        self._ref_class: type[_RefType] = _FSDPRefType



    def _instrument_fsdp_sharded_params_grads(

        self, fsdp_param_group: FSDPParamGroup

    ) -> None:

                                                             

        for fsdp_param in fsdp_param_group.fsdp_params:

            self._update_and_maybe_create_winfos(

                fsdp_param.sharded_param,

                _FSDPRefType.SHARDED_PARAM,

            )

            sharded_grad = fsdp_param.sharded_param.grad

            if sharded_grad is not None:

                self._update_and_maybe_create_winfos(

                    sharded_grad,

                    _FSDPRefType.SHARDED_GRAD,

                )



    def _fsdp_state_pre_forward(

        self,

        fsdp_mod: FSDPModule,

        orig_fsdp_state_pre_fw: Callable[_P, tuple[tuple[Unpack[_Ts]], dict[str, Any]]],

    ) -> Callable[_P, tuple[tuple[Unpack[_Ts]], dict[str, Any]]]:

                                                                                                                     

                                                           

                                                                                                               

                                                                                           

                                                                                                                   

                                                                                                              

                                                                                

                                                                                                                  

                                                                                                                  

                                                                                                                   

                                                                                      

                                                                                                          

                                                                                                            

        @wraps(orig_fsdp_state_pre_fw)

        def inner(

            *args: _P.args, **kwargs: _P.kwargs

        ) -> tuple[tuple[Unpack[_Ts]], dict[str, Any]]:

            self._fsdp_state = _FSDPState.PRE_FW

            mod_fqn = self._mod_tracker.get_known_fqn(fsdp_mod)

            assert mod_fqn is not None

            if fsdp_mod not in self.memory_tracking:

                mod_stat = _FSDPModMemStats(mod_fqn)

                self.memory_tracking[fsdp_mod] = mod_stat

                snapshot = self.get_tracker_snapshot()

                mod_stat.local_peak = {

                    dev: dev_snap[_TOTAL_KEY] for dev, dev_snap in snapshot.items()

                }

                mod_stat.snapshots.setdefault(_FSDPModState.PEAK_FW, []).append(

                    snapshot

                )

                mod_stat.snapshots.setdefault(_FSDPModState.BEF_PRE_FW, []).append(

                    deepcopy(snapshot)

                )

            elif not self._mod_tracker.is_bw:

                parents = self._mod_tracker.parents - {mod_fqn}

                if len(parents) == 1 and "Global" in parents:

                    raise NotImplementedError(

                        "FSDPMemTracker does not support memory tracking for multiple iterative calls."

                        " Either use ``reset_mod_stats`` to clear module memory stats for the previous iteration"

                        " or file a github issue if you need this feature."

                    )



            args, kwargs = orig_fsdp_state_pre_fw(*args, **kwargs)



            fsdp_state = fsdp_mod._get_fsdp_state()

            if fsdp_param_group := fsdp_state._fsdp_param_group:

                for fsdp_param in fsdp_param_group.fsdp_params:

                    self._update_and_maybe_create_winfos(

                        fsdp_param.unsharded_param,

                        _FSDPRefType.UNSHARDED_PARAM,

                    )

            mod_stat = self.memory_tracking[fsdp_mod]

            if self._mod_tracker.is_bw:

                state = _FSDPModState.PRE_FW_AC

                if self._ac_mod is None:

                    self._ac_mod = weakref.ref(fsdp_mod)

                    self._in_ac = True

            else:

                state = _FSDPModState.AFT_PRE_FW

            mod_stat.snapshots.setdefault(state, []).append(self.get_tracker_snapshot())

            self._fsdp_state = _FSDPState.FW

            return args, kwargs



        return inner



    def _fsdp_state_post_forward(

        self,

        fsdp_mod: FSDPModule,

        orig_fsdp_state_post_fw: Callable[_P, _R],

    ) -> Callable[_P, _R]:

                                                                                                                 

                                                                             

                                                                                                                 

                                                                        

                                            

        @wraps(orig_fsdp_state_post_fw)

        def inner(*args: _P.args, **kwargs: _P.kwargs) -> _R:

            mod_stat = self.memory_tracking[fsdp_mod]

            if self._mod_tracker.is_bw:

                state = _FSDPModState.POST_FW_AC

                if self._ac_mod is not None and self._ac_mod() is fsdp_mod:

                    self._ac_mod = None

                    self._in_ac = False

            else:

                state = _FSDPModState.BEF_POST_FW

            mod_stat.snapshots.setdefault(state, []).append(self.get_tracker_snapshot())

            self._fsdp_state = _FSDPState.POST_FW



            output = orig_fsdp_state_post_fw(*args, **kwargs)



            if not self._mod_tracker.is_bw:

                mod_stat.snapshots.setdefault(_FSDPModState.AFT_POST_FW, []).append(

                    self.get_tracker_snapshot()

                )

            return output



        return inner



    def _fsdp_param_group_pre_backward(

        self,

        fsdp_mod: FSDPModule,

        orig_fsdp_param_group_pre_backward: Callable[_P, Any],

    ) -> Callable[_P, None]:

                                                                                                                  

                                                                                                              

        @wraps(orig_fsdp_param_group_pre_backward)

        def inner(*args: _P.args, **kwargs: _P.kwargs) -> None:

            self._fsdp_state = _FSDPState.PRE_BW

            mod_stat = self.memory_tracking[fsdp_mod]

            snapshot = self.get_tracker_snapshot()

            mod_stat.local_peak = {

                dev: dev_snap[_TOTAL_KEY] for dev, dev_snap in snapshot.items()

            }

            mod_stat.snapshots.setdefault(_FSDPModState.PEAK_BW, []).append(snapshot)

            mod_stat.snapshots.setdefault(_FSDPModState.BEF_PRE_BW, []).append(

                deepcopy(snapshot)

            )

            orig_fsdp_param_group_pre_backward(*args, **kwargs)



            mod_stat.snapshots.setdefault(_FSDPModState.AFT_PRE_BW, []).append(

                self.get_tracker_snapshot()

            )

            self._fsdp_state = _FSDPState.BW



        return inner



    def _fsdp_param_group_post_backward(

        self,

        fsdp_mod: FSDPModule,

        orig_fsdp_param_group_post_backward: Callable[_P, Any],

    ) -> Callable[_P, None]:

                                                                                                                  

                                                                                                               

                                  

        @wraps(orig_fsdp_param_group_post_backward)

        def inner(*args: _P.args, **kwargs: _P.kwargs) -> None:

            fsdp_state = fsdp_mod._get_fsdp_state()

            if fsdp_param_group := fsdp_state._fsdp_param_group:

                for fsdp_param in fsdp_param_group.fsdp_params:

                    unsharded_grad = fsdp_param._unsharded_param.grad

                    if unsharded_grad is not None:

                        self._update_and_maybe_create_winfos(

                            unsharded_grad,

                            _FSDPRefType.UNSHARDED_GRAD,

                            update_existing=True,

                        )



            mod_stat = self.memory_tracking[fsdp_mod]

            mod_stat.snapshots.setdefault(_FSDPModState.BEF_POST_BW, []).append(

                self.get_tracker_snapshot()

            )

            self._fsdp_state = _FSDPState.POST_BW

            orig_fsdp_param_group_post_backward(*args, **kwargs)



            if fsdp_param_group := fsdp_state._fsdp_param_group:

                for fsdp_param in fsdp_param_group.fsdp_params:

                    sharded_grad = fsdp_param.sharded_param.grad

                    if sharded_grad is not None:

                        self._update_and_maybe_create_winfos(

                            sharded_grad,

                            _FSDPRefType.SHARDED_GRAD,

                        )



            mod_stat.snapshots.setdefault(_FSDPModState.AFT_POST_BW, []).append(

                self.get_tracker_snapshot()

            )



        return inner



    def _instrument_fsdp_module(self) -> None:

                                                                                                            

                                                                                                            

                                                                                

                                                                                                                              

                                                                                                                   

        for module in self._root_mod.modules():

            if isinstance(module, FSDPModule):

                fsdp_state = module._get_fsdp_state()

                if fsdp_param_group := fsdp_state._fsdp_param_group:

                    self._instrument_fsdp_sharded_params_grads(fsdp_param_group)

                    fsdp_state._pre_forward_hook_handle.remove()

                    fsdp_state._post_forward_hook_handle.remove()

                    fsdp_state._pre_forward_hook_handle = (

                        module.register_forward_pre_hook(

                            self._fsdp_state_pre_forward(

                                module, fsdp_state._pre_forward

                            ),

                            prepend=True,

                            with_kwargs=True,

                        )

                    )

                    fsdp_state._post_forward_hook_handle = module.register_forward_hook(

                        self._fsdp_state_post_forward(module, fsdp_state._post_forward),

                        prepend=False,

                        always_call=True,

                    )

                    self._fsdp_mod_to_saved_methods[module] = _SavedFSDPMethods(

                        fsdp_param_group.pre_backward,

                        fsdp_param_group.post_backward,

                    )

                    fsdp_param_group.pre_backward = self._fsdp_param_group_pre_backward(                            

                        module, fsdp_param_group.pre_backward

                    )

                    fsdp_param_group.post_backward = (                            

                        self._fsdp_param_group_post_backward(

                            module, fsdp_param_group.post_backward

                        )

                    )



        for buffer in self._root_mod.buffers():

            self._update_and_maybe_create_winfos(

                buffer,

                _FSDPRefType.BUFFER,

            )



    def _instrument_optimizer(self) -> None:

                                                                              

                                                                                             

                                                                                          

        if self._optm is not None:

            self._track_optimizer_states(_FSDPRefType.OPT, self._optm)



            def _opt_step_pre_hook(

                optimizer: optim.Optimizer, args: Any, kwargs: Any

            ) -> None:

                self._in_opt = True



            def _opt_step_post_hook(

                optimizer: optim.Optimizer, args: Any, kwargs: Any

            ) -> None:

                self._track_optimizer_states(_FSDPRefType.OPT, optimizer)

                self._in_opt = False



            self._optimizer_hook_handles = (

                self._optm.register_step_pre_hook(_opt_step_pre_hook),

                self._optm.register_step_post_hook(_opt_step_post_hook),

            )



    def _register_module_and_optimizer_hooks(self) -> None:

        self._instrument_fsdp_module()

        self._instrument_optimizer()



    def _deregister_module_and_optimizer_hooks(self) -> None:

        for (

            fsdp_mod,

            saved_methods,

        ) in self._fsdp_mod_to_saved_methods.items():

            fsdp_state = fsdp_mod._get_fsdp_state()

            fsdp_state._pre_forward_hook_handle.remove()

            fsdp_state._post_forward_hook_handle.remove()

            fsdp_state._pre_forward_hook_handle = fsdp_mod.register_forward_pre_hook(

                fsdp_state._pre_forward, prepend=True, with_kwargs=True

            )

            fsdp_state._post_forward_hook_handle = fsdp_mod.register_forward_hook(

                fsdp_state._post_forward, prepend=False

            )

            if fsdp_param_group := fsdp_state._fsdp_param_group:

                fsdp_param_group.pre_backward = saved_methods.pre_backward

                fsdp_param_group.post_backward = saved_methods.post_backward

        self._fsdp_mod_to_saved_methods.clear()



        if self._optimizer_hook_handles is not None:

            for handle in self._optimizer_hook_handles:

                handle.remove()

            self._optimizer_hook_handles = None



    def track_inputs(self, inputs: tuple[Any, ...]) -> None:

        



        def _track_inputs(t: torch.Tensor) -> None:

            self._update_and_maybe_create_winfos(

                t,

                _FSDPRefType.INP,

            )



        tree_map_only(torch.Tensor, _track_inputs, inputs)



    def track_external(

        self, *external: Union[nn.Module, optim.Optimizer, torch.Tensor]

    ) -> None:

        



    def __enter__(self) -> "FSDPMemTracker":

        if self._depth == 0:

            self._register_module_and_optimizer_hooks()

            self._track_resize()

            self._track_dtensor_dispatch()

            self._peak_mem_snap = self.get_tracker_snapshot()

            self._peak_mem = {

                dev: dev_snap[_TOTAL_KEY]

                for dev, dev_snap in self._peak_mem_snap.items()

            }

            self._mod_tracker.__enter__()

        TorchDispatchMode.__enter__(self)

        self._depth += 1

        return self



    def __exit__(self, *args: Any) -> None:

        self._depth -= 1

        if self._depth == 0:

            self._deregister_module_and_optimizer_hooks()

            self._restore_resize()

            self._restore_dtensor_dispatch()

            self._mod_tracker.__exit__(*args)

        TorchDispatchMode.__exit__(self, *args)



    def __torch_dispatch__(self, func, types, args=..., kwargs=None):                                

        if (

            func == torch.ops._c10d_functional.wait_tensor.default

            and active_fake_mode()

        ):

                                                                                                          

                                                                                             

            res = args[0]

        else:

            res = func(*args, **kwargs or {})

                                                                                     

                                                                                                

                                                 

        if self._in_opt:

            reftype = _FSDPRefType.OPT

        elif self._mod_tracker.is_bw and not self._in_ac:

            reftype = _FSDPRefType.TEMP

        else:

            reftype = _FSDPRefType.ACT

        if func == c10d._allgather_base_.default and self._fsdp_state in [

            _FSDPState.PRE_FW,

            _FSDPState.PRE_BW,

        ]:

            output_tensor = args[0]

            self._update_and_maybe_create_winfos(

                output_tensor,

                _FSDPRefType.ALL_GATHER,

                update_existing=True,

            )

        if (

            func == c10d._reduce_scatter_base_.default

            and self._fsdp_state == _FSDPState.POST_BW

        ):

            input_tensor = args[1]

            self._update_and_maybe_create_winfos(

                input_tensor,

                _FSDPRefType.REDUCE_SCATTER,

                update_existing=True,

            )



        tree_map_only(torch.Tensor, partial(self._track, reftype), res)

        peak_state = (

            _FSDPModState.PEAK_BW if self._mod_tracker.is_bw else _FSDPModState.PEAK_FW

        )

        self._update_peak_stats(peak_state)

        return res

