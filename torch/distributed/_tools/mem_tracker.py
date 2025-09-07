import math

import os

import re

import warnings

from contextlib import nullcontext

from copy import deepcopy

from enum import auto, Enum

from functools import partial, wraps

from typing import Any, Callable, Optional, TYPE_CHECKING, Union

from typing_extensions import Self



import torch

import torch.distributed._tools.fake_collectives

from torch import nn, optim

from torch._guards import active_fake_mode

from torch.distributed._tools.common_utils import get_untyped_storages

from torch.distributed._tools.mod_tracker import ModTracker

from torch.distributed.tensor import DTensor

from torch.optim.optimizer import (

    register_optimizer_step_post_hook,

    register_optimizer_step_pre_hook,

)

from torch.utils._python_dispatch import TorchDispatchMode

from torch.utils._pytree import tree_flatten, tree_map_only

from torch.utils.weak import WeakIdKeyDictionary, weakref





if TYPE_CHECKING:

    from torch.utils.hooks import RemovableHandle



                                

                                                                                                                         

_PYTORCH_MIN_ALLOCATE = (

    2**9 if int(os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", 0)) == 0 else 1

)

_TOTAL_KEY = "Total"



__all__ = ["MemTracker"]





class _RefType(str, Enum):

    





class _State(str, Enum):

    





class _MemRefType(_RefType):

    



    PARAM = "Parameter"

    BUFFER = "Buffer"

    GRAD = "Gradient"

    ACT = "Activation"

    TEMP = "Temp"

    OPT = "Optstate"

    OTH = "Other"





class _ModState(_State):

    



    PRE_FW = "Pre-Forward"

    POST_FW = "Post-Forward"

    PEAK_FW = "Peak-Forward"

    PRE_BW = "Pre-Backward"

    PRE_FW_AC = "Pre-Forward-AC"

    POST_FW_AC = "Post-Forward-AC"

    POST_BW = "Post-Backward"

    PEAK_BW = "Peak-Backward"





class _ModMemStats:

    



    def __init__(self, mod_fqn: str):

        self.mod_fqn = mod_fqn

        self.parameter_mem: int

        self.buffer_mem: int

        self.input_mem: int

        self.output_mem: int

        self.local_peak: dict[torch.device, int] = {}

        self.snapshots: dict[_ModState, list[dict[torch.device, dict[str, int]]]] = {}





class _WeakRefInfo:

    



    def __init__(

        self, size: int, element_size: int, device: torch.device, reftype: _RefType

    ) -> None:

        

        self.size = size

        self.element_size = element_size

        self.reftype = reftype

        self.device = device

        self.mem_consumed = self._calculate_mem_consumed()



    def _calculate_mem_consumed(self) -> int:

        

        mem = self.size * self.element_size

        if self.device.type == "cuda":

            return math.ceil((mem) / _PYTORCH_MIN_ALLOCATE) * _PYTORCH_MIN_ALLOCATE

        return mem



    def update_mem_consumed(self, st: torch.UntypedStorage) -> int:

        

        if st.size() != self.size:

            self.size = st.size()

            self.mem_consumed = self._calculate_mem_consumed()

        return self.mem_consumed



    @classmethod

    def create_winfo(

        cls,

        st: torch.UntypedStorage,

        device: torch.device,

        reftype: _RefType,

        callback: Optional[Callable[[Self, weakref.ref], Any]] = None,

    ) -> tuple[Self, weakref.ref]:

        



        winfo = cls(st.size(), st.element_size(), device, reftype)

        w_st = weakref.ref(st, partial(callback, winfo) if callback else None)

        return winfo, w_st





def _get_mem_divisor(units: str) -> int:

    unit_dict = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}

    if units in unit_dict:

        return unit_dict[units]

    else:

        raise ValueError(

            f"Unsupported unit: {units}. Supported units are: {', '.join(unit_dict.keys())}"

        )





def _rounding_fn(value: int, divisor: int, precision: int) -> Union[float, int]:

    return value if divisor == 1 else round(value / divisor, precision)





def _print_snapshot(snapshot: dict[torch.device, dict[str, int]], units: str) -> None:

    if len(snapshot) == 0:

        print("No memory tracked.")

        return

    divisor = _get_mem_divisor(units)

    for dev, dev_snap in snapshot.items():

        if _rounding_fn(dev_snap[_TOTAL_KEY], divisor, 2) <= 0:

            continue

        print(

            f"Device: {dev}",

            *(

                f"\t{k.value}: {_rounding_fn(v, divisor, 2)} {units}"

                if isinstance(k, _RefType)

                else f"\t{k}: {_rounding_fn(v, divisor, 2)} {units}"

                for k, v in dev_snap.items()

            ),

            sep="\n",

        )





def _print_snapshot_tabular(

    snapshot: dict[torch.device, dict[str, int]], units: str

) -> None:

    if len(snapshot) == 0:

        print("No memory tracked.")

        return

    try:

        from tabulate import tabulate

    except ImportError as err:

        raise ImportError(

            "Please install tabulate to use the tabulate option."

        ) from err

    divisor = _get_mem_divisor(units)

    table_data = []

    key_list = list(next(iter(snapshot.values())).keys())

    headers = ["Device"] + [

        f"{key.value}" if isinstance(key, _RefType) else f"{key}" for key in key_list

    ]



    for dev, dev_snap in snapshot.items():

        if _rounding_fn(dev_snap[_TOTAL_KEY], divisor, 2) <= 0:

            continue

        row = [str(dev)]

        row.extend(f"{_rounding_fn(v, divisor, 2)} {units}" for v in dev_snap.values())

        table_data.append(row)

    print(tabulate(table_data, headers=headers, tablefmt="rst"))





def _print_state_snapshots(

    snapshots: dict[_State, list[dict[torch.device, dict[str, int]]]], units: str

) -> None:

    for state, snapshot_list in snapshots.items():

        print(f"{state.value}")

        for i, snapshot in enumerate(snapshot_list):

            print(f"# {i + 1}:")

            _print_snapshot(snapshot, units)

    print()





def _print_state_snapshots_tabular(

    snapshots: dict[_State, list[dict[torch.device, dict[str, int]]]], units: str

) -> None:

    try:

        from tabulate import tabulate

    except ImportError as err:

        raise ImportError(

            "Please install tabulate to use the tabulate option."

        ) from err



    table_data = []

    last_state_call = None

    divisor = _get_mem_divisor(units)

    for state, snapshot_list in snapshots.items():

        for i, snapshot in enumerate(snapshot_list):

            state_call = f"{state.value} # {i + 1}"

            for dev, dev_snap in snapshot.items():

                if _rounding_fn(dev_snap[_TOTAL_KEY], divisor, 2) <= 0:

                    continue

                row = {

                    "State & Call": (

                        state_call if state_call != last_state_call else ""

                    ),

                    "Device": str(dev),

                }

                last_state_call = state_call

                for k, v in dev_snap.items():

                    row[f"{k.value}" if isinstance(k, _RefType) else f"{k}"] = (

                        f"{_rounding_fn(v, divisor, 2)} {units}"

                    )

                table_data.append(row)

    print(tabulate(table_data, headers="keys", tablefmt="rst"))





class _UpdateType(Enum):

                                                                                        

                                                

                                                                               

                                                                                         

                                                                                               

                                                

    ADD = auto()

    DEL = auto()

    REF = auto()

    SIZE = auto()





class MemTracker(TorchDispatchMode):

    



    def __init__(self) -> None:

        self.memory_tracking = WeakIdKeyDictionary()

        self._curr_mem_snap: dict[torch.device, dict[str, int]] = {}

        self._peak_mem: dict[torch.device, int] = {}

        self._peak_mem_snap: dict[torch.device, dict[str, int]] = {}

        self._param_to_grad_hook_handles = WeakIdKeyDictionary()

        self._optimizer_hook_handles: Optional[

            tuple[RemovableHandle, RemovableHandle]

        ] = None

                                                                                                    

        self._WINFO = WeakIdKeyDictionary()

        self._mod_tracker = ModTracker()

                                                                                           

        self._ref_class: type[_RefType] = _MemRefType

                                                                            

        self._in_opt: bool = False

        self._in_ac: bool = False

                                                                   

        self._ac_mod: Optional[weakref.ref] = None

        self._orig_resize = torch.UntypedStorage.resize_

        self._orig_dtensor_dispatch = DTensor._op_dispatcher.dispatch

        self._depth = 0



    def _update_snap(

        self,

        u_type: _UpdateType,

        winfo: _WeakRefInfo,

        old_mem_consumed: Optional[int] = None,

        old_reftype: Optional[_RefType] = None,

    ) -> None:

                                                                                          

        maybe_zero = False

                                                                                                   

        dev_snap = self._curr_mem_snap.setdefault(

            winfo.device, dict.fromkeys(self._ref_class, 0)

        )

        dev_snap.setdefault(_TOTAL_KEY, 0)

                                                                                

        if u_type == _UpdateType.ADD:

                                                                                                

            dev_snap[winfo.reftype] += winfo.mem_consumed

            dev_snap[_TOTAL_KEY] += winfo.mem_consumed

        elif u_type == _UpdateType.DEL:

                                                                                                

            dev_snap[winfo.reftype] -= winfo.mem_consumed

            dev_snap[_TOTAL_KEY] -= winfo.mem_consumed

            maybe_zero = True

        elif u_type == _UpdateType.REF:

            assert old_reftype is not None

                                                                                           

            dev_snap[old_reftype] -= winfo.mem_consumed

            dev_snap[winfo.reftype] += winfo.mem_consumed

        elif u_type == _UpdateType.SIZE:

            assert old_mem_consumed is not None

                                                                                      

            change = winfo.mem_consumed - old_mem_consumed

            dev_snap[winfo.reftype] += change

            dev_snap[_TOTAL_KEY] += change

            maybe_zero = True

        else:

            raise ValueError(f"Invalid update type: {u_type}")

                                                                       

        if maybe_zero:

            if self._curr_mem_snap[winfo.device][_TOTAL_KEY] == 0:

                                                                                               

                del self._curr_mem_snap[winfo.device]



    def _update_and_maybe_create_winfos(

        self,

        t: torch.Tensor,

        reftype: _RefType,

        update_existing: bool = False,

    ) -> set[_WeakRefInfo]:

        sts = get_untyped_storages(t)

        winfos = set()

        for st in sts:

                                                                                                                

            winfo, _ = self._WINFO.get(st, (None, None))

            if winfo is not None:

                                                                                              

                old_reftype = winfo.reftype

                if old_reftype != reftype:

                                                                                       

                    winfo.reftype = reftype

                    self._update_snap(_UpdateType.REF, winfo, old_reftype=old_reftype)

                winfos.add(winfo)

            elif update_existing:

                                                                                                       

                raise KeyError("No existing winfo found")

            else:

                                                                                                                   

                winfo, w_st = _WeakRefInfo.create_winfo(

                    st, t.device, reftype, self._delete_callback

                )

                                                                                                   

                self._WINFO[st] = (winfo, w_st)

                                                                           

                if winfo.mem_consumed > 0:

                    self._update_snap(_UpdateType.ADD, winfo)

                winfos.add(winfo)

        return winfos



    def _delete_callback(self, winfo: _WeakRefInfo, w_st: weakref.ref) -> None:

                                                                                              

                                            

        if winfo.mem_consumed > 0:

            self._update_snap(_UpdateType.DEL, winfo)



    def _track_resize(self) -> None:

                                                                                            

                                   

        @wraps(self._orig_resize)

        def resize_(st: torch.UntypedStorage, size: int) -> None:

            self._orig_resize(st, size)

            winfo, _ = self._WINFO.get(st, (None, None))

            if winfo is not None and winfo.size != st.size():

                old_mem_consumed = winfo.mem_consumed

                winfo.update_mem_consumed(st)

                self._update_snap(

                    _UpdateType.SIZE, winfo, old_mem_consumed=old_mem_consumed

                )



        torch.UntypedStorage.resize_ = resize_                                           



    def _restore_resize(self) -> None:

        torch.UntypedStorage.resize_ = self._orig_resize                               



    def _update_peak_stats(self, peak_state: _State) -> None:

                                                                                         

                                                                                           

                                                                                   

                                                                                    

                                                                                   

        curr_snap = self._curr_mem_snap



        for mod_stats in self.memory_tracking.values():

            if mod_stats.mod_fqn in self._mod_tracker.parents:

                if peak_state in mod_stats.snapshots:

                    for dev, dev_snap in curr_snap.items():

                        if mod_stats.local_peak.get(dev, 0) < dev_snap[_TOTAL_KEY]:

                            mod_stats.local_peak[dev] = dev_snap[_TOTAL_KEY]

                            mod_stats.snapshots[peak_state][-1][dev] = deepcopy(

                                dev_snap

                            )



        for dev, dev_snap in curr_snap.items():

            if self._peak_mem.get(dev, 0) < dev_snap[_TOTAL_KEY]:

                self._peak_mem[dev] = dev_snap[_TOTAL_KEY]

                self._peak_mem_snap[dev] = deepcopy(dev_snap)



    def _track(self, reftype: _RefType, t: torch.Tensor) -> None:

                                                                                   

                                                                                             

                                                                                   

        sts = get_untyped_storages(t)

        for st in sts:

            winfo, _ = self._WINFO.get(st, (None, None))

            if winfo is not None:

                if winfo.size != st.size():

                    old_mem_consumed = winfo.mem_consumed

                    winfo.update_mem_consumed(st)

                    self._update_snap(

                        _UpdateType.SIZE, winfo, old_mem_consumed=old_mem_consumed

                    )

                return

            else:

                winfo, w_st = _WeakRefInfo.create_winfo(

                    st, t.device, reftype, self._delete_callback

                )

                self._WINFO[st] = (winfo, w_st)

                                                                                   

                if winfo.mem_consumed > 0:

                    self._update_snap(_UpdateType.ADD, winfo)



    def get_tracker_snapshot(

        self, type: str = "current"

    ) -> dict[torch.device, dict[str, int]]:

        

        if type == "current":

            return deepcopy(self._curr_mem_snap)

        elif type == "peak":

            return deepcopy(self._peak_mem_snap)

        else:

            raise ValueError(f"Invalid type {type}")



    def _track_module_params_and_buffers(

        self, module: nn.Module, install_grad_hooks: bool = True

    ) -> tuple[int, int]:

                                                                                

                                                                        

                                                                                  

                                                                        

                                                                         

        def _grad_hook(grad: torch.Tensor) -> None:

            self._update_and_maybe_create_winfos(

                grad,

                _MemRefType.GRAD,

            )



        param_memory = 0

        for param in module.parameters():

            winfos = self._update_and_maybe_create_winfos(

                param,

                _MemRefType.PARAM,

            )

            param_memory += sum(winfo.mem_consumed for winfo in winfos)

            if param.grad is not None:

                self._update_and_maybe_create_winfos(

                    param.grad,

                    _MemRefType.GRAD,

                )

            if (

                self._param_to_grad_hook_handles.get(param, None) is None

                and install_grad_hooks

            ):

                grad_hook_handle = param.register_hook(_grad_hook)

                post_acc_grad_hook_handle = param.register_post_accumulate_grad_hook(

                    lambda p: (_grad_hook(p.grad))

                )

                self._param_to_grad_hook_handles[param] = (

                    grad_hook_handle,

                    post_acc_grad_hook_handle,

                )

        buffer_memory = 0

        for buffer in module.buffers():

            winfos = self._update_and_maybe_create_winfos(

                buffer,

                _MemRefType.BUFFER,

            )

            buffer_memory += sum(winfo.mem_consumed for winfo in winfos)

        return (param_memory, buffer_memory)



    def _track_inputs_or_outputs(self, args: Any) -> int:

                                                                               

        input_or_output_memory = 0



        def add_inps_or_outs(t: torch.Tensor) -> None:

            nonlocal input_or_output_memory

            sts = get_untyped_storages(t)

            for st in sts:

                winfo, _ = self._WINFO.get(st, (None, None))

                if winfo is not None:

                    input_or_output_memory += winfo.mem_consumed



        tree_map_only(torch.Tensor, add_inps_or_outs, args)

        return input_or_output_memory



    def _pre_fw_hook(self, module: nn.Module, inputs: Any) -> None:

                                                                                                       

                                                                       

                                                                                                               

                                                                                                              

                                                                   

                                                                                                                   

                                                                                                              

                                                                                

                                                                                                                  

                                                                                                                  

                                                                                                                   

                                                                                      

                                                                                                          

        mod_name = self._mod_tracker.get_known_fqn(module)

        assert mod_name is not None

        if module not in self.memory_tracking:

            mod_stats = _ModMemStats(mod_name)

            param_mem, buffer_mem = self._track_module_params_and_buffers(

                module, install_grad_hooks=True

            )

            input_mem = self._track_inputs_or_outputs(inputs)

            mod_stats.parameter_mem = param_mem

            mod_stats.buffer_mem = buffer_mem

            mod_stats.input_mem = input_mem

            self.memory_tracking[module] = mod_stats

            state = _ModState.PRE_FW



        elif self._mod_tracker.is_bw:

            mod_stats = self.memory_tracking[module]

            state = _ModState.PRE_FW_AC

            if self._ac_mod is None:

                self._ac_mod = weakref.ref(module)

                self._in_ac = True

        else:

            parents = set(self._mod_tracker.parents) - {mod_name}

            if len(parents) == 1 and "Global" in parents:

                raise NotImplementedError(

                    "MemTracker does not support memory tracking for multiple iterative calls."

                    " Either use ``reset_mod_stats`` to clear module memory stats for the previous iteration"

                    " or file a github issue if you need this feature."

                )

            mod_stats = self.memory_tracking[module]

            state = _ModState.PRE_FW

            input_mem = self._track_inputs_or_outputs(inputs)

            mod_stats.mod_fqn = mod_name

            mod_stats.input_mem = input_mem



        mem_snapshot = self.get_tracker_snapshot()

        if state == _ModState.PRE_FW:

            mod_stats.local_peak = {

                dev: dev_snap[_TOTAL_KEY] for dev, dev_snap in mem_snapshot.items()

            }

            mod_stats.snapshots.setdefault(_ModState.PEAK_FW, []).append(mem_snapshot)

        mod_stats.snapshots.setdefault(state, []).append(deepcopy(mem_snapshot))



    def _post_fw_hook(self, module: nn.Module, inputs: Any, outputs: Any) -> None:

                                                                                                        

                                                                       

                                                                                                                 

                                                                        

                                                                             

                                                         

        mod_stats = self.memory_tracking[module]

        if self._mod_tracker.is_bw:

            state = _ModState.POST_FW_AC

            if self._ac_mod is not None and self._ac_mod() is module:

                self._ac_mod = None

                self._in_ac = False

        else:

            state = _ModState.POST_FW

            output_mem = self._track_inputs_or_outputs(outputs)

            mod_stats.output_mem = output_mem

        mod_stats.snapshots.setdefault(state, []).append(self.get_tracker_snapshot())



    def _pre_bw_hook(self, module: nn.Module, args: Any) -> None:

                                                                                                        

                                                                                                         

                                                  

                                                                                                      

                                                                 

        if module is None:

            warnings.warn("Module is None. Skipping PRE_BW hook.", stacklevel=2)

            return

        mod_stats = self.memory_tracking[module]

        mem_snapshot = self.get_tracker_snapshot()

        mod_stats.local_peak = {

            dev: dev_snap[_TOTAL_KEY] for dev, dev_snap in mem_snapshot.items()

        }

        mod_stats.snapshots.setdefault(_ModState.PEAK_BW, []).append(mem_snapshot)

        mod_stats.snapshots.setdefault(_ModState.PRE_BW, []).append(

            deepcopy(mem_snapshot)

        )



    def _post_bw_hook(self, module: nn.Module, args: Any) -> None:

                                                                                                         

                                                    

                                                                                                     

                                                                 

        if module is None:

            warnings.warn("Module is None. Skipping POST_BW hook.", stacklevel=2)

            return

        mod_stats = self.memory_tracking[module]

        mod_stats.snapshots.setdefault(_ModState.POST_BW, []).append(

            self.get_tracker_snapshot()

        )



    def _track_optimizer_states(

        self, reftype: _RefType, optimizer: optim.Optimizer

    ) -> None:

        for states in optimizer.state.values():

            for val in states.values():

                if isinstance(val, torch.Tensor):

                    self._update_and_maybe_create_winfos(

                        val,

                        reftype,

                    )



    def _register_global_optimizer_hook(self) -> None:

                                                                              

                                                                                             

                                                                                          

        def _opt_step_pre_hook(

            optimizer: optim.Optimizer, args: Any, kwargs: Any

        ) -> None:

            self._in_opt = True



        def _opt_step_post_hook(

            optimizer: optim.Optimizer, args: Any, kwargs: Any

        ) -> None:

            self._track_optimizer_states(_MemRefType.OPT, optimizer)

            self._in_opt = False



        self._optimizer_hook_handles = (

            register_optimizer_step_pre_hook(_opt_step_pre_hook),

            register_optimizer_step_post_hook(_opt_step_post_hook),

        )



    def _deregister_param_and_optimizer_hooks(self) -> None:

        for (

            grad_hook_handle,

            post_acc_grad_hook_handle,

        ) in self._param_to_grad_hook_handles.values():

            grad_hook_handle.remove()

            post_acc_grad_hook_handle.remove()

        self._param_to_grad_hook_handles.clear()



        if self._optimizer_hook_handles is not None:

            for handle in self._optimizer_hook_handles:

                handle.remove()

            self._optimizer_hook_handles = None



    def track_external(

        self, *external: Union[nn.Module, optim.Optimizer, torch.Tensor]

    ) -> None:

        

        flat_external, _ = tree_flatten(external)

        for obj in flat_external:

            if isinstance(obj, torch.Tensor):

                self._update_and_maybe_create_winfos(

                    obj,

                    _MemRefType.OTH,

                )

            elif isinstance(obj, torch.nn.Module):

                self._track_module_params_and_buffers(obj, install_grad_hooks=False)

            elif isinstance(obj, optim.Optimizer):

                self._track_optimizer_states(_MemRefType.OPT, obj)

            elif obj is None:

                continue

            else:

                raise TypeError(

                    f"Object of type {type(obj)} is not supported for tracking. "

                    f"Only stateful objects like modules, optimizers, and tensors are supported."

                )



    def display_snapshot(

        self, type: str = "current", units: str = "B", tabulate: bool = False

    ) -> None:

        

        snapshot = self.get_tracker_snapshot(type)

        if tabulate:

            _print_snapshot_tabular(snapshot, units)

        else:

            _print_snapshot(snapshot, units)



    def display_modulewise_snapshots(

        self, depth: int = 2, units: str = "B", tabulate: bool = False

    ) -> None:

        



        def natural_sort_key(s: str) -> list[Union[int, str]]:

            return [

                int(text) if text.isdigit() else text.lower()

                for text in re.split("([0-9]+)", s)

            ]



        for mod_stats in sorted(

            self.memory_tracking.values(),

            key=lambda m_stats: natural_sort_key(m_stats.mod_fqn),

        ):

            mod_fqn = mod_stats.mod_fqn

            mod_depth = mod_fqn.count(".") + 1

            if mod_depth > depth:

                continue

            print(f"Module:  {mod_fqn}")

            if tabulate:

                _print_state_snapshots_tabular(mod_stats.snapshots, units)

            else:

                _print_state_snapshots(mod_stats.snapshots, units)



    def reset_mod_stats(self) -> None:

        

        self.memory_tracking.clear()



    def _track_dtensor_dispatch(self) -> None:

        def track_dtensor_dispatch(

            op_call: torch._ops.OpOverload,

            args: tuple[object, ...],

            kwargs: dict[str, object],

        ) -> object:

            with (

                self

                if op_call in DTensor._op_dispatcher._custom_op_handlers

                else nullcontext()

            ):

                return self._orig_dtensor_dispatch(op_call, args, kwargs)



        DTensor._op_dispatcher.dispatch = track_dtensor_dispatch                                           



    def _restore_dtensor_dispatch(self) -> None:

        DTensor._op_dispatcher.dispatch = self._orig_dtensor_dispatch                               



    def __enter__(self) -> "MemTracker":

        if self._depth == 0:

            self._register_global_optimizer_hook()

            self._mod_tracker.register_user_hooks(

                self._pre_fw_hook,

                self._post_fw_hook,

                self._pre_bw_hook,

                self._post_bw_hook,

            )

            self._track_resize()

            self._track_dtensor_dispatch()

            self._peak_mem_snap = self.get_tracker_snapshot()

            self._peak_mem = {

                dev: dev_snap[_TOTAL_KEY]

                for dev, dev_snap in self._peak_mem_snap.items()

            }

            self._mod_tracker.__enter__()

        super().__enter__()

        self._depth += 1

        return self



    def __exit__(self, *args: Any) -> None:

        self._depth -= 1

        if self._depth == 0:

            self._deregister_param_and_optimizer_hooks()

            self._mod_tracker.clear_user_hooks()

            self._restore_resize()

            self._restore_dtensor_dispatch()

            self._mod_tracker.__exit__(*args)

        super().__exit__(*args)



    def __torch_dispatch__(self, func, types, args=(), kwargs=None):                                

        if (

            func == torch.ops._c10d_functional.wait_tensor.default

            and active_fake_mode()

        ):

                                                                                                          

                                                                                             

            res = args[0]

        else:

            res = func(*args, **kwargs or {})

                                                                                     

                                                                                                

                                                 

        if self._in_opt:

            reftype = _MemRefType.OPT

        elif self._mod_tracker.is_bw and not self._in_ac:

            reftype = _MemRefType.TEMP

        else:

            reftype = _MemRefType.ACT

        tree_map_only(torch.Tensor, partial(self._track, reftype), res)

        peak_state = _ModState.PEAK_BW if self._mod_tracker.is_bw else _ModState.PEAK_FW

        self._update_peak_stats(peak_state)

        return res

