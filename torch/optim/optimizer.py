                          

"""Base optimizer."""



import functools

import warnings

from collections import defaultdict, OrderedDict

from collections.abc import Hashable, Iterable, Sequence

from copy import deepcopy

from itertools import chain

from typing import Any, Callable, cast, Optional, overload, TypeVar, Union

from typing_extensions import ParamSpec, Self, TypeAlias



import torch

import torch.utils.hooks as hooks

from torch.utils._foreach_utils import (

    _get_foreach_kernels_supported_devices,

    _get_fused_kernels_supported_devices,

    _group_tensors_by_device_and_dtype,

    Indices,

    TensorListList,

)

from torch.utils.hooks import RemovableHandle





_T = TypeVar("_T")

_P = ParamSpec("_P")



Args: TypeAlias = tuple[Any, ...]

Kwargs: TypeAlias = dict[str, Any]

StateDict: TypeAlias = dict[str, Any]

DeviceDict: TypeAlias = dict[Optional[torch.device], torch.Tensor]

DeviceDtypeDict: TypeAlias = dict[

    Optional[tuple[torch.device, torch.dtype]], torch.Tensor

]



GlobalOptimizerPreHook: TypeAlias = Callable[

    ["Optimizer", Args, Kwargs], Optional[tuple[Args, Kwargs]]

]

GlobalOptimizerPostHook: TypeAlias = Callable[["Optimizer", Args, Kwargs], None]



__all__ = [

    "Optimizer",

    "register_optimizer_step_pre_hook",

    "register_optimizer_step_post_hook",

]

_global_optimizer_pre_hooks: dict[int, GlobalOptimizerPreHook] = OrderedDict()

_global_optimizer_post_hooks: dict[int, GlobalOptimizerPostHook] = OrderedDict()

_foreach_supported_types = [torch.Tensor, torch.nn.parameter.Parameter]





class _RequiredParameter:

    



    def __repr__(self) -> str:

        return "<required parameter>"





required = _RequiredParameter()





def _use_grad_for_differentiable(func: Callable[_P, _T]) -> Callable[_P, _T]:

    def _use_grad(*args: _P.args, **kwargs: _P.kwargs) -> _T:

        import torch._dynamo



        self = cast(Optimizer, args[0])                                         

        prev_grad = torch.is_grad_enabled()

        try:

                                        

                                                                                        

                                                                                                          

                                                                                                                    

                                                                                         

                                                                                                                

                                                                                                                         

                                                                         

                                                                                                                       

                                                                                                                             

                                                                                          

                                                                  

            torch.set_grad_enabled(self.defaults["differentiable"])

            torch._dynamo.graph_break()

            ret = func(*args, **kwargs)

        finally:

            torch._dynamo.graph_break()

            torch.set_grad_enabled(prev_grad)

        return ret



    functools.update_wrapper(_use_grad, func)

    return _use_grad





def _get_value(x):

                                                                  

    if not torch.jit.is_scripting() and torch.compiler.is_compiling():

        return x

    else:

        return x.item() if isinstance(x, torch.Tensor) else x





def _stack_if_compiling(x):

    if not torch.jit.is_scripting() and torch.compiler.is_compiling():

        return torch.stack(x)

    else:

        return x





def _disable_dynamo_if_unsupported(

    single_tensor_fn: Optional[Callable[..., object]] = None,

) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:

                                   

                                                   

                                                 

                                       

    if single_tensor_fn:

        globals()[single_tensor_fn.__name__] = single_tensor_fn



    def wrapper(func: Callable[_P, _T]) -> Callable[_P, _T]:

        import inspect



        disabled_func = torch._disable_dynamo(func)

        ps = inspect.signature(func).parameters

        has_state_steps = True

        try:

            state_steps_ind = list(ps.keys()).index("state_steps")

        except ValueError:

            has_state_steps = False



                                                           

                                                        

                                                                                

                                                                                

                                                                         

        @functools.wraps(func)

        def maybe_fallback(*args: _P.args, **kwargs: _P.kwargs):

            if torch.compiler.is_compiling() and (

                not kwargs.get("capturable", False)

                and has_state_steps

                and (arg := args[state_steps_ind])

                and isinstance(arg, Sequence)

                and arg[0].is_cuda

                or (

                    "state_steps" in kwargs

                    and (kwarg := kwargs["state_steps"])

                    and isinstance(kwarg, Sequence)

                    and kwarg[0].is_cuda

                )

            ):

                return disabled_func(*args, **kwargs)

            else:

                return func(*args, **kwargs)



        return maybe_fallback



    return wrapper





                                                                              

                                                                                 

                                                                                    

                                                                               

                                                                           

                                

def _default_to_fused_or_foreach(

    params: list[torch.Tensor], differentiable: bool, use_fused: bool = False

) -> tuple[bool, bool]:

    if torch.jit.is_scripting() or differentiable:

        return False, False



    fused_supported_devices = _get_fused_kernels_supported_devices()

    foreach_supported_devices = _get_foreach_kernels_supported_devices()

    fused = use_fused and all(

        p is None

        or (

            type(p) in _foreach_supported_types

            and p.device.type in fused_supported_devices

            and torch.is_floating_point(p)

        )

        for p in params

    )

    foreach = not fused and all(

        p is None

        or (

            type(p) in _foreach_supported_types

            and p.device.type in foreach_supported_devices

        )

        for p in params

    )

    return fused, foreach





def _device_dtype_check_for_fused(

    p: torch.Tensor, cuda_unsupported: bool = False

) -> None:

    fused_supported_devices = _get_fused_kernels_supported_devices()

    if cuda_unsupported:

        fused_supported_devices.remove("cuda")

    if not (p.device.type in fused_supported_devices and torch.is_floating_point(p)):

        raise RuntimeError(

            "`fused=True` requires all the params to be floating point Tensors of "

            f"supported devices: {fused_supported_devices} but {p.dtype} and {p.device.type}"

        )





def _view_as_real(params, *state_and_grads):

    for i, p in enumerate(params):

        if torch.is_complex(p):

            params[i] = torch.view_as_real(params[i])

            for s in state_and_grads:

                s[i] = torch.view_as_real(s[i])





def _get_scalar_dtype(is_fused=None):

    if is_fused:

        return torch.float32

    return (

        torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32

    )





def _get_capturable_supported_devices(supports_xla: bool = True) -> list[str]:

    

    capturable_supported_devices = ["cuda", "xpu", "hpu"]

    if not torch.jit.is_scripting():

        capturable_supported_devices.append(torch._C._get_privateuse1_backend_name())

    if supports_xla:

        capturable_supported_devices.append("xla")

    return capturable_supported_devices





def _to_scalar(x):

    

    if isinstance(x, torch.Tensor) and x.dim() != 0:

        return x.squeeze()

    else:

        return x





                                     

_params_doc = r"""params (iterable): iterable of parameters or named_parameters to optimize
            or iterable of dicts defining parameter groups. When using named_parameters,
            all parameters in all groups should be named"""



_foreach_doc = r"""foreach (bool, optional): whether foreach implementation of optimizer
            is used. If unspecified by the user (so foreach is None), we will try to use
            foreach over the for-loop implementation on CUDA, since it is usually
            significantly more performant. Note that the foreach implementation uses
            ~ sizeof(params) more peak memory than the for-loop version due to the intermediates
            being a tensorlist vs just one tensor. If memory is prohibitive, batch fewer
            parameters through the optimizer at a time or switch this flag to False (default: None)"""



_fused_doc = r"""fused (bool, optional): whether the fused implementation is used.
            Currently, `torch.float64`, `torch.float32`, `torch.float16`, and `torch.bfloat16`
            are supported. (default: None)

    .. note:: The foreach and fused implementations are typically faster than the for-loop,
              single-tensor implementation, with fused being theoretically fastest with both
              vertical and horizontal fusion. As such, if the user has not specified either
              flag (i.e., when foreach = fused = None), we will attempt defaulting to the foreach
              implementation when the tensors are all on CUDA. Why not fused? Since the fused
              implementation is relatively new, we want to give it sufficient bake-in time.
              To specify fused, pass True for fused. To force running the for-loop
              implementation, pass False for either foreach or fused. """



_capturable_doc = r"""capturable (bool, optional): whether this instance is safe to
            capture in a graph, whether for CUDA graphs or for torch.compile support.
            Tensors are only capturable when on supported :ref:`accelerators<accelerators>`.
            Passing True can impair ungraphed performance, so if you don't intend to graph
            capture this instance, leave it False (default: False)"""



_differentiable_doc = r"""differentiable (bool, optional): whether autograd should
            occur through the optimizer step in training. Otherwise, the step()
            function runs in a torch.no_grad() context. Setting to True can impair
            performance, so leave it False if you don't intend to run autograd
            through this instance (default: False)"""



_maximize_doc = r"""maximize (bool, optional): maximize the objective with respect to the
            params, instead of minimizing (default: False)"""





def register_optimizer_step_pre_hook(hook: GlobalOptimizerPreHook) -> RemovableHandle:

    

    handle = hooks.RemovableHandle(_global_optimizer_pre_hooks)

    _global_optimizer_pre_hooks[handle.id] = hook

    return handle





def register_optimizer_step_post_hook(hook: GlobalOptimizerPostHook) -> RemovableHandle:

    

    handle = hooks.RemovableHandle(_global_optimizer_post_hooks)

    _global_optimizer_post_hooks[handle.id] = hook

    return handle





ParamsT: TypeAlias = Union[

    Iterable[torch.Tensor], Iterable[dict[str, Any]], Iterable[tuple[str, torch.Tensor]]

]



R = TypeVar("R")

T = TypeVar("T")





class Optimizer:

    



    OptimizerPreHook: TypeAlias = Callable[

        [Self, Args, Kwargs],                      

        Optional[tuple[Args, Kwargs]],

    ]

    OptimizerPostHook: TypeAlias = Callable[[Self, Args, Kwargs], None]                      



    _optimizer_step_pre_hooks: dict[int, OptimizerPreHook]

    _optimizer_step_post_hooks: dict[int, OptimizerPostHook]

    _optimizer_state_dict_pre_hooks: 'OrderedDict[int, Callable[["Optimizer"], None]]'

    _optimizer_state_dict_post_hooks: (

        'OrderedDict[int, Callable[["Optimizer", StateDict], Optional[StateDict]]]'

    )

    _optimizer_load_state_dict_pre_hooks: (

        'OrderedDict[int, Callable[["Optimizer", StateDict], Optional[StateDict]]]'

    )

    _optimizer_load_state_dict_post_hooks: (

        'OrderedDict[int, Callable[["Optimizer"], None]]'

    )



    def __init__(self, params: ParamsT, defaults: dict[str, Any]) -> None:              

        torch._C._log_api_usage_once("python.optimizer")

        self.defaults = defaults

        self._optimizer_step_pre_hooks = OrderedDict()

        self._optimizer_step_post_hooks = OrderedDict()

        self._optimizer_state_dict_pre_hooks = OrderedDict()

        self._optimizer_state_dict_post_hooks = OrderedDict()

        self._optimizer_load_state_dict_pre_hooks = OrderedDict()

        self._optimizer_load_state_dict_post_hooks = OrderedDict()



        self._patch_step_function()



        if isinstance(params, torch.Tensor):

            raise TypeError(

                "params argument given to the optimizer should be "

                "an iterable of Tensors or dicts, but got " + torch.typename(params)

            )



        self.state: defaultdict[torch.Tensor, Any] = defaultdict(dict)

        self.param_groups: list[dict[str, Any]] = []



        param_groups = list(params)

        if len(param_groups) == 0:

            raise ValueError("optimizer got an empty parameter list")

        if not isinstance(param_groups[0], dict):

            param_groups = [{"params": param_groups}]



        for param_group in param_groups:

            self.add_param_group(cast(dict, param_group))



                                                                                                

                                    

                                                         

        self._warned_capturable_if_run_uncaptured = True



    def __getstate__(self) -> dict[str, Any]:              

        return {

            "defaults": self.defaults,

            "state": self.state,

            "param_groups": self.param_groups,

        }



    def __setstate__(self, state: dict[str, Any]) -> None:              

        self.__dict__.update(state)

        if "_optimizer_step_pre_hooks" not in self.__dict__:

            self._optimizer_step_pre_hooks = OrderedDict()

        if "_optimizer_step_post_hooks" not in self.__dict__:

            self._optimizer_step_post_hooks = OrderedDict()

        if "_optimizer_state_dict_pre_hooks" not in self.__dict__:

            self._optimizer_state_dict_pre_hooks = OrderedDict()

        if "_optimizer_state_dict_post_hooks" not in self.__dict__:

            self._optimizer_state_dict_post_hooks = OrderedDict()

        if "_optimizer_load_state_dict_pre_hooks" not in self.__dict__:

            self._optimizer_load_state_dict_pre_hooks = OrderedDict()

        if "_optimizer_load_state_dict_post_hooks" not in self.__dict__:

            self._optimizer_load_state_dict_post_hooks = OrderedDict()

        self._patch_step_function()                                              

        self.defaults.setdefault("differentiable", False)



    def __repr__(self) -> str:              

        format_string = self.__class__.__name__ + " ("

        for i, group in enumerate(self.param_groups):

            format_string += "\n"

            format_string += f"Parameter Group {i}\n"

            for key in sorted(group.keys()):

                if key != "params":

                    format_string += f"    {key}: {group[key]}\n"

        format_string += ")"

        return format_string



                                        

    def _cuda_graph_capture_health_check(self) -> None:

                                           

                                                                                  

                                                                                      

                                                                              

                                                                                    

                                                                                   

                                                       

                                                                                                                              

                                                                     

                                                                                 

        if (

            not torch.compiler.is_compiling()

            and torch.backends.cuda.is_built()

            and torch.cuda.is_available()

        ):

            capturing = torch.cuda.is_current_stream_capturing()



            if capturing and not all(

                group["capturable"] for group in self.param_groups

            ):

                raise RuntimeError(

                    "Attempting CUDA graph capture of step() for an instance of "

                    + self.__class__.__name__

                    + " but param_groups' capturable is False."

                )



            if (

                (not getattr(self, "_warned_capturable_if_run_uncaptured", False))

                and all(group["capturable"] for group in self.param_groups)

                and (not capturing)

            ):

                warnings.warn(

                    "This instance was constructed with capturable=True or some of all the param_groups came with capturable=True, "

                    "but step() is running without CUDA graph capture. If you never intend to graph-capture this "

                    "instance, capturable=True can impair performance, and you should set capturable=False."

                )

                self._warned_capturable_if_run_uncaptured = True



    def _optimizer_step_code(self) -> None:

        



    @staticmethod

    def profile_hook_step(func: Callable[_P, R]) -> Callable[_P, R]:              

        @functools.wraps(func)

        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> R:

            self, *_ = args

            self = cast(Optimizer, self)

            profile_name = f"Optimizer.step#{self.__class__.__name__}.step"

            with torch.autograd.profiler.record_function(profile_name):

                                               

                for pre_hook in chain(

                    _global_optimizer_pre_hooks.values(),

                    self._optimizer_step_pre_hooks.values(),

                ):

                    result = pre_hook(self, args, kwargs)

                    if result is not None:

                        if isinstance(result, tuple) and len(result) == 2:

                            args, kwargs = result                            

                        else:

                            raise RuntimeError(

                                f"{func} must return None or a tuple of (new_args, new_kwargs), but got {result}."

                            )



                out = func(*args, **kwargs)

                self._optimizer_step_code()



                                                

                for post_hook in chain(

                    self._optimizer_step_post_hooks.values(),

                    _global_optimizer_post_hooks.values(),

                ):

                    post_hook(self, args, kwargs)



                return out



        return wrapper



    @staticmethod

    def _group_tensors_by_device_and_dtype(

        tensorlistlist: TensorListList,

        with_indices: bool = False,

    ) -> Union[

        dict[tuple[None, None], tuple[TensorListList, Indices]],

        dict[tuple[torch.device, torch.dtype], tuple[TensorListList, Indices]],

    ]:

        

        if torch.compiler.is_compiling():

            return {(None, None): (tensorlistlist, list(range(len(tensorlistlist[0]))))}

        else:

            return _group_tensors_by_device_and_dtype(tensorlistlist, with_indices)                                        



    def _patch_step_function(self) -> None:

        self._zero_grad_profile_name = (

            f"Optimizer.zero_grad#{self.__class__.__name__}.zero_grad"

        )

        hooked = getattr(self.__class__.step, "hooked", None)

        if not hooked:

            self.__class__.step = self.profile_hook_step(self.__class__.step)                            

            self.__class__.step.hooked = True                              



    def register_step_pre_hook(self, hook: OptimizerPreHook) -> RemovableHandle:

        

        handle = hooks.RemovableHandle(self._optimizer_step_pre_hooks)

        self._optimizer_step_pre_hooks[handle.id] = hook

        return handle



    def register_step_post_hook(self, hook: OptimizerPostHook) -> RemovableHandle:

        

        handle = hooks.RemovableHandle(self._optimizer_step_post_hooks)

        self._optimizer_step_post_hooks[handle.id] = hook

        return handle



    def register_state_dict_pre_hook(

        self, hook: Callable[["Optimizer"], None], prepend: bool = False

    ) -> RemovableHandle:              

        

        handle = hooks.RemovableHandle(self._optimizer_state_dict_pre_hooks)

        self._optimizer_state_dict_pre_hooks[handle.id] = hook

        if prepend:

            self._optimizer_state_dict_pre_hooks.move_to_end(handle.id, last=False)

        return handle



    def register_state_dict_post_hook(

        self,

        hook: Callable[["Optimizer", StateDict], Optional[StateDict]],

        prepend: bool = False,

    ) -> RemovableHandle:

        

        handle = hooks.RemovableHandle(self._optimizer_state_dict_post_hooks)

        self._optimizer_state_dict_post_hooks[handle.id] = hook

        if prepend:

            self._optimizer_state_dict_post_hooks.move_to_end(handle.id, last=False)

        return handle



    @torch._disable_dynamo

    def state_dict(self) -> StateDict:

        

        for pre_hook in self._optimizer_state_dict_pre_hooks.values():

            pre_hook(self)



                                               

        param_mappings: dict[int, int] = {}

        start_index = 0



        def pack_group(group: dict[str, Any]) -> dict[str, Any]:

            nonlocal start_index

            packed = {k: v for k, v in group.items() if k != "params"}

            param_mappings.update(

                {

                    id(p): i

                    for i, p in enumerate(group["params"], start_index)

                    if id(p) not in param_mappings

                }

            )

            packed["params"] = [param_mappings[id(p)] for p in group["params"]]

            start_index += len(packed["params"])

            return packed



        param_groups = [pack_group(g) for g in self.param_groups]

                                                  

        packed_state = {

            (param_mappings[id(k)] if isinstance(k, torch.Tensor) else k): v

            for k, v in self.state.items()

        }



        state_dict = {

            "state": packed_state,

            "param_groups": param_groups,

        }



        for post_hook in self._optimizer_state_dict_post_hooks.values():

            hook_result = post_hook(self, state_dict)

            if hook_result is not None:

                state_dict = hook_result

        return state_dict



    @staticmethod

    def _process_value_according_to_param_policy(

        param: torch.Tensor,

        value: torch.Tensor,

        param_id: int,

        param_groups: list[dict[Any, Any]],

        key: Hashable = None,

    ) -> torch.Tensor:

                                                                             

                                                              

                                                                                               

                                                                                

        fused = False

        capturable = False

        assert param_groups is not None

        for pg in param_groups:

            if param_id in pg["params"]:

                fused = pg["fused"] if "fused" in pg else False

                capturable = pg["capturable"] if "capturable" in pg else False

                break

        if key == "step":

            if capturable or fused:

                return value.to(dtype=torch.float32, device=param.device)

            else:

                return value

        else:

            if param.is_floating_point():

                return value.to(dtype=param.dtype, device=param.device)

            else:

                return value.to(device=param.device)



    def register_load_state_dict_pre_hook(

        self,

        hook: Callable[["Optimizer", StateDict], Optional[StateDict]],

        prepend: bool = False,

    ) -> RemovableHandle:                   

        

        handle = hooks.RemovableHandle(self._optimizer_load_state_dict_pre_hooks)

        self._optimizer_load_state_dict_pre_hooks[handle.id] = hook

        if prepend:

            self._optimizer_load_state_dict_pre_hooks.move_to_end(handle.id, last=False)

        return handle



    def register_load_state_dict_post_hook(

        self, hook: Callable[["Optimizer"], None], prepend: bool = False

    ) -> RemovableHandle:                   

        

        handle = hooks.RemovableHandle(self._optimizer_load_state_dict_post_hooks)

        self._optimizer_load_state_dict_post_hooks[handle.id] = hook

        if prepend:

            self._optimizer_load_state_dict_post_hooks.move_to_end(

                handle.id, last=False

            )                              

        return handle



    @torch._disable_dynamo

    def load_state_dict(self, state_dict: StateDict) -> None:

        

                                                        

        state_dict = state_dict.copy()



        for pre_hook in self._optimizer_load_state_dict_pre_hooks.values():

            hook_result = pre_hook(self, state_dict)

            if hook_result is not None:

                state_dict = hook_result



                                 

        groups = self.param_groups



                                                                      

        saved_groups = deepcopy(state_dict["param_groups"])



        if len(groups) != len(saved_groups):

            raise ValueError(

                "loaded state dict has a different number of parameter groups"

            )

        param_lens = (len(g["params"]) for g in groups)

        saved_lens = (len(g["params"]) for g in saved_groups)

        if any(p_len != s_len for p_len, s_len in zip(param_lens, saved_lens)):

            raise ValueError(

                "loaded state dict contains a parameter group "

                "that doesn't match the size of optimizer's group"

            )



                          

        id_map = dict(

            zip(

                chain.from_iterable(g["params"] for g in saved_groups),

                chain.from_iterable(g["params"] for g in groups),

            )

        )



        def _cast(param, value, param_id=None, param_groups=None, key=None):

            

            if isinstance(value, torch.Tensor):

                return Optimizer._process_value_according_to_param_policy(

                    param, value, param_id, param_groups, key

                )

            elif isinstance(value, dict):

                return {

                    k: _cast(

                        param, v, param_id=param_id, param_groups=param_groups, key=k

                    )

                    for k, v in value.items()

                }

            elif isinstance(value, Iterable):

                return type(value)(

                    _cast(param, v, param_id=param_id, param_groups=param_groups)

                    for v in value

                )                          

            else:

                return value



                                                                                

                                                                          

                                  

        state: defaultdict[torch.Tensor, dict[Any, Any]] = defaultdict(dict)

        for k, v in state_dict["state"].items():

            if k in id_map:

                param = id_map[k]

                state[param] = _cast(

                    param, v, param_id=k, param_groups=state_dict["param_groups"]

                )

            else:

                state[k] = v



                                                               

        def update_group(

            group: dict[str, Any], new_group: dict[str, Any]

        ) -> dict[str, Any]:

            new_group["params"] = group["params"]

            if "param_names" in group and "param_names" not in new_group:

                new_group["param_names"] = group["param_names"]

            return new_group



        param_groups = [update_group(g, ng) for g, ng in zip(groups, saved_groups)]

        self.__setstate__({"state": state, "param_groups": param_groups})



        for post_hook in self._optimizer_load_state_dict_post_hooks.values():

            post_hook(self)



    @torch._disable_dynamo

    def zero_grad(self, set_to_none: bool = True) -> None:

        

        foreach = self.defaults.get("foreach", False) or self.defaults.get(

            "fused", False

        )



        if not hasattr(self, "_zero_grad_profile_name"):

            self._patch_step_function()



        per_device_and_dtype_grads: Optional[

            defaultdict[torch.device, defaultdict[torch.dtype, list[torch.Tensor]]]

        ]

        if foreach:

            per_device_and_dtype_grads = defaultdict(lambda: defaultdict(list))

        else:

            per_device_and_dtype_grads = None



        with torch.autograd.profiler.record_function(self._zero_grad_profile_name):

            for group in self.param_groups:

                for p in group["params"]:

                    if p.grad is not None:

                        if set_to_none:

                            p.grad = None

                        else:

                            if p.grad.grad_fn is not None:

                                p.grad.detach_()

                            else:

                                p.grad.requires_grad_(False)

                            if not foreach or p.grad.is_sparse:

                                p.grad.zero_()

                            else:

                                assert per_device_and_dtype_grads is not None

                                per_device_and_dtype_grads[p.grad.device][

                                    p.grad.dtype

                                ].append(p.grad)

            if foreach:

                assert per_device_and_dtype_grads is not None

                for per_dtype_grads in per_device_and_dtype_grads.values():

                    for grads in per_dtype_grads.values():

                        torch._foreach_zero_(grads)



    @overload

    def step(self, closure: None = None) -> None: ...



    @overload

    def step(self, closure: Callable[[], float]) -> float: ...



    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:

        

        raise NotImplementedError



    @torch._disable_dynamo

    def add_param_group(self, param_group: dict[str, Any]) -> None:

        

        if not isinstance(param_group, dict):

            raise TypeError(f"param_group must be a dict, but got {type(param_group)}")



        params = param_group["params"]

        if isinstance(params, torch.Tensor):

            param_group["params"] = [params]

        elif isinstance(params, set):

            raise TypeError(

                "optimizer parameters need to be organized in ordered collections, but "

                "the ordering of tensors in sets will change between runs. Please use a list instead."

            )

        else:

            param_group["params"] = list(params)



        extracted_param_tensors = []

        extracted_param_names = []

        for param in param_group["params"]:

            if isinstance(param, tuple):

                param_name = param[0]

                extracted_param_names.append(param_name)

                extracted_param_tensors.append(param[1])

            else:

                extracted_param_tensors.append(param)



        param_group["params"] = extracted_param_tensors

        if len(extracted_param_names) != 0:

            if len(extracted_param_names) == len(extracted_param_tensors):

                param_group["param_names"] = extracted_param_names

            else:

                raise ValueError(

                    "all optimizer params should be with/without names. Some param names are missing"

                )



        for param in param_group["params"]:

            if not isinstance(param, torch.Tensor):

                raise TypeError(

                    "optimizer can only optimize Tensors, "

                    "but one of the params is " + torch.typename(param)

                )

            if not self.defaults.get("differentiable", None) and not (

                param.is_leaf or param.retains_grad

            ):

                raise ValueError("can't optimize a non-leaf Tensor")



        for name, default in self.defaults.items():

            if default is required and name not in param_group:

                raise ValueError(

                    f"parameter group didn't specify a value of required optimization parameter {name}"

                )

            else:

                param_group.setdefault(name, default)



        params = param_group["params"]

        if len(params) != len(set(params)):

            warnings.warn(

                "optimizer contains a parameter group with duplicate parameters; "

                "in future, this will cause an error; "

                "see github.com/pytorch/pytorch/issues/40967 for more information",

                stacklevel=3,

            )



        param_set: set[torch.Tensor] = set()

        for group in self.param_groups:

            param_set.update(set(group["params"]))

            if ("param_names" in param_group) != ("param_names" in group):

                current_group_txt = (

                    "with names" if "param_names" in param_group else "without names"

                )

                raise ValueError(

                    "all optimizer param groups should be with/without names. "

                    f"cannot add param group {current_group_txt} to the optimizer"

                )



        if not param_set.isdisjoint(set(param_group["params"])):

            raise ValueError("some parameters appear in more than one parameter group")



        self.param_groups.append(param_group)

