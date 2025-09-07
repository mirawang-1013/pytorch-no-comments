



import functools

import inspect

import weakref

from dataclasses import dataclass

from types import TracebackType

from typing import Any, Callable, Optional, overload, TYPE_CHECKING, TypeVar, Union

from typing_extensions import ParamSpec



import torch

from torch.compiler import is_compiling

from torch.utils._contextlib import _DecoratorContextManager

from torch.utils._python_dispatch import is_traceable_wrapper_subclass



from . import trace_rules, variables

from .comptime import comptime

from .eval_frame import (

    _set_stance,

    DisableContext,

    DynamoStance,

    innermost_fn,

    RunOnlyContext,

    skip_code,

)

from .exc import IncorrectUsage

from .external_utils import (

    get_nonrecursive_disable_wrapper,

    wrap_dunder_call_ctx_manager,

)

from .utils import _get_error_on_graph_break, _set_error_on_graph_break, is_function





if TYPE_CHECKING:

    from types import FunctionType



    from torch._C._dynamo.eval_frame import (              

        reset_code,

        set_eval_frame,

        set_guard_complete_hook,

        set_guard_error_hook,

        unsupported,

    )



    from .variables import VariableTracker

else:

    for name in dir(torch._C._dynamo.eval_frame):

        if name.startswith("__"):

            continue

        globals()[name] = getattr(torch._C._dynamo.eval_frame, name)





_P = ParamSpec("_P")

_R = TypeVar("_R")

FuncType = Callable[..., Any]

F = TypeVar("F", bound=FuncType)





def run(fn: Optional[Callable[_P, _R]] = None) -> Any:

    

    if fn is not None:

        fn = innermost_fn(fn)

        assert callable(fn)

        return RunOnlyContext()(fn)

    return RunOnlyContext()





def disable(fn=None, recursive=True, *, reason=None, wrapping=True):                                

    

    if recursive:

        if fn is not None:

            fn = innermost_fn(fn)

            assert callable(fn)

            return DisableContext(msg=reason, wrapping=wrapping)(fn)

        return DisableContext(msg=reason, wrapping=wrapping)

    else:



        def wrap(fn: Callable[_P, _R]) -> Callable[_P, _R]:

            fn = innermost_fn(fn)

            assert callable(fn)



            nonrecursive_disable_wrapper = get_nonrecursive_disable_wrapper(fn)

            nonrecursive_disable_wrapper._torchdynamo_disable = True                              

            nonrecursive_disable_wrapper._torchdynamo_disable_msg = reason                              

            nonrecursive_disable_wrapper._torchdynamo_orig_callable = fn                              

            return nonrecursive_disable_wrapper



        if fn is None:

            return wrap

        return wrap(fn)





_nonrecursive_disable_wrapper_code = disable(lambda: None, recursive=False).__code__                              

skip_code(_nonrecursive_disable_wrapper_code)





def skip(fn: Optional[Callable[_P, _R]] = None) -> Callable[..., Any]:

    

    if fn is None:

        return skip

    fn = innermost_fn(fn)

    assert callable(fn)

    skip_code(fn.__code__)

    fn._torchdynamo_disable = True                              

    return fn





class set_stance(_DecoratorContextManager):

    



    _dynamo_forbidden = True



    def __init__(

        self,

        stance: str = "default",

        *,

        skip_guard_eval_unsafe: bool = False,

        force_backend: Union[str, Callable[..., Any], None] = None,

    ) -> None:

        if force_backend is not None and stance != "default":

            raise RuntimeError("non-default stance cannot have force_backend set")



        self.stance = DynamoStance(stance, skip_guard_eval_unsafe, force_backend)

        self.prev = _set_stance(self.stance)



    def __call__(self, fn: F) -> F:

        _set_stance(self.prev)

        wrapper = super().__call__(fn)

                                 

        wrapper._dynamo_forbidden = True                              

        return wrapper



    def __enter__(self) -> None:

        _set_stance(self.stance)



    def __exit__(

        self,

        exc_type: Optional[type[BaseException]],

        exc_val: Optional[BaseException],

        exc_tb: Optional[TracebackType],

    ) -> None:

        _set_stance(self.prev)



    def clone(self) -> "set_stance":

        return self.__class__(self.stance.stance, force_backend=self.stance.backend)





def assume_constant_result(fn):                                

    fn._dynamo_marked_constant = True                              

    return fn





def allow_in_graph(fn):                                

    

    if isinstance(fn, (list, tuple)):

        return [allow_in_graph(x) for x in fn]

    assert callable(fn), "allow_in_graph expects a callable"

    if trace_rules.lookup_callable(fn) != variables.TorchInGraphFunctionVariable:

        fn_id = id(fn)

        trace_rules._disallowed_callable_ids.remove(fn_id)

        trace_rules._allowed_callable_ids.add(fn_id)



                                                   

        def deregister() -> None:

            trace_rules._allowed_callable_ids.remove(fn_id)



        weakref.finalize(fn, deregister)

    return fn





def nonstrict_trace(traceable_fn: Callable[_P, _R]) -> Callable[_P, _R]:

                                                                             

     

                                                                             

                                

                                                                              

                                                                                  

                                  

                                                                                   

                                                                               

                                                                              

                

                                                                                

                                                                                 

                

     

                                                                            

                                                                

    assert callable(traceable_fn), "nonstrict_trace expects a callable"



    @functools.wraps(traceable_fn)

    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:

        return traceable_fn(*args, **kwargs)



    wrapped_id = id(wrapped)



                                                                     

    trace_rules._allowed_callable_ids.add(wrapped_id)



                                                                    

    trace_rules._nonstrict_trace_callable_ids.add(wrapped_id)



                                               

    def deregister() -> None:

        trace_rules._allowed_callable_ids.remove(wrapped_id)

        trace_rules._nonstrict_trace_callable_ids.remove(wrapped_id)



    weakref.finalize(wrapped, deregister)



    return wrapped





def _disallow_in_graph_helper(throw_if_not_allowed: bool) -> Callable[..., Any]:

    def inner(fn: Any) -> Any:

        if isinstance(fn, (list, tuple)):

            return [disallow_in_graph(x) for x in fn]

        assert callable(fn), "disallow_in_graph expects a callable"

        if (

            throw_if_not_allowed

            and trace_rules.lookup_callable(fn)

            != variables.TorchInGraphFunctionVariable

            and trace_rules.lookup(fn) != variables.TorchInGraphFunctionVariable

        ):

            raise IncorrectUsage(

                "disallow_in_graph is expected to be used on an already allowed callable (like torch.* ops). "

                "Allowed callables means callables that TorchDynamo puts as-is in the extracted graph."

            )

        trace_rules._allowed_callable_ids.remove(id(fn))

        trace_rules._nonstrict_trace_callable_ids.remove(id(fn))

        trace_rules._disallowed_callable_ids.add(id(fn))

        return fn



    return inner





def disallow_in_graph(fn: Callable[..., Any]) -> Any:

    

    return _disallow_in_graph_helper(throw_if_not_allowed=True)(fn)





@_disallow_in_graph_helper(throw_if_not_allowed=False)

def graph_break(msg: str = "") -> None:

    





                                                       

@_disallow_in_graph_helper(throw_if_not_allowed=False)

def skip_frame(msg: str = "") -> None:

    





def forbid_in_graph(fn: Any) -> Any:

    

    if isinstance(fn, (list, tuple)):

        return [forbid_in_graph(x) for x in fn]

    assert callable(fn), "forbid_in_graph applies only to callables"

    fn._dynamo_forbidden = True

    return fn





def substitute_in_graph(

    original_fn: Callable[_P, _R],

    *,

    can_constant_fold_through: bool = False,

    skip_signature_check: bool = False,

                                                     

    is_embedded_type: bool = False,                     

) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:

    

    if not is_function(original_fn) and not (

        is_embedded_type and inspect.isclass(original_fn)

    ):

        raise TypeError(

            f"substitute_in_graph expects a function but got {type(original_fn)!r}"

        )

    if is_embedded_type:

        if not inspect.isclass(original_fn):

            raise TypeError(

                f"substitute_in_graph expects a class but got {type(original_fn)!r}"

            )



        from .variables.builder import ITERTOOLS_POLYFILLED_TYPE_IDS, ITERTOOLS_TYPE_IDS



        if id(original_fn) in ITERTOOLS_TYPE_IDS:

            ITERTOOLS_POLYFILLED_TYPE_IDS.add(id(original_fn))



    def wrapper(traceable_fn: Callable[_P, _R]) -> Callable[_P, _R]:

        if not is_function(traceable_fn):

            raise TypeError(

                f"@substitute_in_graph(...) expects a function but got {type(traceable_fn)!r}"

            )



        if not skip_signature_check:

            try:

                original_sig = inspect.signature(original_fn)

            except ValueError:

                pass

            else:

                traceable_sig = inspect.signature(traceable_fn)



                def sig_ident(

                    sig: inspect.Signature,

                ) -> tuple[tuple[str, ...], set[str], dict[str, Any]]:

                                                                       

                    return (

                        tuple(

                            p.name

                            for p in sig.parameters.values()

                            if (

                                p.kind

                                not in {

                                    p.KEYWORD_ONLY,

                                                                                     

                                    p.VAR_POSITIONAL,

                                    p.VAR_KEYWORD,

                                }

                            )

                        ),

                        {

                            p.name

                            for p in sig.parameters.values()

                            if p.kind == p.KEYWORD_ONLY

                        },

                        {

                            p.name: p.default

                            for p in sig.parameters.values()

                                                                             

                            if p.kind not in {p.VAR_POSITIONAL, p.VAR_KEYWORD}

                        },

                    )



                wildcard_sig = inspect.signature(lambda *args, **kwargs: None)



                if (

                    sig_ident(original_sig) != sig_ident(traceable_sig)

                    and sig_ident(original_sig) != sig_ident(wildcard_sig)

                    and sig_ident(traceable_sig) != sig_ident(wildcard_sig)

                ):

                    raise TypeError(

                        f"Signature mismatch between {original_fn} and {traceable_fn}: "

                        f"{original_sig} != {traceable_sig}"

                    )



        from torch._dynamo.guards import GuardBuilder

        from torch._dynamo.trace_rules import (

            _polyfilled_function_ids,

            get_torch_obj_rule_map,

        )

        from torch._dynamo.variables import PolyfilledFunctionVariable

        from torch._dynamo.variables.builder import VariableBuilder



        id_dispatch_map = VariableBuilder._id_dispatch()

        if id(original_fn) in id_dispatch_map:

            raise ValueError(

                f"Duplicate dispatch rule for {original_fn}: "

                "already registered in VariableBuilder's id dispatch map"

            )



        if id(original_fn) in _polyfilled_function_ids:

            raise ValueError(f"Duplicate polyfilled object {original_fn}")



        rule_map: dict[Any, type[VariableTracker]] = get_torch_obj_rule_map()

        if original_fn in rule_map:

            raise ValueError(

                f"Duplicate object {original_fn} with different rules: "

                f"{PolyfilledFunctionVariable}, {rule_map[original_fn]}"

            )



        polyfill_handlers: dict[Callable[..., Any], FunctionType]

        polyfill_handlers = PolyfilledFunctionVariable._get_polyfill_handlers()

        if original_fn in polyfill_handlers:

            raise ValueError(

                f"Duplicate polyfill handlers for {original_fn}: "

                f"already handled by {polyfill_handlers[original_fn]}"

            )



                                                                                               

                       

        @functools.wraps(traceable_fn)

        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:

            return original_fn(*args, **kwargs)



        def dispatch_fn(

            self: VariableBuilder, value: Callable[_P, _R]

        ) -> PolyfilledFunctionVariable:

            return PolyfilledFunctionVariable(

                value,

                source=self.source,

                **self.install_guards(GuardBuilder.FUNCTION_MATCH),

            )



        id_dispatch_map[id(original_fn)] = id_dispatch_map[id(wrapped)] = dispatch_fn

        _polyfilled_function_ids.add(id(original_fn))

        _polyfilled_function_ids.add(id(wrapped))

        rule_map[original_fn] = rule_map[wrapped] = PolyfilledFunctionVariable

        polyfill_handlers[original_fn] = polyfill_handlers[wrapped] = wrapped                            



        wrapped.__torch_dynamo_original__ = original_fn                              

        wrapped.__torch_dynamo_polyfill__ = traceable_fn                              

        wrapped.__torch_dynamo_can_constant_fold_through__ = can_constant_fold_through                              



        return wrapped                              



    return wrapper





                                                                      

                                                                        

                                  

def _apply_func_to_inner_tensors_of_same_dim(

    func: Callable[..., Any], t: object, *args: Any, **kwargs: Any

) -> None:

    assert is_traceable_wrapper_subclass(t)



    attrs, _ctx = t.__tensor_flatten__()

    assert isinstance(t, torch.Tensor)

    for attr in attrs:

        inner = getattr(t, attr)

        if inner.dim() == t.dim():

            func(inner, *args, **kwargs)





@dataclass(frozen=True)

class _DimRange:

    



    dim: int

    min: int

    max: int





@forbid_in_graph

def mark_unbacked(

    t: Any,

    index: Union[int, list[Any], tuple[Any]],

    strict: bool = False,

    specialize_on: Optional[list[Any]] = None,

) -> None:

    

                                                                           

                        

    assert not is_traceable_wrapper_subclass(t), "not implemented yet"



    if isinstance(index, int):

        if strict:

            if not hasattr(t, "_dynamo_strict_unbacked_indices"):

                t._dynamo_strict_unbacked_indices = set()

            t._dynamo_strict_unbacked_indices.add(index)

            return



        if not hasattr(t, "_specialized_on"):

            t._specialize_on = {}



        if not hasattr(t, "_dynamo_unbacked_indices"):

            t._dynamo_unbacked_indices = set()



                                                                                                                

                                                                        

        if isinstance(t._specialize_on, dict):

            t._specialize_on[index] = specialize_on if specialize_on is not None else []



        t._dynamo_unbacked_indices.add(index)

        return



    assert isinstance(index, (list, tuple))

    for i in index:

        mark_unbacked(t, i)





@forbid_in_graph

def mark_dynamic(

    t: Any,

    index: Union[int, list[Any], tuple[Any]],

    *,

    hint_override: Optional[int] = None,

    min: Optional[int] = None,

    max: Optional[int] = None,

    specialize_on: Optional[list[Any]] = None,

) -> None:

    

    if is_traceable_wrapper_subclass(t):

                                                                                         

                                                                 

        _apply_func_to_inner_tensors_of_same_dim(

            mark_dynamic, t, index, min=min, max=max

        )



    if isinstance(index, int):

        if not hasattr(t, "_dynamo_dynamic_indices"):

            t._dynamo_dynamic_indices = set()

            t._dynamo_dynamic_range = set()

            t._dynamo_hint_overrides = {}



        if not hasattr(t, "_specialize_on"):

            t._specialize_on = {}



        if hint_override:

            t._dynamo_hint_overrides[index] = hint_override

                                            

        t._dynamo_dynamic_indices.add(index)

        t._dynamo_dynamic_range.add(_DimRange(index, min, max))                          



                                                                                                                

                                                                        

        if isinstance(t._specialize_on, dict):

            t._specialize_on[index] = specialize_on if specialize_on is not None else []



        return



    assert isinstance(index, (list, tuple))

    for i in index:

        mark_dynamic(t, i, min=min, max=max)

        mark_dynamic(t, i, min=min, max=max, specialize_on=specialize_on)





@forbid_in_graph

def maybe_mark_dynamic(t: Any, index: Union[int, list[Any], tuple[Any]]) -> None:

    

    if is_traceable_wrapper_subclass(t):

                                                                                               

                                                                 

        _apply_func_to_inner_tensors_of_same_dim(maybe_mark_dynamic, t, index)



    if isinstance(index, int):

        if not hasattr(t, "_dynamo_weak_dynamic_indices"):

            t._dynamo_weak_dynamic_indices = set()

                                            

        t._dynamo_weak_dynamic_indices.add(index)

        return



    assert isinstance(index, (list, tuple))

    for i in index:

        maybe_mark_dynamic(t, i)





def mark_static(

    t: Any, index: Optional[Union[int, list[Any], tuple[Any]]] = None

) -> None:

    

    if is_compiling():

        if index is None:

            for s in t.size():

                comptime.force_static(s)

        else:

            comptime.force_static(t.size(index))

        return



    if is_traceable_wrapper_subclass(t):

                                                                                        

                                                                 

        _apply_func_to_inner_tensors_of_same_dim(mark_static, t, index)



    if not isinstance(t, torch.Tensor) and issubclass(t, torch.nn.Module):

        t._dynamo_marked_static = True

        return t



    if not isinstance(t, torch.Tensor):

        raise TypeError(

            f"mark_static expects a tensor/nn.Module class but received {type(t)}"

        )



    if isinstance(index, int):

        if not hasattr(t, "_dynamo_static_indices"):

            t._dynamo_static_indices = set()                              

                                            

        t._dynamo_static_indices.add(index)                              

    elif index is None:

        for i in range(t.dim()):

            mark_static(t, i)

    else:

        assert isinstance(index, (list, tuple))

        for i in index:

            mark_static(t, i)





@forbid_in_graph

def mark_static_address(t: Any, guard: bool = True) -> None:

    

    if not isinstance(t, torch.Tensor):

        raise TypeError(f"mark_static_address expects a tensor but received {type(t)}")



    if guard:

        t._dynamo_static_input_type = "guarded"                              

    else:

        t._dynamo_static_input_type = "unguarded"                              





                                                                                      

                                                                                 

                                                           

def _allow_in_graph_einops() -> None:

    import einops



    try:

                                               

        from einops._torch_specific import (                                            

            _ops_were_registered_in_torchdynamo,

        )



                                                                               

    except ImportError:

                         

        allow_in_graph(einops.rearrange)

        allow_in_graph(einops.reduce)

        if hasattr(einops, "repeat"):

            allow_in_graph(einops.repeat)                                

        if hasattr(einops, "einsum"):

            allow_in_graph(einops.einsum)                                

        if hasattr(einops, "pack"):

            allow_in_graph(einops.pack)                                

        if hasattr(einops, "unpack"):

            allow_in_graph(einops.unpack)                                





                                                    

trace_rules.add_module_init_func("einops", _allow_in_graph_einops)





                                                                                                    

                                                                                               

class DynamoConfigPatchProxy:

    def __init__(self, config_patch: Any) -> None:

        self.config_patch = config_patch



    @property

    def changes(self) -> dict[str, Any]:

        return self.config_patch.changes



                                                                               

                                                               

    __call__ = wrap_dunder_call_ctx_manager



    def __enter__(self) -> None:

        return self.config_patch.__enter__()



    def __exit__(

        self,

        exc_type: Optional[type[BaseException]],

        exc_val: Optional[BaseException],

        exc_tb: Optional[TracebackType],

    ) -> None:

        return self.config_patch.__exit__(exc_type, exc_val, exc_tb)





                                

                                                                       

                                          

                                                                                    

                                    

                                                               

                                                                            

                                                                                     

                                                                                     

                                              

_allowed_config_patches = (

    "verbose",

    "verify_correctness",

    "rewrite_assert_with_torch_assert",

    "capture_scalar_outputs",

    "allow_unspec_int_on_nn_module",

    "skip_torchrec",

    "dont_skip_tracing",

)



from . import config





for name in _allowed_config_patches:

    assert hasattr(config, name), "nonexistent config"

del config





def _patch_dynamo_config_check(changes: dict[str, Any]) -> None:

    for k, v in changes.items():

        if k not in _allowed_config_patches:

            raise ValueError(

                f"patch_dynamo_config does not support patching config {k}"

            )

        if not torch._dynamo.utils.is_safe_constant(v):

            raise ValueError(

                f"patch_dynamo_config does not support patching config {k} "

                f"with non-safe-constant value {v}"

            )





                                                                          

                                                                        

                                           

def patch_dynamo_config(

    arg1: Optional[Union[str, dict[str, Any], tuple[tuple[str, Any], ...]]] = None,

    arg2: Any = None,

    **kwargs: Any,

) -> DynamoConfigPatchProxy:

    

    if isinstance(arg1, tuple):

        arg1 = dict(arg1)

    config_patch = torch._dynamo.config.patch(arg1, arg2, **kwargs)

    _patch_dynamo_config_check(config_patch.changes)

                                                         

    return DynamoConfigPatchProxy(config_patch)





@overload

def dont_skip_tracing(fn: None = None) -> DynamoConfigPatchProxy: ...





@overload

def dont_skip_tracing(fn: Callable[_P, _R]) -> Callable[_P, _R]: ...





def dont_skip_tracing(fn: Optional[Any] = None) -> Any:

    

    ctx = patch_dynamo_config(dont_skip_tracing=True)

    if fn:

        return ctx(fn)

    return ctx





class SetFullgraphDecoratorContextManager:

    def __init__(self, fullgraph: bool) -> None:

        self.fullgraph = fullgraph



    __call__ = wrap_dunder_call_ctx_manager



    def __enter__(self) -> None:

        self.prev_fullgraph = _get_error_on_graph_break()

        _set_error_on_graph_break(self.fullgraph)



    def __exit__(

        self,

        exc_type: Optional[type[BaseException]],

        exc_val: Optional[BaseException],

        exc_tb: Optional[TracebackType],

    ) -> None:

        _set_error_on_graph_break(self.prev_fullgraph)





def set_fullgraph(fullgraph: bool) -> SetFullgraphDecoratorContextManager:

    

    return SetFullgraphDecoratorContextManager(fullgraph)

