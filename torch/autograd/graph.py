import abc

import contextlib

import functools

import logging

import threading

from collections import defaultdict, deque

from collections.abc import Generator, Iterable, Iterator, MutableMapping, Sequence

from typing import (

    Any,

    Callable,

    cast,

    Literal,

    NamedTuple,

    Optional,

    TYPE_CHECKING,

    Union,

)

from typing_extensions import TypeAlias

from weakref import WeakKeyDictionary, WeakValueDictionary



import torch

from torch.autograd.variable import Variable

from torch.utils._python_dispatch import TorchDispatchMode

from torch.utils.hooks import RemovableHandle





if TYPE_CHECKING:

    from torch._ops import OpOverload





__all__ = [

    "saved_tensors_hooks",

    "save_on_cpu",

    "disable_saved_tensors_hooks",

    "register_multi_grad_hook",

    "allow_mutation_on_saved_tensors",

    "Node",

    "GradientEdge",

    "get_gradient_edge",

    "increment_version",

]





log = logging.getLogger(__name__)





class Node(abc.ABC):

    @abc.abstractmethod

    def name(self) -> str:

        

        raise NotImplementedError



    @property

    @abc.abstractmethod

    def next_functions(self) -> tuple[tuple[Optional["Node"], int], ...]:

        raise NotImplementedError



    @abc.abstractmethod

    def metadata(self) -> dict:

        

        raise NotImplementedError



    @property

    @abc.abstractmethod

    def _input_metadata(self) -> list[Any]:

        raise NotImplementedError



    @abc.abstractmethod

    def _register_hook_dict(self, tensor: torch.Tensor) -> None:

        raise NotImplementedError



    @abc.abstractmethod

    def register_hook(self, fn: Callable[..., Any]) -> RemovableHandle:

        

        raise NotImplementedError



    @abc.abstractmethod

    def register_prehook(self, fn: Callable[..., Any]) -> RemovableHandle:

        

        raise NotImplementedError



    @classmethod

    def __subclasshook__(cls, subclass: type) -> bool:

        if cls is Node and (

            (

                subclass is not None

                and subclass is getattr(torch._C._functions, subclass.__name__, None)

            )

            or issubclass(subclass, torch.autograd.function.BackwardCFunction)

        ):

            return True

        return NotImplemented





def _get_grad_fn_or_grad_acc(t: Union[torch.Tensor, "GradientEdge"]) -> Node:

    if isinstance(t, GradientEdge):

        return t.node

    if t.requires_grad and t.grad_fn is None:

        with torch.enable_grad():

            node = t.view_as(t).grad_fn.next_functions[0][0]                            

    else:

        node = t.grad_fn

    assert node is not None

    return node





class GradientEdge(NamedTuple):

    



    node: Node

    output_nr: int

                                                                              

                             

    ownership_token: Optional[Node] = None





def get_gradient_edge(tensor: torch.Tensor) -> GradientEdge:

    

    if not tensor.requires_grad:

        raise RuntimeError(

            "It is not possible to get the gradient edge for a Tensor "

            "that does not require gradients",

        )

    grad_fn = _get_grad_fn_or_grad_acc(tensor)



                                                                            

                                                            

                                                                             

                         

    token = None

    if isinstance(grad_fn, torch._C._FunctionBase):

        with torch.enable_grad():

            token = tensor.view_as(tensor).grad_fn



                                                               

                                  

    return GradientEdge(grad_fn, tensor.output_nr, ownership_token=token)





def increment_version(tensor: Union[torch.Tensor, Iterable[torch.Tensor]]) -> None:

    

    if isinstance(tensor, torch.Tensor):

        tensor = (tensor,)

    torch._C._increment_version(tensor)





class saved_tensors_hooks:

    



    def __init__(

        self,

        pack_hook: Callable[[torch.Tensor], Any],

        unpack_hook: Callable[[Any], torch.Tensor],

    ) -> None:

        self.pack_hook = pack_hook

        self.unpack_hook = unpack_hook



    def __enter__(self) -> None:

        torch._C._autograd._push_saved_tensors_default_hooks(

            self.pack_hook, self.unpack_hook

        )



    def __exit__(self, *args: object) -> None:

        torch._C._autograd._pop_saved_tensors_default_hooks()





class save_on_cpu(saved_tensors_hooks):

    



    def __init__(self, pin_memory: bool = False, device_type: str = "cuda") -> None:

        device_module = getattr(torch, device_type, torch.cuda)



        def pack_to_cpu(tensor: torch.Tensor) -> tuple[torch.device, torch.Tensor]:

            if not pin_memory:

                return (tensor.device, tensor.cpu())

            packed = torch.empty(

                tensor.size(),

                dtype=tensor.dtype,

                layout=tensor.layout,

                pin_memory=(device_module.is_available() and not tensor.is_sparse),

            )

            packed.copy_(tensor)

            return (tensor.device, packed)



        def unpack_from_cpu(packed: tuple[torch.device, torch.Tensor]) -> torch.Tensor:

            device, tensor = packed

            return tensor.to(device, non_blocking=pin_memory)



        super().__init__(pack_to_cpu, unpack_from_cpu)





@contextlib.contextmanager

def disable_saved_tensors_hooks(error_message: str) -> Generator[None, None, None]:

    

    maybe_prev_message = None

    try:

        maybe_prev_message = (

            torch._C._autograd._saved_tensors_hooks_get_disabled_error_message()

        )

        torch._C._autograd._saved_tensors_hooks_disable(error_message)

        yield

    finally:

                                                      

        if maybe_prev_message is None:

            torch._C._autograd._saved_tensors_hooks_enable()

        else:

            torch._C._autograd._saved_tensors_hooks_disable(maybe_prev_message)





class _MultiHandle(RemovableHandle):

    handles: tuple[RemovableHandle, ...]



    def __init__(self, handles: tuple[RemovableHandle, ...]) -> None:

        self.handles = handles



    def remove(self) -> None:

        for handle in self.handles:

            handle.remove()



    def __getstate__(self) -> tuple[RemovableHandle, ...]:

        return self.handles



    def __setstate__(self, state: tuple[RemovableHandle, ...]) -> None:

        self.handles = state





def register_multi_grad_hook(

    tensors: Sequence[torch.Tensor],

    fn: Union[

        Callable[[Sequence[Optional[torch.Tensor]]], None],

        Callable[[torch.Tensor], None],

    ],

    *,

    mode: Literal["all", "any"] = "all",

) -> RemovableHandle:

    

    supported_modes = ("all", "any")

    lock = threading.Lock()



    if mode not in supported_modes:

        raise ValueError(f"Expects mode to be one of {supported_modes} but got {mode}")



    if mode == "all":

        count: dict[int, int] = {}

        nb_calls = None

        buffer: dict[int, list[Optional[torch.Tensor]]] = {}



        grad_fns = list(map(_get_grad_fn_or_grad_acc, tensors))

        len_tensors = len(tensors)



        def get_inner_hook(idx: int) -> Callable[[torch.Tensor], None]:

            def inner_hook(grad: torch.Tensor) -> None:

                nonlocal count, nb_calls, buffer, fn

                id = torch._C._current_graph_task_id()

                assert id != -1, (

                    "expected this hook to be called inside a backward call"

                )

                count[id] = count.get(id, 0)

                buffer[id] = buffer.get(id, [None] * len_tensors)



                with lock:

                    curr_count, count[id] = count[id], count[id] + 1



                    if curr_count == 0:

                                                                                   

                        nb_calls = sum(

                            map(torch._C._will_engine_execute_node, grad_fns)

                        )



                buffer[id][idx] = grad



                assert nb_calls is not None

                if curr_count == nb_calls - 1:

                    fn = cast(Callable[[Sequence[Optional[torch.Tensor]]], None], fn)

                    fn(buffer[id])

                    del count[id]

                    del buffer[id]



            return inner_hook



        handles = tuple(

            t.register_hook(get_inner_hook(i)) for i, t in enumerate(tensors)

        )

    elif mode == "any":

        fn = cast(Callable[[torch.Tensor], None], fn)

        ran_hook: dict[int, bool] = defaultdict(bool)



        @functools.wraps(fn)

        def wrapped_fn(grad: torch.Tensor) -> None:

            nonlocal ran_hook

            id = torch._C._current_graph_task_id()

            assert id != -1, "expected this hook to be called inside a backward call"

            with lock:

                prev, ran_hook[id] = ran_hook[id], True

            if prev:

                return

            fn(grad)



        handles = tuple(

            tensor.register_hook(wrapped_fn)

            for tensor in tensors

            if tensor.requires_grad

        )



    return _MultiHandle(handles)                                    





                                                     

 

                                   

                                                                  

                                                                 

                                                   

                                     

                                     

                                                                          

                                       

                                             

                    

                                                                     

_allow_mutation_on_saved_tensors_enabled: bool = False





_TID: TypeAlias = tuple[int, int, int]

_SID: TypeAlias = tuple[int, int]





def _get_tid(tensor: torch.Tensor) -> _TID:

                                             

    if isinstance(

        tensor,

        (

            torch._subclasses.fake_tensor.FakeTensor,

            torch._subclasses.functional_tensor.FunctionalTensor,

        ),

    ):

        data_ptr = 0

    else:

        data_ptr = tensor.data_ptr()

    return (id(tensor), data_ptr, tensor._version)





def _get_sid(tensor: torch.Tensor) -> _SID:

                                             

    if isinstance(

        tensor,

        (

            torch._subclasses.fake_tensor.FakeTensor,

            torch._subclasses.functional_tensor.FunctionalTensor,

        ),

    ):

        data_ptr = 0

    else:

        data_ptr = tensor.data_ptr()

    return (data_ptr, tensor._version)





class _Handle:

    pass





class _swap_with_cloned(saved_tensors_hooks):

    def __init__(self, ctx: "_AllowMutationOnSavedContext") -> None:

        def pack_hook(tensor: torch.Tensor) -> _Handle:

            tid = _get_tid(tensor)

            sid = _get_sid(tensor)

                                                                            

            handle: Optional[_Handle] = None



                                       

            ctx.sid_to_tid[sid].add(tid)



                                                                                   

            if tid not in ctx.tid_to_weakhandle:

                handle = _Handle()

                ctx.tid_to_weakhandle[tid] = handle

                ctx.original[handle] = tensor

            else:

                                                                    

                handle = ctx.tid_to_weakhandle[tid]

            return handle



        def unpack_hook(handle: _Handle) -> torch.Tensor:

            error_msg = (

                "Trying to backward outside of the 'allow_mutation_on_saved_tensors' context"

                "in which the graph was originally recorded."

            )

            assert _allow_mutation_on_saved_tensors_enabled, error_msg

            if handle in ctx.cloned:

                res = ctx.cloned[handle]

            else:

                assert handle in ctx.original, error_msg

                res = ctx.original[handle]

            return res



        super().__init__(pack_hook, unpack_hook)





class _CloneArgBeforeMutateMode(TorchDispatchMode):

    def __init__(self, ctx: "_AllowMutationOnSavedContext") -> None:

        self.ctx = ctx



    def __torch_dispatch__(

        self,

        func: "OpOverload",

        types: Iterable[type],

        args: tuple[Any, ...] = (),

        kwargs: Optional[dict[Any, Any]] = None,

    ) -> Any:

        kwargs = kwargs or {}



        def maybe_clone(t: torch.Tensor) -> None:

            tid = _get_tid(t)

            sid = _get_sid(t)

            ctx = self.ctx

            if sid in ctx.sid_to_tid:

                for tid in ctx.sid_to_tid[sid]:

                    if tid not in ctx.tid_to_weakhandle:

                                                                                       

                                                                                         

                                                                                           

                                                                   

                         

                                                                               

                                                

                                            

                                      

                        continue

                    handle = ctx.tid_to_weakhandle[tid]

                    if handle in ctx.cloned:

                                                                       

                        continue

                    ctx.cloned[handle] = ctx.original[handle].clone()

                    del ctx.original[handle]



        for idx, arg in enumerate(func._schema.arguments):

            if arg.alias_info is not None and arg.alias_info.is_write:

                if arg.is_out:

                    maybe_clone(kwargs["out"])

                elif isinstance(args[idx], list):

                                                                          

                                                                       

                    for t in args[idx]:

                        maybe_clone(t)

                else:

                    maybe_clone(args[idx])



        return func(*args, **kwargs)





class _AllowMutationOnSavedContext:

    def __init__(self) -> None:

        self.cloned: MutableMapping[_Handle, torch.Tensor] = WeakKeyDictionary()

        self.original: MutableMapping[_Handle, torch.Tensor] = WeakKeyDictionary()

        self.tid_to_weakhandle: MutableMapping[_TID, _Handle] = WeakValueDictionary()

        self.sid_to_tid: dict[_SID, set[_TID]] = defaultdict(set)



    def clear(self) -> None:

        self.cloned.clear()

        self.original.clear()

        self.tid_to_weakhandle.clear()

        self.sid_to_tid.clear()





@contextlib.contextmanager

def allow_mutation_on_saved_tensors() -> Generator[

    _AllowMutationOnSavedContext, None, None

]:

    

    global _allow_mutation_on_saved_tensors_enabled



    ctx = _AllowMutationOnSavedContext()



    with _swap_with_cloned(ctx), _CloneArgBeforeMutateMode(ctx):

        try:

            if _allow_mutation_on_saved_tensors_enabled:

                raise RuntimeError(

                    "allow_mutation_on_saved_tensors contexts cannot be nested"

                )

            _allow_mutation_on_saved_tensors_enabled = True

            yield ctx

        finally:

            ctx.clear()

            _allow_mutation_on_saved_tensors_enabled = False





def _register_logging_hooks_on_whole_graph(

    t_outputs: Sequence[Union[torch.Tensor, GradientEdge]],

) -> Callable[[], None]:

    grad_fns = list(map(_get_grad_fn_or_grad_acc, t_outputs))



    def iter_graph(roots: list[Node]) -> Iterator[Node]:

        if not roots:

            return

        seen: set[Node] = set()

        q: deque[Node] = deque()

        for node in roots:

            if node is not None:

                seen.add(node)

                q.append(node)



        while q:

            node = q.popleft()

            for fn, _ in node.next_functions:

                if fn in seen or fn is None:

                    continue

                seen.add(fn)

                q.append(fn)



            yield node



    def fmt(t: Optional[torch.Tensor]) -> str:

                               

        from torch.utils._dtype_abbrs import dtype_abbrs



        if t is None:

            return "None"

        return f"{dtype_abbrs[t.dtype]}[{', '.join(map(str, t.shape))}]"



    def prehook(grad_outputs: Sequence[Optional[torch.Tensor]]) -> None:

        node = torch._C._current_autograd_node()

        grad_outputs_str = f"[{','.join(fmt(t) for t in grad_outputs)}]"

        log_str = f"Executing: {node} with grad_outputs: {grad_outputs_str}"

        log.debug(log_str)



    handles = [node.register_prehook(prehook) for node in iter_graph(grad_fns)]



    def unregister_hooks() -> None:

        for handle in handles:

            handle.remove()



    return unregister_hooks





def _engine_run_backward(

    t_outputs: Sequence[Union[torch.Tensor, GradientEdge]],

    *args: Any,

    **kwargs: Any,

) -> tuple[torch.Tensor, ...]:

    attach_logging_hooks = log.getEffectiveLevel() <= logging.DEBUG

    if attach_logging_hooks:

        unregister_hooks = _register_logging_hooks_on_whole_graph(t_outputs)

    try:

        return Variable._execution_engine.run_backward(                                                      

            t_outputs, *args, **kwargs

        )                                                      

    finally:

        if attach_logging_hooks:

            unregister_hooks()                                    

