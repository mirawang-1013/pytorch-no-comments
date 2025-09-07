from __future__ import annotations



import gc

import typing

from typing import Callable, Optional, overload, TYPE_CHECKING, Union

from typing_extensions import ParamSpec, Self, TypeAlias, TypeVar



import torch

from torch import Tensor





if TYPE_CHECKING:

                                                                       

    from torch.cuda import _POOL_HANDLE



from .._utils import _dummy_type





__all__ = [

    "is_current_stream_capturing",

    "graph_pool_handle",

    "CUDAGraph",

    "graph",

    "make_graphed_callables",

]





_R = TypeVar("_R")

_P = ParamSpec("_P")





if not hasattr(torch._C, "_CudaStreamBase"):

                               

    torch._C.__dict__["_CUDAGraph"] = _dummy_type("_CUDAGraph")

    torch._C.__dict__["_graph_pool_handle"] = _dummy_type("_graph_pool_handle")

    torch._C.__dict__["_cuda_isCurrentStreamCapturing"] = _dummy_type(

        "_cuda_isCurrentStreamCapturing"

    )



from torch._C import (              

    _cuda_isCurrentStreamCapturing,

    _CUDAGraph,

    _graph_pool_handle,

)





def is_current_stream_capturing() -> bool:

    

    return _cuda_isCurrentStreamCapturing()





                                                            

def graph_pool_handle() -> _POOL_HANDLE:

    

    return torch.cuda._POOL_HANDLE(_graph_pool_handle())





                                                            

class CUDAGraph(torch._C._CUDAGraph):

    



    def __new__(cls, keep_graph: bool = False) -> Self:

        return super().__new__(cls, keep_graph)



    def capture_begin(

        self, pool: Optional[_POOL_HANDLE] = None, capture_error_mode: str = "global"

    ) -> None:

                      

        super().capture_begin(pool=pool, capture_error_mode=capture_error_mode)



    def capture_end(self) -> None:

        

        super().capture_end()



    def instantiate(self) -> None:

        

        super().instantiate()



    def replay(self) -> None:

        

        super().replay()



    def reset(self) -> None:

        

        super().reset()



    def pool(self) -> _POOL_HANDLE:

        

        return super().pool()



    def enable_debug_mode(self) -> None:

        

        return super().enable_debug_mode()



    def debug_dump(self, debug_path: str) -> None:

        

        return super().debug_dump(debug_path)



    def raw_cuda_graph(self) -> int:

                      

        return super().raw_cuda_graph()



    def raw_cuda_graph_exec(self) -> int:

                      

        return super().raw_cuda_graph_exec()





class graph:

                  



    default_capture_stream: Optional[torch.cuda.Stream] = None



    def __init__(

        self,

        cuda_graph: CUDAGraph,

        pool: Optional[_POOL_HANDLE] = None,

        stream: Optional[torch.cuda.Stream] = None,

        capture_error_mode: str = "global",

    ):

                                                                                 

                                                                                      

                                                                                     

        if self.__class__.default_capture_stream is None:

            self.__class__.default_capture_stream = torch.cuda.Stream()



        self.pool: Union[tuple[()], tuple[_POOL_HANDLE]] = (

            () if pool is None else (pool,)

        )

        self.capture_stream = (

            stream if stream is not None else self.__class__.default_capture_stream

        )

        assert self.capture_stream is not None

        self.stream_ctx = torch.cuda.stream(self.capture_stream)

        self.cuda_graph = cuda_graph

        self.capture_error_mode = capture_error_mode



    def __enter__(self) -> None:

                                                     

        torch.cuda.synchronize()



        if torch.compiler.config.force_cudagraph_gc:

                                                                               

                                                                              

                                                                            

                                                                               

                                                                   

            gc.collect()



        torch.cuda.empty_cache()



                                                           

                                                                                               

        self.stream_ctx.__enter__()



        self.cuda_graph.capture_begin(

                                

            *self.pool,

            capture_error_mode=self.capture_error_mode,

        )



    def __exit__(self, *args: object) -> None:

        self.cuda_graph.capture_end()

        self.stream_ctx.__exit__(*args)

                                                                                                     





_ModuleOrCallable: TypeAlias = Union["torch.nn.Module", Callable[..., object]]





@overload

def make_graphed_callables(

    callables: _ModuleOrCallable,

    sample_args: tuple[Tensor, ...],

    num_warmup_iters: int = 3,

    allow_unused_input: bool = False,

    pool: Optional[_POOL_HANDLE] = None,

) -> _ModuleOrCallable: ...





@overload

def make_graphed_callables(

    callables: tuple[_ModuleOrCallable, ...],

    sample_args: tuple[tuple[Tensor, ...], ...],

    num_warmup_iters: int = 3,

    allow_unused_input: bool = False,

    pool: Optional[_POOL_HANDLE] = None,

) -> tuple[_ModuleOrCallable, ...]: ...





def make_graphed_callables(

    callables: Union[_ModuleOrCallable, tuple[_ModuleOrCallable, ...]],

    sample_args: Union[tuple[Tensor, ...], tuple[tuple[Tensor, ...], ...]],

    num_warmup_iters: int = 3,

    allow_unused_input: bool = False,

    pool: Optional[_POOL_HANDLE] = None,

) -> Union[_ModuleOrCallable, tuple[_ModuleOrCallable, ...]]:

    

    if torch.is_autocast_enabled() and torch.is_autocast_cache_enabled():

        raise RuntimeError(

            "make_graphed_callables does not support the autocast caching. Please set `cache_enabled=False`."

        )



    just_one_callable = False



    _sample_args: tuple[tuple[Tensor, ...], ...]

    if not isinstance(callables, tuple):

        just_one_callable = True

        callables = (callables,)

        _sample_args = (typing.cast(tuple[Tensor, ...], sample_args),)

    else:

        _sample_args = typing.cast(tuple[tuple[Tensor, ...], ...], sample_args)



    flatten_sample_args = []



    for c, args in zip(callables, _sample_args):

        if isinstance(c, torch.nn.Module):

            assert (

                len(c._backward_hooks) == 0

                and len(c._forward_hooks) == 0

                and len(c._forward_pre_hooks) == 0

            ), (

                "Modules must not have hooks registered at the time they are passed. However, registering hooks "

                + "on modules after passing them through make_graphed_callables is allowed."

            )

            assert all(b.requires_grad is False for b in c.buffers()), (

                "In any :class:`~torch.nn.Module` passed to "

                + ":func:`~make_graphed_callables`, only parameters may be trainable. All buffers must have "

                + "``requires_grad=False``."

            )

        flatten_arg = torch.utils._pytree.arg_tree_leaves(*args)

        flatten_sample_args.append(tuple(flatten_arg))

        assert all(isinstance(arg, torch.Tensor) for arg in flatten_arg), (

            "In the beta API, sample_args "

            + "for each callable must contain only Tensors. Other types are not allowed."

        )



                                                                                                   

                                                                                    

    per_callable_len_user_args = [len(args) for args in flatten_sample_args]

    per_callable_module_params = [

        tuple(c.parameters()) if isinstance(c, torch.nn.Module) else ()

        for c in callables

    ]

    per_callable_static_input_surfaces = [

        flatten_sample_args[i] + per_callable_module_params[i]

        for i in range(len(callables))

    ]



    fwd_graphs = [torch.cuda.CUDAGraph() for _ in range(len(callables))]

    bwd_graphs = [torch.cuda.CUDAGraph() for _ in range(len(callables))]



    mempool = graph_pool_handle() if pool is None else pool



            

                                                                                   

                                     

    torch.cuda.synchronize()

    with torch.cuda.stream(torch.cuda.Stream()):

        for func, args, static_input_surface in zip(

            callables, _sample_args, per_callable_static_input_surfaces

        ):

            grad_inputs, outputs, outputs_grad = None, None, None

            for _ in range(num_warmup_iters):

                outputs = torch.utils._pytree.tree_leaves(func(*args))

                outputs_grad = tuple(o for o in outputs if o.requires_grad)

                if len(outputs_grad) > 0:

                    grad_inputs = torch.autograd.grad(

                        outputs=outputs_grad,

                        inputs=tuple(

                            i for i in static_input_surface if i.requires_grad

                        ),

                        grad_outputs=tuple(

                            torch.empty_like(o) for o in outputs if o.requires_grad

                        ),

                        only_inputs=True,

                        allow_unused=allow_unused_input,

                    )

            for v in [outputs, outputs_grad, grad_inputs]:

                del v



    torch.cuda.synchronize()



                                                                                         

                                                                                 

                                                              



                            

    per_callable_static_outputs = []

    per_callable_output_unflatten_spec = []

    for func, args, fwd_graph in zip(callables, _sample_args, fwd_graphs):

        with torch.cuda.graph(fwd_graph, pool=mempool):

            func_outputs = func(*args)



        flatten_outputs, spec = torch.utils._pytree.tree_flatten(func_outputs)

        per_callable_static_outputs.append(tuple(flatten_outputs))

        per_callable_output_unflatten_spec.append(spec)



                                              

    per_callable_static_grad_outputs = []

    per_callable_static_grad_inputs = []

    for static_input_surface, static_outputs, bwd_graph in zip(

        reversed(per_callable_static_input_surfaces),

        reversed(per_callable_static_outputs),

        reversed(bwd_graphs),

    ):

                                                          

                                                                                                                

        static_grad_outputs = tuple(

            torch.empty_like(o) if o.requires_grad else None for o in static_outputs

        )



        outputs_grad = tuple(o for o in static_outputs if o.requires_grad)

        grad_inputs = None

        if len(outputs_grad) > 0:

            with torch.cuda.graph(bwd_graph, pool=mempool):

                grad_inputs = torch.autograd.grad(

                    outputs=outputs_grad,

                    inputs=tuple(i for i in static_input_surface if i.requires_grad),

                    grad_outputs=tuple(o for o in static_grad_outputs if o is not None),

                    only_inputs=True,

                    allow_unused=allow_unused_input,

                )



                                                                          

                                                                                                             

                                                                 

        static_grad_inputs = []

        grad_idx = 0

        for arg in static_input_surface:

            if arg.requires_grad and grad_inputs is not None:

                static_grad_inputs.append(grad_inputs[grad_idx])

                grad_idx += 1

            else:

                static_grad_inputs.append(None)                          

        static_grad_inputs = tuple(static_grad_inputs)                            



        per_callable_static_grad_outputs.append(static_grad_outputs)

        per_callable_static_grad_inputs.append(static_grad_inputs)



                                        

    per_callable_static_grad_outputs.reverse()

    per_callable_static_grad_inputs.reverse()

                                                                                              



    def make_graphed_autograd_function(

        fwd_graph: CUDAGraph,

        bwd_graph: CUDAGraph,

        module_params: tuple[torch.nn.Parameter, ...],

        len_user_args: int,

        output_unflatten_spec: torch.utils._pytree.TreeSpec,

        static_input_surface: tuple[Tensor, ...],

        static_outputs: tuple[Tensor, ...],

        static_grad_outputs: tuple[Optional[Tensor], ...],

        static_grad_inputs: tuple[Tensor, ...],

    ) -> Callable[..., object]:

        class Graphed(torch.autograd.Function):

            @staticmethod

            def forward(ctx: object, *inputs: Tensor) -> tuple[Tensor, ...]:

                                                                                     

                for i in range(len_user_args):

                    if static_input_surface[i].data_ptr() != inputs[i].data_ptr():

                        static_input_surface[i].copy_(inputs[i])

                fwd_graph.replay()

                assert isinstance(static_outputs, tuple)

                return tuple(o.detach() for o in static_outputs)



            @staticmethod

            @torch.autograd.function.once_differentiable

            def backward(ctx: object, *grads: Tensor) -> tuple[Tensor, ...]:

                assert len(grads) == len(static_grad_outputs)

                for g, grad in zip(static_grad_outputs, grads):

                    if g is not None:

                                                                            

                                                                     

                        if g.data_ptr() != grad.data_ptr():

                            g.copy_(grad)

                bwd_graph.replay()



                                                                             

                assert isinstance(static_grad_inputs, tuple)

                return tuple(

                    b.detach() if b is not None else b for b in static_grad_inputs

                )



        def functionalized(*user_args: object) -> object:

                                                                                                       

                                                      

                                                                

            flatten_user_args = torch.utils._pytree.arg_tree_leaves(*user_args)

            out = Graphed.apply(*(tuple(flatten_user_args) + module_params))

            return torch.utils._pytree.tree_unflatten(out, output_unflatten_spec)



        return functionalized



                                              

    ret: list[_ModuleOrCallable] = []

    for i, func in enumerate(callables):

        graphed = make_graphed_autograd_function(

            fwd_graphs[i],

            bwd_graphs[i],

            per_callable_module_params[i],

            per_callable_len_user_args[i],

            per_callable_output_unflatten_spec[i],

            per_callable_static_input_surfaces[i],

            per_callable_static_outputs[i],

            per_callable_static_grad_outputs[i],

            per_callable_static_grad_inputs[i],

        )



        if isinstance(func, torch.nn.Module):



            def make_graphed_forward(

                func: torch.nn.Module,

                graph_training_state: bool,

                graphed: Callable[_P, _R],

                orig_fwd: Callable[_P, _R],

            ) -> Callable[_P, _R]:

                def new_fwd(*user_args: _P.args, **user_kwargs: _P.kwargs) -> _R:

                                                                                     

                                                                              

                    if func.training == graph_training_state:

                        return graphed(*user_args, **user_kwargs)

                    else:

                        return orig_fwd(*user_args, **user_kwargs)



                return new_fwd



            func.forward = make_graphed_forward(

                func, func.training, graphed, func.forward

            )

            ret.append(func)

        else:

            ret.append(graphed)



    if just_one_callable:

        return ret[0]



    return tuple(ret)

