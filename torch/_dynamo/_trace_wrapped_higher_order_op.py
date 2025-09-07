



from typing import Any, Optional



import torch

import torch.utils._pytree as pytree

from torch._C import DispatchKey

from torch._higher_order_ops.utils import autograd_not_implemented

from torch._ops import HigherOrderOperator, OpOverload

from torch._subclasses import FakeTensorMode

from torch.fx.experimental._backward_state import BackwardState

from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode, track_tensor_tree

from torch.overrides import TorchFunctionMode

from torch.utils._python_dispatch import _get_current_dispatch_mode

from torch.utils._pytree import tree_map_only





Tensor = torch.Tensor





__all__ = ["trace_wrapped"]





@torch.library.custom_op("flex_lib::zeros_and_scatter", mutates_args=())                      

def zeros_and_scatter(

    shape: list[int],

    indices: list[Tensor],

    vals: Tensor,

) -> Tensor:

    

    grad = torch.zeros(shape, device=vals.device, dtype=vals.dtype)

    return torch.ops.aten.index_put(grad, indices, vals, accumulate=True)





@zeros_and_scatter.register_fake                      

def _(

    shape: list[int],

    indices: list[Tensor],

    vals: Tensor,

) -> Tensor:

    return vals.new_empty(shape)





@zeros_and_scatter.register_vmap                      

def _(info, indims, shape, indices, value):                                

    

    indices_indims = indims[1]

    expanded_indices = []

    for idx, idx_indim in zip(indices, indices_indims):

                                                                                 

        if idx_indim is None:

            expanded_indices.append(idx.expand(value.shape))

        else:

                                                                                          

            assert idx.shape == value.shape

            expanded_indices.append(idx)



    out = torch.ops.flex_lib.zeros_and_scatter(

        shape,

        expanded_indices,

        value,

    )

    return out, None





class ModIndex(torch.autograd.Function):

    generate_vmap_rule = True



    @staticmethod

    def forward(x: Tensor, indices: list[Tensor]) -> Tensor:

        return torch.ops.aten.index(x, indices)



    @staticmethod

    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:

        x, indices = inputs

        ctx.save_for_backward(*indices)

        ctx.input_shape = x.shape



    @staticmethod

    def backward(ctx, gradOut):                                

        indices = ctx.saved_tensors

        return (

            torch.ops.flex_lib.zeros_and_scatter(

                ctx.input_shape,

                indices,

                gradOut,

            ),

            None,

        )





mod_index = ModIndex.apply





class TransformGetItemToIndex(TorchFunctionMode):

                                                     

                                                            

                                                                                

                                                                                

                                                                        

                                

    def __torch_function__(

        self,

        func: OpOverload,

        types: tuple[torch._C._TensorMeta, ...],

        args: tuple[object, ...] = (),

        kwargs: Optional[dict[str, object]] = None,

    ) -> object:

        if func == torch.Tensor.__getitem__:

            index_args = pytree.tree_leaves(args[1])

            if all(isinstance(x, torch.Tensor) for x in index_args):

                return mod_index(args[0], index_args)

        return func(*args, **(kwargs or {}))





def trace_wrapped(*args: Any, **kwargs: Any) -> Any:

    with torch.no_grad():

        return _trace_wrapped_op(*args, **kwargs)





class TraceWrapped(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("trace_wrapped")



    def __call__(self, *args: Any, **kwargs: Any) -> Any:

        return super().__call__(*args, **kwargs)





                                                      

_trace_wrapped_op = TraceWrapped()





def _assert_meta(

    grad: torch.Tensor,

    size: tuple[int, ...],

    stride: tuple[int, ...],

    dtype: torch.dtype,

) -> torch.Tensor:

    assert grad.size() == size, "size mismatch"

    assert grad.stride() == stride, "stride mismatch"

    assert grad.dtype == dtype, "dtype mismatch"

    return grad





@_trace_wrapped_op.py_impl(ProxyTorchDispatchMode)

def inner_trace(

    mode: ProxyTorchDispatchMode,

    *args: Any,

    bw_state: Optional[BackwardState] = None,

    **kwargs: Any,

) -> Any:

    def self_invoke(*args: Any, **dyn_kwargs: Any) -> Any:

        with torch.no_grad():

            return _trace_wrapped_op(*args, **dyn_kwargs, **kwargs)



    def unwrap_proxies(x: Any) -> Any:

        if isinstance(x, torch.Tensor):

            return mode.tracer.unwrap_proxy(x)                            

        if isinstance(x, (list, tuple)):

            return type(x)(map(unwrap_proxies, x))

        if x is None:

            return None

        raise AssertionError(f"unhandled type: {type(x)}")



    proxy_kwargs = {}

    if bw_state is not None:

        assert isinstance(bw_state, BackwardState) and bw_state.proxy is not None

        proxy_kwargs["bw_state"] = bw_state.proxy

    out_proxy = mode.tracer.create_proxy(

        "call_function",

        self_invoke,

        unwrap_proxies(args),

        proxy_kwargs,

        name="trace_wrapped",

    )



    if args[0] is None:

        grad = args[1]                         

    else:

        grad = args[0]                        

    grad = tree_map_only(torch.Tensor, torch.empty_like, grad)

    track_tensor_tree(grad, out_proxy, constant=None, tracer=mode.tracer)

    return grad





@_trace_wrapped_op.py_impl(FakeTensorMode)

def inner_fake(*args: Any, **kwargs: Any) -> None:

    raise RuntimeError("This op should never be invoked here")





@_trace_wrapped_op.py_impl(DispatchKey.CompositeExplicitAutograd)

def _trace_wrapped_op_dense(*args: Any, fn: Any, **kwargs: Any) -> Any:

    mode = _get_current_dispatch_mode()

    assert mode is None, "Mode should never be enabled for CPU/CUDA key"

    return fn(*args, **kwargs)





_trace_wrapped_op.py_impl(DispatchKey.Autograd)(

    autograd_not_implemented(_trace_wrapped_op, deferred_error=True)

)





@_trace_wrapped_op.py_functionalize_impl

def _trace_wrapped_functionalized(ctx: Any, *args: Any, **kwargs: Any) -> Any:

    unwrapped_args = ctx.unwrap_tensors(args)

    with ctx.redispatch_to_next():

        return ctx.wrap_tensors(_trace_wrapped_op(*unwrapped_args, **kwargs))





def autograd_function_backward_rewritten(original_backward: Any) -> Any:

    def new_backward(ctx: Any, *grads: Any) -> Any:

        grads = [g.contiguous() for g in grads]

        return original_backward(ctx, *grads)



    return new_backward

