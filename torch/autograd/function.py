                          

import functools

import inspect

import itertools

import warnings

from collections import OrderedDict

from typing import Any, Callable, Optional, TypeVar

from typing_extensions import Concatenate, deprecated, ParamSpec



import torch

import torch._C as _C

import torch._functorch as _functorch

import torch.utils.hooks as hooks

from torch._C import _functions

from torch._functorch.autograd_function import custom_function_call





__all__ = [

    "FunctionCtx",

    "BackwardCFunction",

    "FunctionMeta",

    "Function",

    "once_differentiable",

    "InplaceFunction",

    "NestedIOFunction",

]



                                                            

                                                             

AUTOGRAD_FUNCTION_COUNTER = itertools.count()



_T = TypeVar("_T")

_R = TypeVar("_R")

_P = ParamSpec("_P")





                                        

class FunctionCtx:

    def save_for_backward(self, *tensors: torch.Tensor):

        

        self.to_save = tensors



    def save_for_forward(self, *tensors: torch.Tensor):

        

        for tensor in tensors:

            assert isinstance(tensor, torch.Tensor) or tensor is None, (

                "save_for_forward expects all arguments to be tensors; you should "

                "save non-tensors as attributes on ctx."

            )



        self.saved_for_forward = tensors



    def mark_dirty(self, *args: torch.Tensor):

        

        self.dirty_tensors = args



    @deprecated(

        "`mark_shared_storage` is deprecated. "

        "Tensors with shared storages are automatically tracked. "

        "Note that calls to `set_()` are not tracked",

        category=FutureWarning,

    )

    def mark_shared_storage(self, *pairs):

        pass



    def mark_non_differentiable(self, *args: torch.Tensor):

        

        self.non_differentiable = args



    def set_materialize_grads(self, value: bool):

        

        self.materialize_grads = value





                                                                           

_ContextMethodMixin = FunctionCtx





class _HookMixin:

    @staticmethod

    def _register_hook(backward_hooks, hook):

        if backward_hooks is None:

            backward_hooks = OrderedDict()

        handle = hooks.RemovableHandle(backward_hooks)

        backward_hooks[handle.id] = hook

        return backward_hooks, handle





class BackwardCFunction(_C._FunctionBase, FunctionCtx, _HookMixin):

    



    def apply(self, *args):

        

                                                  

                                                                       

        backward_fn = self._forward_cls.backward                              

        vjp_fn = self._forward_cls.vjp                              

        if backward_fn is not Function.backward and vjp_fn is not Function.vjp:

            raise RuntimeError(

                "Implementing both 'backward' and 'vjp' for a custom "

                "Function is not allowed. You should only implement one "

                "of them."

            )

        user_fn = vjp_fn if vjp_fn is not Function.vjp else backward_fn

        return user_fn(self, *args)



    def apply_jvp(self, *args):

        

                                                  

        return self._forward_cls.jvp(self, *args)                              



    def _compiled_autograd_key(self):

        return self._forward_cls._compiled_autograd_key(self)                              





class FunctionMeta(type):

    



    def __init__(cls, name, bases, attrs):

        backward_fn = type(

            name + "Backward", (BackwardCFunction,), {"_forward_cls": cls}

        )

        backward_fn._autograd_function_id = next(AUTOGRAD_FUNCTION_COUNTER)                              

        cls._backward_cls = backward_fn



        super().__init__(name, bases, attrs)





class _SingleLevelFunction(

    _C._FunctionBase, FunctionCtx, _HookMixin, metaclass=FunctionMeta

):

    @staticmethod

    def forward(*args: Any, **kwargs: Any) -> Any:

        

        raise NotImplementedError(

            "You must implement the forward function for custom autograd.Function."

        )



    @staticmethod

    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> Any:

        

        raise NotImplementedError("setup_context is not implemented.")



    @staticmethod

    def backward(ctx: Any, *grad_outputs: Any) -> Any:

        

        raise NotImplementedError(

            "You must implement either the backward or vjp method for "

            "your custom autograd.Function to use it with backward "

            "mode AD."

        )



                                              

    vjp = backward



    @staticmethod

    def jvp(ctx: Any, *grad_inputs: Any) -> Any:

        

        raise NotImplementedError(

            "You must implement the jvp function for custom "

            "autograd.Function to use it with forward mode AD."

        )





class Function(_SingleLevelFunction):

    



    def __init__(self, *args, **kwargs):

        warnings.warn(

            f"{self.__class__} should not be instantiated. Methods on autograd functions "

            "are all static, so you should invoke them on the class itself. "

            "Instantiating an autograd function will raise an "

            "error in a future version of PyTorch.",

            DeprecationWarning,

            stacklevel=2,

        )



    def __call__(self, *args, **kwargs):

        raise RuntimeError(

            "Legacy autograd function with non-static forward method is deprecated. "

            "Please use new-style autograd function with static forward method. "

            "(Example: https://pytorch.org/docs/stable/autograd.html#torch.autograd.Function)"

        )



    """
    Bool that specifies if PyTorch should attempt to autogenerate
    :func:`torch.vmap` support for this autograd.Function. You may set this to
    True only if this autograd.Function's forward, backward, and jvp (if they
    exist) are written using PyTorch operations; otherwise, please override
    :meth:`torch.autograd.Function.vmap` to add support for :func:`torch.vmap`.

    Please see :ref:`func-autograd-function` for more details.
    """

    generate_vmap_rule = False



    @staticmethod

    def vmap(info, in_dims, *args):

        

        raise NotImplementedError(

            "To use autograd.Function with vmap, you must either override the "

            "vmap staticmethod or set generate_vmap_rule=True."

        )



    @classmethod

    def apply(cls, *args, **kwargs):

        def bind_default_args(func, *args, **kwargs):

            signature = inspect.signature(func)

            bound_args = signature.bind(*args, **kwargs)

            bound_args.apply_defaults()



            return bound_args.args



        is_setup_ctx_defined = _is_setup_context_defined(cls.setup_context)

        if is_setup_ctx_defined:

            args = bind_default_args(cls.forward, *args, **kwargs)



        if not torch._C._are_functorch_transforms_active():

                                                                

            args = _functorch.utils.unwrap_dead_wrappers(args)

            return super().apply(*args, **kwargs)                      



        if not is_setup_ctx_defined:

            raise RuntimeError(

                "In order to use an autograd.Function with functorch transforms "

                "(vmap, grad, jvp, jacrev, ...), it must override the setup_context "

                "staticmethod. For more details, please see "

                "https://pytorch.org/docs/main/notes/extending.func.html"

            )



        return custom_function_call(cls, *args, **kwargs)



    @staticmethod

    def _compiled_autograd_key(ctx):

        return (ctx._autograd_function_id,)





def _is_setup_context_defined(fn):

    return fn != _SingleLevelFunction.setup_context





def once_differentiable(

    fn: Callable[Concatenate[_T, _P], _R],

) -> Callable[Concatenate[_T, _P], _R]:

    @functools.wraps(fn)

    def wrapper(ctx: _T, *args: _P.args, **kwargs: _P.kwargs) -> _R:

        with torch.no_grad():

            outputs = fn(ctx, *args, **kwargs)



        if not torch.is_grad_enabled():

            return outputs



                                                                            

                                                                           

                                                         

                                                                              

                                                                          

                                                              

                                                                           

                                                                        

                                                                  

        requires_grad = any(

            isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args

        )

        if not requires_grad:

            return outputs



        if not isinstance(outputs, tuple):

            outputs_ = (outputs,)

        else:

            outputs_ = outputs



        err_fn = _functions.DelayedError(

            b"trying to differentiate twice a function that was marked "

            b"with @once_differentiable",

            len(outputs_),

        )



                                                                            

                                                                          

                                     

        def fake_requires_grad(var):

            if var is not None:

                var = var.detach()

                var.requires_grad = True

            return var



        return err_fn(*[fake_requires_grad(v) for v in outputs_])                              



    return wrapper





class InplaceFunction(Function):

    



    def __init__(self, inplace=False):

        super().__init__()

        self.inplace = inplace





def _nested_map(condition, fn, condition_msg=None):

    def _map(obj):

        if condition(obj):

            return fn(obj)

        elif obj is None:

            return None

        elif isinstance(obj, (list, tuple)):

            mapped = (_map(x) for x in obj)

            if hasattr(obj, "_fields"):

                                   

                return type(obj)(*mapped)

            return type(obj)(mapped)

        elif isinstance(obj, dict):

            return {x: _map(obj[x]) for x in obj}

        else:

            raise ValueError(

                "Auto nesting doesn't know how to process "

                "an input object of type "

                + torch.typename(obj)

                + (

                    ". Accepted types: " + condition_msg + ", or lists/tuples of them"

                    if condition_msg

                    else ""

                )

            )



    return _map





def _jit_unwrap_structured(obj):

    if hasattr(obj, "_jit_unwrap"):

        return obj._jit_unwrap()

    return obj





def _iter_filter(condition, allow_unknown=False, condition_msg=None, conversion=None):

    def _iter(obj):

        if conversion is not None:

            obj = conversion(obj)

        if condition(obj):

            yield obj

        elif obj is None:

            return

        elif isinstance(obj, (list, tuple)):

            for o in obj:

                yield from _iter(o)

        elif isinstance(obj, dict):

                                                                            

            for o in obj.values():

                yield from _iter(o)

        elif allow_unknown:

            yield obj

        else:

            raise ValueError(

                "Auto nesting doesn't know how to process "

                "an input object of type "

                + torch.typename(obj)

                + (

                    ". Accepted types: " + condition_msg + ", or lists/tuples of them"

                    if condition_msg

                    else ""

                )

            )



    return _iter





def _unflatten(input, proto):

                                                                        

                        

    def unflatten_helper(input, proto):

        res: list[Optional[torch.Tensor]] = []

        if hasattr(proto, "_jit_wrap"):

            return proto._jit_wrap(input)

        if not isinstance(proto, (list, tuple)):

            return input[0], input[1:]

        for e in proto:

            if e is None:

                res.append(e)

            else:

                res_e, input = unflatten_helper(input, e)

                res.append(res_e)

        return type(proto)(res), input



    return unflatten_helper(input, proto)[0]





_iter_jit_values = _iter_filter(

    lambda o: o is None or isinstance(o, torch._C.Value),

    condition_msg="jit's Values or None",

)

_iter_tensors = _iter_filter(

    lambda x: isinstance(x, torch.Tensor),

    condition_msg="Tensors",

    conversion=_jit_unwrap_structured,

)

_iter_tensors_permissive = _iter_filter(

    lambda x: isinstance(x, torch.Tensor),

    allow_unknown=True,

    condition_msg="Tensors (permissive)",

)

_iter_None_tensors = _iter_filter(

    lambda o: o is None or isinstance(o, torch.Tensor), condition_msg="Tensors or None"

)

_map_tensor_data = _nested_map(

    lambda x: isinstance(x, torch.Tensor), lambda o: o.data, condition_msg="Tensors"

)





class NestedIOFunction(Function):

    



                                                                                                                  

                                                                                              



    def _do_forward(self, *input):

        self._nested_input = input

        flat_input = tuple(_iter_tensors(input))

        flat_output = super()._do_forward(*flat_input)                      

        nested_tensors = _unflatten(flat_output, self._nested_output)

        return nested_tensors



    def _do_backward(self, gradients, retain_variables):

        self.retain_variables = retain_variables

        result = super()._do_backward(gradients, retain_variables)                      

        if not retain_variables:

            del self._nested_output

            del self._to_save_nested

        return result



    def backward(self, *gradients: Any) -> Any:                          

        

        nested_gradients = _unflatten(gradients, self._nested_output)

        result = self.backward_extended(*nested_gradients)                                    

        return tuple(_iter_None_tensors(result))



    __call__ = _do_forward



    def forward(self, *args: Any) -> Any:                          

        

        nested_tensors = _map_tensor_data(self._nested_input)

        result = self.forward_extended(*nested_tensors)                                    

        del self._nested_input

        self._nested_output = result

        return tuple(_iter_tensors(result))



    def save_for_backward(self, *args: Any) -> None:

        

        self.to_save = tuple(_iter_tensors(args))

        self._to_save_nested = args



    @property

    def saved_tensors(self):                          

        

        flat_tensors = super().saved_tensors                      

        return _unflatten(flat_tensors, self._to_save_nested)



    def mark_dirty(self, *args: Any, **kwargs: Any) -> None:

        

        self.dirty_tensors = tuple(_iter_tensors((args, kwargs)))



    def mark_non_differentiable(self, *args: Any, **kwargs: Any) -> None:

        

        self.non_differentiable = tuple(_iter_tensors((args, kwargs)))



    def forward_extended(self, *input: Any) -> None:

        

        raise NotImplementedError



    def backward_extended(self, *grad_output: Any) -> None:

        

        raise NotImplementedError

