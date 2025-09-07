                          

import inspect

import types

import warnings

from collections.abc import Sequence

from functools import wraps

from types import GenericAlias

from typing import Callable, NamedTuple, Optional, overload, TypeVar, Union

from typing_extensions import ParamSpec



import torch

import torch._prims_common as utils

from torch._prims_common import (

    CustomOutParamAnnotation,

    ELEMENTWISE_TYPE_PROMOTION_KIND,

    Number,

    NumberType,

    ShapeType,

    TensorLike,

    TensorLikeType,

)

from torch.utils import _pytree as pytree

from torch.utils._pytree import tree_flatten, tree_unflatten





_T = TypeVar("_T")

_P = ParamSpec("_P")





@overload

def _maybe_convert_to_dtype(a: TensorLikeType, dtype: torch.dtype) -> TensorLikeType:

    pass





@overload

def _maybe_convert_to_dtype(a: NumberType, dtype: torch.dtype) -> NumberType:

    pass





@overload

def _maybe_convert_to_dtype(a: Sequence, dtype: torch.dtype) -> Sequence:

    pass





@overload

def _maybe_convert_to_dtype(a: None, dtype: torch.dtype) -> None:

    pass





                                                                 

def _maybe_convert_to_dtype(a, dtype):

    if isinstance(a, TensorLike):

        if a.dtype != dtype:

            return a.to(dtype)

        return a

    if isinstance(a, Number):

        return utils.dtype_to_type_ctor(dtype)(a)                          

    if isinstance(a, Sequence):

        return tuple(_maybe_convert_to_dtype(x, dtype) for x in a)

                                                                         

                                      

    if a is None:

        return None



    raise ValueError(

        f"Received unsupported type {type(a)}. Expected TensorLike, Number, or Sequence."

    )





def _maybe_convert_to_type(a: NumberType, typ: type) -> NumberType:

    if not isinstance(a, Number):

        msg = f"Found unknown type {type(a)} when trying to convert scalars!"

        raise ValueError(msg)

    if not utils.is_weakly_lesser_type(type(a), typ):

        msg = f"Scalar {a} of type {type(a)} cannot be safely cast to type {typ}!"

        raise ValueError(msg)



    return typ(a)





def _annotation_has_type(*, typ, annotation):

    if hasattr(annotation, "__args__"):

        for a in annotation.__args__:

            if _annotation_has_type(typ=typ, annotation=a):

                return True

        return False



    return typ is annotation





class elementwise_type_promotion_wrapper:

    



    def __init__(

        self,

        *,

        type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND,

        type_promoting_args: Optional[Sequence[str]] = None,

    ):

        self.type_promoting_arg_names = type_promoting_args

        self.type_promotion_kind = type_promotion_kind



    def __call__(self, fn: Callable) -> Callable:

        sig = inspect.signature(fn)



                                                                                        

                                                                                              

        @torch._disable_dynamo

        @wraps(fn)

        def _fn(*args, **kwargs):

            bound = sig.bind(*args, **kwargs)

            type_promoting_args = tuple(

                bound.arguments[x]

                for x in self.type_promoting_arg_names                            

                if x in bound.arguments.keys()

            )



            flattened_type_promoting_args = pytree.arg_tree_leaves(*type_promoting_args)

            compute_dtype, result_dtype = utils.elementwise_dtypes(

                *flattened_type_promoting_args,

                type_promotion_kind=self.type_promotion_kind,

            )



            promoted_args = {

                x: _maybe_convert_to_dtype(bound.arguments[x], compute_dtype)

                for x in self.type_promoting_arg_names                            

                if x in bound.arguments.keys()

            }

            bound.arguments.update(promoted_args)



            result = fn(**bound.arguments)



                                                                              

            if "dtype" in bound.arguments:

                maybe_dtype = bound.arguments["dtype"]

                if maybe_dtype:                        

                    result_dtype = maybe_dtype



            if isinstance(result, TensorLike):

                return _maybe_convert_to_dtype(result, result_dtype)

            if isinstance(result, Sequence):

                return tuple(_maybe_convert_to_dtype(x, result_dtype) for x in result)

            raise AssertionError(f"Unhandled result type: {type(result)}")



        _fn.__signature__ = sig                              

        return _fn





                                     

def _resize_output_check(out: TensorLikeType, shape: ShapeType):

                                                     

    if utils.same_shape(out.shape, shape):

        return False

    if out.numel() != 0:

        msg = (

            f"An output with one or more elements was resized since it had shape {str(out.shape)} "

            "which does not match the required output shape {str(shape)}. "

            "This behavior is deprecated, and in a future PyTorch release outputs will not "

            "be resized unless they have zero elements. "

            "You can explicitly reuse an out tensor t by resizing it, inplace, to zero elements with t.resize_(0)."

        )

        warnings.warn(msg)

    return True





                                

def _maybe_resize_out(

    out: TensorLikeType,

    shape: ShapeType,

    memory_format: Optional[torch.memory_format] = None,

):

    if _resize_output_check(out, shape):

        return out.resize_(shape, memory_format=memory_format)

    else:

        return out





def is_cpu_scalar(x: TensorLikeType) -> bool:

    return x.dim() == 0 and x.device.type == "cpu"





def check_copy_devices(*, copy_from: TensorLikeType, copy_to: TensorLikeType) -> None:

    if copy_from.device != copy_to.device:

        msg = (

            f"Attempting to copy from device {copy_from.device} "

            f"to device {copy_to.device}, but cross-device copies are not allowed!"

        )

        raise RuntimeError(msg)





def _safe_copy_out(

    *, copy_from: TensorLikeType, copy_to: TensorLikeType, exact_dtype: bool = False

):

                        

    if not is_cpu_scalar(copy_from):

        check_copy_devices(copy_from=copy_from, copy_to=copy_to)



                      

    if exact_dtype:

        torch._check(

            copy_from.dtype == copy_to.dtype,

            lambda: f"Expected out tensor to have dtype {copy_from.dtype} "

            f"but got {copy_to.dtype} instead",

        )

    else:

        torch._check(

            utils.can_safe_cast_to(cast_from=copy_from.dtype, cast_to=copy_to.dtype),

            lambda: f"Attempting to cast from {copy_from.dtype} to out tensor with dtype {copy_to.dtype}, "

            "but this can't be cast because it is not safe!",

        )



    return copy_to.copy_(copy_from)





def out_wrapper(

    *out_names: str,

    exact_dtype: bool = False,

    pass_is_out: bool = False,

    preserve_memory_format: bool = False,

) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:

                                                                           

                                                                          

                                                                         

                                                                          

                                           



    default_out_names = ("out",)

    if len(out_names) == 0:

                                 

        out_names = default_out_names



    is_tensor = len(out_names) == 1



    def maybe_compute_memory_format(t):

        return utils.suggest_memory_format(t) if preserve_memory_format else None



    def _out_wrapper(fn: Callable[_P, _T]) -> Callable[_P, _T]:

        

        out_type = (

            TensorLikeType

            if is_tensor

            else GenericAlias(

                tuple, tuple(TensorLikeType for _ in range(len(out_names)))

            )

        )

                                                                           

                                 

        bc_out_type = (

            TensorLikeType

            if is_tensor

            else types.GenericAlias(

                tuple, tuple(TensorLikeType for _ in range(len(out_names)))

            )

        )

        return_type = (

            TensorLikeType

            if is_tensor

            else NamedTuple(

                f"return_types_{fn.__name__}", [(o, TensorLikeType) for o in out_names]

            )

        )



        sig = inspect.signature(fn)

        factory_kwargs = ("device", "dtype")

        is_factory_fn = all(p in sig.parameters for p in factory_kwargs)



        @wraps(fn)

        def _fn(*args: _P.args, **kwargs: _P.kwargs):

            out = kwargs.pop("out", None)

            if is_factory_fn and out is not None:

                for k in factory_kwargs:

                    out_attr = getattr(out, k)

                    if k not in kwargs:

                        kwargs[k] = out_attr



            def maybe_check_copy_devices(out):

                if isinstance(out, TensorLike) and isinstance(args[0], TensorLike):

                    check_copy_devices(copy_from=args[0], copy_to=out)



            if isinstance(out, (tuple, list)):

                for o in out:

                    maybe_check_copy_devices(o)

            else:

                maybe_check_copy_devices(out)



            if pass_is_out:

                result = fn(*args, is_out=(out is not None), **kwargs)                          

            else:

                result = fn(*args, **kwargs)

            if result is NotImplemented:

                return NotImplemented

            assert (

                (isinstance(result, TensorLike) and is_tensor)

                or (

                    isinstance(result, tuple)                          

                    and len(result) == len(out_names)                          

                )

                or (

                    fn.__name__ == "unbind" and isinstance(result, (list, tuple))                          

                )

            )

                                                                                                 

            if out is not None:

                                                                      

                           

                 

                                                    

                 

                                                                     

                                                                   

                                                                      

                                                                        

                                                              

                                                                      

                                                                   

                                                                 

                                                                   

                                                                

                           

                if is_tensor and fn.__name__ != "unbind":

                    assert isinstance(out, TensorLike)

                                                            

                    _maybe_resize_out(

                        out,

                        result.shape,                            

                        maybe_compute_memory_format(result),

                    )

                    _safe_copy_out(

                        copy_from=result,                          

                        copy_to=out,

                        exact_dtype=exact_dtype,

                    )

                else:

                    if fn.__name__ != "unbind":

                        assert isinstance(out, tuple)                          

                    else:

                        assert isinstance(out, (list, tuple))                          

                    torch._check_type(

                        len(out) == len(result),                          

                        lambda: f"expected tuple of {len(result)} elements but got {len(out)}",                          

                    )

                    for r, o in zip(result, out):                          

                                                                

                        _maybe_resize_out(o, r.shape, maybe_compute_memory_format(r))

                        _safe_copy_out(copy_from=r, copy_to=o, exact_dtype=exact_dtype)                          

            else:

                out = result

                                                                                                        

            return out if is_tensor else return_type(*out)                          



        out_param = inspect.Parameter(

            "out",

            kind=inspect.Parameter.KEYWORD_ONLY,

            default=None,

            annotation=out_type,

        )

                                                    

        assert isinstance(

            sig.return_annotation, (str, TypeVar)

        ) or sig.return_annotation in (

            sig.empty,

            out_type,

            bc_out_type,

        )

        params = *sig.parameters.values(), out_param



                                                                                    

                                                                               

                                                                               

        params = sorted(params, key=lambda p: p.kind)



        _fn.__signature__ = inspect.Signature(                              

            parameters=params,

            return_annotation=return_type,                          

        )



        _fn.__annotations__ = dict(getattr(fn, "__annotations__", {}))

        _fn.__annotations__["out"] = out_type

        _fn.__annotations__["return"] = return_type



                                                                            

                                                                             

        if is_tensor and out_names != default_out_names:

            _fn.__annotations__[CustomOutParamAnnotation] = out_names[0]



                                                                      

                                                                                

             

        _fn._torch_decompositions_out_wrapper = (                              

            f"This function is wrapped by {out_wrapper.__module__}.out_wrapper"

        )



        return _fn



    return _out_wrapper





def _maybe_remove_out_wrapper(fn: Callable):

    return inspect.unwrap(

        fn,

        stop=lambda f: not hasattr(f, "_torch_decompositions_out_wrapper"),

    )





def backwards_not_supported(prim):

    def redispatch_prim(args, kwargs):

        with torch._C._AutoDispatchBelowAutograd():

            return prim(*args, **kwargs)



    class BackwardsNotSupported(torch.autograd.Function):

        @staticmethod

        def forward(ctx, args_spec, *flat_args):

            args, kwargs = tree_unflatten(flat_args, args_spec)                          

            return redispatch_prim(args, kwargs)



        @staticmethod

        def backward(ctx, *args):

            raise RuntimeError("backwards not supported on prim")



    @wraps(prim)

    def _autograd_impl(*args, **kwargs):

        flat_args, args_spec = tree_flatten((args, kwargs))

        if torch.is_grad_enabled() and any(

            a.requires_grad for a in flat_args if isinstance(a, torch.Tensor)

        ):

                                                                  

                                                                       

                                                                     

                                                                    

                                                                   

                                                                

                                                                   

                                                                   

                                                                     

                                                           

            return BackwardsNotSupported.apply(args_spec, *flat_args)

        else:

            return redispatch_prim(args, kwargs)



    return _autograd_impl





                                                                           

                                                                                       

                                          

def elementwise_unary_scalar_wrapper(

    fn: Callable[_P, _T],

) -> Callable[_P, Union[_T, NumberType]]:

    

    sig = inspect.signature(fn)



    @wraps(fn)

    def _fn(*args, **kwargs):

        if len(args) > 0 and isinstance(args[0], Number):

            dtype = utils.type_to_dtype(type(args[0]))

            args_ = list(args)

            args_[0] = torch.tensor(args[0], dtype=dtype)

            result = fn(*args_, **kwargs)

            assert isinstance(result, torch.Tensor)

            return result.item()



        return fn(*args, **kwargs)



    _fn.__signature__ = sig                              

    return _fn

