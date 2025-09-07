                                

                          

import math

from functools import wraps

from typing import Callable, Optional, TypeVar, Union

from typing_extensions import Concatenate, ParamSpec



import torch

import torch._prims as prims

import torch._prims_common as utils

import torch._refs as refs

from torch._decomp import register_decomposition

from torch._prims_common import (

    ELEMENTWISE_TYPE_PROMOTION_KIND,

    NumberType,

    ShapeType,

    TensorLike,

    TensorLikeType,

)

from torch._prims_common.wrappers import (

    elementwise_type_promotion_wrapper,

    elementwise_unary_scalar_wrapper,

    out_wrapper,

)

from torch._refs import _make_inplace





__all__ = [

    "alpha_dropout",

    "celu",

    "celu_",

    "channel_shuffle",

    "dropout",

    "elu",

    "elu_",

    "gelu",

    "glu",

    "group_norm",

    "hardshrink",

    "hardtanh",

    "hinge_embedding_loss",

    "huber_loss",

    "l1_loss",

    "layer_norm",

    "leaky_relu",

    "log_softmax",

    "margin_ranking_loss",

    "mish",

    "mish_",

    "mse_loss",

    "nll_loss",

    "pairwise_distance",

    "pdist",

    "poisson_nll_loss",

    "prelu",

    "relu",

    "relu6",

    "selu",

    "selu_",

    "smooth_l1_loss",

    "softmax",

    "softmin",

    "softplus",

    "softshrink",

    "tanhshrink",

    "threshold",

    "threshold_",

    "triplet_margin_loss",

]



_T = TypeVar("_T")

_P = ParamSpec("_P")



Tensor = torch.Tensor

aten = torch._ops.ops.aten

DispatchKey = torch._C.DispatchKey                              





def _dropout_helper(

    self: TensorLikeType,

    val: float,

) -> TensorLikeType:

    



    return (

        refs._uniform_helper(

            self.shape, low=0.0, high=1.0, dtype=torch.float32, device=self.device

        )

        < val

    )





@register_decomposition(aten.alpha_dropout)

def alpha_dropout(

    self: TensorLikeType, p: float = 0.5, training: bool = False, inplace: bool = False

) -> TensorLikeType:

    if inplace:

        raise NotImplementedError



    if not training:

        return self



    torch._check(

        p <= 1 and p >= 0,

        lambda: f"dropout probability has to be between 0 and 1, but got, {p}",

    )



    if p == 1:

        return torch.zeros_like(self)



    if p == 0:

        return self



    dropout_mask = _dropout_helper(self, 1 - p)



                                                                                         

                                             

                                                        

                                                    

    alpha = -1.7580993408473766



    a = 1.0 / math.sqrt((alpha * alpha * p + 1) * (1 - p))

    b = torch.logical_not(dropout_mask)

    b = b * (alpha * a) + alpha * a * p

    dropout_mask = a * dropout_mask



    return self * dropout_mask + b





def _inplace_wrapper(fn: Callable[_P, _T]) -> Callable[_P, _T]:

    



                                                                            

    @wraps(fn)

    def _fn(*args: _P.args, **kwargs: _P.kwargs) -> _T:

        a = args[0]

        if "inplace" not in kwargs:

            kwargs["inplace"] = False

        if kwargs["inplace"]:

            torch._check(

                "out" not in kwargs,

                lambda: "Cannot set inplace=True and pass out= at the same time",

            )

            kwargs["inplace"] = False

            kwargs["out"] = a

            return fn(*args, **kwargs)

        else:

            return fn(*args, **kwargs)



    return _fn





                                                                

                             

@register_decomposition(aten.celu)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def celu(

    a: TensorLikeType, alpha: Optional[NumberType] = None, inplace: bool = False

) -> TensorLikeType:

    



    if inplace:

        raise NotImplementedError



    rhs: TensorLikeType

    if alpha is not None:

        python_type = utils.dtype_to_type(a.dtype)

        if not utils.is_weakly_lesser_type(type(alpha), python_type):

            msg = f"alpha argument of type {type(alpha)} cannot be safely cast to type {python_type}!"

            raise ValueError(msg)

        rhs = alpha * torch.expm1(torch.true_divide(a, alpha))                          

    else:

        rhs = torch.expm1(a)



    return torch.where(a > 0, a, rhs)





@_inplace_wrapper

@out_wrapper()

def dropout(

    a: TensorLikeType, p: float = 0.5, training: bool = True, inplace: bool = False

) -> TensorLikeType:

    if inplace:

        raise NotImplementedError



    if not training:

        return a



    torch._check(

        p <= 1 and p >= 0,

        lambda: f"dropout probability has to be between 0 and 1, but got, {p}",

    )



    if p == 1:

        return torch.zeros_like(a)



    if p == 0:

        return a



    scale = 1 / (1 - p)

    dropout_mask = _dropout_helper(a, 1 - p)



    return a * dropout_mask * scale





@register_decomposition(aten.elu)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def elu(

    a: TensorLikeType,

    alpha: NumberType = 1.0,

    scale: NumberType = 1.0,

    input_scale: NumberType = 1.0,

    inplace: bool = False,

) -> TensorLikeType:

    

    if inplace:

        raise NotImplementedError



                                                                  

    python_type = utils.dtype_to_type(a.dtype)

    torch._check(

        utils.is_weakly_lesser_type(type(input_scale), python_type),

        lambda: f"input_scale argument of type {type(input_scale)} cannot be safely cast to type {python_type}!",

    )

    torch._check(

        utils.is_weakly_lesser_type(type(scale), python_type),

        lambda: f"scale argument of type {type(scale)} cannot be safely cast to type {python_type}!",

    )

    torch._check(

        utils.is_weakly_lesser_type(type(alpha), python_type),

        lambda: f"alpha argument of type {type(alpha)} cannot be safely cast to type {python_type}!",

    )



    return torch.where(a > 0, scale * a, (alpha * scale) * torch.expm1(a * input_scale))





@register_decomposition(aten.relu)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def relu(a: TensorLikeType, inplace: bool = False) -> TensorLikeType:

    



    if inplace:

        raise NotImplementedError



    return torch.where(torch.le(a, 0), 0, a)





@register_decomposition(aten.channel_shuffle)

@out_wrapper()

def channel_shuffle(input: TensorLikeType, groups: int) -> TensorLikeType:

    

    from torch._meta_registrations import device_hint



    torch._check(

        input.dim() > 2,

        lambda: f"channel_shuffle expects input with > 2 dims, but got input with sizes {list(input.size())}",

    )

    c = input.shape[1]

    torch._check(

        groups > 0,

        lambda: f"Number of groups to divide channels in must be positive. Value of groups:{groups}",

    )

    torch._check(

        (c % groups) == 0,

        lambda: f"Number of channels must be divisible by groups. Got {c} channels and {groups} groups.",

    )

    n = input.shape[0]

    cg = c // groups

    dhw = input.shape[2:]



    if input.numel() == 0 or (

        device_hint(input) == "cuda" and (groups == 1 or groups == c)

    ):

        return input.view(input.shape)



    return (

        input.reshape(n, groups, cg, *dhw)

        .transpose(1, 2)

        .reshape(input.shape)

        .contiguous()

    )





def group_norm(

    input: Tensor,

    num_groups: int,

    weight: Optional[Tensor] = None,

    bias: Optional[Tensor] = None,

    eps: float = 1e-5,

) -> Tensor:

    

    torch._check(

        input.ndim >= 2,

        lambda: f"Expected at least 2 dimensions for input tensor but received {input.ndim}",

    )



    batch_size = input.shape[0]

    num_channels = input.shape[1]

    torch._check(

        num_channels % num_groups == 0,

        lambda: "Expected number of channels in input to be divisible by num_groups, "

        + f"but got input of shape {input.shape} and num_groups = {num_groups}",

    )



                                                                                

    flattened_inner_size = 1

    for dim_length in input.shape[2:]:

        flattened_inner_size *= dim_length



    return torch.native_group_norm(

        input,

        weight,

        bias,

        batch_size,

        num_channels,

        flattened_inner_size,

        num_groups,

        eps,

    )[0]





def layer_norm(

    input: Tensor,

    normalized_shape: ShapeType,

    weight: Optional[Tensor] = None,

    bias: Optional[Tensor] = None,

    eps: float = 1e-5,

) -> Tensor:

    

    return torch.native_layer_norm(input, normalized_shape, weight, bias, eps)[0]





@register_decomposition(aten.leaky_relu)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def leaky_relu(

    a: TensorLikeType, negative_slope: float = 0.01, inplace: bool = False

) -> TensorLikeType:

    



    if inplace:

        raise NotImplementedError



    python_type = utils.dtype_to_type(a.dtype)

    if not utils.is_weakly_lesser_type(type(negative_slope), python_type):

        msg = f"negative_slope argument of type {type(negative_slope)} cannot be safely cast to type {python_type}!"

        raise ValueError(msg)

    return torch.where(torch.gt(a, 0), a, torch.mul(a, negative_slope))





@register_decomposition(aten.mish)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def mish(a: TensorLikeType, inplace: bool = False) -> TensorLikeType:

    



    if inplace:

        raise NotImplementedError

    return a * torch.tanh(torch.nn.functional.softplus(a))





@register_decomposition(aten.selu)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def selu(a: TensorLikeType, inplace: bool = False) -> TensorLikeType:

    

    if inplace:

        raise NotImplementedError



    alpha = 1.6732632423543772848170429916717

    scale = 1.0507009873554804934193349852946



    rhs = alpha * torch.expm1(a)



    return scale * torch.where(a > 0, a, rhs)





                                                                        

                                                   

def softmax(

    a: TensorLikeType,

    dim: Optional[int] = None,

    _stacklevel: int = 3,                                                    

    dtype: Optional[torch.dtype] = None,

) -> TensorLikeType:

                                                                           

                                                                          

                                                                            

                                      

    torch._check(dim is not None, lambda: "implicit dim not supported, use dim=X")

    return torch.softmax(a=a, dim=dim, dtype=dtype)                               





                                                   

def softmin(

    a: TensorLikeType,

    dim: Optional[int] = None,

    _stacklevel: int = 3,                                                    

    dtype: Optional[torch.dtype] = None,

) -> TensorLikeType:

                                                                           

                                                                          

                                                                            

                                      

    torch._check(dim is not None, lambda: "implicit dim not supported, use dim=X")

    return torch.softmax(a=-a, dim=dim, dtype=dtype)                               





                                                                               

@register_decomposition(aten.softplus)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def softplus(

    a: TensorLikeType,

    beta: Optional[NumberType] = None,

    threshold: NumberType = 20,

    inplace: bool = False,

) -> TensorLikeType:

    



    if inplace:

        raise NotImplementedError



    rhs: TensorLikeType

    if beta is not None:

        python_type = utils.dtype_to_type(a.dtype)

        if not utils.is_weakly_lesser_type(type(beta), python_type):

            msg = f"beta argument of type {type(beta)} cannot be safely cast to type {python_type}!"

            raise ValueError(msg)

        scaled_input = a * beta

        rhs = torch.true_divide(torch.log1p(torch.exp(scaled_input)), beta)                          



    else:

        scaled_input = a

        rhs = torch.log1p(torch.exp(scaled_input))



    return torch.where(scaled_input > threshold, a, rhs)





@aten.hardshrink.default.py_impl(DispatchKey.Autograd)

@register_decomposition(aten.hardshrink)

@out_wrapper()

def hardshrink(a: TensorLikeType, lambd: float = 0.5):

                            

                                    

                                     

                                 

    return torch.where(torch.abs(a) <= lambd, 0, a)





@aten.softshrink.default.py_impl(DispatchKey.Autograd)

@register_decomposition(aten.softshrink)

@out_wrapper()

def softshrink(a: TensorLikeType, lambd: float = 0.5):

                            

                                            

                                             

                                 

    torch._check(

        lambd >= 0,

        lambda: f"lambda must be greater or equal to 0, but found to be {lambd}",

    )

                                                                                  

                                                                               

                                            

    return torch.where(torch.abs(a) > lambd, a - torch.sign(a) * lambd, a * 0)





        

def _reduction_int_to_str(reduction: int) -> str:

    from torch._decomp.decompositions import Reduction



    if reduction == Reduction.NONE.value:

        return "none"

    elif reduction == Reduction.MEAN.value:

        return "mean"

    elif reduction == Reduction.SUM.value:

        return "sum"

    else:

        raise ValueError(f"{reduction} is not a valid value for reduction")





def _apply_loss_reduction(loss: TensorLikeType, reduction: str) -> TensorLikeType:

    if reduction == "sum":

        return torch.sum(loss)

    elif reduction == "mean":

        return torch.mean(loss)

    else:                       

        return loss





def _check_reduction_value(reduction: str):

    if reduction not in ("mean", "sum", "none"):

        raise ValueError(f"{reduction} is not a valid value for reduction")





                                                                              

                                                    

def _get_string_reduction_arg(

    *, size_average: Optional[bool], reduce: Optional[bool]

) -> str:

    if size_average is None:

        size_average = True

    if reduce is None:

        reduce = True

    if size_average and reduce:

        ret = "mean"

    elif reduce:

        ret = "sum"

    else:

        ret = "none"

    return ret





                                                   

@elementwise_type_promotion_wrapper(

    type_promoting_args=("input", "target"),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT,

)

def l1_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    size_average: Optional[bool] = None,

    reduce: Optional[bool] = None,

    reduction: str = "mean",

) -> TensorLikeType:

    

    if size_average is not None or reduce is not None:

                                                                              

                                                                       

                                                                                             

        reduction = _get_string_reduction_arg(size_average=size_average, reduce=reduce)

    _check_reduction_value(reduction)

    loss = torch.abs(input - target)

    return _apply_loss_reduction(loss, reduction)





@elementwise_type_promotion_wrapper(

    type_promoting_args=("input", "target"),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT,

)

def smooth_l1_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    size_average: Optional[bool] = None,

    reduce: Optional[bool] = None,

    reduction: str = "mean",

    beta: float = 1.0,

) -> TensorLikeType:

    

    if size_average is not None or reduce is not None:

                                                                              

                                                                       

                                                                                             

        reduction = _get_string_reduction_arg(size_average=size_average, reduce=reduce)

    _check_reduction_value(reduction)



    if beta == 0.0:

        return torch.nn.functional.l1_loss(

            input, target, size_average=size_average, reduce=reduce, reduction=reduction

        )

    else:

        loss = torch.abs(input - target)

        loss = torch.where(loss < beta, 0.5 * loss**2 / beta, loss - 0.5 * beta)

        return _apply_loss_reduction(loss, reduction)





                                                                        

                                                   

def log_softmax(

    a: TensorLikeType,

    dim: Optional[int] = None,

    _stacklevel: int = 3,                                                    

    dtype: Optional[torch.dtype] = None,

) -> TensorLikeType:

                                                                           

                                                                          

                                                                            

                                      

    torch._check(dim is not None, lambda: "implicit dim not supported, use dim=X")

    return torch.log_softmax(a=a, dim=dim, dtype=dtype)                               





@register_decomposition(aten.margin_ranking_loss)

def margin_ranking_loss(

    input1: TensorLikeType,

    input2: TensorLikeType,

    target: TensorLikeType,

    margin: float = 0.0,

    reduction: str = "mean",

) -> TensorLikeType:

                                                                           

    if input1.ndim != input2.ndim or input1.ndim != target.ndim:

        raise RuntimeError(

            "margin_ranking_loss : All input tensors should have same dimension but got sizes: "

            f"input1: {input1.shape}, input2: {input2.shape}, target: {target.shape} "

        )

    _check_reduction_value(reduction)

    loss = torch.clamp_min(-target * (input1 - input2) + margin, 0)

    return _apply_loss_reduction(loss, reduction)





@elementwise_type_promotion_wrapper(

    type_promoting_args=("input", "target"),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT,

)

def mse_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    size_average: Optional[bool] = None,

    reduce: Optional[bool] = None,

    reduction: str = "mean",

) -> TensorLikeType:

    if size_average is not None or reduce is not None:

                                                                              

                                                                       

                                                                                             

        reduction = _get_string_reduction_arg(size_average=size_average, reduce=reduce)

    _check_reduction_value(reduction)

    loss = torch.pow(input - target, 2)

    return _apply_loss_reduction(loss, reduction)





@register_decomposition(aten.hinge_embedding_loss)

def hinge_embedding_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    margin: float = 1.0,

    reduction: str = "mean",

) -> TensorLikeType:

                                              

                                                                

    _check_reduction_value(reduction)

    margin_clamp = torch.clamp_min(margin - input, 0)

    output_margin = torch.where(target != 1, margin_clamp, 0)

    output_self = torch.where(target != -1, input, 0)

    loss = output_margin + output_self

    return _apply_loss_reduction(loss, reduction)





def _nll_loss_nd(

    input: TensorLikeType,

    target: TensorLikeType,

    weight: Optional[TensorLikeType],

    reduction: str,

    ignore_index: int,

) -> TensorLikeType:

    torch._check(

        input.ndim > 0 and input.ndim <= 3,

        lambda: f"Expected input dimension to be either [1, 2, 3] but received {input.ndim}.",

    )



    torch._check(

        (input.ndim == 1) or (input.shape[0] == target.shape[0]),

        lambda: f"Expected input batch size {input.shape[0]} to match target batch size {target.shape[0]}.",

    )



    _check_reduction_value(reduction)



    flat_target = torch.flatten(target)

    ignore_classes_mask = torch.eq(flat_target, ignore_index)



                                                        

                                                                             

                                                             

    """
    from torch._subclasses.fake_tensor import FakeTensor
    num_classes = input.shape[1] if input.ndim > 1 else input.shape[0]
    valid_classes_mask = torch.logical_and(
        (flat_target >= 0), (flat_target < num_classes)
    )
    class_check = torch.all(torch.logical_or(ignore_classes_mask, valid_classes_mask))
    torch._check(
        isinstance(target, FakeTensor) or bool(class_check.item()),
        lambda: "A target class is out-of-bounds and not the ignore index.",
    )
    """



    ignore_class_weight = torch.scalar_tensor(0, dtype=input.dtype, device=input.device)

    class_weight = (

        torch.scalar_tensor(1, dtype=input.dtype, device=input.device)

        if weight is None

        else weight[flat_target]

    )

    current_weight = torch.where(

        ignore_classes_mask,

        ignore_class_weight,

        class_weight,

    )



    if input.ndim == 1:

                                 

                                         

        loss = -input[target] * current_weight

    elif input.ndim == 2:

                                         

        batch_size = input.shape[0]

        loss = -input[torch.arange(batch_size), target] * current_weight

    else:

                                                         

                                            

        batch_size = input.shape[0]

        extent = input.shape[2]

        numel = batch_size * extent

        indices = torch.arange(numel)

        bdx = indices // extent

        kdx = indices % extent

        loss = -input[bdx, flat_target, kdx] * current_weight

    loss = torch.reshape(loss, target.shape)



    if reduction == "none":

        return loss

    elif reduction == "sum":

        return torch.sum(loss)

    else:

                                                      

        return torch.sum(loss) / torch.sum(current_weight)





@register_decomposition(aten.nll_loss)

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("input",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def nll_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    weight: Optional[TensorLikeType] = None,

    size_average: Optional[bool] = None,

    ignore_index: int = -100,

    reduce: Optional[bool] = None,

    reduction: str = "mean",

) -> TensorLikeType:

    

    torch._check(

        input.ndim > 0,

        lambda: f"Expected input tensor to have 1 or more dimensions (got {input.ndim})",

    )



                                                       

                                                                                         

                                                               

    if size_average is not None or reduce is not None:

        reduction = _get_string_reduction_arg(size_average=size_average, reduce=reduce)



                                                                         

                                         

                                         

                                          

                                                                         

                                                                          

    if input.numel() == 0 and target.numel() == 0:

        if reduction == "none":

            return torch.zeros_like(target)

        elif reduction == "sum":

            return torch.empty_like(target)

        else:

            return torch.full_like(target, float("nan"))



                                                                     

                                

                                                

                       

                                                    

                       

                                                          

    if input.ndim <= 3:

        return _nll_loss_nd(input, target, weight, reduction, ignore_index)



                                                                

                                                   

                                         

    torch._check(

        input.ndim > 0 and target.ndim > 0 and target.shape[1:] == input.shape[2:],

        lambda: (

            "Expected input and target to both have ndim > 0 and "

            "target.shape[1:] == input.shape[2:], but got "

            f"target.shape {target.shape} and input.shape {input.shape}"

        ),

    )



    batch_size = input.shape[0]

    num_classes = input.shape[1]

    out_size = [batch_size] + list(target.shape[1:])



    input = torch.reshape(input, [batch_size, num_classes, -1])

    target = torch.reshape(target, [batch_size, -1])

    if reduction != "none":

        return _nll_loss_nd(input, target, weight, reduction, ignore_index)

    else:

        result = _nll_loss_nd(input, target, weight, reduction, ignore_index)

                                                              

        return torch.reshape(result, out_size)





                                                                                 

                                                 

                                              

                                               

@register_decomposition(aten.huber_loss)

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("input", "target"),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def huber_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    reduction: Union[str, int] = "mean",

    delta: float = 1.0,

) -> TensorLikeType:

    

    if type(reduction) is int:

        reduction = _reduction_int_to_str(reduction)

    _check_reduction_value(reduction)                          

    torch._check(

        delta > 0,

        lambda: "huber_loss does not support non-positive values for delta.",

    )

    z = (input - target).abs()

    loss = torch.where(z < delta, 0.5 * z * z, delta * (z - 0.5 * delta))

    return _apply_loss_reduction(loss, reduction)                          





                                                                                           

@elementwise_unary_scalar_wrapper

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=utils.ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,

)

def tanhshrink(a: TensorLikeType) -> TensorLikeType:

    

    if not isinstance(a, TensorLike):

        raise RuntimeError(

            "Expected a tensor input for an elementwise unary operation!"

        )

    return a - torch.tanh(a)





@register_decomposition(aten.threshold)

@_inplace_wrapper

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def threshold(

    a: TensorLikeType,

    threshold: NumberType,

    value: Union[bool, int, float],

    inplace: bool = False,

) -> TensorLikeType:

    



    if inplace:

        raise NotImplementedError



    return torch.where(a <= threshold, value, a)





                                                   

                                                                         

def triplet_margin_loss(

    anchor: TensorLikeType,

    positive: TensorLikeType,

    negative: TensorLikeType,

    margin: float = 1.0,

    p: float = 2,

    eps: float = 1e-6,

    swap: bool = False,

    size_average: Optional[bool] = None,

    reduce: Optional[bool] = None,

    reduction: str = "mean",

) -> TensorLikeType:

    if size_average is not None or reduce is not None:

                                                                              

                                                                       

                                                                                             

        reduction = _get_string_reduction_arg(size_average=size_average, reduce=reduce)



    if margin <= 0:

        raise ValueError(f"margin must be greater than 0, got {margin}")



                                                                              

                                                                        

    return _triplet_margin_with_distance_loss(

        anchor=anchor,

        positive=positive,

        negative=negative,

        distance_function=lambda x, y: torch.pairwise_distance(x, y, p, eps),

        margin=margin,

        swap=swap,

        reduction=reduction,

    )





                                                                             

                                                                          

def _triplet_margin_with_distance_loss(

    anchor: TensorLikeType,

    positive: TensorLikeType,

    negative: TensorLikeType,

    *,

    distance_function: Optional[

        Callable[[TensorLikeType, TensorLikeType], TensorLikeType]

    ] = None,

    margin: float = 1.0,

    swap: bool = False,

    reduction: str = "mean",

) -> TensorLikeType:

    _check_reduction_value(reduction)



    a_dim = anchor.ndim

    p_dim = positive.ndim

    n_dim = negative.ndim

    torch._check(

        a_dim == p_dim and p_dim == n_dim,

        lambda: (

            f"The anchor, positive, and negative tensors are expected to have "

            f"the same number of dimensions, but got: anchor {a_dim}D, "

            f"positive {p_dim}D, and negative {n_dim}D inputs"

        ),

    )



    if distance_function is None:

        distance_function = torch.pairwise_distance



    dist_pos = distance_function(anchor, positive)

    dist_neg = distance_function(anchor, negative)

                                                                   

                                                                              

                                                                        

                                                                             

                                     

    if swap:

        dist_swap = distance_function(positive, negative)

        dist_neg = torch.minimum(dist_neg, dist_swap)

    loss = torch.clamp_min(margin + dist_pos - dist_neg, 0)

    return _apply_loss_reduction(loss, reduction)





@register_decomposition(aten.hardtanh)

@_inplace_wrapper

@out_wrapper()

@elementwise_unary_scalar_wrapper

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a"),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def hardtanh(

    a: TensorLikeType,

    min_val: NumberType = -1,

    max_val: NumberType = 1,

    inplace: bool = False,

) -> TensorLikeType:

    

    if inplace:

        raise NotImplementedError

    if utils.is_boolean_dtype(a.dtype):

        raise RuntimeError("Bool inputs not supported for hardtanh")



                                                                       

    if utils.is_integer_dtype(a.dtype):

        min_val = int(min_val)                          

        max_val = int(max_val)                          

        if not (a.dtype != torch.uint8 or (min_val >= 0 and max_val >= 0)):

            raise RuntimeError(

                "Cannot do hardtanh on an unsigned type with negative limits"

            )



    if min_val > max_val:                          

        raise ValueError("min_val cannot be greater than max_val")



    return torch.clamp(a, min_val, max_val)                          





@register_decomposition(aten.gelu)

@out_wrapper()

@elementwise_unary_scalar_wrapper

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=utils.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def gelu(a: TensorLikeType, approximate: str = "none") -> TensorLikeType:

    

    if not isinstance(a, TensorLike):

        raise RuntimeError(

            "Expected a tensor input for an elementwise unary operation!"

        )

    M_SQRT2 = 1.41421356237309504880

    M_SQRT1_2 = 0.70710678118654752440

    M_2_SQRTPI = 1.12837916709551257390

    if approximate == "tanh":

        kBeta = M_SQRT2 * M_2_SQRTPI * 0.5

        kKappa = 0.044715

        a_cube = a * a * a

        inner = kBeta * (a + kKappa * a_cube)

        return 0.5 * a * (1 + torch.tanh(inner))

    elif approximate == "none":

        kAlpha = M_SQRT1_2

        return a * 0.5 * (1 + torch.erf(a * kAlpha))

    else:

        raise RuntimeError("approximate argument must be either none or tanh.")





                                                   

@elementwise_type_promotion_wrapper(

    type_promoting_args=("input", "target"),

    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,

)

def poisson_nll_loss(

    input: TensorLikeType,

    target: TensorLikeType,

    log_input: bool = True,

    full: bool = False,

    size_average: Optional[bool] = None,

    eps: float = 1e-8,

    reduce: Optional[bool] = None,

    reduction: str = "mean",

) -> TensorLikeType:

    

    if size_average is not None or reduce is not None:

                                                                              

                                                                       

                                                                                             

        reduction = _get_string_reduction_arg(size_average=size_average, reduce=reduce)

    _check_reduction_value(reduction)

    if log_input:

        loss = torch.exp(input) - target * input

    else:

        loss = input - target * torch.log(input + eps)



    if full:

        stirling_term = (

            target * torch.log(target) - target + 0.5 * torch.log(2 * torch.pi * target)

        )

                           

        loss = loss + stirling_term.masked_fill(target <= 1, 0)

    return _apply_loss_reduction(loss, reduction)





@register_decomposition(aten.prelu)

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a", "weight"),

    type_promotion_kind=utils.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def prelu(a: TensorLikeType, weight: TensorLikeType) -> TensorLikeType:

    

    torch._check(

        isinstance(a, TensorLike),

        lambda: f"prelu: Expected `a` to be tensor, but got: {type(a)}",

    )

    torch._check(

        isinstance(weight, TensorLike),

        lambda: f"prelu: Expected `weight` to be tensor, but got: {type(weight)}",

    )



    if weight.numel() != 1:

        torch._check(a.ndim > 0, lambda: "Not allow zero-dim input tensor.")

        channel_size = a.shape[1] if a.ndim >= 2 else 1

        torch._check(

            weight.numel() == channel_size,

            lambda: f"Mismatch of parameter numbers and input channel size. Found parameter numbers ="

            f" {weight.numel()} and channel size = {channel_size}.",

        )



    torch._check(

        weight.ndim == 0 or weight.ndim == 1,

        lambda: f"prelu: Expected `weight` to be a scalar or 1D tensor, but got: "

        f"ndim = {weight.ndim}",

    )

    if a.ndim == 0:

        weight = weight[0] if weight.ndim == 1 else weight

    else:

        weight = prims.broadcast_in_dim(

            weight, a.shape, () if weight.ndim == 0 else (0 if a.ndim == 1 else 1,)

        )



    return torch.where(a > 0, a, a * weight)





@register_decomposition(aten.relu6)

@_inplace_wrapper

@out_wrapper()

def relu6(a: TensorLikeType, inplace: bool = False) -> TensorLikeType:

    

    if inplace:

        raise NotImplementedError



                                                                             

                                                                          

                                                 

    return torch.nn.functional.hardtanh(a, 0, 6)





@register_decomposition(aten.glu)

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=utils.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def glu(a: TensorLikeType, dim: int = -1) -> TensorLikeType:

    dim = utils.canonicalize_dims(a.ndim, dim)

    torch._check(

        a.shape[dim] % 2 == 0,

        lambda: f"Halving dimension must be even, but dimension {dim} is size {a.shape[dim]}",

    )

    b, c = torch.tensor_split(a, 2, dim)



    return b * torch.sigmoid(c)





@register_decomposition(aten.pairwise_distance)

@out_wrapper()

def pairwise_distance(

    x1: TensorLikeType,

    x2: TensorLikeType,

    p: NumberType = 2.0,

    eps: NumberType = 1e-6,

    keepdim=False,

) -> TensorLikeType:

    return torch.linalg.vector_norm(x1 - x2 + eps, ord=p, dim=-1, keepdim=keepdim)





@register_decomposition(aten.pdist)

@out_wrapper()

@elementwise_type_promotion_wrapper(

    type_promoting_args=("a",),

    type_promotion_kind=utils.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,

)

def pdist(a: TensorLikeType, p: float = 2) -> TensorLikeType:

    torch._check(a.ndim == 2, lambda: f"pdist only supports 2D tensors, got: {a.ndim}D")

    torch._check(p >= 0, lambda: "pdist only supports non-negative p values")

                                                                              

                                                                    

    if p == 2:

        aTa = torch.mm(a, a.T)

        aTa_diag = torch.diag(aTa)

        t = torch.sqrt(torch.clamp(aTa_diag + aTa_diag.unsqueeze(-1) - 2 * aTa, min=0))

    else:

        t = torch.linalg.vector_norm(a.unsqueeze(1) - a, ord=p, dim=2)

    i = torch.triu_indices(t.shape[0], t.shape[1], offset=1, device=a.device)

    return t.flatten().index_select(0, i[0] * t.shape[0] + i[1])





@register_decomposition(aten.pixel_shuffle)

@out_wrapper()

def pixel_shuffle(self: Tensor, upscale_factor: int):

    torch._check(

        self.dim() >= 3,

        lambda: f"pixel_shuffle expects input to have at least 3 dimensions, but got input with {self.dim} dimension(s)",

    )

    batch = self.shape[:-3]

    C_out = self.shape[-3] // upscale_factor**2

    HW_out = (self.shape[-2] * upscale_factor, self.shape[-1] * upscale_factor)

    n = len(batch)

    B_dims = range(n)

    C_dim, r1_dim, r2_dim, H_dim, W_dim = range(n, n + 5)

    return (

        self.view(

            *batch,

            C_out,

            upscale_factor,

            upscale_factor,

            self.shape[-2],

            self.shape[-1],

        )

        .permute(*B_dims, C_dim, H_dim, r1_dim, W_dim, r2_dim)

        .reshape(*batch, C_out, *HW_out)

        .clone(memory_format=utils.suggest_memory_format(self))

    )





@register_decomposition(aten.pixel_unshuffle)

@out_wrapper()

def pixel_unshuffle(self: Tensor, downscale_factor: int):

    torch._check(

        self.dim() >= 3,

        lambda: f"pixel_unshuffle expects input to have at least 3 dimensions, but got input with {self.dim} dimension(s)",

    )

    batch = self.shape[:-3]

    C_out = self.shape[-3] * downscale_factor**2

    HW_out = (self.shape[-2] // downscale_factor, self.shape[-1] // downscale_factor)

    n = len(batch)

    B_dims = range(n)

    C_dim, H_dim, r1_dim, W_dim, r2_dim = range(n, n + 5)

    return (

        self.view(

            *batch,

            self.shape[-3],

            HW_out[0],

            downscale_factor,

            HW_out[1],

            downscale_factor,

        )

        .permute(*B_dims, C_dim, r1_dim, r2_dim, H_dim, W_dim)

        .reshape(*batch, C_out, *HW_out)

        .clone(memory_format=utils.suggest_memory_format(self))

    )





                                                                                   

celu_ = _make_inplace(celu)

elu_ = _make_inplace(elu)

mish_ = _make_inplace(mish)

selu_ = _make_inplace(selu)

threshold_ = _make_inplace(threshold)

