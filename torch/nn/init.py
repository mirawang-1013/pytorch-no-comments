



import math

import warnings

from typing import Callable, Literal, Optional as _Optional, TypeVar, Union

from typing_extensions import ParamSpec



import torch

from torch import Tensor





__all__ = [

    "calculate_gain",

    "uniform_",

    "normal_",

    "trunc_normal_",

    "constant_",

    "ones_",

    "zeros_",

    "eye_",

    "dirac_",

    "xavier_uniform_",

    "xavier_normal_",

    "kaiming_uniform_",

    "kaiming_normal_",

    "orthogonal_",

    "sparse_",

                                                     

    "uniform",

    "normal",

    "constant",

    "eye",

    "dirac",

    "xavier_uniform",

    "xavier_normal",

    "kaiming_uniform",

    "kaiming_normal",

    "orthogonal",

    "sparse",

]





_R = TypeVar("_R")

_P = ParamSpec("_P")



_NonlinearityType = Literal[

    "linear",

    "conv1d",

    "conv2d",

    "conv3d",

    "conv_transpose1d",

    "conv_transpose2d",

    "conv_transpose3d",

    "sigmoid",

    "tanh",

    "relu",

    "leaky_relu",

    "selu",

]



_FanMode = Literal["fan_in", "fan_out"]





                                                                               

                                                                            

                                                                             

                                                 

def _no_grad_uniform_(

    tensor: Tensor, a: float, b: float, generator: _Optional[torch.Generator] = None

) -> Tensor:

    with torch.no_grad():

        return tensor.uniform_(a, b, generator=generator)





def _no_grad_normal_(

    tensor: Tensor,

    mean: float,

    std: float,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    with torch.no_grad():

        return tensor.normal_(mean, std, generator=generator)





def _no_grad_trunc_normal_(

    tensor: Tensor,

    mean: float,

    std: float,

    a: float,

    b: float,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

                                                                                             

    def norm_cdf(x: float) -> float:

                                                                   

        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0



    if (mean < a - 2 * std) or (mean > b + 2 * std):

        warnings.warn(

            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "

            "The distribution of values may be incorrect.",

            stacklevel=2,

        )



    with torch.no_grad():

                                                                            

                                                                 

                                        

        l = norm_cdf((a - mean) / std)

        u = norm_cdf((b - mean) / std)



                                                                          

                       

        tensor.uniform_(2 * l - 1, 2 * u - 1, generator=generator)



                                                                            

                         

        tensor.erfinv_()



                                       

        tensor.mul_(std * math.sqrt(2.0))

        tensor.add_(mean)



                                                  

        tensor.clamp_(min=a, max=b)

        return tensor





def _no_grad_fill_(tensor: Tensor, val: float) -> Tensor:

    with torch.no_grad():

        return tensor.fill_(val)





def _no_grad_zero_(tensor: Tensor) -> Tensor:

    with torch.no_grad():

        return tensor.zero_()





def calculate_gain(

    nonlinearity: _NonlinearityType, param: _Optional[Union[int, float]] = None

) -> float:

    

    linear_fns = [

        "linear",

        "conv1d",

        "conv2d",

        "conv3d",

        "conv_transpose1d",

        "conv_transpose2d",

        "conv_transpose3d",

    ]

    if nonlinearity in linear_fns or nonlinearity == "sigmoid":

        return 1

    elif nonlinearity == "tanh":

        return 5.0 / 3

    elif nonlinearity == "relu":

        return math.sqrt(2.0)

    elif nonlinearity == "leaky_relu":

        if param is None:

            negative_slope = 0.01

        elif (

            not isinstance(param, bool)

            and isinstance(param, int)

            or isinstance(param, float)

        ):

                                                                

            negative_slope = param

        else:

            raise ValueError(f"negative_slope {param} not a valid number")

        return math.sqrt(2.0 / (1 + negative_slope**2))

    elif nonlinearity == "selu":

        return (

            3.0 / 4

        )                                                                           

    else:

        raise ValueError(f"Unsupported nonlinearity {nonlinearity}")





def uniform_(

    tensor: Tensor,

    a: float = 0.0,

    b: float = 1.0,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    if torch.overrides.has_torch_function_variadic(tensor):

        return torch.overrides.handle_torch_function(

            uniform_, (tensor,), tensor=tensor, a=a, b=b, generator=generator

        )

    return _no_grad_uniform_(tensor, a, b, generator)





def normal_(

    tensor: Tensor,

    mean: float = 0.0,

    std: float = 1.0,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    if torch.overrides.has_torch_function_variadic(tensor):

        return torch.overrides.handle_torch_function(

            normal_, (tensor,), tensor=tensor, mean=mean, std=std, generator=generator

        )

    return _no_grad_normal_(tensor, mean, std, generator)





def trunc_normal_(

    tensor: Tensor,

    mean: float = 0.0,

    std: float = 1.0,

    a: float = -2.0,

    b: float = 2.0,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    return _no_grad_trunc_normal_(tensor, mean, std, a, b, generator=generator)





def constant_(tensor: Tensor, val: float) -> Tensor:

    

    if torch.overrides.has_torch_function_variadic(tensor):

        return torch.overrides.handle_torch_function(

            constant_, (tensor,), tensor=tensor, val=val

        )

    return _no_grad_fill_(tensor, val)





def ones_(tensor: Tensor) -> Tensor:

    

    return _no_grad_fill_(tensor, 1.0)





def zeros_(tensor: Tensor) -> Tensor:

    

    return _no_grad_zero_(tensor)





def eye_(tensor: Tensor) -> Tensor:

    

    if tensor.ndimension() != 2:

        raise ValueError("Only tensors with 2 dimensions are supported")



    with torch.no_grad():

        torch.eye(*tensor.shape, out=tensor, requires_grad=tensor.requires_grad)

    return tensor





def dirac_(tensor: Tensor, groups: int = 1) -> Tensor:

    

    dimensions = tensor.ndimension()

    if dimensions not in [3, 4, 5]:

        raise ValueError("Only tensors with 3, 4, or 5 dimensions are supported")



    sizes = tensor.size()



    if sizes[0] % groups != 0:

        raise ValueError("dim 0 must be divisible by groups")



    out_chans_per_grp = sizes[0] // groups

    min_dim = min(out_chans_per_grp, sizes[1])



    with torch.no_grad():

        tensor.zero_()



        for g in range(groups):

            for d in range(min_dim):

                if dimensions == 3:                        

                    tensor[g * out_chans_per_grp + d, d, tensor.size(2) // 2] = 1

                elif dimensions == 4:                       

                    tensor[

                        g * out_chans_per_grp + d,

                        d,

                        tensor.size(2) // 2,

                        tensor.size(3) // 2,

                    ] = 1

                else:                          

                    tensor[

                        g * out_chans_per_grp + d,

                        d,

                        tensor.size(2) // 2,

                        tensor.size(3) // 2,

                        tensor.size(4) // 2,

                    ] = 1

    return tensor





def _calculate_fan_in_and_fan_out(tensor: Tensor) -> tuple[int, int]:

    dimensions = tensor.dim()

    if dimensions < 2:

        raise ValueError(

            "Fan in and fan out can not be computed for tensor with fewer than 2 dimensions"

        )



    num_input_fmaps = tensor.size(1)

    num_output_fmaps = tensor.size(0)

    receptive_field_size = 1

    if tensor.dim() > 2:

                                                                            

                                                                                

        for s in tensor.shape[2:]:

            receptive_field_size *= s

    fan_in = num_input_fmaps * receptive_field_size

    fan_out = num_output_fmaps * receptive_field_size



    return fan_in, fan_out





def xavier_uniform_(

    tensor: Tensor,

    gain: float = 1.0,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)

    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))

    a = math.sqrt(3.0) * std                                                    



    return _no_grad_uniform_(tensor, -a, a, generator)





def xavier_normal_(

    tensor: Tensor,

    gain: float = 1.0,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)

    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))



    return _no_grad_normal_(tensor, 0.0, std, generator)





def _calculate_correct_fan(tensor: Tensor, mode: _FanMode) -> int:

    mode = mode.lower()

    valid_modes = ["fan_in", "fan_out"]

    if mode not in valid_modes:

        raise ValueError(f"Mode {mode} not supported, please use one of {valid_modes}")



    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)

    return fan_in if mode == "fan_in" else fan_out





def kaiming_uniform_(

    tensor: Tensor,

    a: float = 0,

    mode: _FanMode = "fan_in",

    nonlinearity: _NonlinearityType = "leaky_relu",

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    if torch.overrides.has_torch_function_variadic(tensor):

        return torch.overrides.handle_torch_function(

            kaiming_uniform_,

            (tensor,),

            tensor=tensor,

            a=a,

            mode=mode,

            nonlinearity=nonlinearity,

            generator=generator,

        )



    if 0 in tensor.shape:

        warnings.warn("Initializing zero-element tensors is a no-op")

        return tensor

    fan = _calculate_correct_fan(tensor, mode)

    gain = calculate_gain(nonlinearity, a)

    std = gain / math.sqrt(fan)

    bound = math.sqrt(3.0) * std                                                    

    with torch.no_grad():

        return tensor.uniform_(-bound, bound, generator=generator)





def kaiming_normal_(

    tensor: Tensor,

    a: float = 0,

    mode: _FanMode = "fan_in",

    nonlinearity: _NonlinearityType = "leaky_relu",

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    if 0 in tensor.shape:

        warnings.warn("Initializing zero-element tensors is a no-op")

        return tensor

    fan = _calculate_correct_fan(tensor, mode)

    gain = calculate_gain(nonlinearity, a)

    std = gain / math.sqrt(fan)

    with torch.no_grad():

        return tensor.normal_(0, std, generator=generator)





def orthogonal_(

    tensor: Tensor,

    gain: float = 1,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    if tensor.ndimension() < 2:

        raise ValueError("Only tensors with 2 or more dimensions are supported")



    if tensor.numel() == 0:

               

        return tensor

    rows = tensor.size(0)

    cols = tensor.numel() // rows

    flattened = tensor.new_empty((rows, cols)).normal_(0, 1, generator=generator)



    if rows < cols:

        flattened.t_()



                                  

    q, r = torch.linalg.qr(flattened)

                                                                           

    d = torch.diag(r, 0)

    ph = d.sign()

    q *= ph



    if rows < cols:

        q.t_()



    with torch.no_grad():

        tensor.view_as(q).copy_(q)

        tensor.mul_(gain)

    return tensor





def sparse_(

    tensor: Tensor,

    sparsity: float,

    std: float = 0.01,

    generator: _Optional[torch.Generator] = None,

) -> Tensor:

    

    if tensor.ndimension() != 2:

        raise ValueError("Only tensors with 2 dimensions are supported")



    rows, cols = tensor.shape

    num_zeros = int(math.ceil(sparsity * rows))



    with torch.no_grad():

        tensor.normal_(0, std, generator=generator)

        for col_idx in range(cols):

            row_indices = torch.randperm(rows)

            zero_indices = row_indices[:num_zeros]

            tensor[zero_indices, col_idx] = 0

    return tensor





                            

def _make_deprecate(meth: Callable[_P, _R]) -> Callable[_P, _R]:

    new_name = meth.__name__

    old_name = new_name[:-1]



    def deprecated_init(*args: _P.args, **kwargs: _P.kwargs) -> _R:

        warnings.warn(

            f"`nn.init.{old_name}` is now deprecated in favor of `nn.init.{new_name}`.",

            FutureWarning,

            stacklevel=2,

        )

        return meth(*args, **kwargs)



    deprecated_init.__doc__ = rf"""
    {old_name}(...)

    .. warning::
        This method is now deprecated in favor of :func:`torch.nn.init.{new_name}`.

    See :func:`~torch.nn.init.{new_name}` for details."""

    deprecated_init.__name__ = old_name

    return deprecated_init





uniform = _make_deprecate(uniform_)

normal = _make_deprecate(normal_)

constant = _make_deprecate(constant_)

eye = _make_deprecate(eye_)

dirac = _make_deprecate(dirac_)

xavier_uniform = _make_deprecate(xavier_uniform_)

xavier_normal = _make_deprecate(xavier_normal_)

kaiming_uniform = _make_deprecate(kaiming_uniform_)

kaiming_normal = _make_deprecate(kaiming_normal_)

orthogonal = _make_deprecate(orthogonal_)

sparse = _make_deprecate(sparse_)

