                                

                          

import functools

import types

import typing

import warnings

from typing import Callable, cast, Optional, TypeVar, Union

from typing_extensions import deprecated, ParamSpec, TypeAlias



import torch

from torch import Tensor

from torch.utils._foreach_utils import (

    _device_has_foreach_support,

    _group_tensors_by_device_and_dtype,

    _has_foreach_support,

)





__all__: list[str] = [

    "clip_grad_norm",

    "clip_grad_norm_",

    "clip_grad_value_",

]





_tensor_or_tensors: TypeAlias = Union[                

    torch.Tensor,

    typing.Iterable[torch.Tensor],                                                     

]



_P = ParamSpec("_P")

_R = TypeVar("_R")





def _no_grad(func: Callable[_P, _R]) -> Callable[_P, _R]:

    



    def _no_grad_wrapper(*args, **kwargs):

        with torch.no_grad():

            return func(*args, **kwargs)



    functools.update_wrapper(_no_grad_wrapper, func)

    return _no_grad_wrapper





@_no_grad

def _get_total_norm(

    tensors: _tensor_or_tensors,

    norm_type: float = 2.0,

    error_if_nonfinite: bool = False,

    foreach: Optional[bool] = None,

) -> torch.Tensor:

    

    if isinstance(tensors, torch.Tensor):

        tensors = [tensors]

    else:

        tensors = list(tensors)

    norm_type = float(norm_type)

    if len(tensors) == 0:

        return torch.tensor(0.0)

    first_device = tensors[0].device

    grouped_tensors: dict[

        tuple[torch.device, torch.dtype], tuple[list[list[Tensor]], list[int]]

    ] = _group_tensors_by_device_and_dtype(

        [tensors]                           

    )                            



    norms: list[Tensor] = []

    for (device, _), ([device_tensors], _) in grouped_tensors.items():

        if (foreach is None and _has_foreach_support(device_tensors, device)) or (

            foreach and _device_has_foreach_support(device)

        ):

            norms.extend(torch._foreach_norm(device_tensors, norm_type))

        elif foreach:

            raise RuntimeError(

                f"foreach=True was passed, but can't use the foreach API on {device.type} tensors"

            )

        else:

            norms.extend(

                [torch.linalg.vector_norm(g, norm_type) for g in device_tensors]

            )



    total_norm = torch.linalg.vector_norm(

        torch.stack([norm.to(first_device) for norm in norms]), norm_type

    )



    if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):

        raise RuntimeError(

            f"The total norm of order {norm_type} for gradients from "

            "`parameters` is non-finite, so it cannot be clipped. To disable "

            "this error and scale the gradients by the non-finite norm anyway, "

            "set `error_if_nonfinite=False`"

        )

    return total_norm





@_no_grad

def _clip_grads_with_norm_(

    parameters: _tensor_or_tensors,

    max_norm: float,

    total_norm: torch.Tensor,

    foreach: Optional[bool] = None,

) -> None:

    

    if isinstance(parameters, torch.Tensor):

        parameters = [parameters]

    grads = [p.grad for p in parameters if p.grad is not None]

    max_norm = float(max_norm)

    if len(grads) == 0:

        return

    grouped_grads: dict[

        tuple[torch.device, torch.dtype], tuple[list[list[Tensor]], list[int]]

    ] = _group_tensors_by_device_and_dtype([grads])                            



    clip_coef = max_norm / (total_norm + 1e-6)

                                                                                                    

                                                                                                 

                                                     

    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

    for (device, _), ([device_grads], _) in grouped_grads.items():

        if (foreach is None and _has_foreach_support(device_grads, device)) or (

            foreach and _device_has_foreach_support(device)

        ):

            torch._foreach_mul_(device_grads, clip_coef_clamped.to(device))

        elif foreach:

            raise RuntimeError(

                f"foreach=True was passed, but can't use the foreach API on {device.type} tensors"

            )

        else:

            clip_coef_clamped_device = clip_coef_clamped.to(device)

            for g in device_grads:

                g.mul_(clip_coef_clamped_device)





@_no_grad

def clip_grad_norm_(

    parameters: _tensor_or_tensors,

    max_norm: float,

    norm_type: float = 2.0,

    error_if_nonfinite: bool = False,

    foreach: Optional[bool] = None,

) -> torch.Tensor:

    

    if isinstance(parameters, torch.Tensor):

        parameters = [parameters]

    else:

        is_generator = isinstance(parameters, types.GeneratorType)

                                                 

        parameters = list(parameters)

        if is_generator and len(parameters) == 0:

            warnings.warn(

                "`parameters` is an empty generator, no gradient clipping will occur.",

                stacklevel=3,

            )

    grads = [p.grad for p in parameters if p.grad is not None]

    total_norm = _get_total_norm(grads, norm_type, error_if_nonfinite, foreach)

    _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)

    return total_norm





@deprecated(

    "`torch.nn.utils.clip_grad_norm` is now deprecated "

    "in favor of `torch.nn.utils.clip_grad_norm_`.",

    category=FutureWarning,

)

def clip_grad_norm(

    parameters: _tensor_or_tensors,

    max_norm: float,

    norm_type: float = 2.0,

    error_if_nonfinite: bool = False,

    foreach: Optional[bool] = None,

) -> torch.Tensor:

    

    return clip_grad_norm_(parameters, max_norm, norm_type, error_if_nonfinite, foreach)





@_no_grad

def clip_grad_value_(

    parameters: _tensor_or_tensors,

    clip_value: float,

    foreach: Optional[bool] = None,

) -> None:

    

    if isinstance(parameters, torch.Tensor):

        parameters = [parameters]

    clip_value = float(clip_value)



    grads = [p.grad for p in parameters if p.grad is not None]

    grouped_grads = _group_tensors_by_device_and_dtype([grads])



    for (device, _), ([grads], _) in grouped_grads.items():

        if (

            foreach is None

            and _has_foreach_support(cast(list[Tensor], grads), device=device)

        ) or (foreach and _device_has_foreach_support(device)):

            torch._foreach_clamp_min_(cast(list[Tensor], grads), -clip_value)

            torch._foreach_clamp_max_(cast(list[Tensor], grads), clip_value)

        elif foreach:

            raise RuntimeError(

                f"foreach=True was passed, but can't use the foreach API on {device.type} tensors"

            )

        else:

            for grad in grads:

                cast(Tensor, grad).clamp_(min=-clip_value, max=clip_value)

