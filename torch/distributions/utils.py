from collections.abc import Sequence

from functools import update_wrapper

from typing import Any, Callable, Final, Generic, Optional, overload, TypeVar, Union



import torch

import torch.nn.functional as F

from torch import SymInt, Tensor

from torch.overrides import is_tensor_like

from torch.types import _dtype, _Number, Device, Number





euler_constant: Final[float] = 0.57721566490153286060                             



__all__ = [

    "broadcast_all",

    "logits_to_probs",

    "clamp_probs",

    "probs_to_logits",

    "lazy_property",

    "tril_matrix_to_vec",

    "vec_to_tril_matrix",

]





                                                                                       

                                                                            

def broadcast_all(*values: Union[Tensor, Number]) -> tuple[Tensor, ...]:

    

    if not all(is_tensor_like(v) or isinstance(v, _Number) for v in values):

        raise ValueError(

            "Input arguments must all be instances of Number, "

            "torch.Tensor or objects implementing __torch_function__."

        )

    if not all(is_tensor_like(v) for v in values):

        options: dict[str, Any] = dict(dtype=torch.get_default_dtype())

        for value in values:

            if isinstance(value, torch.Tensor):

                options = dict(dtype=value.dtype, device=value.device)

                break

        new_values = [

            v if is_tensor_like(v) else torch.tensor(v, **options) for v in values

        ]

        return torch.broadcast_tensors(*new_values)

    return torch.broadcast_tensors(*values)





def _standard_normal(

    shape: Sequence[Union[int, SymInt]],

    dtype: Optional[_dtype],

    device: Optional[Device],

) -> Tensor:

    if torch._C._get_tracing_state():

                                                         

        return torch.normal(

            torch.zeros(shape, dtype=dtype, device=device),

            torch.ones(shape, dtype=dtype, device=device),

        )

    return torch.empty(shape, dtype=dtype, device=device).normal_()





def _sum_rightmost(value: Tensor, dim: int) -> Tensor:

    

    if dim == 0:

        return value

    required_shape = value.shape[:-dim] + (-1,)

    return value.reshape(required_shape).sum(-1)





def logits_to_probs(logits: Tensor, is_binary: bool = False) -> Tensor:

    

    if is_binary:

        return torch.sigmoid(logits)

    return F.softmax(logits, dim=-1)





def clamp_probs(probs: Tensor) -> Tensor:

    

    eps = torch.finfo(probs.dtype).eps

    return probs.clamp(min=eps, max=1 - eps)





def probs_to_logits(probs: Tensor, is_binary: bool = False) -> Tensor:

    

    ps_clamped = clamp_probs(probs)

    if is_binary:

        return torch.log(ps_clamped) - torch.log1p(-ps_clamped)

    return torch.log(ps_clamped)





T = TypeVar("T", contravariant=True)

R = TypeVar("R", covariant=True)





class lazy_property(Generic[T, R]):

    



    def __init__(self, wrapped: Callable[[T], R]) -> None:

        self.wrapped: Callable[[T], R] = wrapped

        update_wrapper(self, wrapped)                         



    @overload

    def __get__(

        self, instance: None, obj_type: Any = None

    ) -> "_lazy_property_and_property[T, R]": ...



    @overload

    def __get__(self, instance: T, obj_type: Any = None) -> R: ...



    def __get__(

        self, instance: Union[T, None], obj_type: Any = None

    ) -> "R | _lazy_property_and_property[T, R]":

        if instance is None:

            return _lazy_property_and_property(self.wrapped)

        with torch.enable_grad():

            value = self.wrapped(instance)

        setattr(instance, self.wrapped.__name__, value)

        return value





class _lazy_property_and_property(lazy_property[T, R], property):

    



    def __init__(self, wrapped: Callable[[T], R]) -> None:

        property.__init__(self, wrapped)





def tril_matrix_to_vec(mat: Tensor, diag: int = 0) -> Tensor:

    

    n = mat.shape[-1]

    if not torch._C._get_tracing_state() and (diag < -n or diag >= n):

        raise ValueError(f"diag ({diag}) provided is outside [{-n}, {n - 1}].")

    arange = torch.arange(n, device=mat.device)

    tril_mask = arange < arange.view(-1, 1) + (diag + 1)

    vec = mat[..., tril_mask]

    return vec





def vec_to_tril_matrix(vec: Tensor, diag: int = 0) -> Tensor:

    

                                                                               

    n = (

        -(1 + 2 * diag)

        + ((1 + 2 * diag) ** 2 + 8 * vec.shape[-1] + 4 * abs(diag) * (diag + 1)) ** 0.5

    ) / 2

    eps = torch.finfo(vec.dtype).eps

    if not torch._C._get_tracing_state() and (round(n) - n > eps):

        raise ValueError(

            f"The size of last dimension is {vec.shape[-1]} which cannot be expressed as "

            + "the lower triangular part of a square D x D matrix."

        )

    n = round(n.item()) if isinstance(n, torch.Tensor) else round(n)

    mat = vec.new_zeros(vec.shape[:-1] + torch.Size((n, n)))

    arange = torch.arange(n, device=vec.device)

    tril_mask = arange < arange.view(-1, 1) + (diag + 1)

    mat[..., tril_mask] = vec

    return mat

