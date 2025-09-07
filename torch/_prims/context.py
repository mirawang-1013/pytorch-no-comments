from __future__ import annotations



import functools

from contextlib import nullcontext

from typing import Any, Callable, TYPE_CHECKING, TypeVar

from typing_extensions import ParamSpec





if TYPE_CHECKING:

    from collections.abc import Sequence



import torch

import torch._decomp

import torch._prims

import torch._refs

import torch._refs.nn

import torch._refs.nn.functional

import torch._refs.special

import torch.overrides

from torch._prims_common import torch_function_passthrough





_P = ParamSpec("_P")

_R = TypeVar("_R")





@functools.cache

def torch_to_refs_map() -> dict[Any, Any]:

    

    modules = [

        (torch, torch._refs),

        (torch.nn, torch._refs.nn),

        (torch.nn.functional, torch._refs.nn.functional),

        (torch.special, torch._refs.special),

        (torch.fft, torch._refs.fft),

        (torch.linalg, torch._refs.linalg),

    ]

    r: dict[Any, Any] = {

        torch.Tensor.__invert__: torch._refs.bitwise_not,

        torch.Tensor.__xor__: torch._refs.bitwise_xor,

        torch.Tensor.__and__: torch._refs.bitwise_and,

        torch.Tensor.__or__: torch._refs.bitwise_or,

        torch.Tensor.__eq__: torch._refs.eq,

        torch.Tensor.__rsub__: torch._refs.rsub,

        torch.Tensor.__rtruediv__: torch._refs.rtruediv,

        torch.Tensor.__floordiv__: torch._refs.floor_divide,

        torch.Tensor.__rfloordiv__: torch._refs.rfloordiv,

        torch.Tensor.__pow__: torch._refs.pow,

        torch.Tensor.__rpow__: torch._refs.rpow,

        torch.Tensor.new_empty: torch._refs.new_empty,

        torch.Tensor.new_full: torch._refs.new_full,

        torch.Tensor.new_zeros: torch._refs.new_zeros,

        torch.Tensor.new_ones: torch._refs.new_ones,

        torch.Tensor.fill_: torch._refs.fill_,

        torch.Tensor.zero_: torch._refs.zero_,

        torch.Tensor.to: torch._refs.to,

        torch.Tensor.sum_to_size: torch._refs.sum_to_size,

                                                              

        torch.Tensor.copy_: torch._prims.copy_to,

        torch.Tensor.resize: torch._prims.resize,

    }

    for mod_torch, mod_refs in modules:

        for s in mod_refs.__all__:                              

            r[mod_torch.__dict__.get(s)] = mod_refs.__dict__.get(s)



                                                     

    for s in dir(torch.Tensor):

        if s in torch._refs.__all__:

            r[getattr(torch.Tensor, s)] = torch._refs.__dict__.get(s)



                         

    for s in torch._refs._conversions.__all__:

        tensor_attr = getattr(torch.Tensor, s, None) or getattr(torch, s)

        r[tensor_attr] = torch._refs._conversions.__dict__.get(s)



    return r





@functools.cache

def all_prims() -> set[Any]:

    

    return {torch._prims.__dict__.get(s) for s in torch._prims.__all__}





class TorchRefsMode(torch.overrides.TorchFunctionMode):

    



    def __init__(

        self,

        strict: bool = False,

        should_fallback_fn: Callable[..., bool] = lambda *_: False,

        prims_mode_cls: type = nullcontext,

    ) -> None:

        self.strict = strict

        self.should_fallback_fn = should_fallback_fn

        self.prims_mode_cls = prims_mode_cls



    def __torch_function__(

        self,

        orig_func: Callable[_P, _R],

        types: Sequence[type],

        args: Sequence[Any] = (),

        kwargs: dict[str, Any] | None = None,

    ) -> Any:

        if kwargs is None:

            kwargs = {}

                                                                       

                                                                           

        if orig_func in torch_function_passthrough or orig_func in all_prims():

            with self.prims_mode_cls():

                return orig_func(*args, **kwargs)

        mapping = torch_to_refs_map()

        func = mapping.get(orig_func, None)



                                                                                

                                                                   

                                                                         

                          

                                                              

                                                                                 

        if func is None and isinstance(orig_func, torch._ops.OpOverload):

            func = torch._decomp.decomposition_table.get(orig_func, None)

        elif func is None and isinstance(orig_func, torch._ops.OpOverloadPacket):

            default = getattr(orig_func, "default", None)

            if default is None and orig_func._dir:

                default = getattr(orig_func, orig_func._dir[0], None)

            if default is not None:

                func = torch._decomp.decomposition_table.get(default, None)



        if func is not None:

                                                                     

            if self.should_fallback_fn(self, orig_func, func, args, kwargs):

                return orig_func(*args, **kwargs)

                                                                         

            with self:

                return func(*args, **kwargs)

        if self.strict:

            raise RuntimeError(

                f"no _refs support for {torch.overrides.resolve_name(orig_func)}"

            )

        return orig_func(*args, **kwargs)

