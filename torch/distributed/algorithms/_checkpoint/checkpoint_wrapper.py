                          

import warnings

from abc import ABC, abstractmethod

from collections.abc import Iterator

from enum import auto, Enum

from functools import partial

from typing import Any, Callable, Optional



import torch

import torch.nn as nn

from torch.autograd.graph import save_on_cpu

from torch.distributed.utils import _pack_kwargs, _replace_by_prefix, _unpack_kwargs

from torch.utils.checkpoint import checkpoint as torch_utils_checkpoint





_CHECKPOINT_WRAPPED_MODULE = "_checkpoint_wrapped_module"

_CHECKPOINT_PREFIX = _CHECKPOINT_WRAPPED_MODULE + "."





class CheckpointImpl(Enum):

    REENTRANT = auto()

    NO_REENTRANT = auto()





class ActivationWrapper(torch.nn.Module, ABC):

    



    def __init__(self, mod):

        super().__init__()

        self._checkpoint_wrapped_module = mod

                                                                       

                                        

        self._register_state_dict_hook(self._post_state_dict_hook)

                                                             

                                    

        self.register_load_state_dict_pre_hook(self._pre_load_state_dict_hook)



    @abstractmethod

    def forward(self, *args, **kwargs):

        raise ValueError("Subclasses should implement forward().")



    def __getattr__(self, name: str) -> Any:

        

        try:

            return super().__getattr__(name)                              

        except AttributeError:

            return getattr(self._checkpoint_wrapped_module, name)



    def __getitem__(self, key: int) -> Any:

        

        return self._checkpoint_wrapped_module.__getitem__(key)                          



    def named_parameters(

        self,

        *args,

        **kwargs,

    ) -> Iterator[tuple[str, torch.nn.Parameter]]:

        

        for param_name, param in super().named_parameters(*args, **kwargs):

            yield param_name.replace(_CHECKPOINT_PREFIX, ""), param



    @staticmethod

    def _post_state_dict_hook(

        module: nn.Module,

        state_dict: dict[str, Any],

        prefix: str,

        *args: Any,

    ) -> dict[str, Any]:

        

        _replace_by_prefix(state_dict, f"{prefix}{_CHECKPOINT_PREFIX}", prefix)

        return state_dict



    @staticmethod

    def _pre_load_state_dict_hook(

        module: nn.Module,

        state_dict: dict[str, Any],

        prefix: str,

        *args: Any,

    ) -> None:

        

        _replace_by_prefix(state_dict, prefix, prefix + f"{_CHECKPOINT_PREFIX}")





class OffloadWrapper(ActivationWrapper):

    def __init__(self, mod):

        super().__init__(mod)



    def forward(self, *args, **kwargs):

        with save_on_cpu(pin_memory=True):

            return self._checkpoint_wrapped_module(*args, **kwargs)





class CheckpointWrapper(ActivationWrapper):

    



    def __init__(

        self,

        mod: torch.nn.Module,

        checkpoint_impl: CheckpointImpl = CheckpointImpl.NO_REENTRANT,

        checkpoint_fn=None,

        **checkpoint_fn_kwargs,

    ):

        super().__init__(mod)

        self.checkpoint_impl = checkpoint_impl

        if checkpoint_fn is None:

                                        

            self.checkpoint_fn = partial(

                torch_utils_checkpoint,

                use_reentrant=(self.checkpoint_impl == CheckpointImpl.REENTRANT),

                **checkpoint_fn_kwargs,

            )

        else:

                                                           

            self.checkpoint_fn = partial(

                checkpoint_fn,

                **checkpoint_fn_kwargs,

            )



    def forward(self, *args, **kwargs):

                                                                            

                                                                          

                                               

        if self.checkpoint_impl == CheckpointImpl.REENTRANT and kwargs != {}:

                                      

            flat_args, kwarg_keys = _pack_kwargs(*args, **kwargs)



                                                                         

                                                                    

                                               

            def my_function(*inputs):

                                                  

                unpacked_args, unpacked_kwargs = _unpack_kwargs(inputs, kwarg_keys)

                                     

                return self._checkpoint_wrapped_module(

                    *unpacked_args, **unpacked_kwargs

                )



                                                                          

                             

            return self.checkpoint_fn(                      

                my_function,

                *flat_args,

            )

        else:

            return self.checkpoint_fn(                      

                self._checkpoint_wrapped_module, *args, **kwargs

            )





def offload_wrapper(module: torch.nn.Module) -> torch.nn.Module:

    

    return OffloadWrapper(module)





def checkpoint_wrapper(

    module: torch.nn.Module,

    checkpoint_impl: CheckpointImpl = CheckpointImpl.NO_REENTRANT,

    checkpoint_fn=None,

    **checkpoint_fn_kwargs,

) -> torch.nn.Module:

    



    if checkpoint_impl == CheckpointImpl.REENTRANT:

        warnings.warn(

            f"Please specify {CheckpointImpl.NO_REENTRANT} as "

            f"{CheckpointImpl.REENTRANT} will soon be removed as "

            "the default and eventually deprecated.",

            FutureWarning,

            stacklevel=2,

        )

    return CheckpointWrapper(

        module,

        checkpoint_impl,

        checkpoint_fn,

        **checkpoint_fn_kwargs,

    )





def apply_activation_checkpointing(

    model,

    checkpoint_wrapper_fn=checkpoint_wrapper,

    check_fn=lambda _: True,

    auto_wrap_policy: Optional[Callable[[nn.Module, bool, int], bool]] = None,

):

    

                                                                                     

                                                                                             

    from torch.distributed.fsdp._wrap_utils import _construct_wrap_fn, _post_order_apply

    from torch.distributed.fsdp.wrap import (

        _Policy,

        _recursive_wrap,

        lambda_auto_wrap_policy,

    )



    policy = (

        auto_wrap_policy

        if auto_wrap_policy is not None

        else partial(lambda_auto_wrap_policy, lambda_fn=check_fn)

    )

    if not callable(policy):

        if not isinstance(policy, _Policy):

            raise ValueError(

                f"Expected {policy} to be callable or be a pre-defined wrap policy"

            )

        target_module_to_kwargs = policy._run_policy(

            model, ignored_modules=set(), root_kwargs={}

        )

        wrap_fn = _construct_wrap_fn(

            model, target_module_to_kwargs, checkpoint_wrapper_fn

        )

        _post_order_apply(model, wrap_fn)

        return



    _recursive_wrap(

        module=model,

        auto_wrap_policy=policy,                          

        wrapper_cls=checkpoint_wrapper_fn,

        ignored_modules=set(),

        ignored_params=set(),

        only_wrap_children=True,

    )

