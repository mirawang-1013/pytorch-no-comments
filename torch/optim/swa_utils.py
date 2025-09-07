                          

r"""Implementation for Stochastic Weight Averaging implementation."""



import itertools

import math

import warnings

from collections.abc import Iterable

from copy import deepcopy

from typing import Any, Callable, cast, Literal, Optional, Union



import torch

from torch import Tensor

from torch.nn import Module

from torch.optim.lr_scheduler import _format_param, LRScheduler

from torch.utils._foreach_utils import _get_foreach_kernels_supported_devices



from .optimizer import Optimizer





__all__ = [

    "AveragedModel",

    "update_bn",

    "SWALR",

    "get_ema_multi_avg_fn",

    "get_swa_multi_avg_fn",

    "get_ema_avg_fn",

    "get_swa_avg_fn",

]



from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype





PARAM_LIST = Union[tuple[Tensor, ...], list[Tensor]]





def get_ema_multi_avg_fn(decay=0.999):

    



    if decay < 0.0 or decay > 1.0:

        raise ValueError(

            f"Invalid decay value {decay} provided. Please provide a value in [0,1] range."

        )



    @torch.no_grad()

    def ema_update(ema_param_list: PARAM_LIST, current_param_list: PARAM_LIST, _):

                                                     

        if torch.is_floating_point(ema_param_list[0]) or torch.is_complex(

            ema_param_list[0]

        ):

            torch._foreach_lerp_(ema_param_list, current_param_list, 1 - decay)

        else:

            for p_ema, p_model in zip(ema_param_list, current_param_list):

                p_ema.copy_(p_ema * decay + p_model * (1 - decay))



    return ema_update





def get_swa_multi_avg_fn():

    



    @torch.no_grad()

    def swa_update(

        averaged_param_list: PARAM_LIST,

        current_param_list: PARAM_LIST,

        num_averaged: Union[Tensor, int],

    ):

                                                     

        if torch.is_floating_point(averaged_param_list[0]) or torch.is_complex(

            averaged_param_list[0]

        ):

            torch._foreach_lerp_(

                averaged_param_list,

                current_param_list,

                cast(float, 1 / (num_averaged + 1)),

            )

        else:

            diffs = torch._foreach_sub(current_param_list, averaged_param_list)

            if isinstance(num_averaged, Tensor):

                torch._foreach_addcdiv_(

                    averaged_param_list,

                    diffs,

                    [num_averaged + 1] * len(averaged_param_list),

                )

            else:

                torch._foreach_add_(

                    averaged_param_list, diffs, alpha=1.0 / (num_averaged + 1)

                )



    return swa_update





def get_ema_avg_fn(decay=0.999):

    



    if decay < 0.0 or decay > 1.0:

        raise ValueError(

            f"Invalid decay value {decay} provided. Please provide a value in [0,1] range."

        )



    @torch.no_grad()

    def ema_update(ema_param: Tensor, current_param: Tensor, num_averaged):

        return decay * ema_param + (1 - decay) * current_param



    return ema_update





def get_swa_avg_fn():

    



    @torch.no_grad()

    def swa_update(

        averaged_param: Tensor, current_param: Tensor, num_averaged: Union[Tensor, int]

    ):

        return averaged_param + (current_param - averaged_param) / (num_averaged + 1)



    return swa_update





class AveragedModel(Module):

    



    n_averaged: Tensor



    def __init__(

        self,

        model: Module,

        device: Optional[Union[int, torch.device]] = None,

        avg_fn: Optional[Callable[[Tensor, Tensor, Union[Tensor, int]], Tensor]] = None,

        multi_avg_fn: Optional[

            Callable[[PARAM_LIST, PARAM_LIST, Union[Tensor, int]], None]

        ] = None,

        use_buffers=False,

    ):              

        super().__init__()

        assert avg_fn is None or multi_avg_fn is None, (

            "Only one of avg_fn and multi_avg_fn should be provided"

        )

        self.module = deepcopy(model)

        if device is not None:

            self.module = self.module.to(device)

        self.register_buffer(

            "n_averaged", torch.tensor(0, dtype=torch.long, device=device)

        )

        self.avg_fn = avg_fn

        self.multi_avg_fn = multi_avg_fn

        self.use_buffers = use_buffers



    def forward(self, *args, **kwargs):

        

        return self.module(*args, **kwargs)



    def update_parameters(self, model: Module):

        

        self_param = (

            itertools.chain(self.module.parameters(), self.module.buffers())

            if self.use_buffers

            else self.parameters()

        )

        model_param = (

            itertools.chain(model.parameters(), model.buffers())

            if self.use_buffers

            else model.parameters()

        )

        self_param_detached: list[Optional[Tensor]] = []

        model_param_detached: list[Optional[Tensor]] = []

        copy_param = bool(self.n_averaged == 0)

        for p_averaged, p_model in zip(self_param, model_param):

            p_model_ = p_model.detach().to(p_averaged.device)

            self_param_detached.append(p_averaged.detach())

            model_param_detached.append(p_model_)

            if copy_param:

                p_averaged.detach().copy_(p_model_)



        if self.n_averaged > 0:

            if self.multi_avg_fn is not None or self.avg_fn is None:

                grouped_tensors = _group_tensors_by_device_and_dtype(

                    [self_param_detached, model_param_detached]

                )

                for (device, _), (

                    [self_params, model_params],

                    _,

                ) in grouped_tensors.items():

                    if self.multi_avg_fn:

                        self.multi_avg_fn(

                            self_params,                          

                            model_params,                          

                            self.n_averaged.to(device),

                        )

                    elif (

                        device is not None

                        and device.type in _get_foreach_kernels_supported_devices()

                    ):

                        multi_avg_fn = get_swa_multi_avg_fn()

                        multi_avg_fn(

                            self_params, model_params, self.n_averaged.to(device)

                        )

                    else:

                        avg_fn = get_swa_avg_fn()

                        n_averaged = self.n_averaged.to(device)

                        for p_averaged, p_model in zip(self_params, model_params):                            

                            p_averaged.copy_(avg_fn(p_averaged, p_model, n_averaged))

            else:

                for p_averaged, p_model in zip(                            

                    self_param_detached, model_param_detached

                ):

                    n_averaged = self.n_averaged.to(p_averaged.device)

                    p_averaged.detach().copy_(

                        self.avg_fn(p_averaged.detach(), p_model, n_averaged)

                    )



        if not self.use_buffers:

                                                           

                                                             

            for b_swa, b_model in zip(self.module.buffers(), model.buffers()):

                b_swa.detach().copy_(b_model.detach().to(b_swa.device))

        self.n_averaged += 1





@torch.no_grad()

def update_bn(

    loader: Iterable[Any],

    model: Module,

    device: Optional[Union[int, torch.device]] = None,

):

    

    momenta = {}

    for module in model.modules():

        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):

            module.reset_running_stats()

            momenta[module] = module.momentum



    if not momenta:

        return



    was_training = model.training

    model.train()

    for module in momenta.keys():

        module.momentum = None



    for input in loader:

        if isinstance(input, (list, tuple)):

            input = input[0]

        if device is not None:

            input = input.to(device)



        model(input)



    for bn_module in momenta.keys():

        bn_module.momentum = momenta[bn_module]

    model.train(was_training)





class SWALR(LRScheduler):

    



    def __init__(

        self,

        optimizer: Optimizer,

        swa_lr: float,

        anneal_epochs=10,

        anneal_strategy: Literal["cos", "linear"] = "cos",

        last_epoch=-1,

    ):              

        swa_lrs = _format_param("swa_lr", optimizer, swa_lr)

        for swa_lr, group in zip(swa_lrs, optimizer.param_groups):

            group["swa_lr"] = swa_lr

        if anneal_strategy not in ["cos", "linear"]:

            raise ValueError(

                "anneal_strategy must by one of 'cos' or 'linear', "

                f"instead got {anneal_strategy}"

            )

        elif anneal_strategy == "cos":

            self.anneal_func = self._cosine_anneal

        elif anneal_strategy == "linear":

            self.anneal_func = self._linear_anneal

        if not isinstance(anneal_epochs, int) or anneal_epochs < 0:

            raise ValueError(

                f"anneal_epochs must be equal or greater than 0, got {anneal_epochs}"

            )

        self.anneal_epochs = anneal_epochs

        super().__init__(optimizer, last_epoch)



    @staticmethod

    def _linear_anneal(t):

        return t



    @staticmethod

    def _cosine_anneal(t):

        return (1 - math.cos(math.pi * t)) / 2



    @staticmethod

    def _get_initial_lr(lr, swa_lr, alpha):

        if alpha == 1:

            return swa_lr

        return (lr - alpha * swa_lr) / (1 - alpha)



    def get_lr(self):

        

                                                                               

                                                                                      

        if not self._get_lr_called_within_step:

            warnings.warn(

                "To get the last learning rate computed by the scheduler, "

                "please use `get_last_lr()`.",

                UserWarning,

            )

                                              

        step = self._step_count - 1

        if self.anneal_epochs == 0:

            step = max(1, step)

        prev_t = max(0, min(1, (step - 1) / max(1, self.anneal_epochs)))

        prev_alpha = self.anneal_func(prev_t)

        prev_lrs = [

            self._get_initial_lr(group["lr"], group["swa_lr"], prev_alpha)

            for group in self.optimizer.param_groups

        ]

        t = max(0, min(1, step / max(1, self.anneal_epochs)))

        alpha = self.anneal_func(t)

        return [

            group["swa_lr"] * alpha + lr * (1 - alpha)

            for group, lr in zip(self.optimizer.param_groups, prev_lrs)

        ]

