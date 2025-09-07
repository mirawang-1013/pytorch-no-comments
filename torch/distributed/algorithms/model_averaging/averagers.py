                          

import warnings

from abc import ABC, abstractmethod

from collections.abc import Iterable

from typing import Optional, Union



import torch

import torch.distributed as dist

import torch.distributed.algorithms.model_averaging.utils as utils

from torch.utils._typing_utils import not_none as _not_none





__all__ = ["ModelAverager", "PeriodicModelAverager"]





class ModelAverager(ABC):

    



    def __init__(self, process_group: Optional[dist.ProcessGroup] = None):

        self.process_group = (

            process_group if process_group is not None else _not_none(dist.group.WORLD)

        )

        self.step = 0



    @abstractmethod

    def average_parameters(self, params):

        raise NotImplementedError





class PeriodicModelAverager(ModelAverager):

    



    def __init__(

        self, period, warmup_steps=0, process_group: Optional[dist.ProcessGroup] = None

    ):

        super().__init__(process_group)

        if warmup_steps < 0:

            raise ValueError("Arg ``warmup_steps`` must be a non-negative number.")

        self.warmup_steps = warmup_steps

        if period < 1:

            raise ValueError("Arg ``period`` must be a positive value.")

        elif period == 1:

            warnings.warn(

                "When period is 1, no need to use model averaging because the communication cost "

                "of all-reducing parameters will be no less than the cost of all-reducing gradients "

                "by DistributedDataParallel in the backward pass. Therefore, only "

                "DistributedDataParallel should be used for this case."

            )

        self.period = period



    def average_parameters(

        self,

        params: Union[

            Iterable[torch.nn.Parameter], Iterable[dict[str, torch.nn.Parameter]]

        ],

    ):

        

        if (

            self.step >= self.warmup_steps

            and (self.step - self.warmup_steps) % self.period == 0

        ):

            utils.average_parameters_or_parameter_groups(

                params, _not_none(self.process_group)

            )

        self.step += 1

