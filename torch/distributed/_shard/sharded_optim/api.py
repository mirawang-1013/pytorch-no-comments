                          

from collections.abc import Mapping

from typing import Any, Union



import torch.optim as optim

from torch import Tensor

from torch.distributed._shard.sharded_tensor import ShardedTensor





class ShardedOptimizer(optim.Optimizer):

    def __init__(

        self,

        named_params: Mapping[str, Union[Tensor, ShardedTensor]],

        optimizer_class,

        *optimizer_args,

        **optimizer_kwargs,

    ):

        

        tensors: list[Tensor] = []

        for value in named_params.values():

            if isinstance(value, ShardedTensor):

                tensors.extend(

                    local_shard.tensor for local_shard in value.local_shards()

                )

            else:

                tensors.append(value)



        self.named_params = named_params

        self._optim = optimizer_class(tensors, *optimizer_args, **optimizer_kwargs)

        self.param_groups = self._optim.param_groups

        self.state = self._optim.state



    def zero_grad(self, set_to_none: bool = True):                          

        

        self._optim.zero_grad(set_to_none)



    def step(self, closure=None):

        

        self._optim.step(closure)



    def state_dict(self) -> dict[str, Any]:

        

                                    

        raise NotImplementedError("ShardedOptimizer state_dict not implemented yet!")



    def load_state_dict(self, state_dict: Mapping[str, Any]):

        

                                         

        raise NotImplementedError(

            "ShardedOptimizer load_state_dict not implemented yet!"

        )



    def add_param_group(self, param_group: Any):

        

                                         

        raise NotImplementedError(

            "ShardedOptimizer add_param_group not implemented yet!"

        )

