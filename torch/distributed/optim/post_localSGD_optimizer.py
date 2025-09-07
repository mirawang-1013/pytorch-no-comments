                          

import warnings



import torch

import torch.distributed.algorithms.model_averaging.averagers as averagers





class PostLocalSGDOptimizer(torch.optim.Optimizer):

    



    def __init__(self, optim: torch.optim.Optimizer, averager: averagers.ModelAverager):

        self.optim = optim

        self.param_groups = self.optim.param_groups

        self.averager = averager



    @property

    def state(self):                          

        return self.optim.state



    def __repr__(self):

        return self.optim.__repr__()



    def state_dict(self):

        

        optim_state_dict = self.optim.state_dict()

        optim_state_dict["step"] = self.averager.step

        return optim_state_dict



    def load_state_dict(self, state_dict):

        

        self.optim.load_state_dict(state_dict)

        if "step" in state_dict:

            self.averager.step = state_dict["step"]

        else:

            warnings.warn(

                "Loaded state dict does not contain a step counter for an averager. "

                "Setting step counter to 0."

            )

            self.averager.step = 0



    def step(self):                          

        

        self.optim.step()

        self.averager.average_parameters(params=self.param_groups)



    def zero_grad(self, set_to_none: bool = True):                          

        self.optim.zero_grad(set_to_none=set_to_none)



    def add_param_group(self, param_group):

        self.optim.add_param_group(param_group)

