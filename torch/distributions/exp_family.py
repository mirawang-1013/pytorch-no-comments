                          

from typing import Union



import torch

from torch import Tensor

from torch.distributions.distribution import Distribution





__all__ = ["ExponentialFamily"]





class ExponentialFamily(Distribution):

    



    @property

    def _natural_params(self) -> tuple[Tensor, ...]:

        

        raise NotImplementedError



    def _log_normalizer(self, *natural_params):

        

        raise NotImplementedError



    @property

    def _mean_carrier_measure(self) -> float:

        

        raise NotImplementedError



    def entropy(self):

        

        result: Union[Tensor, float] = -self._mean_carrier_measure

        nparams = [p.detach().requires_grad_() for p in self._natural_params]

        lg_normal = self._log_normalizer(*nparams)

        gradients = torch.autograd.grad(lg_normal.sum(), nparams, create_graph=True)

        result += lg_normal

        for np, g in zip(nparams, gradients):

            result -= (np * g).reshape(self._batch_shape + (-1,)).sum(-1)

        return result

