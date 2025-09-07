                          

from typing import Optional, Union



import torch

from torch import Tensor

from torch.distributions import constraints

from torch.distributions.gamma import Gamma

from torch.distributions.transformed_distribution import TransformedDistribution

from torch.distributions.transforms import PowerTransform





__all__ = ["InverseGamma"]





class InverseGamma(TransformedDistribution):

    



    arg_constraints = {

        "concentration": constraints.positive,

        "rate": constraints.positive,

    }

    support = constraints.positive

    has_rsample = True

    base_dist: Gamma



    def __init__(

        self,

        concentration: Union[Tensor, float],

        rate: Union[Tensor, float],

        validate_args: Optional[bool] = None,

    ) -> None:

        base_dist = Gamma(concentration, rate, validate_args=validate_args)

        neg_one = -base_dist.rate.new_ones(())

        super().__init__(

            base_dist, PowerTransform(neg_one), validate_args=validate_args

        )



    def expand(self, batch_shape, _instance=None):

        new = self._get_checked_instance(InverseGamma, _instance)

        return super().expand(batch_shape, _instance=new)



    @property

    def concentration(self) -> Tensor:

        return self.base_dist.concentration



    @property

    def rate(self) -> Tensor:

        return self.base_dist.rate



    @property

    def mean(self) -> Tensor:

        result = self.rate / (self.concentration - 1)

        return torch.where(self.concentration > 1, result, torch.inf)



    @property

    def mode(self) -> Tensor:

        return self.rate / (self.concentration + 1)



    @property

    def variance(self) -> Tensor:

        result = self.rate.square() / (

            (self.concentration - 1).square() * (self.concentration - 2)

        )

        return torch.where(self.concentration > 2, result, torch.inf)



    def entropy(self):

        return (

            self.concentration

            + self.rate.log()

            + self.concentration.lgamma()

            - (1 + self.concentration) * self.concentration.digamma()

        )

