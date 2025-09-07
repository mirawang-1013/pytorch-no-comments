                          

from typing import Optional, Union



from torch import Tensor

from torch.distributions import constraints, Independent

from torch.distributions.normal import Normal

from torch.distributions.transformed_distribution import TransformedDistribution

from torch.distributions.transforms import StickBreakingTransform





__all__ = ["LogisticNormal"]





class LogisticNormal(TransformedDistribution):

    



    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}

    support = constraints.simplex

    has_rsample = True

    base_dist: Independent[Normal]



    def __init__(

        self,

        loc: Union[Tensor, float],

        scale: Union[Tensor, float],

        validate_args: Optional[bool] = None,

    ) -> None:

        base_dist = Normal(loc, scale, validate_args=validate_args)

        if not base_dist.batch_shape:

            base_dist = base_dist.expand([1])

        super().__init__(

            base_dist, StickBreakingTransform(), validate_args=validate_args

        )



    def expand(self, batch_shape, _instance=None):

        new = self._get_checked_instance(LogisticNormal, _instance)

        return super().expand(batch_shape, _instance=new)



    @property

    def loc(self) -> Tensor:

        return self.base_dist.base_dist.loc



    @property

    def scale(self) -> Tensor:

        return self.base_dist.base_dist.scale

