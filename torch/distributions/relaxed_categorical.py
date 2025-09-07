                          

from typing import Optional



import torch

from torch import Tensor

from torch.distributions import constraints

from torch.distributions.categorical import Categorical

from torch.distributions.distribution import Distribution

from torch.distributions.transformed_distribution import TransformedDistribution

from torch.distributions.transforms import ExpTransform

from torch.distributions.utils import broadcast_all, clamp_probs

from torch.types import _size





__all__ = ["ExpRelaxedCategorical", "RelaxedOneHotCategorical"]





class ExpRelaxedCategorical(Distribution):

    



    arg_constraints = {"probs": constraints.simplex, "logits": constraints.real_vector}

    support = (

        constraints.real_vector

    )                                                       

    has_rsample = True



    def __init__(

        self,

        temperature: Tensor,

        probs: Optional[Tensor] = None,

        logits: Optional[Tensor] = None,

        validate_args: Optional[bool] = None,

    ) -> None:

        self._categorical = Categorical(probs, logits)

        self.temperature = temperature

        batch_shape = self._categorical.batch_shape

        event_shape = self._categorical.param_shape[-1:]

        super().__init__(batch_shape, event_shape, validate_args=validate_args)



    def expand(self, batch_shape, _instance=None):

        new = self._get_checked_instance(ExpRelaxedCategorical, _instance)

        batch_shape = torch.Size(batch_shape)

        new.temperature = self.temperature

        new._categorical = self._categorical.expand(batch_shape)

        super(ExpRelaxedCategorical, new).__init__(

            batch_shape, self.event_shape, validate_args=False

        )

        new._validate_args = self._validate_args

        return new



    def _new(self, *args, **kwargs):

        return self._categorical._new(*args, **kwargs)



    @property

    def param_shape(self) -> torch.Size:

        return self._categorical.param_shape



    @property

    def logits(self) -> Tensor:

        return self._categorical.logits



    @property

    def probs(self) -> Tensor:

        return self._categorical.probs



    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:

        shape = self._extended_shape(sample_shape)

        uniforms = clamp_probs(

            torch.rand(shape, dtype=self.logits.dtype, device=self.logits.device)

        )

        gumbels = -((-(uniforms.log())).log())

        scores = (self.logits + gumbels) / self.temperature

        return scores - scores.logsumexp(dim=-1, keepdim=True)



    def log_prob(self, value):

        K = self._categorical._num_events

        if self._validate_args:

            self._validate_sample(value)

        logits, value = broadcast_all(self.logits, value)

        log_scale = torch.full_like(

            self.temperature, float(K)

        ).lgamma() - self.temperature.log().mul(-(K - 1))

        score = logits - value.mul(self.temperature)

        score = (score - score.logsumexp(dim=-1, keepdim=True)).sum(-1)

        return score + log_scale





class RelaxedOneHotCategorical(TransformedDistribution):

    



    arg_constraints = {"probs": constraints.simplex, "logits": constraints.real_vector}

    support = constraints.simplex

    has_rsample = True

    base_dist: ExpRelaxedCategorical



    def __init__(

        self,

        temperature: Tensor,

        probs: Optional[Tensor] = None,

        logits: Optional[Tensor] = None,

        validate_args: Optional[bool] = None,

    ) -> None:

        base_dist = ExpRelaxedCategorical(

            temperature, probs, logits, validate_args=validate_args

        )

        super().__init__(base_dist, ExpTransform(), validate_args=validate_args)



    def expand(self, batch_shape, _instance=None):

        new = self._get_checked_instance(RelaxedOneHotCategorical, _instance)

        return super().expand(batch_shape, _instance=new)



    @property

    def temperature(self) -> Tensor:

        return self.base_dist.temperature



    @property

    def logits(self) -> Tensor:

        return self.base_dist.logits



    @property

    def probs(self) -> Tensor:

        return self.base_dist.probs

