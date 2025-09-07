                          

"""
This closely follows the implementation in NumPyro (https://github.com/pyro-ppl/numpyro).

Original copyright notice:

# Copyright: Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0
"""



import math

from typing import Optional, Union



import torch

from torch import Tensor

from torch.distributions import Beta, constraints

from torch.distributions.distribution import Distribution

from torch.distributions.utils import broadcast_all





__all__ = ["LKJCholesky"]





class LKJCholesky(Distribution):

    



    arg_constraints = {"concentration": constraints.positive}

    support = constraints.corr_cholesky



    def __init__(

        self,

        dim: int,

        concentration: Union[Tensor, float] = 1.0,

        validate_args: Optional[bool] = None,

    ) -> None:

        if dim < 2:

            raise ValueError(

                f"Expected dim to be an integer greater than or equal to 2. Found dim={dim}."

            )

        self.dim = dim

        (self.concentration,) = broadcast_all(concentration)

        batch_shape = self.concentration.size()

        event_shape = torch.Size((dim, dim))

                                                                                                

        marginal_conc = self.concentration + 0.5 * (self.dim - 2)

        offset = torch.arange(

            self.dim - 1,

            dtype=self.concentration.dtype,

            device=self.concentration.device,

        )

        offset = torch.cat([offset.new_zeros((1,)), offset])

        beta_conc1 = offset + 0.5

        beta_conc0 = marginal_conc.unsqueeze(-1) - 0.5 * offset

        self._beta = Beta(beta_conc1, beta_conc0)

        super().__init__(batch_shape, event_shape, validate_args)



    def expand(self, batch_shape, _instance=None):

        new = self._get_checked_instance(LKJCholesky, _instance)

        batch_shape = torch.Size(batch_shape)

        new.dim = self.dim

        new.concentration = self.concentration.expand(batch_shape)

        new._beta = self._beta.expand(batch_shape + (self.dim,))

        super(LKJCholesky, new).__init__(

            batch_shape, self.event_shape, validate_args=False

        )

        new._validate_args = self._validate_args

        return new



    def sample(self, sample_shape=torch.Size()):

                                                                                        

                                                                              

                                              

                                                                                    

                                                                                     

                                         

        y = self._beta.sample(sample_shape).unsqueeze(-1)

        u_normal = torch.randn(

            self._extended_shape(sample_shape), dtype=y.dtype, device=y.device

        ).tril(-1)

        u_hypersphere = u_normal / u_normal.norm(dim=-1, keepdim=True)

                                   

        u_hypersphere[..., 0, :].fill_(0.0)

        w = torch.sqrt(y) * u_hypersphere

                                                               

        eps = torch.finfo(w.dtype).tiny

        diag_elems = torch.clamp(1 - torch.sum(w**2, dim=-1), min=eps).sqrt()

        w += torch.diag_embed(diag_elems)

        return w



    def log_prob(self, value):

                                                                                                           

                                                                    

                                                                                  

                                                                                  

                                

                                

                                                                    

                                                                               

                                                      

        if self._validate_args:

            self._validate_sample(value)

        diag_elems = value.diagonal(dim1=-1, dim2=-2)[..., 1:]

        order = torch.arange(2, self.dim + 1, device=self.concentration.device)

        order = 2 * (self.concentration - 1).unsqueeze(-1) + self.dim - order

        unnormalized_log_pdf = torch.sum(order * diag_elems.log(), dim=-1)

                                                           

        dm1 = self.dim - 1

        alpha = self.concentration + 0.5 * dm1

        denominator = torch.lgamma(alpha) * dm1

        numerator = torch.mvlgamma(alpha - 0.5, dm1)

                                                         

                                                                        

                                                                     

        pi_constant = 0.5 * dm1 * math.log(math.pi)

        normalize_term = pi_constant + numerator - denominator

        return unnormalized_log_pdf - normalize_term

