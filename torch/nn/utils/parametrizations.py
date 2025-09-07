                          

from enum import auto, Enum

from typing import Optional



import torch

import torch.nn.functional as F

from torch import Tensor

from torch.nn.modules import Module

from torch.nn.utils import parametrize





__all__ = ["orthogonal", "spectral_norm", "weight_norm"]





def _is_orthogonal(Q, eps=None):

    n, k = Q.size(-2), Q.size(-1)

    Id = torch.eye(k, dtype=Q.dtype, device=Q.device)

                                         

    eps = 10.0 * n * torch.finfo(Q.dtype).eps

    return torch.allclose(Q.mH @ Q, Id, atol=eps)





def _make_orthogonal(A):

    

    X, tau = torch.geqrf(A)

    Q = torch.linalg.householder_product(X, tau)

                                                                                                

    Q *= X.diagonal(dim1=-2, dim2=-1).sgn().unsqueeze(-2)

    return Q





class _OrthMaps(Enum):

    matrix_exp = auto()

    cayley = auto()

    householder = auto()





class _Orthogonal(Module):

    base: Tensor



    def __init__(

        self, weight, orthogonal_map: _OrthMaps, *, use_trivialization=True

    ) -> None:

        super().__init__()



                                    

                                                                                           

                                                         

                                                                  

               

               

               

                                                                                                  

                                                                                                  

                                                                                                 

                                                                          

                                                                

        if weight.is_complex() and orthogonal_map == _OrthMaps.householder:

            raise ValueError(

                "The householder parametrization does not support complex tensors."

            )



        self.shape = weight.shape

        self.orthogonal_map = orthogonal_map

        if use_trivialization:

            self.register_buffer("base", None)



    def forward(self, X: torch.Tensor) -> torch.Tensor:

        n, k = X.size(-2), X.size(-1)

        transposed = n < k

        if transposed:

            X = X.mT

            n, k = k, n

                                           

        if (

            self.orthogonal_map == _OrthMaps.matrix_exp

            or self.orthogonal_map == _OrthMaps.cayley

        ):

                                                      

            X = X.tril()

            if n != k:

                                            

                X = torch.cat(

                    [X, X.new_zeros(n, n - k).expand(*X.shape[:-2], -1, -1)], dim=-1

                )

            A = X - X.mH

                                                     

            if self.orthogonal_map == _OrthMaps.matrix_exp:

                Q = torch.matrix_exp(A)

            elif self.orthogonal_map == _OrthMaps.cayley:

                                                                    

                Id = torch.eye(n, dtype=A.dtype, device=A.device)

                Q = torch.linalg.solve(

                    torch.add(Id, A, alpha=-0.5), torch.add(Id, A, alpha=0.5)

                )

                                                                  

            if n != k:

                Q = Q[..., :k]

                                                                    

        else:

                                                                                   

            A = X.tril(diagonal=-1)

            tau = 2.0 / (1.0 + (A * A).sum(dim=-2))

            Q = torch.linalg.householder_product(A, tau)

                                               

                                                                                                        

            Q = Q * X.diagonal(dim1=-2, dim2=-1).int().unsqueeze(-2)



        if hasattr(self, "base"):

            Q = self.base @ Q

        if transposed:

            Q = Q.mT

        return Q                                    



    @torch.autograd.no_grad()

    def right_inverse(self, Q: torch.Tensor) -> torch.Tensor:

        if Q.shape != self.shape:

            raise ValueError(

                f"Expected a matrix or batch of matrices of shape {self.shape}. "

                f"Got a tensor of shape {Q.shape}."

            )



        Q_init = Q

        n, k = Q.size(-2), Q.size(-1)

        transpose = n < k

        if transpose:

            Q = Q.mT

            n, k = k, n



                                                            

        if not hasattr(self, "base"):

                                              

                                                                                                     

                                                                                 

                                                                         

                                                                                                    

                          

                              

                                                                        

                                                                                   

                                                        

            if (

                self.orthogonal_map == _OrthMaps.cayley

                or self.orthogonal_map == _OrthMaps.matrix_exp

            ):

                raise NotImplementedError(

                    "It is not possible to assign to the matrix exponential "

                    "or the Cayley parametrizations when use_trivialization=False."

                )



                                                                                                      

                                                                                               

                                            

            A, tau = torch.geqrf(Q)

                                                                                            

                                                                                                   

                                                                              

            A.diagonal(dim1=-2, dim2=-1).sign_()

                                                                                                

                                            

            A.diagonal(dim1=-2, dim2=-1)[tau == 0.0] *= -1

            return A.mT if transpose else A

        else:

            if n == k:

                                                  

                if not _is_orthogonal(Q):

                    Q = _make_orthogonal(Q)

                else:                 

                    Q = Q.clone()

            else:

                                                                

                N = torch.randn(

                    *(Q.size()[:-2] + (n, n - k)), dtype=Q.dtype, device=Q.device

                )

                Q = torch.cat([Q, N], dim=-1)

                Q = _make_orthogonal(Q)

            self.base = Q



                                                                               

                                                           

                                                             

                                            

            neg_Id = torch.zeros_like(Q_init)

            neg_Id.diagonal(dim1=-2, dim2=-1).fill_(-1.0)

            return neg_Id





def orthogonal(

    module: Module,

    name: str = "weight",

    orthogonal_map: Optional[str] = None,

    *,

    use_trivialization: bool = True,

) -> Module:

    

    weight = getattr(module, name, None)

    if not isinstance(weight, Tensor):

        raise ValueError(

            f"Module '{module}' has no parameter or buffer with name '{name}'"

        )



                                                                         

                                                        

    if weight.ndim < 2:

        raise ValueError(

            "Expected a matrix or batch of matrices. "

            f"Got a tensor of {weight.ndim} dimensions."

        )



    if orthogonal_map is None:

        orthogonal_map = (

            "matrix_exp"

            if weight.size(-2) == weight.size(-1) or weight.is_complex()

            else "householder"

        )



    orth_enum = getattr(_OrthMaps, orthogonal_map, None)

    if orth_enum is None:

        raise ValueError(

            'orthogonal_map has to be one of "matrix_exp", "cayley", "householder". '

            f"Got: {orthogonal_map}"

        )

    orth = _Orthogonal(weight, orth_enum, use_trivialization=use_trivialization)

    parametrize.register_parametrization(module, name, orth, unsafe=True)

    return module





class _WeightNorm(Module):

    def __init__(

        self,

        dim: Optional[int] = 0,

    ) -> None:

        super().__init__()

        if dim is None:

            dim = -1

        self.dim = dim



    def forward(self, weight_g, weight_v):

        return torch._weight_norm(weight_v, weight_g, self.dim)



    def right_inverse(self, weight):

        weight_g = torch.norm_except_dim(weight, 2, self.dim)

        weight_v = weight



        return weight_g, weight_v





def weight_norm(module: Module, name: str = "weight", dim: int = 0):

    

    _weight_norm = _WeightNorm(dim)

    parametrize.register_parametrization(module, name, _weight_norm, unsafe=True)



    def _weight_norm_compat_hook(

        state_dict,

        prefix,

        local_metadata,

        strict,

        missing_keys,

        unexpected_keys,

        error_msgs,

    ):

        g_key = f"{prefix}{name}_g"

        v_key = f"{prefix}{name}_v"

        if g_key in state_dict and v_key in state_dict:

            original0 = state_dict.pop(g_key)

            original1 = state_dict.pop(v_key)

            state_dict[f"{prefix}parametrizations.{name}.original0"] = original0

            state_dict[f"{prefix}parametrizations.{name}.original1"] = original1



    module._register_load_state_dict_pre_hook(_weight_norm_compat_hook)

    return module





class _SpectralNorm(Module):

    def __init__(

        self,

        weight: torch.Tensor,

        n_power_iterations: int = 1,

        dim: int = 0,

        eps: float = 1e-12,

    ) -> None:

        super().__init__()

        ndim = weight.ndim

        if dim >= ndim or dim < -ndim:

            raise IndexError(

                "Dimension out of range (expected to be in range of "

                f"[-{ndim}, {ndim - 1}] but got {dim})"

            )



        if n_power_iterations <= 0:

            raise ValueError(

                "Expected n_power_iterations to be positive, but "

                f"got n_power_iterations={n_power_iterations}"

            )

        self.dim = dim if dim >= 0 else dim + ndim

        self.eps = eps

        if ndim > 1:

                                                                                              

            self.n_power_iterations = n_power_iterations

            weight_mat = self._reshape_weight_to_matrix(weight)

            h, w = weight_mat.size()



            u = weight_mat.new_empty(h).normal_(0, 1)

            v = weight_mat.new_empty(w).normal_(0, 1)

            self.register_buffer("_u", F.normalize(u, dim=0, eps=self.eps))

            self.register_buffer("_v", F.normalize(v, dim=0, eps=self.eps))



                                                                                          

                                               

            self._power_method(weight_mat, 15)



    def _reshape_weight_to_matrix(self, weight: torch.Tensor) -> torch.Tensor:

                      

        assert weight.ndim > 1



        if self.dim != 0:

                                  

            weight = weight.permute(

                self.dim, *(d for d in range(weight.dim()) if d != self.dim)

            )



        return weight.flatten(1)



    @torch.autograd.no_grad()

    def _power_method(self, weight_mat: torch.Tensor, n_power_iterations: int) -> None:

                                                              

                                                                         

                                                                             

                                                                                

                                                                            

                                                                               

                                                                             

                                                                                

                                                                               

                                                                             

                                 

         

                                                                          

                                                            

                                                                               

                                                                           

                                                                 

                                                                               

                                           

                                                                           

                                                                               

                                                                                

                                                      

         

                                                                                

                                                                               

                                                                                

                                                                           

                                                                                

                                                                               



                      

        assert weight_mat.ndim > 1



        for _ in range(n_power_iterations):

                                                                            

                                                            

                                                                          

            self._u = F.normalize(

                torch.mv(weight_mat, self._v),                          

                dim=0,

                eps=self.eps,

                out=self._u,                          

            )

            self._v = F.normalize(

                torch.mv(weight_mat.H, self._u),                          

                dim=0,

                eps=self.eps,

                out=self._v,                          

            )



    def forward(self, weight: torch.Tensor) -> torch.Tensor:

        if weight.ndim == 1:

                                                                         

            return F.normalize(weight, dim=0, eps=self.eps)

        else:

            weight_mat = self._reshape_weight_to_matrix(weight)

            if self.training:

                self._power_method(weight_mat, self.n_power_iterations)

                                               

            u = self._u.clone(memory_format=torch.contiguous_format)

            v = self._v.clone(memory_format=torch.contiguous_format)

                                                                                

                                                      

                                                             

            sigma = torch.vdot(u, torch.mv(weight_mat, v))

            return weight / sigma



    def right_inverse(self, value: torch.Tensor) -> torch.Tensor:

                                                                  

                               

        return value





def spectral_norm(

    module: Module,

    name: str = "weight",

    n_power_iterations: int = 1,

    eps: float = 1e-12,

    dim: Optional[int] = None,

) -> Module:

    

    weight = getattr(module, name, None)

    if not isinstance(weight, Tensor):

        raise ValueError(

            f"Module '{module}' has no parameter or buffer with name '{name}'"

        )



    if dim is None:

        if isinstance(

            module,

            (

                torch.nn.ConvTranspose1d,

                torch.nn.ConvTranspose2d,

                torch.nn.ConvTranspose3d,

            ),

        ):

            dim = 1

        else:

            dim = 0

    parametrize.register_parametrization(

        module, name, _SpectralNorm(weight, n_power_iterations, dim, eps)

    )

    return module

