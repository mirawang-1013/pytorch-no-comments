



__all__ = ["svd_lowrank", "pca_lowrank"]



from typing import Optional



import torch

from torch import _linalg_utils as _utils, Tensor

from torch.overrides import handle_torch_function, has_torch_function





def get_approximate_basis(

    A: Tensor,

    q: int,

    niter: Optional[int] = 2,

    M: Optional[Tensor] = None,

) -> Tensor:

    



    niter = 2 if niter is None else niter

    dtype = _utils.get_floating_dtype(A) if not A.is_complex() else A.dtype

    matmul = _utils.matmul



    R = torch.randn(A.shape[-1], q, dtype=dtype, device=A.device)



                                                                             

                                     



    X = matmul(A, R)

    if M is not None:

        X = X - matmul(M, R)

    Q = torch.linalg.qr(X).Q

    for _ in range(niter):

        X = matmul(A.mH, Q)

        if M is not None:

            X = X - matmul(M.mH, Q)

        Q = torch.linalg.qr(X).Q

        X = matmul(A, Q)

        if M is not None:

            X = X - matmul(M, Q)

        Q = torch.linalg.qr(X).Q

    return Q





def svd_lowrank(

    A: Tensor,

    q: Optional[int] = 6,

    niter: Optional[int] = 2,

    M: Optional[Tensor] = None,

) -> tuple[Tensor, Tensor, Tensor]:

    

    if not torch.jit.is_scripting():

        tensor_ops = (A, M)

        if not set(map(type, tensor_ops)).issubset(

            (torch.Tensor, type(None))

        ) and has_torch_function(tensor_ops):

            return handle_torch_function(

                svd_lowrank, tensor_ops, A, q=q, niter=niter, M=M

            )

    return _svd_lowrank(A, q=q, niter=niter, M=M)





def _svd_lowrank(

    A: Tensor,

    q: Optional[int] = 6,

    niter: Optional[int] = 2,

    M: Optional[Tensor] = None,

) -> tuple[Tensor, Tensor, Tensor]:

                                         



    q = 6 if q is None else q

    m, n = A.shape[-2:]

    matmul = _utils.matmul

    if M is not None:

        M = M.broadcast_to(A.size())



                           

    if m < n:

        A = A.mH

        if M is not None:

            M = M.mH



    Q = get_approximate_basis(A, q, niter=niter, M=M)

    B = matmul(Q.mH, A)

    if M is not None:

        B = B - matmul(Q.mH, M)

    U, S, Vh = torch.linalg.svd(B, full_matrices=False)

    V = Vh.mH

    U = Q.matmul(U)



    if m < n:

        U, V = V, U



    return U, S, V





def pca_lowrank(

    A: Tensor,

    q: Optional[int] = None,

    center: bool = True,

    niter: int = 2,

) -> tuple[Tensor, Tensor, Tensor]:

    



    if not torch.jit.is_scripting():

        if type(A) is not torch.Tensor and has_torch_function((A,)):

            return handle_torch_function(

                pca_lowrank, (A,), A, q=q, center=center, niter=niter

            )



    (m, n) = A.shape[-2:]



    if q is None:

        q = min(6, m, n)

    elif not (q >= 0 and q <= min(m, n)):

        raise ValueError(

            f"q(={q}) must be non-negative integer and not greater than min(m, n)={min(m, n)}"

        )

    if not (niter >= 0):

        raise ValueError(f"niter(={niter}) must be non-negative integer")



    dtype = _utils.get_floating_dtype(A)



    if not center:

        return _svd_lowrank(A, q, niter=niter, M=None)



    if _utils.is_sparse(A):

        if len(A.shape) != 2:

            raise ValueError("pca_lowrank input is expected to be 2-dimensional tensor")

        c = torch.sparse.sum(A, dim=(-2,)) / m

                   

        column_indices = c.indices()[0]

        indices = torch.zeros(

            2,

            len(column_indices),

            dtype=column_indices.dtype,

            device=column_indices.device,

        )

        indices[0] = column_indices

        C_t = torch.sparse_coo_tensor(

            indices, c.values(), (n, 1), dtype=dtype, device=A.device

        )



        ones_m1_t = torch.ones(A.shape[:-2] + (1, m), dtype=dtype, device=A.device)

        M = torch.sparse.mm(C_t, ones_m1_t).mT

        return _svd_lowrank(A, q, niter=niter, M=M)

    else:

        C = A.mean(dim=(-2,), keepdim=True)

        return _svd_lowrank(A - C, q, niter=niter, M=None)

