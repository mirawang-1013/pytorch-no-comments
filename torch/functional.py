                          

import itertools

import operator

from collections.abc import Sequence

from typing import Any, Optional, TYPE_CHECKING, Union



import torch

import torch.nn.functional as F

from torch import _VF, Tensor

from torch._C import _add_docstr

from torch._jit_internal import _overload as overload, boolean_dispatch

from torch._lowrank import pca_lowrank, svd_lowrank

from torch.overrides import (

    handle_torch_function,

    has_torch_function,

    has_torch_function_unary,

    has_torch_function_variadic,

)





__all__ = [

    "atleast_1d",

    "atleast_2d",

    "atleast_3d",

    "align_tensors",

    "broadcast_shapes",

    "broadcast_tensors",

    "cartesian_prod",

    "block_diag",

    "cdist",

    "chain_matmul",

    "einsum",

    "istft",

    "lu",

    "norm",

    "meshgrid",

    "pca_lowrank",

    "split",

    "stft",

    "svd_lowrank",

    "tensordot",

    "unique",

    "unique_consecutive",

    "unravel_index",

]





def broadcast_tensors(*tensors):

    

                                                   

    if has_torch_function(tensors):

        return handle_torch_function(broadcast_tensors, tensors, *tensors)

    return _VF.broadcast_tensors(tensors)                              





def broadcast_shapes(*shapes):

    

                                                   

                                                                           

    if not torch.jit.is_tracing():

        result = torch._refs._broadcast_shapes(*shapes)

        if result is None:

            return torch.Size([])

        return torch.Size(result)

    else:

                                                                                                            

        with torch.no_grad():

            scalar = torch.zeros((), device="cpu")

            tensors = [scalar.expand(shape) for shape in shapes]

            tensors = broadcast_tensors(*tensors)

            return tensors[0].shape





def split(

    tensor: Tensor,

    split_size_or_sections: Union[int, list[int]],

    dim: int = 0,

) -> tuple[Tensor, ...]:

    

    if has_torch_function_unary(tensor):

        return handle_torch_function(

            split, (tensor,), tensor, split_size_or_sections, dim=dim

        )

                         

                                                                    

                                                                           

                

    return tensor.split(split_size_or_sections, dim)





def einsum(*args: Any) -> Tensor:

    

    import torch.backends.opt_einsum as opt_einsum



                                                   

    if len(args) < 2:

        raise ValueError(

            "einsum(): must specify the equation string and at least one operand, "

            "or at least one operand and its subscripts list"

        )



    equation = None

    operands = None



    if isinstance(args[0], torch.Tensor):

                                                                                                  

                                                                                                              

                                                                                                                 

                                                          

        def parse_subscript(n: int) -> str:

            if n == Ellipsis:

                return "..."

            if n >= 0 and n < 26:

                return chr(ord("A") + n)

            if n >= 26 and n < 52:

                return chr(ord("a") + n - 26)

            raise ValueError(

                "einsum(): subscript in subscript list is not within the valid range [0, 52)"

            )



                                             

        equation = ",".join("".join(parse_subscript(s) for s in l) for l in args[1::2])



                                                                                         

        if len(args) % 2 == 1:

            equation += "->" + "".join(parse_subscript(s) for s in args[-1])

            operands = args[:-1:2]

        else:

            operands = args[::2]

    else:

        equation = args[0]

        operands = args[1:]



    if has_torch_function(operands):

        return handle_torch_function(einsum, operands, equation, *operands)



    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):

                                                                        

        _operands = operands[0]

                                                                         

                                                             

        return einsum(equation, *_operands)



    if len(operands) <= 2 or not opt_einsum.enabled:

                                                                      

                                                   

        return _VF.einsum(equation, operands)                              



    path = None

    if opt_einsum.is_available():

        _opt_einsum = opt_einsum.get_opt_einsum()

        tupled_path = _opt_einsum.contract_path(

            equation, *operands, optimize=opt_einsum.strategy

        )[0]

                                             

        path = [*itertools.chain.from_iterable(tupled_path)]

    return _VF.einsum(equation, operands, path=path)                              





                                               

if TYPE_CHECKING:

                                                                            

    def meshgrid(

        *tensors: Union[Tensor, list[Tensor]], indexing: Optional[str] = None

    ) -> tuple[Tensor, ...]:

        return _meshgrid(*tensors, indexing=indexing)



else:



    def meshgrid(*tensors, indexing: Optional[str] = None) -> tuple[Tensor, ...]:

        

        return _meshgrid(*tensors, indexing=indexing)





def _meshgrid(*tensors, indexing: Optional[str]):

    if has_torch_function(tensors):

        return handle_torch_function(meshgrid, tensors, *tensors, indexing=indexing)

    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):

                                                                        

        tensors = tensors[0]                            



                                                                 

                                              

     

                                          

    kwargs = {} if indexing is None else {"indexing": indexing}

    return _VF.meshgrid(tensors, **kwargs)                              





def stft(

    input: Tensor,

    n_fft: int,

    hop_length: Optional[int] = None,

    win_length: Optional[int] = None,

    window: Optional[Tensor] = None,

    center: bool = True,

    pad_mode: str = "reflect",

    normalized: bool = False,

    onesided: Optional[bool] = None,

    return_complex: Optional[bool] = None,

    align_to_window: Optional[bool] = None,

) -> Tensor:

    

    if has_torch_function_unary(input):

        return handle_torch_function(

            stft,

            (input,),

            input,

            n_fft,

            hop_length=hop_length,

            win_length=win_length,

            window=window,

            center=center,

            pad_mode=pad_mode,

            normalized=normalized,

            onesided=onesided,

            return_complex=return_complex,

            align_to_window=align_to_window,

        )

    if center and align_to_window is not None:

        raise RuntimeError(

            "stft align_to_window should only be set when center = false"

        )

                                                                                 

                                        

    if center:

        signal_dim = input.dim()

        extended_shape = [1] * (3 - signal_dim) + list(input.size())

        pad = int(n_fft // 2)

        input = F.pad(input.view(extended_shape), [pad, pad], pad_mode)

        input = input.view(input.shape[-signal_dim:])

    return _VF.stft(                              

        input,

        n_fft,

        hop_length,

        win_length,

        window,

        normalized,

        onesided,

        return_complex,

        align_to_window,

    )





istft = _add_docstr(

    torch.istft,

    "istft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, "

    "normalized=False, onesided=None, length=None, return_complex=False) -> Tensor:\n"

    r"""
Inverse short time Fourier Transform. This is expected to be the inverse of :func:`~torch.stft`.

.. warning::
    From version 2.1, a warning will be provided if a :attr:`window` is
    not specified. In a future release, this attribute will be required.
    Please provide the same window used in the stft call.

It has the same parameters (+ additional optional parameter of :attr:`length`) and it should return the
least squares estimation of the original signal. The algorithm will check using the NOLA condition (
nonzero overlap).

Important consideration in the parameters :attr:`window` and :attr:`center` so that the envelope
created by the summation of all the windows is never zero at certain point in time. Specifically,
:math:`\sum_{t=-\infty}^{\infty} |w|^2[n-t\times hop\_length] \cancel{=} 0`.

Since :func:`~torch.stft` discards elements at the end of the signal if they do not fit in a frame,
``istft`` may return a shorter signal than the original signal (can occur if :attr:`center` is False
since the signal isn't padded). If `length` is given in the arguments and is longer than expected,
``istft`` will pad zeros to the end of the returned signal.

If :attr:`center` is ``True``, then there will be padding e.g. ``'constant'``, ``'reflect'``, etc.
Left padding can be trimmed off exactly because they can be calculated but right padding cannot be
calculated without additional information.

Example: Suppose the last window is:
``[17, 18, 0, 0, 0]`` vs ``[18, 0, 0, 0, 0]``

The :attr:`n_fft`, :attr:`hop_length`, :attr:`win_length` are all the same which prevents the calculation
of right padding. These additional values could be zeros or a reflection of the signal so providing
:attr:`length` could be useful. If :attr:`length` is ``None`` then padding will be aggressively removed
(some loss of signal).

[1] D. W. Griffin and J. S. Lim, "Signal estimation from modified short-time Fourier transform,"
IEEE Trans. ASSP, vol.32, no.2, pp.236-243, Apr. 1984.

Args:
    input (Tensor): The input tensor. Expected to be in the format of :func:`~torch.stft`,
        output. That is a complex tensor of shape `(B?, N, T)` where

        - `B?` is an optional batch dimension
        - `N` is the number of frequency samples, `(n_fft // 2) + 1`
          for onesided input, or otherwise `n_fft`.
        - `T` is the number of frames, `1 + length // hop_length` for centered stft,
          or `1 + (length - n_fft) // hop_length` otherwise.

        .. versionchanged:: 2.0
            Real datatype inputs are no longer supported. Input must now have a
            complex datatype, as returned by ``stft(..., return_complex=True)``.
    n_fft (int): Size of Fourier transform
    hop_length (Optional[int]): The distance between neighboring sliding window frames.
        (Default: ``n_fft // 4``)
    win_length (Optional[int]): The size of window frame and STFT filter. (Default: ``n_fft``)
    window (Optional[torch.Tensor]): The optional window function.
        Shape must be 1d and `<= n_fft`
        (Default: ``torch.ones(win_length)``)
    center (bool): Whether :attr:`input` was padded on both sides so that the :math:`t`-th frame is
        centered at time :math:`t \times \text{hop\_length}`.
        (Default: ``True``)
    normalized (bool): Whether the STFT was normalized. (Default: ``False``)
    onesided (Optional[bool]): Whether the STFT was onesided.
        (Default: ``True`` if `n_fft != fft_size` in the input size)
    length (Optional[int]): The amount to trim the signal by (i.e. the
        original signal length). Defaults to `(T - 1) * hop_length` for
        centered stft, or `n_fft + (T - 1) * hop_length` otherwise, where `T`
        is the number of input frames.
    return_complex (Optional[bool]):
        Whether the output should be complex, or if the input should be
        assumed to derive from a real signal and window.
        Note that this is incompatible with ``onesided=True``.
        (Default: ``False``)

Returns:
    Tensor: Least squares estimation of the original signal of shape `(B?, length)` where
        `B?` is an optional batch dimension from the input tensor.
""",

)





if TYPE_CHECKING:

                                                                              

                                                                           

                                              

    _unique_impl_out = Any

else:

    _unique_impl_out = tuple[Tensor, Tensor, Tensor]





def _unique_impl(

    input: Tensor,

    sorted: bool = True,

    return_inverse: bool = False,

    return_counts: bool = False,

    dim: Optional[int] = None,

) -> _unique_impl_out:

    

    if has_torch_function_unary(input):

        return handle_torch_function(

            unique,

            (input,),

            input,

            sorted=sorted,

            return_inverse=return_inverse,

            return_counts=return_counts,

            dim=dim,

        )



    if dim is not None:

        output, inverse_indices, counts = _VF.unique_dim(

            input,

            dim,

            sorted=sorted,

            return_inverse=return_inverse,

            return_counts=return_counts,

        )

    else:

        output, inverse_indices, counts = torch._unique2(

            input,

            sorted=sorted,

            return_inverse=return_inverse,

            return_counts=return_counts,

        )

    return output, inverse_indices, counts





def _unique_consecutive_impl(

    input: Tensor,

    return_inverse: bool = False,

    return_counts: bool = False,

    dim: Optional[int] = None,

) -> _unique_impl_out:

    

    if has_torch_function_unary(input):

        return handle_torch_function(

            unique_consecutive,

            (input,),

            input,

            return_inverse=return_inverse,

            return_counts=return_counts,

            dim=dim,

        )

    output, inverse_indices, counts = _VF.unique_consecutive(                              

        input, return_inverse=return_inverse, return_counts=return_counts, dim=dim

    )

    return output, inverse_indices, counts





def _return_counts(

    input,

    sorted=True,

    return_inverse=False,

    return_counts=False,

    dim=None,

):

                                                                              



    if has_torch_function_unary(input):

        return _unique_impl(input, sorted, return_inverse, return_counts, dim)



    output, _, counts = _unique_impl(input, sorted, return_inverse, return_counts, dim)

    return output, counts





def _return_output(

    input,

    sorted=True,

    return_inverse=False,

    return_counts=False,

    dim=None,

):

                                                               



    if has_torch_function_unary(input):

        return _unique_impl(input, sorted, return_inverse, return_counts, dim)



    output, _, _ = _unique_impl(input, sorted, return_inverse, return_counts, dim)

    return output





def _return_inverse(

    input,

    sorted=True,

    return_inverse=False,

    return_counts=False,

    dim=None,

):

                                                                              



    if has_torch_function_unary(input):

        return _unique_impl(input, sorted, return_inverse, return_counts, dim)



    output, inverse_indices, _ = _unique_impl(

        input, sorted, return_inverse, return_counts, dim

    )

    return output, inverse_indices





_return_inverse_false = boolean_dispatch(

    arg_name="return_counts",

    arg_index=3,

    default=False,

    if_true=_return_counts,

    if_false=_return_output,

    module_name=__name__,

    func_name="unique",

)



_return_inverse_true = boolean_dispatch(

    arg_name="return_counts",

    arg_index=3,

    default=False,

    if_true=_unique_impl,

    if_false=_return_inverse,

    module_name=__name__,

    func_name="unique",

)



                                                                                           

                                                                                                



unique = boolean_dispatch(

    arg_name="return_inverse",

    arg_index=2,

    default=False,

    if_true=_return_inverse_true,

    if_false=_return_inverse_false,

    module_name=__name__,

    func_name="unique",

)

unique.__doc__ = _unique_impl.__doc__





def _consecutive_return_counts(

    input,

    return_inverse=False,

    return_counts=False,

    dim=None,

):

                                                                        



    if has_torch_function_unary(input):

        return _unique_consecutive_impl(input, return_inverse, return_counts, dim)



    output, _, counts = _unique_consecutive_impl(

        input, return_inverse, return_counts, dim

    )

    return output, counts





def _consecutive_return_output(

    input,

    return_inverse=False,

    return_counts=False,

    dim=None,

):

                                                         



    if has_torch_function_unary(input):

        return _unique_consecutive_impl(input, return_inverse, return_counts, dim)



    output, _, _ = _unique_consecutive_impl(input, return_inverse, return_counts, dim)

    return output





def _consecutive_return_inverse(

    input,

    return_inverse=False,

    return_counts=False,

    dim=None,

):

                                                                        



    if has_torch_function_unary(input):

        return _unique_consecutive_impl(input, return_inverse, return_counts, dim)



    output, inverse_indices, _ = _unique_consecutive_impl(

        input, return_inverse, return_counts, dim

    )

    return output, inverse_indices





_consecutive_return_inverse_false = boolean_dispatch(

    arg_name="return_counts",

    arg_index=1,

    default=False,

    if_true=_consecutive_return_counts,

    if_false=_consecutive_return_output,

    module_name=__name__,

    func_name="unique_consecutive",

)



_consecutive_return_inverse_true = boolean_dispatch(

    arg_name="return_counts",

    arg_index=1,

    default=False,

    if_true=_unique_consecutive_impl,

    if_false=_consecutive_return_inverse,

    module_name=__name__,

    func_name="unique_consecutive",

)



                                                                                           

                                                                                                



unique_consecutive = boolean_dispatch(

    arg_name="return_inverse",

    arg_index=2,

    default=False,

    if_true=_consecutive_return_inverse_true,

    if_false=_consecutive_return_inverse_false,

    module_name=__name__,

    func_name="unique_consecutive",

)

unique_consecutive.__doc__ = _unique_consecutive_impl.__doc__



if TYPE_CHECKING:

    pass

                                                                          

                                                   

else:



    @overload

    def tensordot(

        a,

        b,

        dims: int = 2,

        out: Optional[torch.Tensor] = None,

    ):

        pass



    @overload

    def tensordot(              

        a,

        b,

        dims: tuple[list[int], list[int]],

        out: Optional[torch.Tensor] = None,

    ):

        pass



    @overload

    def tensordot(              

        a,

        b,

        dims: list[list[int]],

        out: Optional[torch.Tensor] = None,

    ):

        pass



    @overload

    def tensordot(              

        a,

        b,

        dims: torch.Tensor,

        out: Optional[torch.Tensor] = None,

    ):

        pass





def tensordot(              

    a,

    b,

    dims=2,

    out: Optional[torch.Tensor] = None,

):

    

    if has_torch_function_variadic(a, b):

        return handle_torch_function(tensordot, (a, b), a, b, dims=dims, out=out)



    if not isinstance(dims, (tuple, list, torch.Tensor, int, torch.SymInt)):

        raise RuntimeError(

            "tensordot expects dims to be int or "

            + "tuple[list[int], list[int]] or "

            + "list[list[int]] containing two lists, but got "

            + f"dims={dims}"

        )



    dims_a: list[int] = []

    dims_b: list[int] = []



    if isinstance(dims, (tuple, list)):

        dims_a, dims_b = dims



    if isinstance(dims, torch.Tensor):

        num_elements = dims.numel()

        if num_elements > 1:

            assert dims.size()[0] == 2

            dims_a = torch.jit.annotate(list[int], dims[0].tolist())

            dims_b = torch.jit.annotate(list[int], dims[1].tolist())

        else:

            dims_val = int(dims.item())

            if dims_val < 0:

                raise RuntimeError(f"tensordot expects dims >= 0, but got dims={dims}")

            dims_a = list(range(-dims_val, 0))

            dims_b = list(range(dims_val))



    if isinstance(dims, (int, torch.SymInt)):

        if dims < 0:

            raise RuntimeError(f"tensordot expects dims >= 0, but got dims={dims}")

        if dims > min(a.dim(), b.dim()):

            raise RuntimeError(

                f"tensordot expects dims < ndim_a or ndim_b, but got dims={dims}"

            )

        dims_a = list(range(-dims, 0))

        dims_b = list(range(dims))



    if out is None:

        return _VF.tensordot(a, b, dims_a, dims_b)                              

    else:

        return _VF.tensordot(a, b, dims_a, dims_b, out=out)                              





def cartesian_prod(*tensors: Tensor) -> Tensor:

    

                                                   

    if has_torch_function(tensors):

        return handle_torch_function(cartesian_prod, tensors, *tensors)

    return _VF.cartesian_prod(tensors)                              





def block_diag(*tensors):

    

                                                   

    if has_torch_function(tensors):

        return handle_torch_function(block_diag, tensors, *tensors)

    return torch._C._VariableFunctions.block_diag(tensors)                              





def cdist(x1, x2, p=2.0, compute_mode="use_mm_for_euclid_dist_if_necessary"):

                                                    

    

    if has_torch_function_variadic(x1, x2):

        return handle_torch_function(

            cdist, (x1, x2), x1, x2, p=p, compute_mode=compute_mode

        )

    if compute_mode == "use_mm_for_euclid_dist_if_necessary":

        return _VF.cdist(x1, x2, p, None)                              

    elif compute_mode == "use_mm_for_euclid_dist":

        return _VF.cdist(x1, x2, p, 1)                              

    elif compute_mode == "donot_use_mm_for_euclid_dist":

        return _VF.cdist(x1, x2, p, 2)                              

    else:

        raise ValueError(f"{compute_mode} is not a valid value for compute_mode")





def atleast_1d(*tensors):

    

                                                   

    if has_torch_function(tensors):

        return handle_torch_function(atleast_1d, tensors, *tensors)

    if len(tensors) == 1:

        tensors = tensors[0]

    return _VF.atleast_1d(tensors)                              





def atleast_2d(*tensors):

    

                                                   

    if has_torch_function(tensors):

        return handle_torch_function(atleast_2d, tensors, *tensors)

    if len(tensors) == 1:

        tensors = tensors[0]

    return _VF.atleast_2d(tensors)                              





def atleast_3d(*tensors):

    

                                                   

    if has_torch_function(tensors):

        return handle_torch_function(atleast_3d, tensors, *tensors)

    if len(tensors) == 1:

        tensors = tensors[0]

    return _VF.atleast_3d(tensors)                              





if TYPE_CHECKING:

    pass

                                                                              

                                                                              

                       

                                

                                                          

                                                              

                                        

                                               

                                                  

                                                                  

else:

                                             

                                                              

    @overload

    def norm(

        input,

        p="fro",

        dim=None,

        keepdim=False,

        out=None,

        dtype=None,

    ):

                                                                                                   

        pass



    @overload

    def norm(              

        input,

        p="fro",

        dim=None,

        keepdim=False,

        out=None,

        dtype=None,

    ):

                                                                                                                

        pass



    @overload

    def norm(              

        input,

        p="fro",

        dim=None,

        keepdim=False,

        out=None,

        dtype=None,

    ):

                                                                                                          

        pass



    @overload

    def norm(              

        input,

        p="fro",

        dim=None,

        keepdim=False,

        out=None,

        dtype=None,

    ):

                                                                                             

        pass





def norm(              

    input,

    p: Optional[Union[float, str]] = "fro",

    dim=None,

    keepdim=False,

    out=None,

    dtype=None,

):

    



    if has_torch_function_unary(input):

        return handle_torch_function(

            norm, (input,), input, p=p, dim=dim, keepdim=keepdim, out=out, dtype=dtype

        )



                                                                          

                                                                                            



                                                

    if input.layout == torch.strided and input.device.type in (

        "cpu",

        "cuda",

        "xpu",

        "meta",

        torch.utils.backend_registration._privateuse1_backend_name,

    ):

        if dim is not None:

            if isinstance(dim, (int, torch.SymInt)):

                _dim = [dim]

            else:

                _dim = dim

        else:

            _dim = None                            



        if isinstance(p, str):

            if p == "fro" and (

                dim is None or isinstance(dim, (int, torch.SymInt)) or len(dim) <= 2

            ):

                if out is None:

                    return torch.linalg.vector_norm(

                        input, 2, _dim, keepdim, dtype=dtype

                    )

                else:

                    return torch.linalg.vector_norm(

                        input, 2, _dim, keepdim, dtype=dtype, out=out

                    )



                                                                                              

                                      

            if _dim is None:

                _dim = list(range(input.ndim))

            if out is None:

                return torch.linalg.matrix_norm(input, p, _dim, keepdim, dtype=dtype)

            else:

                return torch.linalg.matrix_norm(

                    input, p, _dim, keepdim, dtype=dtype, out=out

                )

        else:

                                                               

            _p = 2.0 if p is None else p

            if out is None:

                return torch.linalg.vector_norm(input, _p, _dim, keepdim, dtype=dtype)

            else:

                return torch.linalg.vector_norm(

                    input, _p, _dim, keepdim, dtype=dtype, out=out

                )



    ndim = input.dim()



                        

    if dim is None and out is None and dtype is None and p is not None:

        if isinstance(p, str):

            if p == "fro":

                return _VF.frobenius_norm(input, dim=(), keepdim=keepdim)

        if not isinstance(p, str):

            _dim = list(range(ndim))

            return _VF.norm(input, p, dim=_dim, keepdim=keepdim)                              



                                                                         

                                                                                 

                                                       

    if dim is not None:

        if isinstance(dim, (int, torch.SymInt)):

            _dim = [dim]

        else:

            _dim = dim

    else:

        _dim = None                            



    if isinstance(p, str):

        if p == "fro":

            if dtype is not None:

                raise ValueError("dtype argument is not supported in frobenius norm")



            if _dim is None:

                _dim = list(range(ndim))

            if out is None:

                return _VF.frobenius_norm(input, _dim, keepdim=keepdim)                          

            else:

                return _VF.frobenius_norm(input, _dim, keepdim=keepdim, out=out)                          

        elif p == "nuc":

            if dtype is not None:

                raise ValueError("dtype argument is not supported in nuclear norm")

            if _dim is None:

                if out is None:

                    return _VF.nuclear_norm(input, keepdim=keepdim)                          

                else:

                    return _VF.nuclear_norm(input, keepdim=keepdim, out=out)                          

            else:

                if out is None:

                    return _VF.nuclear_norm(input, _dim, keepdim=keepdim)                          

                else:

                    return _VF.nuclear_norm(input, _dim, keepdim=keepdim, out=out)                          

        raise RuntimeError(f"only valid string values are 'fro' and 'nuc', found {p}")

    else:

        if _dim is None:

            _dim = list(range(ndim))



        if out is None:

            if dtype is None:

                return _VF.norm(input, p, _dim, keepdim=keepdim)                              

            else:

                return _VF.norm(input, p, _dim, keepdim=keepdim, dtype=dtype)                              

        else:

            if dtype is None:

                return _VF.norm(input, p, _dim, keepdim=keepdim, out=out)                              

            else:

                return _VF.norm(input, p, _dim, keepdim=keepdim, dtype=dtype, out=out)                              





def unravel_index(

    indices: Tensor,

    shape: Union[int, Sequence[int], torch.Size],

) -> tuple[Tensor, ...]:

    

    if has_torch_function_unary(indices):

        return handle_torch_function(unravel_index, (indices,), indices, shape=shape)

    res_tensor = _unravel_index(indices, shape)

    return res_tensor.unbind(-1)





def _unravel_index(indices: Tensor, shape: Union[int, Sequence[int]]) -> Tensor:

    torch._check_type(

        not indices.is_complex()

        and not indices.is_floating_point()

        and not indices.dtype == torch.bool,

        lambda: f"expected 'indices' to be integer dtype, but got {indices.dtype}",

    )



    torch._check_type(

        isinstance(shape, (int, torch.SymInt, Sequence)),

        lambda: f"expected 'shape' to be int or sequence of ints, but got {type(shape)}",

    )



    if isinstance(shape, (int, torch.SymInt)):

        shape = torch.Size([shape])

    else:

        for dim in shape:

            torch._check_type(

                isinstance(dim, (int, torch.SymInt)),

                lambda: f"expected 'shape' sequence to only contain ints, but got {type(dim)}",

            )

        shape = torch.Size(shape)



    torch._check_value(

        all(dim >= 0 for dim in shape),

        lambda: f"'shape' cannot have negative values, but got {tuple(shape)}",

    )



    coefs = list(

        reversed(

            list(

                itertools.accumulate(

                    reversed(shape[1:] + torch.Size([1])), func=operator.mul

                )

            )

        )

    )

    return indices.unsqueeze(-1).floor_divide(

        torch.tensor(coefs, device=indices.device, dtype=torch.int64)

    ) % torch.tensor(shape, device=indices.device, dtype=torch.int64)





def chain_matmul(*matrices, out=None):

    

                                                   

    if has_torch_function(matrices):

        return handle_torch_function(chain_matmul, matrices, *matrices)



    if out is None:

        return _VF.chain_matmul(matrices)                              

    else:

        return _VF.chain_matmul(matrices, out=out)                              





def _lu_impl(A, pivot=True, get_infos=False, out=None):

                                                                      

    

                                                                                 

    return torch._lu_with_info(A, pivot=pivot, check_errors=(not get_infos))





if TYPE_CHECKING:

    _ListOrSeq = Sequence[Tensor]

else:

    _ListOrSeq = list[Tensor]





def _check_list_size(out_len: int, get_infos: bool, out: _ListOrSeq) -> None:

    get_infos_int = 1 if get_infos else 0

    if out_len - get_infos_int != 2:

        raise TypeError(

            f"expected tuple of {2 + int(get_infos)} elements but got {out_len}"

        )

    if not isinstance(out, (tuple, list)):

        raise TypeError(

            f"argument 'out' must be tuple of Tensors, not {type(out).__name__}"

        )





def _lu_with_infos(A, pivot=True, get_infos=False, out=None):

                                                                                                          

    if has_torch_function_unary(A):

        return handle_torch_function(

            lu, (A,), A, pivot=pivot, get_infos=get_infos, out=out

        )

    result = _lu_impl(A, pivot, get_infos, out)

    if out is not None:

        _check_list_size(len(out), get_infos, out)

        for i in range(len(out)):

            out[i].resize_as_(result[i]).copy_(result[i])

        return out

    else:

        return result                       





def _lu_no_infos(A, pivot=True, get_infos=False, out=None):

                                                                                          

                                                              

    if has_torch_function_unary(A):

        return handle_torch_function(

            lu, (A,), A, pivot=pivot, get_infos=get_infos, out=out

        )

    result = _lu_impl(A, pivot, get_infos, out)

    if out is not None:

        _check_list_size(len(out), get_infos, out)

        for i in range(len(out)):

            out[i].resize_as_(result[i]).copy_(result[i])

        return out

    else:

        return result[0], result[1]                





                                                                                      

                                                                          

lu = boolean_dispatch(

    arg_name="get_infos",

    arg_index=2,

    default=False,

    if_true=_lu_with_infos,

    if_false=_lu_no_infos,

    module_name=__name__,

    func_name="lu",

)

lu.__doc__ = _lu_impl.__doc__





def align_tensors(*tensors):

    raise RuntimeError("`align_tensors` not yet implemented.")

