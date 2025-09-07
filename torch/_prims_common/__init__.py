                          

from __future__ import annotations



import operator

import typing

import warnings

from collections.abc import Sequence

from contextlib import AbstractContextManager, nullcontext

from enum import Enum

from functools import reduce

from typing import (

    Any,

    Callable,

    cast,

    NamedTuple,

    Optional,

    overload,

    TYPE_CHECKING,

    TypeVar,

    Union,

)

from typing_extensions import deprecated, TypeAlias



import torch

from torch import sym_float, sym_int, sym_max





if TYPE_CHECKING:

                                                                                             

                                                                                               

                            



    import sympy



    class _WorksWithInt(typing.Protocol):

        def __add__(self, other: Any) -> typing.Self: ...



        def __radd__(self, other: Any) -> typing.Self: ...



        def __mul__(self, other: Any) -> typing.Self: ...



        def __rmul__(self, other: Any) -> typing.Self: ...



    _IntLikeT = TypeVar("_IntLikeT", bound=_WorksWithInt)





ShapeType: TypeAlias = Union[torch.Size, list[int], tuple[int, ...]]

StrideType: TypeAlias = Union[list[int], tuple[int, ...]]

DimsType: TypeAlias = Union[int, list[int], tuple[int, ...]]

DimsSequenceType: TypeAlias = Union[list[int], tuple[int, ...]]

                                                

NumberTypeType: TypeAlias = Union[type[bool], type[int], type[float], type[complex]]

                                              

                                                                             

NumberType: TypeAlias = Union[bool, int, float, complex]

RealNumberType: TypeAlias = Union[bool, int, float]



Number = (bool, int, float, complex, torch.SymInt, torch.SymFloat, torch.SymBool)

                                                                              

          

Dim = int

IntLike = (int, torch.SymInt)

FloatLike = (float, torch.SymFloat)

BoolLike = (bool, torch.SymBool)

IntWithoutSymInt = int

FloatWithoutSymFloat = float

DeviceLikeType: TypeAlias = Union[str, torch.device, int]

Tensor = torch.Tensor





torch_function_passthrough = {

    torch.device,

    torch.sym_not,

    torch.sym_float,

    torch.sym_int,

    torch.sym_max,

    torch.sym_min,

    torch._sym_sqrt,                              

    torch.sym_ite,

    torch.Tensor.dim,

    torch.Tensor.ndim.__get__,                              

    torch.Tensor.numel,

    torch.Tensor.size,

    torch.Tensor.storage_offset,

    torch.Tensor.stride,

    torch.Tensor.dtype.__get__,                              

    torch.Tensor.is_sparse.__get__,                              

    torch.Tensor.shape.__get__,                              

    torch.Tensor.device.__get__,                              

    torch.Tensor.requires_grad.__get__,                              

    torch.Tensor.layout.__get__,                              

    torch.Tensor.is_contiguous,

                            

    torch.Tensor.__format__,

    torch.Tensor.__repr__,

    torch.Tensor.requires_grad.__get__,                              

    torch.Tensor.__getitem__,

}





TensorLikeType = torch.Tensor

TensorLike = torch.Tensor

TensorSequenceType: TypeAlias = Union[list[TensorLikeType], tuple[TensorLikeType, ...]]

TensorOrNumberLikeType: TypeAlias = Union[TensorLikeType, NumberType]



CustomOutParamAnnotation = "__custom_out_param__"





def same_shape(a: ShapeType, b: ShapeType, *, allow_rhs_unbacked=False) -> bool:

    from torch.fx.experimental.symbolic_shapes import guard_size_oblivious



    if len(a) != len(b):

        return False



    for x, y in zip(a, b):

        if allow_rhs_unbacked:

                                                                   

                             

            if isinstance(y, torch.SymInt):

                continue

                                                                            

                                                                              

                                                                             

                                                                             

                                                            

                                                                  

        if guard_size_oblivious(x != y):

            return False



    return True





def _maybe_get_pytype(t):

    if t is torch.SymFloat:

        return float

    elif t is torch.SymInt:

        return int

    elif t is torch.SymBool:

        return bool

    else:

        return t





                                                                       

                            

def compare_tensor_meta(

    a: TensorLikeType,

    b: TensorLikeType,

    check_sizes=True,

    check_strides=False,

    *,

    allow_rhs_unbacked=False,

    check_conj=True,

):

    

    from torch._subclasses.fake_tensor import MetadataMismatchError



    assert isinstance(a, TensorLike)

    assert isinstance(b, TensorLike)



    if check_sizes and not same_shape(

        a.shape, b.shape, allow_rhs_unbacked=allow_rhs_unbacked

    ):

        msg = f"Shapes {a.shape} and {b.shape} are not equal!"

        raise MetadataMismatchError(msg)



    if a.dtype != b.dtype:

        msg = f"Dtypes {a.dtype} and {b.dtype} are not equal!"

        raise MetadataMismatchError(msg)



    if a.device != b.device:

                                             

                                                                         

        if (str(a.device) == "cuda:0" or str(a.device) == "cuda") and (

            str(b.device) == "cuda:0" or str(b.device) == "cuda"

        ):

            pass

        else:

            msg = f"Devices {a.device} and {b.device} are not equal!"

            raise MetadataMismatchError(msg)



                                                                                                

    if check_strides:

        same_strides, idx = check_significant_strides(

            a, b, allow_rhs_unbacked=allow_rhs_unbacked

        )

        if not same_strides:

            msg = f"Stride mismatch! Strides are {a.stride()} and {b.stride()} (mismatched at {idx})!"

            raise MetadataMismatchError(msg)



        if a.storage_offset() != b.storage_offset():

            msg = f"Storage offset mismatch! Storage offsets are {a.storage_offset()} and {b.storage_offset()}!"

            raise MetadataMismatchError(msg)



    if check_conj:

        if a.is_conj() != b.is_conj():

            raise MetadataMismatchError(

                f"Conj mismatch! is_conj is set to {a.is_conj()} and {b.is_conj()}"

            )



    if a.is_neg() != b.is_neg():

        raise MetadataMismatchError(

            f"Neg mismatch! is_neg is set to {a.is_neg()} and {b.is_neg()}"

        )





def _check_strides_helper(

    a: TensorLikeType,

    b: TensorLikeType,

    *,

    only_cuda=True,

    significant_only=True,

    allow_rhs_unbacked=False,

) -> tuple[bool, Optional[int]]:

                                                                                 

                                                         

                                                                                           

                                                

    if (

        not only_cuda or a.device.type == "cuda" or b.device.type == "cuda"

    ) and a.numel() > 0:

        for idx in range(a.ndim):

            check = not significant_only or a.shape[idx] > 1

                                                                    

            if isinstance(b.stride()[idx], torch.SymInt):

                continue

            if a.stride()[idx] != b.stride()[idx] and check:

                return False, idx



    return True, None





def check_significant_strides(

    a: TensorLikeType, b: TensorLikeType, *, only_cuda=True, allow_rhs_unbacked=False

) -> tuple[bool, Optional[int]]:

    return _check_strides_helper(

        a,

        b,

        only_cuda=only_cuda,

        significant_only=True,

        allow_rhs_unbacked=allow_rhs_unbacked,

    )





def check_all_strides(

    a: TensorLikeType, b: TensorLikeType, *, only_cuda=True

) -> tuple[bool, Optional[int]]:

    return _check_strides_helper(a, b, only_cuda=only_cuda, significant_only=False)





def check_contiguous_sizes_strides(sizes, strides, false_if_dde=False):

    



    from torch.fx.experimental.symbolic_shapes import (

        guard_or_false,

        guard_or_true,

        guard_size_oblivious,

        is_nested_int,

    )



    maybe_guard_or_false = guard_or_false if false_if_dde else guard_size_oblivious

    maybe_guard_or_true = guard_or_true if false_if_dde else guard_size_oblivious



    expected_stride = 1

    expected_stride_max = 1



    for x, y in reversed(tuple(zip(sizes, strides))):

                                                               

        if maybe_guard_or_false(x == 1):

            continue



        if maybe_guard_or_true(y != expected_stride) and maybe_guard_or_true(

            y != expected_stride_max

        ):

            return False



                                                                                     

                                                                                 

                                                                                 

                                                              

        expected_stride_max *= x if is_nested_int(x) else sym_max(x, 1)                           



        expected_stride *= x



    return True





                                                                         

def is_contiguous(a: TensorLikeType, false_if_dde=False) -> bool:

    

    from torch.fx.experimental.symbolic_shapes import (

        guard_or_false,

        guard_size_oblivious,

    )



    maybe_guard_or_false = guard_or_false if false_if_dde else guard_size_oblivious



    if maybe_guard_or_false(a.numel() < 2):

        return True



    return check_contiguous_sizes_strides(

        a.shape, a.stride(), false_if_dde=false_if_dde

    )





                                                                                        

def is_channels_last_contiguous_2d(a: Tensor, false_if_dde=False) -> bool:

                                             

    if a.ndim != 4:

        return False



    from torch.fx.experimental.symbolic_shapes import (

        guard_or_false,

        guard_or_true,

        guard_size_oblivious,

    )



    maybe_guard_or_false = guard_or_false if false_if_dde else guard_size_oblivious

    maybe_guard_or_true = guard_or_true if false_if_dde else guard_size_oblivious



    expected_stride = 1

    for idx in (1, 3, 2, 0):

        length = a.shape[idx]

        if maybe_guard_or_false(length == 1):

            continue



        stride = a.stride()[idx]

        if maybe_guard_or_true(stride != expected_stride):

            return False



        expected_stride *= length



    return True





def is_channels_last_contiguous_3d(a: Tensor, false_if_dde=False) -> bool:

                                              

    if a.ndim != 5:

        return False



    from torch.fx.experimental.symbolic_shapes import (

        guard_or_false,

        guard_or_true,

        guard_size_oblivious,

    )



    maybe_guard_or_false = guard_or_false if false_if_dde else guard_size_oblivious

    maybe_guard_or_true = guard_or_true if false_if_dde else guard_size_oblivious



    expected_stride = 1

    for idx in (1, 4, 3, 2, 0):

        length = a.shape[idx]

        if maybe_guard_or_false(length == 1):

            continue



        stride = a.stride()[idx]

        if maybe_guard_or_true(stride != expected_stride):

            return False



        expected_stride *= length



    return True





_memory_formats = {

    torch.contiguous_format,

    torch.preserve_format,

    torch.channels_last,

    torch.channels_last_3d,

}





def validate_memory_format(memory_format: torch.memory_format):

    torch._check(

        memory_format in _memory_formats,

        lambda: f"Received unknown memory format {memory_format}!",

    )





def is_contiguous_for_memory_format(                        

    a: Tensor, *, memory_format: torch.memory_format, false_if_dde=False

) -> bool:

    validate_memory_format(memory_format)



    if memory_format == torch.contiguous_format:

        return is_contiguous(a, false_if_dde)

    if memory_format == torch.channels_last:

        return is_channels_last_contiguous_2d(a, false_if_dde)

    if memory_format == torch.channels_last_3d:

        return is_channels_last_contiguous_3d(a, false_if_dde)



    torch._check(

        False,

        lambda: f"is_contiguous received unsupported memory format {memory_format}",

    )





def is_contiguous_or_false(a: TensorLikeType) -> bool:

    return is_contiguous(a, false_if_dde=True)





                                                                                

def is_channels_last_contiguous_or_false_2d(a: Tensor) -> bool:

    return is_channels_last_contiguous_2d(a, false_if_dde=True)





                                                                                

def is_channels_last_contiguous_or_false_3d(a: Tensor) -> bool:

    return is_channels_last_contiguous_3d(a, false_if_dde=True)





                                                                                 

def contiguous_for_memory_format_or_false(                        

    a: Tensor, *, memory_format: torch.memory_format

) -> bool:

    return is_contiguous_for_memory_format(

        a, memory_format=memory_format, false_if_dde=True

    )





                                                              

def is_channels_last_contiguous(a: Tensor) -> bool:

    

    return is_channels_last_contiguous_2d(a) or is_channels_last_contiguous_3d(a)





                                                                             

def is_channels_last_contiguous_or_false(a: Tensor) -> bool:

    return is_channels_last_contiguous_or_false_2d(

        a

    ) or is_channels_last_contiguous_or_false_3d(a)





def _is_non_overlapping_and_dense_or_false(sizes, strides) -> bool:

    

    from torch.fx.experimental.symbolic_shapes import guard_or_false, guard_or_true

    from torch.utils._sympy.functions import Max



                                            

    if guard_or_false(prod(sizes) < 2):                          

        return True



                                                       

                                                        

    if len(sizes) == 1:

        return guard_or_false(strides[0] == 1)



                                                                                               

                                            

     

                                                                       

                                                                    

                                               

    class K(NamedTuple):

        size: int

        stride: int



        def __lt__(self, other):

                                                                   

                                                                    

                                                                                  

                                                                                           

            return (

                guard_or_false(

                    self.stride < other.stride

                )                                      

                or (

                    (

                        guard_or_false(self.stride == 0)

                        or guard_or_false(other.stride % self.stride == 0)

                    )

                    and guard_or_true(self.stride != other.stride)

                )                                                    

            )



    lengths_and_strides = sorted(map(K, sizes, strides))



                                                               

    sizes = [x.size for x in lengths_and_strides][::-1]

    strides = [x.stride for x in lengths_and_strides][::-1]

    return check_contiguous_sizes_strides(sizes, strides, false_if_dde=True)





def is_non_overlapping_and_dense(a: Tensor) -> bool:

    

    from torch.fx.experimental.symbolic_shapes import guard_or_false



    if a.is_sparse:

        return False



    return _is_non_overlapping_and_dense_or_false(a.shape, a.stride())





                                                                        

                                                              

                                                          

                                                         

                                                   

                                    

                                                                   

                                                   

def compute_elementwise_output_logical_to_physical_perm(

    *tensors, _skip_checks=False

) -> list[int]:

    from torch.fx.experimental.symbolic_shapes import guard_size_oblivious



    if not _skip_checks and len(tensors) == 0:

        msg = "Can't compute elementwise output strides for zero tensors!"

        raise ValueError(msg)



    if not _skip_checks:

        check_same_shape(*tensors, allow_cpu_scalar_tensors=True)



                                           

    if not _skip_checks:

        tensors = tuple(

            a

            for a in tensors

            if isinstance(a, TensorLike) and not is_cpu_scalar_tensor(a)

        )



                                        

    if len(tensors) == 0:

        return []



                                                           

                                

    ndim = tensors[0].ndim

    if ndim == 0:

        return []

    if ndim == 1:

        return [0]



                                                                                  

                                                        

    is_contiguous = True

    is_channels_last = True

    for t in tensors:

        is_contiguous = is_contiguous and contiguous_for_memory_format_or_false(

            t, memory_format=torch.contiguous_format

        )

        is_channels_last = is_channels_last and contiguous_for_memory_format_or_false(

            t, memory_format=torch.channels_last

        )



    if is_contiguous and not is_channels_last:

        return list(range(ndim))



    if is_channels_last and not is_contiguous:

        return [0, *list(range(2, ndim)), 1]



    shape = tensors[0].shape



    def should_swap(idx_a, idx_b):

        for tensor in tensors:

            stride_a = tensor.stride()[idx_a]

            stride_b = tensor.stride()[idx_b]



            if guard_size_oblivious(stride_a == 0) or guard_size_oblivious(

                stride_b == 0

            ):

                continue



            if guard_size_oblivious(stride_a < stride_b):

                return -1



            if guard_size_oblivious(stride_a > stride_b):

                return 1



                                  

            if guard_size_oblivious(shape[idx_a] > shape[idx_b]):

                return 1



                                                         

                                                                          

        return 0



                                                                

                                                                  

                                                          

     

                                                                       

    perm = list(reversed(range(ndim)))



                                                           

    for i in range(1, ndim):

        dim1 = i

        for dim0 in reversed(range(i)):

            comparison = should_swap(perm[dim0], perm[dim1])

            if comparison > 0:

                perm[dim0], perm[dim1] = perm[dim1], perm[dim0]

                dim1 = dim0

            elif comparison < 0:

                break



    return list(reversed(perm))





def compute_elementwise_output_strides(*tensors) -> tuple[int, ...]:

    

    if len(tensors) == 0:

        msg = "Can't compute elementwise output strides for zero tensors!"

        raise ValueError(msg)



    check_same_shape(*tensors, allow_cpu_scalar_tensors=True)



                                           

    tensors = tuple(

        a for a in tensors if isinstance(a, TensorLike) and not is_cpu_scalar_tensor(a)

    )



                                        

    if len(tensors) == 0:

        return ()



    ndim = tensors[0].ndim

    shape = tensors[0].shape



    if ndim == 0:

        return ()

    if ndim == 1:

        return (1,)



    logical_to_physical_perm = compute_elementwise_output_logical_to_physical_perm(

        *tensors, _skip_checks=True

    )

    permuted_shape = apply_perm(shape, logical_to_physical_perm)               



    new_strides = make_contiguous_strides_for(permuted_shape)

    permuted_strides = apply_perm(

        new_strides, invert_perm(logical_to_physical_perm)

    )              



    return tuple(permuted_strides)





                                   

def apply_perm(inp, perm):

    ndim = len(inp)

    permuted_inp = [-1] * ndim

    for idx, x in enumerate(perm):

        permuted_inp[idx] = inp[x]

    return permuted_inp





def invert_perm(perm):

    ndim = len(perm)

    new_perm = [-1] * ndim

    for idx, x in enumerate(perm):

        new_perm[x] = idx

    return new_perm





 

                         

 





def validate_dim_length(length: int):

    



    if isinstance(length, (int, torch.SymInt)):

        torch._check_is_size(length)

    else:

                                                            

        assert length >= 0





def validate_shape(shape: ShapeType):

    



    assert isinstance(shape, Sequence), type(shape)

    for l in shape:

        validate_dim_length(l)





def validate_strides(strides: StrideType):

    



    assert isinstance(strides, Sequence)

    for stride in strides:

        assert stride >= 0





def validate_idx(rank: int, idx: int):

    



    assert isinstance(idx, Dim)

    assert isinstance(rank, Dim)



    assert idx >= 0 and idx < rank or idx == 0





def validate_dimension_indices(rank: int, indices: DimsSequenceType):

    for idx in indices:

        validate_idx(rank, idx)





def validate_exclusive_idx(rank: int, ex_idx: int):

    



    assert isinstance(ex_idx, Dim)

    assert isinstance(rank, Dim)

    assert ex_idx > 0 and ex_idx <= rank





                                                                        

                                                                        

                                                                          

                                             

def canonicalize_dim(rank: int, idx: int, wrap_scalar: bool = True) -> int:

    if rank < 0:

        msg = f"Rank cannot be negative but got {rank}"

        raise IndexError(msg)



    if rank == 0:

        if not wrap_scalar:

            msg = f"Dimension specified as {idx} but tensor has no dimensions"

            raise IndexError(msg)

        rank = 1



    if idx >= 0 and idx < rank:

        return idx



    if idx < 0:

        _idx = idx + rank

    else:

        _idx = idx



    if _idx < 0 or _idx >= rank:

                                                                  

        msg = f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {idx})"

        raise IndexError(msg)



    return _idx





                                                               

                                           

@overload

def canonicalize_dims(

    rank: int, indices: Sequence[int], wrap_scalar: bool = True

) -> tuple[int, ...]:

    pass





@overload

def canonicalize_dims(rank: int, indices: int, wrap_scalar: bool = True) -> int:

    pass





def canonicalize_dims(rank, indices, wrap_scalar=True):

    if isinstance(indices, Dim):

        return canonicalize_dim(rank, indices, wrap_scalar)



    return tuple(canonicalize_dim(rank, x, wrap_scalar) for x in indices)





def is_valid_permutation(rank: int, perm: DimsSequenceType) -> bool:

    



    return isinstance(perm, Sequence) and sorted(perm) == list(range(rank))





def is_same_shape(a: Sequence, b: Sequence) -> bool:

    



    return tuple(a) == tuple(b)





def is_cpu_scalar_tensor(a: Any) -> bool:

    return isinstance(a, TensorLike) and a.ndim == 0 and a.device.type == "cpu"





def check_same_device(*args, allow_cpu_scalar_tensors):

    

                                                                                     

    if len(args) <= 1:

        return



                                                                                    

    device = None

    for arg in args:

        if isinstance(arg, Number):

            continue

        elif isinstance(arg, TensorLike):

            if allow_cpu_scalar_tensors and is_cpu_scalar_tensor(arg):

                continue



            if device is None:

                device = arg.device



            if device != arg.device:

                msg = (

                    "Tensor on device "

                    + str(arg.device)

                    + " is not on the expected device "

                    + str(device)

                    + "!"

                )

                raise RuntimeError(msg)

        else:

            msg = (

                "Unexpected type when checking for same device, " + str(type(arg)) + "!"

            )

            raise RuntimeError(msg)





def canonicalize_device(device: DeviceLikeType) -> torch.device:

    if isinstance(device, torch.device):

        return device



    assert isinstance(device, str)

    return torch.device(device)





                                           

                                         

                                          

def check_same_shape(*args, allow_cpu_scalar_tensors: bool):

    

    shape = None



    for arg in args:

        if isinstance(arg, Number):

            continue

        elif isinstance(arg, TensorLike):

            if allow_cpu_scalar_tensors and is_cpu_scalar_tensor(arg):

                continue



            if shape is None:

                shape = arg.shape



            if not is_same_shape(shape, arg.shape):

                msg = f"Shape {arg.shape} is not the expected shape {shape}!"

                raise RuntimeError(msg)

        else:

            msg = (

                "Unexpected type when checking for same shape, " + str(type(arg)) + "!"

            )

            raise RuntimeError(msg)





                                                                           

                            

def extract_shape(*args, allow_cpu_scalar_tensors: bool) -> Optional[ShapeType]:

    shape = None

    scalar_shape = None



    for arg in args:

        if isinstance(arg, Number):

            continue

        elif isinstance(arg, TensorLike):

            if allow_cpu_scalar_tensors and is_cpu_scalar_tensor(arg):

                scalar_shape = arg.shape

                continue



            if shape is None:

                shape = arg.shape



            if not is_same_shape(shape, arg.shape):

                return None

        else:

            return None



    return shape if shape is not None else scalar_shape





                                                                                

                                    

def extract_dims_from_varargs(

    dims: Union[DimsSequenceType, tuple[DimsSequenceType, ...]],

) -> DimsSequenceType:

    if dims and isinstance(dims[0], Sequence):

        assert len(dims) == 1

        dims = cast(tuple[DimsSequenceType], dims)

        return dims[0]

    else:

        return cast(DimsSequenceType, dims)





def extract_shape_from_varargs(

    shape: Union[ShapeType, tuple[ShapeType]],

    validate=True,

) -> tuple[int, ...]:

    



                              

    if len(shape) == 1 and isinstance(shape[0], Sequence):

        shape = shape[0]



    if validate:

        validate_shape(shape)                          

    return shape                              





def infer_size_shapes(a: ShapeType, b: ShapeType) -> tuple[int, ...]:

    ndim = max(len(a), len(b))

    expandedSizes = [0] * ndim



    for i in range(ndim - 1, -1, -1):

        offset = ndim - 1 - i

        dimA = len(a) - 1 - offset

        dimB = len(b) - 1 - offset

        sizeA = a[dimA] if dimA >= 0 else 1

        sizeB = b[dimB] if dimB >= 0 else 1



        torch._check(

            (sizeA == sizeB) or (sizeA == 1) or (sizeB == 1),

            lambda: (

                f"The size of tensor a ({sizeA}) must match the size of "

                f"tensor b ({sizeB}) at non-jagged dimension {i}"

            ),

        )



                                           

        expandedSizes[i] = sizeB if sizeA == 1 else sizeA



    return tuple(expandedSizes)





def infer_size(shape: ShapeType, numel: int) -> tuple[int, ...]:

    

    from torch.fx.experimental.symbolic_shapes import guard_or_false



    dim = None

    newsize = 1

    for i, d in enumerate(shape):

        if guard_or_false(d == -1):

            torch._check(dim is None, lambda: "only one dimension can be inferred")

            dim = i

        else:

            torch._check(

                d >= 0,

                lambda: (

                    f"invalid shape dimension {d}. If this was symbolic, it was assumed to not be -1."

                    "If this was meant to be inferred, please explicitly pass in -1."

                ),

            )

            newsize *= d

    if dim is None:

        torch._check(

            numel == newsize,

            lambda: f"shape '{list(shape)}' is invalid for input of size {numel}",

        )

    else:

        torch._check(

            newsize != 0,

            lambda: (

                f"cannot reshape tensor of 0 elements into shape {list(shape)} because the "

                f"unspecified dimension size -1 can be any value and is ambiguous"

                if guard_or_false(numel == 0)

                else f"shape '{list(shape)}' is invalid for input of size {numel}"

            ),

        )

        torch._check(

            numel % newsize == 0,

            lambda: f"shape '{list(shape)}' is invalid for input of size {numel}",

        )

                                                                         

                                                             

        shape = list(shape)

        shape[dim] = numel // newsize

                                                                      

                                                                       

                                                                       

                                                                        

                                                                        

                                           

        torch._check_is_size(shape[dim])

    return tuple(shape)





_integer_dtypes = (

    torch.uint8,

    torch.uint16,

    torch.uint32,

    torch.uint64,

    torch.int8,

    torch.int16,

    torch.int32,

    torch.int64,

)

_low_precision_dtypes = (torch.float16, torch.bfloat16, torch.complex32)

_complex_dtypes = (torch.complex32, torch.complex64, torch.complex128)





def is_boolean_dtype(dtype: torch.dtype) -> bool:

    assert isinstance(dtype, torch.dtype)

    return dtype is torch.bool





def is_integer_dtype(dtype: torch.dtype) -> bool:

    assert isinstance(dtype, torch.dtype)

    return dtype in _integer_dtypes





def is_low_precision_dtype(dtype: torch.dtype) -> bool:

    assert isinstance(dtype, torch.dtype)

    return dtype in _low_precision_dtypes





def is_float_dtype(dtype: torch.dtype) -> bool:

    assert isinstance(dtype, torch.dtype)

    return dtype.is_floating_point





def is_complex_dtype(dtype: torch.dtype) -> bool:

    assert isinstance(dtype, torch.dtype)

    return dtype in _complex_dtypes





def is_grad_dtype(dtype: torch.dtype) -> bool:

    

    return dtype.is_floating_point or is_complex_dtype(dtype)





_complex_to_real_dtype_map = {

    torch.complex128: torch.float64,

    torch.complex64: torch.float32,

    torch.complex32: torch.float16,

}



_real_to_complex_dtype_map = {

    torch.float16: torch.complex32,

    torch.bfloat16: torch.complex64,

    torch.float32: torch.complex64,

    torch.float64: torch.complex128,

}





def corresponding_real_dtype(dtype: torch.dtype) -> torch.dtype:

    return _complex_to_real_dtype_map[dtype]





def corresponding_complex_dtype(dtype: torch.dtype) -> torch.dtype:

    return _real_to_complex_dtype_map[dtype]





def dtype_to_type(dtype: torch.dtype) -> type:

    

    assert isinstance(dtype, torch.dtype)



    if dtype is torch.bool:

        return bool

    if dtype in _integer_dtypes:

        return int

    if dtype.is_floating_point:

        return float

    if dtype in _complex_dtypes:

        return complex



    raise ValueError("Invalid dtype!")





def dtype_to_type_ctor(dtype: torch.dtype) -> Callable[[NumberType], NumberType]:

    

    assert isinstance(dtype, torch.dtype)



    if dtype is torch.bool:

        return lambda x: bool(x)

    if dtype in _integer_dtypes:

        return sym_int

    if dtype.is_floating_point:

        return sym_float

    if dtype in _complex_dtypes:

                                                                 

        return lambda x: complex(x)                          



    raise ValueError("Invalid dtype!")





def type_to_dtype(typ: type) -> torch.dtype:

    



    assert isinstance(typ, type)



    if typ in (bool, torch.SymBool):

        return torch.bool

    if typ in (int, torch.SymInt):

        return torch.long

    if typ in (float, torch.SymFloat):

        return torch.get_default_dtype()

                              

    if typ is complex:

        return corresponding_complex_dtype(torch.get_default_dtype())



    raise ValueError(f"Invalid type {typ}!")





def get_dtype(x: Union[torch.Tensor, NumberType]):

    if isinstance(x, torch.Tensor):

        return x.dtype

    else:

        return type_to_dtype(type(x))





_ordered_types = (bool, int, float, complex)





def check_fp_or_complex(

    dtype: torch.dtype, fn_name: str, allow_low_precision_dtypes: bool = True

):

    

    torch._check(

        is_float_dtype(dtype) or is_complex_dtype(dtype),

        lambda: f"{fn_name}: Expected a floating point or complex tensor as input. Got {dtype}",

    )

    torch._check(

        allow_low_precision_dtypes or not is_low_precision_dtype(dtype),

        lambda: f"{fn_name}: Half precision dtypes not supported. Got {dtype}",

    )





def check_is_matrix(A: TensorLikeType, f_name: str, arg_name: str = "A"):

    torch._check(

        len(A.shape) >= 2,

        lambda: f"{f_name}: The input tensor {arg_name} must have at least 2 dimensions.",

    )





def get_higher_type(a: type, b: type) -> type:

    

    a, b = _maybe_get_pytype(a), _maybe_get_pytype(b)

                   

    if a not in _ordered_types or b not in _ordered_types:

        raise RuntimeError(f"Expected builtin numeric types, found {a}, {b}")



    if a is b:

        return a



    for typ in _ordered_types:

        if a is typ:

            return b

        if b is typ:

            return a



    raise ValueError("Unknown Python scalar type!")





                                                                  

                                                    

                   

def get_higher_dtype(

    a: Optional[Union[torch.dtype, TensorLikeType, NumberType]],

    b: Optional[Union[torch.dtype, TensorLikeType, NumberType]],

) -> Optional[torch.dtype]:

    



                   

    assert a is None or isinstance(a, (torch.dtype, TensorLike, Number))

    assert b is None or isinstance(b, (torch.dtype, TensorLike, Number))



    def _extract_dtype(

        x: Optional[Union[torch.dtype, TensorLikeType, NumberType]],

    ) -> Optional[torch.dtype]:

        if x is None:

            return None

        if isinstance(x, torch.dtype):

            return x

        if isinstance(x, TensorLike):

            return x.dtype

        if isinstance(x, Number):

            return type_to_dtype(type(x))



        raise RuntimeError("Unexpected type given to _extract_dtype!")



    a, b = _extract_dtype(a), _extract_dtype(b)



    if a is b:

        return a



    if a is None:

        return b



    if b is None:

        return a



    ordered_datatypes = (

        (torch.bool,),

        (torch.uint8, torch.int8),

        (torch.int16,),

        (torch.int32,),

        (torch.int64,),

        (torch.float16, torch.bfloat16),

        (torch.float32,),

        (torch.float64,),

        (torch.complex32,),

        (torch.complex64,),

        (torch.complex128,),

    )



    for idx, dtypes in enumerate(ordered_datatypes):

        if a in dtypes and b in dtypes:

            return ordered_datatypes[idx + 1][0]

        if a in dtypes:

            return b

        if b in dtypes:

            return a



    raise RuntimeError("Unexpected termination!")





def check_pin_memory(pin_memory: bool):

    torch._check_not_implemented(

        not pin_memory, lambda: "PrimTorch does not support pinned memory"

    )





def check_layout(layout: torch.layout):

    torch._check_not_implemented(

        layout == torch.strided, lambda: f"PrimTorch doesn't support layout={layout}"

    )





                                     

def is_weakly_lesser_type(a: type, b: type) -> bool:

    



    a, b = _maybe_get_pytype(a), _maybe_get_pytype(b)



    if a not in _ordered_types or b not in _ordered_types:

        raise RuntimeError(f"Expected builtin numeric types, found {a}, {b}")



    for typ in _ordered_types:

        if a == typ:

            return True

        if b == typ:

            return False



    raise RuntimeError("Unexpected termination!")





def can_safe_cast_to(*, cast_to: torch.dtype, cast_from: torch.dtype) -> bool:

    for fn in (is_complex_dtype, is_float_dtype, is_integer_dtype, is_boolean_dtype):

        if fn(cast_to):

            return True

        if fn(cast_from):

            return False



    raise ValueError(f"Received unknown dtypes {cast_to}, {cast_from}!")





def check_same_dtype(*args):

    

    full_dtype = None

    scalar_type = None



    for arg in args:

        if isinstance(arg, Number):

                                                                                 

            continue

                                     

                                         



                                              

                         

                                       

                                      

                                                       

                                        

                           

                   

                                         

        elif isinstance(arg, TensorLike):

            if full_dtype is None:

                full_dtype = arg.dtype

            if scalar_type is None:

                scalar_type = dtype_to_type(arg.dtype)



            if full_dtype is not arg.dtype:

                msg = (

                    "Tensor with dtype "

                    + str(arg.dtype)

                    + " is not the expected dtype of "

                    + str(full_dtype)

                    + "!"

                )

                raise RuntimeError(msg)



            arg_type = dtype_to_type(arg.dtype)

            if arg_type is not scalar_type:

                msg = (

                    "Tensor with corresponding Python type "

                    + str(arg_type)

                    + " is not the expected type of "

                    + str(scalar_type)

                    + "!"

                )

                raise RuntimeError(msg)

        else:

            msg = (

                "Unexpected type when checking for same dtype, " + str(type(arg)) + "!"

            )

            raise RuntimeError(msg)





                                                                      

_computation_dtype_map = {

    torch.bfloat16: torch.float32,

    torch.float16: torch.float32,

    torch.complex32: torch.complex64,

}





def get_computation_dtype(dtype: torch.dtype) -> torch.dtype:

    return _computation_dtype_map.get(dtype, dtype)





_cpu_acc_type_map = {

    torch.bfloat16: torch.float64,

    torch.float16: torch.float64,

    torch.float32: torch.float64,

    torch.complex32: torch.complex128,

    torch.complex64: torch.complex128,

}





def get_acc_type(dtype: torch.dtype, device: torch.device) -> torch.dtype:

                                                                                 

    if device.type == "cpu":

        return _cpu_acc_type_map.get(dtype, dtype)

    else:

        return get_computation_dtype(dtype)





class ELEMENTWISE_TYPE_PROMOTION_KIND(Enum):

    DEFAULT = (0,)

    NO_OPMATH = (1,)

    INT_TO_FLOAT = (2,)

    ALWAYS_BOOL = (3,)

    COMPLEX_TO_FLOAT = (4,)

    BOOL_TO_LONG = (5,)





class REDUCTION_OUTPUT_TYPE_KIND(Enum):

    SAME = (0,)

    COMPLEX_TO_FLOAT = (1,)                                                     

    KEEP_PROMOTED_TYPE = (2,)                                               

    ALWAYS_BOOL = (3,)





                                             

 

                                  

                                                 

                                                    

 

                                                           

class RETURN_TYPE(Enum):

    NEW = (0,)

    VIEW = (1,)

    INPLACE = (2,)

    NONE = (3,)





                                                                 

def number_type(

    x: Union[NumberType, torch.SymInt, torch.SymFloat, torch.SymBool],

) -> type:

    if isinstance(x, torch.SymInt):

        return int

    elif isinstance(x, torch.SymFloat):

        return float

    elif isinstance(x, torch.SymBool):

        return bool

    else:

        return type(x)





def expr_type(x: sympy.Basic) -> type:

    import sympy



    if x.kind is sympy.core.kind.BooleanKind:

        return bool

    elif x.is_integer:                              

        return int

    else:

                                                                               

        return float





                                     

def elementwise_dtypes(

    *_args,

    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND,

) -> tuple[torch.dtype, torch.dtype]:

    



    args = tuple(x for x in _args if x is not None)



    highest_type: type = bool



                                                                                 

                                                                                                

    import sympy



    for x in args:

        if not isinstance(x, (Number, TensorLike, sympy.Basic)):

            msg = f"Unexpected type {str(type(x))} when computing elementwise type promotion!"

            raise ValueError(msg)



        if isinstance(x, Number):

            highest_type = get_higher_type(highest_type, number_type(x))

        elif isinstance(x, sympy.Basic):

            highest_type = get_higher_type(highest_type, expr_type(x))

        else:

                               

            highest_type = get_higher_type(highest_type, dtype_to_type(x.dtype))



    result_dtype = None



    def _find_highest_dtype_filtered(

        args, filter, *, float_as_complex=False

    ) -> Optional[torch.dtype]:

        zero_dim_tensor_dtype = None

        one_plus_dim_tensor_dtype = None

        for x in args:

            if isinstance(x, TensorLike) and filter(x.dtype):

                _dtype = x.dtype

                if float_as_complex and is_float_dtype(_dtype):

                    _dtype = corresponding_complex_dtype(_dtype)

                if x.ndim == 0:

                    zero_dim_tensor_dtype = get_higher_dtype(

                        zero_dim_tensor_dtype, _dtype

                    )

                else:

                                

                    one_plus_dim_tensor_dtype = get_higher_dtype(

                        one_plus_dim_tensor_dtype, _dtype

                    )



                                                              

        if one_plus_dim_tensor_dtype is not None:

            return one_plus_dim_tensor_dtype



        return zero_dim_tensor_dtype



    if highest_type is float:

        result_dtype = _find_highest_dtype_filtered(args, is_float_dtype)

        result_dtype = (

            torch.get_default_dtype() if result_dtype is None else result_dtype

        )

    elif highest_type is complex:

        result_dtype = _find_highest_dtype_filtered(

            args,

            lambda x: is_float_dtype(x) or is_complex_dtype(x),

            float_as_complex=True,

        )

        if result_dtype is None:

            result_dtype = corresponding_complex_dtype(torch.get_default_dtype())

    elif highest_type is int:

        result_dtype = _find_highest_dtype_filtered(args, is_integer_dtype)

        result_dtype = torch.long if result_dtype is None else result_dtype

    else:

                              

        result_dtype = torch.bool



    if type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT:

        return get_computation_dtype(result_dtype), result_dtype

    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH:

        return result_dtype, result_dtype

    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT:

        if is_integer_dtype(result_dtype) or is_boolean_dtype(result_dtype):

            result_dtype = torch.get_default_dtype()

        return get_computation_dtype(result_dtype), result_dtype

    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT:

                                                              

        computation_dtype = get_computation_dtype(result_dtype)

        if is_complex_dtype(result_dtype):

            result_dtype = corresponding_real_dtype(result_dtype)

        return computation_dtype, result_dtype

    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.BOOL_TO_LONG:

        if is_boolean_dtype(result_dtype):

            return torch.long, torch.long

        return get_computation_dtype(result_dtype), result_dtype

    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.ALWAYS_BOOL:

        return get_computation_dtype(result_dtype), torch.bool

    else:

        raise ValueError(f"Unknown type promotion kind {str(type_promotion_kind)}")





def reduction_dtypes(

    arg,

    output_dtype_kind: REDUCTION_OUTPUT_TYPE_KIND,

    dtype: Optional[torch.dtype] = None,

) -> tuple[torch.dtype, Optional[torch.dtype]]:

                                                                                            

                                                                                             

                                                                     

    inp_dtype = dtype if dtype is not None else arg.dtype

    computation_dtype = get_computation_dtype(inp_dtype)

    if (

        output_dtype_kind == REDUCTION_OUTPUT_TYPE_KIND.SAME

        or output_dtype_kind == REDUCTION_OUTPUT_TYPE_KIND.COMPLEX_TO_FLOAT

    ):

        result_dtype = dtype if dtype else arg.dtype

        if (

            output_dtype_kind == REDUCTION_OUTPUT_TYPE_KIND.COMPLEX_TO_FLOAT

            and is_complex_dtype(result_dtype)

        ):

            result_dtype = corresponding_real_dtype(result_dtype)

    elif output_dtype_kind == REDUCTION_OUTPUT_TYPE_KIND.KEEP_PROMOTED_TYPE:

        result_dtype = None

    else:               

        result_dtype = torch.bool

    return computation_dtype, result_dtype





                                                                                

                                                          

def make_contiguous_strides_for(

    shape: ShapeType, row_major: bool = True

) -> tuple[Union[_IntLikeT, int], ...]:

    

                                                

    validate_shape(shape)

    if not shape:

        return ()



    from torch.fx.experimental.symbolic_shapes import is_nested_int



    multiplier: Union[_IntLikeT, int] = 1

    strides = []

    for l in reversed(shape):

        strides.append(multiplier)

        multiplier *= l if is_nested_int(l) else sym_max(l, 1)                           



    result = tuple(reversed(strides))



                                                                                      

    if row_major:

        return result

    else:

        if len(shape) < 2:

            return result

        return result[:-2] + (1, max(shape[-2], 1))





def make_channels_last_1d_strides_for(

    shape: Sequence[_IntLikeT],

) -> tuple[Union[_IntLikeT, int], ...]:

    torch._check(

        len(shape) == 3,

        lambda: "Only tensors of rank 3 can use the channels_last_1d memory format",

    )



    multiplier: Union[_IntLikeT, int] = 1

    strides: list[Union[_IntLikeT, int]] = [0] * 3

    for idx in (1, -1, 0):

                                                                         

                                       

        strides[idx] = multiplier

        multiplier *= shape[idx]



    return tuple(strides)





def make_channels_last_2d_strides_for(

    shape: Sequence[_IntLikeT],

) -> tuple[Union[_IntLikeT, int], ...]:

                                                                                 

    torch._check(

        len(shape) == 4,

        lambda: "Only tensors of rank 4 can use the channels_last memory format",

    )



    multiplier: Union[_IntLikeT, int] = 1

    strides: list[Union[_IntLikeT, int]] = [0] * 4

    for idx in (1, -1, -2, 0):

                                                                         

                                       

        strides[idx] = multiplier

        multiplier *= shape[idx]



    return tuple(strides)





def make_channels_last_3d_strides_for(

    shape: Sequence[_IntLikeT],

) -> tuple[Union[_IntLikeT, int], ...]:

    torch._check(

        len(shape) == 5,

        lambda: "Only tensors of rank 5 can use the channels_last_3d memory format",

    )



    multiplier: Union[_IntLikeT, int] = 1

    strides: list[Union[_IntLikeT, int]] = [0] * 5

    for idx in (1, -1, -2, -3, 0):

                                                                         

                                       

        strides[idx] = multiplier

        multiplier *= shape[idx]



    return tuple(strides)





def make_channels_last_strides_for(

    shape: Sequence[_IntLikeT],

) -> tuple[Union[_IntLikeT, int], ...]:

    ndim = len(shape) if isinstance(shape, Sequence) else 1

    if ndim == 3:

        return make_channels_last_1d_strides_for(shape)

    elif ndim == 4:

        return make_channels_last_2d_strides_for(shape)

    elif ndim == 5:

        return make_channels_last_3d_strides_for(shape)

    else:

        raise RuntimeError(

            f"no channels last format strides exist in {ndim} dimensions"

        )





def compute_reduction_output_shape(

    shape: ShapeType, dimensions: Sequence

) -> tuple[int, ...]:

    for idx in dimensions:

        validate_idx(len(shape), idx)



    new_shape = []

    for idx in range(len(shape)):

        if idx in dimensions:

            continue



        new_shape.append(shape[idx])



    return tuple(new_shape)





def validate_no_repeating_dims(dims: Sequence):

    if len(dims) != len(set(dims)):

        raise RuntimeError("duplicate value in the list of dims")





def reduction_dims(shape: ShapeType, dims: Optional[Sequence]) -> tuple[int, ...]:

    if dims is None:

        return tuple(range(len(shape)))

    dims = tuple(canonicalize_dim(len(shape), idx) for idx in dims)

    validate_no_repeating_dims(dims)

    return dims





def set_correction(

    unbiased: Optional[bool] = None,

    correction: Optional[NumberType] = None,

) -> float:

    if correction is not None and unbiased is not None:

        raise RuntimeError("cannot specify both correction and unbiased arguments")

    elif correction is None and unbiased is None:

        correction = 1.0

    elif correction is None and unbiased is not None:

        correction = 0.0 if unbiased is False else 1.0

                                                                            

    if not isinstance(correction, (IntLike, FloatLike)):

        raise ValueError("correction argument should be integer or float")

    if correction < 0:

        raise ValueError("correction argument should be non-negative")

    return sym_float(correction)





def compute_required_storage_length(

    shape: ShapeType, strides: StrideType, storage_offset: int

) -> int:

    

    from torch.fx.experimental.symbolic_shapes import guard_or_false



                                                 

                                                                      

                         

    if guard_or_false(reduce(operator.mul, shape, 1) == 0):

        return 0



    max_offset = sum((x - 1) * y for x, y in zip(shape, strides))

                                                                      

    return 1 + storage_offset + max_offset





def check_in_bounds_for_storage(

    a: torch.TypedStorage, shape: ShapeType, strides: StrideType, storage_offset: int

):

    



    required_length = compute_required_storage_length(shape, strides, storage_offset)

    if a.size() < required_length:

        msg = (

            f"Can't view a storage of size {a.size()} with an offset of {storage_offset}, "

            f"shape of {str(shape)}, and strides of {str(strides)}, "

            f"which requires a storage of size {required_length}"

        )

        raise ValueError(msg)





                                                                              

                                                                           

                                                                            

@deprecated(

    "`torch._prims_common.check` is deprecated and will be removed in the future. "

    "Please use `torch._check*` functions instead.",

    category=FutureWarning,

)

def check(

    b: bool, s: Callable[[], str], exc_type: type[Exception] = RuntimeError

) -> None:

    

    torch._check_with(exc_type, b, s)





                                                                              

                                           

def are_strides_like_channels_last(

    shape: Sequence[int], strides: Sequence[int]

) -> bool:

    from torch.fx.experimental.symbolic_shapes import guard_size_oblivious



    ndim = len(shape)



    if ndim == 4:

                                    

        dim_order = [1, 3, 2, 0]

    elif ndim == 5:

                                    

        dim_order = [1, 4, 3, 2, 0]

    else:

        return False



    if guard_size_oblivious(strides[1] == 0):

        return False



    min = 0

    for d in dim_order:

        if guard_size_oblivious(shape[d] == 0):

            return False

        if guard_size_oblivious(strides[d] < min):

            return False

        if d == 0 and min == strides[1]:

            return False

        min = strides[d]

        if guard_size_oblivious(strides[d] > 1):

            min *= shape[d]

    return True





def suggest_memory_format(x: TensorLikeType) -> torch.memory_format:

    if x.layout != torch.strided:

        return torch.contiguous_format



    if are_strides_like_channels_last(x.shape, x.stride()):

        return torch.channels_last if x.ndim == 4 else torch.channels_last_3d



    return torch.contiguous_format





def prod(xs: Sequence[NumberType]) -> NumberType:

    

    return reduce(operator.mul, xs, 1)





def is_expandable_to(shape: ShapeType, desired: ShapeType) -> bool:

    

                                        

                                                  

    if len(shape) > len(desired):

        return False

    for i in range(len(shape)):

        if shape[-i - 1] != desired[-i - 1] and shape[-i - 1] != 1:

            return False

    return True





def mask_tensor(mask: TensorLikeType, t: TensorLikeType):

    

                                               

                                                   

    if t.dtype is torch.bool:

        return mask.logical_and(t)

    else:

        return torch.where(mask, t, 0)





def get_aten_op(fn: Callable, name: str):

    

    module = fn.__module__

    prefix = "torch._refs"

    assert module.startswith(prefix)

    module = module[len(prefix) :]

                                                  

                                              

    if module:

        module = module[1:]

        module = module.replace(".", "_")

        module = module + "_"

    return getattr(torch._ops.ops.aten, f"{module}{name}")





def dtype_or_default(dtype: Optional[torch.dtype]) -> torch.dtype:

    return dtype if dtype is not None else torch.get_default_dtype()





def device_or_default(device: Optional[DeviceLikeType]) -> DeviceLikeType:

    return device if device is not None else torch.device("cpu")





def layout_or_default(layout: Optional[torch.layout]) -> torch.layout:

    return layout if layout is not None else torch.strided





def clone_preserve_strides(x):

    needed_size = compute_required_storage_length(

        x.size(), x.stride(), x.storage_offset()

    )

                                                                                    

                                                           

                                                                     

                                                                                    

                                                                       

                                                                         

    try:

        old = torch._C._dispatch_tls_is_dispatch_key_excluded(

            torch._C.DispatchKey.ADInplaceOrView

        )

        torch._C._dispatch_tls_set_dispatch_key_excluded(

            torch._C.DispatchKey.ADInplaceOrView, True

        )

        buffer = torch.as_strided(x, (needed_size,), (1,), 0).clone()

        return torch.as_strided(buffer, x.size(), x.stride(), x.storage_offset())

    finally:

        torch._C._dispatch_tls_set_dispatch_key_excluded(

            torch._C.DispatchKey.ADInplaceOrView, old

        )





def alert_not_deterministic(caller: str):

    if torch.are_deterministic_algorithms_enabled():

        if torch.is_deterministic_algorithms_warn_only_enabled():

            warnings.warn(

                f"{caller} does not have a deterministic implementation, but you set "

                f"'torch.use_deterministic_algorithms(True, warn_only=True)'. "

                f"You can file an issue at https://github.com/pytorch/pytorch/issues "

                f"to help us prioritize adding deterministic support for this operation."

            )

        else:

            torch._check(

                False,

                lambda: (

                    f"{caller} does not have a deterministic implementation, but you set "

                    f"'torch.use_deterministic_algorithms(True)'. You can turn off "

                    f"determinism just for this operation, or you can use the "

                    f"'warn_only=True' option, if that's acceptable for your application. "

                    f"You can also file an issue at https://github.com/pytorch/pytorch/issues "

                    f"to help us prioritize adding deterministic support for this operation."

                ),

            )





class CUDARngStateHelper:

    @staticmethod

    def get_torch_state_as_tuple(

        fake_mode: AbstractContextManager[Any] = nullcontext(),

    ):

        if not torch.cuda.is_available():

            raise RuntimeError("CUDA not available")



        with fake_mode:

            seed = torch.tensor(torch.cuda.initial_seed())

            offset = torch.tensor(torch.cuda._get_rng_state_offset())

            return seed, offset



    @staticmethod

    def set_torch_state_tensor(seed, offset):

                                                   

        seed_portion = seed.reshape([1]).view(torch.uint8)

        offset_portion = offset.reshape([1]).view(torch.uint8)

        new_state = torch.cat([seed_portion, offset_portion])

        torch.cuda.set_rng_state(new_state)



    @staticmethod

    def set_new_offset(relative_offset):

        torch.cuda._set_rng_state_offset(relative_offset.item())

