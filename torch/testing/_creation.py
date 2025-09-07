



import collections.abc

import functools

import math

import warnings

from typing import cast, Optional, Union



import torch





_INTEGRAL_TYPES = [

    torch.uint8,

    torch.int8,

    torch.int16,

    torch.int32,

    torch.int64,

    torch.uint16,

    torch.uint32,

    torch.uint64,

]

_FLOATING_TYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]

_FLOATING_8BIT_TYPES = [

    torch.float8_e4m3fn,

    torch.float8_e5m2,

    torch.float8_e4m3fnuz,

    torch.float8_e5m2fnuz,

]

_COMPLEX_TYPES = [torch.complex32, torch.complex64, torch.complex128]

_BOOLEAN_OR_INTEGRAL_TYPES = [torch.bool, *_INTEGRAL_TYPES]

_FLOATING_OR_COMPLEX_TYPES = [*_FLOATING_TYPES, *_COMPLEX_TYPES]





def _uniform_random_(t: torch.Tensor, low: float, high: float) -> torch.Tensor:

                                                                       

                                                                     

    if high - low >= torch.finfo(t.dtype).max:

        return t.uniform_(low / 2, high / 2).mul_(2)

    else:

        return t.uniform_(low, high)





def make_tensor(

    *shape: Union[int, torch.Size, list[int], tuple[int, ...]],

    dtype: torch.dtype,

    device: Union[str, torch.device],

    low: Optional[float] = None,

    high: Optional[float] = None,

    requires_grad: bool = False,

    noncontiguous: bool = False,

    exclude_zero: bool = False,

    memory_format: Optional[torch.memory_format] = None,

) -> torch.Tensor:

    



    def modify_low_high(

        low: Optional[float],

        high: Optional[float],

        *,

        lowest_inclusive: float,

        highest_exclusive: float,

        default_low: float,

        default_high: float,

    ) -> tuple[float, float]:

        



        def clamp(a: float, l: float, h: float) -> float:

            return min(max(a, l), h)



        low = low if low is not None else default_low

        high = high if high is not None else default_high



        if any(isinstance(value, float) and math.isnan(value) for value in [low, high]):

            raise ValueError(

                f"`low` and `high` cannot be NaN, but got {low=} and {high=}"

            )

        elif low == high and dtype in _FLOATING_OR_COMPLEX_TYPES:

            warnings.warn(

                "Passing `low==high` to `torch.testing.make_tensor` for floating or complex types "

                "is deprecated since 2.1 and will be removed in 2.3. "

                "Use `torch.full(...)` instead.",

                FutureWarning,

                stacklevel=3,

            )

        elif low >= high:

            raise ValueError(f"`low` must be less than `high`, but got {low} >= {high}")

        elif high < lowest_inclusive or low >= highest_exclusive:

            raise ValueError(

                f"The value interval specified by `low` and `high` is [{low}, {high}), "

                f"but {dtype} only supports [{lowest_inclusive}, {highest_exclusive})"

            )



        low = clamp(low, lowest_inclusive, highest_exclusive)

        high = clamp(high, lowest_inclusive, highest_exclusive)



        if dtype in _BOOLEAN_OR_INTEGRAL_TYPES:

                                                                                                                    

                                                                                                               

                                                                                     

            return math.ceil(low), math.ceil(high)



        return low, high



    if len(shape) == 1 and isinstance(shape[0], collections.abc.Sequence):

        shape = shape[0]                            

    shape = cast(tuple[int, ...], tuple(shape))



    if noncontiguous and memory_format is not None:

        raise ValueError(

            f"The parameters `noncontiguous` and `memory_format` are mutually exclusive, "

            f"but got {noncontiguous=} and {memory_format=}"

        )



    if requires_grad and dtype in _BOOLEAN_OR_INTEGRAL_TYPES:

        raise ValueError(

            f"`requires_grad=True` is not supported for boolean and integral dtypes, but got {dtype=}"

        )



    noncontiguous = noncontiguous and functools.reduce(lambda x, y: x * y, shape, 1) > 1

    if noncontiguous:

                                                                             

                                                                         

        shape = cast(tuple[int, ...], (*shape[:-1], 2 * shape[-1]))



    if dtype is torch.bool:

        low, high = cast(

            tuple[int, int],

            modify_low_high(

                low,

                high,

                lowest_inclusive=0,

                highest_exclusive=2,

                default_low=0,

                default_high=2,

            ),

        )

        result = torch.randint(low, high, shape, device=device, dtype=dtype)

    elif dtype in _BOOLEAN_OR_INTEGRAL_TYPES:

        low, high = cast(

            tuple[int, int],

            modify_low_high(

                low,

                high,

                lowest_inclusive=torch.iinfo(dtype).min,

                highest_exclusive=torch.iinfo(dtype).max

                                                                                                                 

                                                                                                                       

                                                                                                                 

                + (1 if dtype is not torch.int64 else 0),

                                                                                                                

                                                                                         

                default_low=-9,

                default_high=10,

            ),

        )

        result = torch.randint(low, high, shape, device=device, dtype=dtype)

    elif dtype in _FLOATING_OR_COMPLEX_TYPES:

        low, high = modify_low_high(

            low,

            high,

            lowest_inclusive=torch.finfo(dtype).min,

            highest_exclusive=torch.finfo(dtype).max,

            default_low=-9,

            default_high=9,

        )

        result = torch.empty(shape, device=device, dtype=dtype)

        _uniform_random_(

            torch.view_as_real(result) if dtype in _COMPLEX_TYPES else result, low, high

        )

    elif dtype in _FLOATING_8BIT_TYPES:

        low, high = modify_low_high(

            low,

            high,

            lowest_inclusive=torch.finfo(dtype).min,

            highest_exclusive=torch.finfo(dtype).max,

            default_low=-9,

            default_high=9,

        )

        result = torch.empty(shape, device=device, dtype=torch.float32)

        _uniform_random_(result, low, high)

        result = result.to(dtype)

    else:

        raise TypeError(

            f"The requested dtype '{dtype}' is not supported by torch.testing.make_tensor()."

            " To request support, file an issue at: https://github.com/pytorch/pytorch/issues"

        )



    if noncontiguous:

                                                     

        result = result[..., 1::2]

    elif memory_format is not None:

        result = result.clone(memory_format=memory_format)



    if exclude_zero:

        result[result == 0] = (

            1 if dtype in _BOOLEAN_OR_INTEGRAL_TYPES else torch.finfo(dtype).tiny

        )



    if dtype in _FLOATING_OR_COMPLEX_TYPES:

        result.requires_grad = requires_grad



    return result

