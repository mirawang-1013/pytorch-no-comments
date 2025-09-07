                                                                                      

                                                                                      

                                                                

import logging

from abc import ABCMeta

from typing import Any, Optional, Union



import torch

from torch.ao.quantization.observer import (

    AffineQuantizedObserverBase,

    get_block_size,

    Granularity,

    MappingType,

    TorchAODType,

    ZeroPointDomain,

)





ABC: Any = ABCMeta("ABC", (object,), {})                                     



logger = logging.getLogger(__name__)



FP8_TYPES = {

    torch.float8_e4m3fn,

    torch.float8_e5m2,

    torch.float8_e4m3fnuz,

    torch.float8_e5m2fnuz,

}

_SUB_BYTE_UINT_BOUNDS = {

    torch.uint1: (0, 2**1 - 1),

    torch.uint2: (0, 2**2 - 1),

    torch.uint3: (0, 2**3 - 1),

    torch.uint4: (0, 2**4 - 1),

    torch.uint5: (0, 2**5 - 1),

    torch.uint6: (0, 2**6 - 1),

    torch.uint7: (0, 2**7 - 1),

}



"""
Map from dtype to the bound value of integers
TODO: maybe can replace this with call to torch.iinfo
"""

_DTYPE_TO_QVALUE_BOUNDS: dict[Union[torch.dtype, TorchAODType], tuple[int, int]] = {

    torch.uint8: (0, 255),

    torch.int8: (-128, 127),

    torch.int16: (-(2**15), 2**15 - 1),

    torch.int32: (-(2**31), 2**31 - 1),

}

_DTYPE_TO_QVALUE_BOUNDS.update(_SUB_BYTE_UINT_BOUNDS)





def _is_float8_type(dtype: torch.dtype) -> bool:

    fp8_types = {

        torch.float8_e4m3fn,

        torch.float8_e4m3fnuz,

        torch.float8_e5m2,

        torch.float8_e5m2fnuz,

    }

    return dtype in fp8_types





                                                                     

def _get_and_check_qmin_qmax(dtype, quant_min, quant_max):

    

    if dtype in FP8_TYPES:

        quant_min_lower_bound, quant_max_upper_bound = (

            torch.finfo(dtype).min,

            torch.finfo(dtype).max,

        )

    elif dtype not in _DTYPE_TO_QVALUE_BOUNDS:

        raise ValueError(f"Unsupported dtype: {dtype}")

    else:

        quant_min_lower_bound, quant_max_upper_bound = _DTYPE_TO_QVALUE_BOUNDS[dtype]

    if quant_min is None:

        quant_min = quant_min_lower_bound

    if quant_max is None:

        quant_max = quant_max_upper_bound



    assert quant_min >= quant_min_lower_bound, (

        "quant_min out of bound for dtype, "

        f"quant_min_lower_bound: {quant_min_lower_bound} quant_min: {quant_min}"

    )



    assert quant_max <= quant_max_upper_bound, (

        "quant_max out of bound for dtype, "

        f"quant_max_upper_bound: {quant_max_upper_bound} quant_max: {quant_max}"

    )

    return quant_min, quant_max





def _get_reduction_params(block_size, input_size):

    

    assert len(block_size) == len(input_size)

    shape_for_reduction = []

    reduction_dims = []

    cur_dim = 0

    for i in range(len(block_size)):

        if block_size[i] != input_size[i] and block_size[i] > 1:

            assert input_size[i] % block_size[i] == 0, (

                f"Expecting input size at {i} dimension: "

                f"{input_size[i]} to be divisible by block_size at {i} dimension: {block_size[i]}"

            )

            shape_for_reduction.append(input_size[i] // block_size[i])

            shape_for_reduction.append(block_size[i])

                                               

            reduction_dims.append(cur_dim + 1)

            cur_dim += 2

        else:

                                                                  

            shape_for_reduction.append(input_size[i])

                                                                                       

                                                                  

            if block_size[i] != 1:

                reduction_dims.append(cur_dim)

            cur_dim += 1

    return shape_for_reduction, reduction_dims





def _register_custom_op(lib):

    

    from torch._inductor.decomposition import register_decomposition



    def decorator(fn):

        from torch._library.infer_schema import infer_schema



                                                                            

                                         

        assert fn.__name__[0] == "_", (

            f"Expecting function name starts with `_`, got {fn.__name__}"

        )

        assert not any(c in fn.__name__ for c in ".<>"), (

            f"Expecting op to be defined in normal functions, not lambda or local: {fn.__name__}"

        )

        op_name = fn.__name__[1:]

        schema = op_name + infer_schema(fn, mutates_args={})

        lib.define(schema)

        lib.impl(op_name, fn, "CompositeImplicitAutograd")



        lib_namespace = lib.ns

        op = getattr(getattr(torch.ops, lib_namespace), op_name)

        register_decomposition([op])(fn)

        return op



    return decorator





quant_lib = torch.library.Library("pt2e_quant", "FRAGMENT")                



register_custom_op = _register_custom_op(quant_lib)





def choose_qparams_affine_with_min_max(

    min_val: torch.Tensor,

    max_val: torch.Tensor,

    mapping_type: MappingType,

    block_size: tuple[int, ...],

    target_dtype: torch.dtype,

    quant_min: Optional[int] = None,

    quant_max: Optional[int] = None,

    eps: Optional[float] = None,

    scale_dtype: Optional[torch.dtype] = None,

    zero_point_dtype: Optional[torch.dtype] = None,

    preserve_zero: bool = True,

    zero_point_domain: Optional[ZeroPointDomain] = ZeroPointDomain.INT,

) -> tuple[torch.Tensor, torch.Tensor]:

    

    return _choose_qparams_affine(

        None,

        mapping_type.name,

        block_size,

        target_dtype,

        quant_min,

        quant_max,

        eps,

        scale_dtype,

        zero_point_dtype,

        preserve_zero,

        zero_point_domain.name if zero_point_domain is not None else None,

        min_val,

        max_val,

    )





@register_custom_op

def _choose_qparams_affine(

    input: Optional[torch.Tensor],

    mapping_type: str,

    block_size: list[int],

    target_dtype: torch.dtype,

    quant_min: Optional[Union[int, float, bool]] = None,

    quant_max: Optional[Union[int, float, bool]] = None,

    eps: Optional[float] = None,

    scale_dtype: Optional[torch.dtype] = None,

    zero_point_dtype: Optional[torch.dtype] = None,

    preserve_zero: bool = True,

    zero_point_domain: Optional[str] = "INT",

    min_val: Optional[torch.Tensor] = None,

    max_val: Optional[torch.Tensor] = None,

) -> tuple[torch.Tensor, torch.Tensor]:

    

    quant_min, quant_max = _get_and_check_qmin_qmax(target_dtype, quant_min, quant_max)

    assert mapping_type in [

        MappingType.SYMMETRIC.name,

        MappingType.SYMMETRIC_NO_CLIPPING_ERR.name,

        MappingType.ASYMMETRIC.name,

    ], f"Unsupported mapping type: {mapping_type}"

    if target_dtype in FP8_TYPES:

        assert mapping_type == MappingType.SYMMETRIC.name, (

            f"Only symmetric quantization is supported for FP8 types, got {mapping_type}"

        )



    if input is not None:

        if scale_dtype is None:

            scale_dtype = input.dtype

        if zero_point_dtype is None:

            zero_point_dtype = input.dtype

        if eps is None:

            eps = torch.finfo(input.dtype).eps



        assert len(block_size) == input.dim(), (

            f"Got input dim:{input.dim()}, block_size: {block_size}"

        )

        shape_for_reduction, reduction_dims = _get_reduction_params(

            block_size, input.size()

        )

        input = input.view(shape_for_reduction)



        min_val = torch.amin(input, dim=reduction_dims, keepdim=False)

        max_val = torch.amax(input, dim=reduction_dims, keepdim=False)

    else:

        assert min_val is not None and max_val is not None, (

            "Need to provide `min_val` and `max_val` when `input` is None, got: {min_val, max_val}"

        )

        assert min_val.dtype == max_val.dtype, (

            "Expecting `min_val` and `max_val` to have the same dtype, got: {min_val.dtype, max_val.dtype}"

        )



        if scale_dtype is None:

            scale_dtype = min_val.dtype

        if zero_point_dtype is None:

            zero_point_dtype = min_val.dtype

        if eps is None:

            eps = torch.finfo(min_val.dtype).eps



    if preserve_zero:

        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))

        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))

    else:

        min_val_neg = min_val

        max_val_pos = max_val



    if (

        mapping_type == MappingType.SYMMETRIC.name

        or mapping_type == MappingType.SYMMETRIC_NO_CLIPPING_ERR.name

    ):

                

        if mapping_type == MappingType.SYMMETRIC.name:

            max_val_pos = torch.max(-min_val_neg, max_val_pos)

            scale = max_val_pos / (float(quant_max - quant_min) / 2)

        else:

            assert mapping_type == MappingType.SYMMETRIC_NO_CLIPPING_ERR.name

                                                                                                                

                            

                                                                                                           

                                                     

                                                                                   

                                                                                                                       

                           

            smin = min_val_neg / float(quant_min)

            smax = max_val_pos / float(quant_max)

            mask = smin > smax

            scale = torch.where(mask, smin, smax)

               

        if not preserve_zero:

            raise ValueError(

                "preserve_zero == False is not supported for symmetric quantization"

            )

        if (

            zero_point_domain is not None

            and zero_point_domain != ZeroPointDomain.INT.name

        ):

            raise ValueError(

                "zero_point_domain != ZeroPointDomain.INT is not supported for symmetric quantization"

            )

        scale = torch.clamp(scale, min=eps)

        zero_point = torch.full_like(scale, int((quant_max + quant_min + 1) / 2))

    else:

        assert mapping_type == MappingType.ASYMMETRIC.name

        scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)

        scale = torch.clamp(scale, min=eps)

        if zero_point_domain == ZeroPointDomain.NONE.name:

            zero_point = None

        else:

            if preserve_zero:

                zero_point = quant_min - torch.round(min_val_neg / scale)

                zero_point = torch.clamp(zero_point, quant_min, quant_max)

            else:

                assert zero_point_domain == ZeroPointDomain.FLOAT.name, (

                    "if not preserve_zero, zero_point must be in FLOAT domain"

                )

                mid_point = (quant_max + quant_min + 1) / 2

                zero_point = min_val_neg + scale * mid_point



    if zero_point is not None:

        zero_point = zero_point.to(dtype=zero_point_dtype)

    return scale.to(dtype=scale_dtype), zero_point





@torch.no_grad()

def quantize_affine(

    input: torch.Tensor,

    block_size: tuple[int, ...],

    scale: torch.Tensor,

    zero_point: Optional[torch.Tensor],

    output_dtype: torch.dtype,

    quant_min: Optional[Union[int, float]] = None,

    quant_max: Optional[Union[int, float]] = None,

    zero_point_domain: Optional[ZeroPointDomain] = ZeroPointDomain.INT,

) -> torch.Tensor:

    

    return _quantize_affine(

        input,

        block_size,

        scale,

        zero_point,

        output_dtype,

        quant_min,

        quant_max,

        zero_point_domain.name if zero_point_domain is not None else None,

    )





@register_custom_op

def _quantize_affine(

    input: torch.Tensor,

    block_size: list[int],

    scale: torch.Tensor,

    zero_point: Optional[torch.Tensor],

    output_dtype: torch.dtype,

    quant_min: Optional[Union[int, float, bool]] = None,

    quant_max: Optional[Union[int, float, bool]] = None,

    zero_point_domain: Optional[str] = ZeroPointDomain.INT.name,

) -> torch.Tensor:

    

    quant_min, quant_max = _get_and_check_qmin_qmax(output_dtype, quant_min, quant_max)

                                                                                        

                            

    if output_dtype in _SUB_BYTE_UINT_BOUNDS:

        output_dtype = torch.uint8

    return _quantize_affine_no_dtype_cast(

        input,

        block_size,

        scale,

        zero_point,

        quant_min,

        quant_max,

        zero_point_domain,

    ).to(output_dtype)





def _quantize_affine_no_dtype_cast(

    input: torch.Tensor,

    block_size: list[int],

    scale: torch.Tensor,

    zero_point: Optional[torch.Tensor],

    quant_min: Union[int, float],

    quant_max: Union[int, float],

    zero_point_domain: Optional[str] = ZeroPointDomain.INT.name,

) -> torch.Tensor:

    

                       

                                                                               

    assert input.dtype in [

        torch.float32,

        torch.float16,

        torch.bfloat16,

    ], f"Unsupported input dtype: {input.dtype}"

    assert len(block_size) == input.dim(), (

        f"Got input dim:{input.dim()}, block_size: {block_size}"

    )

    shape_for_reduction, reduction_dims = _get_reduction_params(

        block_size, input.size()

    )

    original_shape = input.shape

    input = input.view(shape_for_reduction)

    shape_after_reduction = shape_for_reduction

    for i in reduction_dims:

        shape_after_reduction[i] = 1

    scale = scale.view(shape_after_reduction)

    if zero_point is not None:

        zero_point = zero_point.view(shape_after_reduction)



    if zero_point_domain == ZeroPointDomain.INT.name:

        quant = torch.clamp(

            torch.round(input * (1.0 / scale)) + zero_point, quant_min, quant_max

        )

    elif zero_point_domain == ZeroPointDomain.NONE.name:

        assert zero_point is None, (

            "zero_point should be None when zero_point_domain is NONE"

        )

        quant = torch.clamp(torch.round(input * (1.0 / scale)), quant_min, quant_max)

    elif zero_point_domain is None:

                                                                                                    

        assert zero_point is None, (

            "zero_point should be None when zero_point_domain is None"

        )

        quant = torch.clamp(input * scale.reciprocal(), quant_min, quant_max)

    else:

        assert zero_point_domain == ZeroPointDomain.FLOAT.name

        mid_point = (quant_max + quant_min + 1) / 2

        min_val = zero_point - scale * mid_point

        quant = torch.clamp(

            torch.round((input - min_val) / scale), quant_min, quant_max

        )

    quant = quant.view(original_shape)



    return quant





def dequantize_affine(

    input: torch.Tensor,

    block_size: tuple[int, ...],

    scale: torch.Tensor,

    zero_point: Optional[torch.Tensor],

    input_dtype: torch.dtype,

    quant_min: Optional[Union[int, float]] = None,

    quant_max: Optional[Union[int, float]] = None,

    zero_point_domain: ZeroPointDomain = ZeroPointDomain.INT,

    *,

    output_dtype: torch.dtype = torch.float32,

) -> torch.Tensor:

    

    return _dequantize_affine(

        input,

        block_size,

        scale,

        zero_point,

        input_dtype,

        quant_min,

        quant_max,

        zero_point_domain.name if zero_point_domain is not None else None,

        output_dtype=output_dtype,

    )





@register_custom_op

def _dequantize_affine(

    input: torch.Tensor,

    block_size: list[int],

    scale: torch.Tensor,

    zero_point: Optional[torch.Tensor],

    input_dtype: torch.dtype,

    quant_min: Optional[Union[int, float, bool]] = None,

    quant_max: Optional[Union[int, float, bool]] = None,

    zero_point_domain: Optional[str] = ZeroPointDomain.INT.name,

    output_dtype: torch.dtype = torch.float32,

) -> torch.Tensor:

    

                                                                               

    if input_dtype not in _SUB_BYTE_UINT_BOUNDS:

        assert input.dtype == input_dtype, (

            f"Expected: {input_dtype}, got: {input.dtype}"

        )

    assert output_dtype in [

        torch.float32,

        torch.float16,

        torch.bfloat16,

    ], f"Unsupported output dtype: {output_dtype}"

    quant_min, quant_max = _get_and_check_qmin_qmax(input_dtype, quant_min, quant_max)

    return _dequantize_affine_no_dtype_check(

        input,

        block_size,

        scale,

        zero_point,

        quant_min,

        quant_max,

        zero_point_domain,

        output_dtype,

    )





def _dequantize_affine_no_dtype_check(

    input: torch.Tensor,

    block_size: list[int],

    scale: torch.Tensor,

    zero_point: Optional[torch.Tensor],

    quant_min: Union[int, float],

    quant_max: Union[int, float],

    zero_point_domain: Optional[str] = ZeroPointDomain.INT.name,

    output_dtype: torch.dtype = torch.float32,

) -> torch.Tensor:

    

    assert len(block_size) == input.dim(), (

        f"Got input dim:{input.dim()}, block_size: {block_size}"

    )

    shape_for_reduction, reduction_dims = _get_reduction_params(

        block_size, input.size()

    )

    original_shape = input.shape

    input = input.view(shape_for_reduction)

    shape_after_reduction = shape_for_reduction

    for i in reduction_dims:

        shape_after_reduction[i] = 1

    scale = scale.view(shape_after_reduction)



    if zero_point is not None:

        zero_point = zero_point.view(shape_after_reduction)



    if zero_point_domain == ZeroPointDomain.INT.name:

                                                      

                                          

        dequant = input.to(torch.int32, copy=True)

        if zero_point is not None:

            dequant = dequant - zero_point.to(torch.int32)

        dequant = dequant.to(output_dtype)

        dequant = dequant * scale

    elif zero_point_domain == ZeroPointDomain.NONE.name:

        assert zero_point is None, (

            "zero_point should be None when zero_point_domain is NONE"

        )

        dequant = input.to(output_dtype)

        dequant = dequant * scale

    elif zero_point_domain is None:

                                                                                                      

        assert zero_point is None, (

            "zero_point should be None when zero_point_domain is None"

        )

        assert _is_float8_type(input.dtype), (

            f"dequantiztion with no zero point domain is only supported with FP8 types, got {input.dtype}"

        )

        dequant = input.to(output_dtype)

        dequant = dequant * scale

    else:

        assert zero_point_domain == ZeroPointDomain.FLOAT.name, (

            f"Unexpected zero point domain: {zero_point_domain}"

        )

                                                                                                                    

        mid_point = (quant_max + quant_min + 1) / 2

                                                                      

        dequant = input - mid_point

        dequant = dequant.to(output_dtype)

        dequant *= scale

        if zero_point is not None:

            dequant += zero_point



    return dequant.view(original_shape).to(output_dtype)





class AffineQuantizedMinMaxObserver(AffineQuantizedObserverBase):

    def forward(self, input: torch.Tensor):

        if input.numel() == 0:

            return input



        input_detached = input.detach()

        self.original_dtype = input_detached.dtype

        assert self.granularity is not None, "granularity is None"

        self.block_size = get_block_size(input_detached.shape, self.granularity)



        shape_for_reduction, reduction_dims = _get_reduction_params(

            self.block_size, input_detached.size()

        )

        input_detached = input_detached.view(shape_for_reduction)

        min_val = torch.amin(input_detached, dim=reduction_dims, keepdim=False)

        max_val = torch.amax(input_detached, dim=reduction_dims, keepdim=False)

        if not hasattr(self, "min_val") or not hasattr(self, "max_val"):

            self.min_val = min_val

            self.max_val = max_val

        else:

            assert self.min_val.shape == min_val.shape, (

                f"Can't update existing min_val - shape mismatch, self.min_val:{self.min_val.shape} != min_val:{min_val.shape}"

            )

            assert self.max_val.shape == max_val.shape, (

                f"Can't update existing max_val - shape mismatch, self.max_val {self.max_val.shape} != max_val:{max_val.shape}"

            )

            min_val = torch.min(self.min_val, min_val)

            max_val = torch.max(self.max_val, max_val)

            self.min_val.copy_(min_val)

            self.max_val.copy_(max_val)

                                  

        return input



    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:

        assert hasattr(self, "min_val") and hasattr(self, "max_val"), (

            "Expecting the observer has min_val and max_val, please run the observer before calling calculate_qparams"

        )

        return choose_qparams_affine_with_min_max(

            self.min_val,

            self.max_val,

            self.mapping_type,

            [],                                                                   

            self.target_dtype,

            self.quant_min,

            self.quant_max,

            self.eps,

            self.scale_dtype,

            self.zero_point_dtype,

            self.preserve_zero,

            self.zero_point_domain,

        )





class AffineQuantizedMovingAverageMinMaxObserver(AffineQuantizedObserverBase):

    def __init__(

        self,

        mapping_type: MappingType,

        target_dtype: torch.dtype,

        granularity: Granularity,

        averaging_constant=0.01,

        quant_min: Optional[int] = None,

        quant_max: Optional[int] = None,

        eps: Optional[float] = None,

        is_dynamic=False,

        scale_dtype: Optional[torch.dtype] = None,

        zero_point_dtype: Optional[torch.dtype] = None,

        preserve_zero: bool = True,

        zero_point_domain: Optional[ZeroPointDomain] = ZeroPointDomain.INT,

                                                       

        **kwargs,

    ):

        self.is_dynamic = is_dynamic

        self.averaging_constant = averaging_constant

        if is_dynamic and self.averaging_constant != 1:

            raise NotImplementedError(

                "MovingAverageMinMaxObserver doesn't support dynamic quantization for "

                f"averaging constant of {self.averaging_constant}"

            )



        super().__init__(

            mapping_type=mapping_type,

            target_dtype=target_dtype,

            granularity=granularity,

            quant_min=quant_min,

            quant_max=quant_max,

            eps=eps,

            scale_dtype=scale_dtype,

            zero_point_dtype=zero_point_dtype,

            preserve_zero=preserve_zero,

            zero_point_domain=zero_point_domain,

        )



    def forward(self, input: torch.Tensor):

        if input.numel() == 0:

            return input



        input_detached = input.detach()

        self.original_dtype = input_detached.dtype

        assert self.granularity is not None, "granularity is None"

        self.block_size = get_block_size(input_detached.shape, self.granularity)



        shape_for_reduction, reduction_dims = _get_reduction_params(

            self.block_size, input_detached.size()

        )

        input_detached = input_detached.view(shape_for_reduction)

        min_val = torch.amin(input_detached, dim=reduction_dims, keepdim=False)

        max_val = torch.amax(input_detached, dim=reduction_dims, keepdim=False)

        if not hasattr(self, "min_val") or not hasattr(self, "max_val"):

            self.min_val = min_val

            self.max_val = max_val

        else:

            assert self.min_val.shape == min_val.shape, (

                f"Can't update existing min_val - shape mismatch, self.min_val:{self.min_val.shape} != min_val:{min_val.shape}"

            )

            assert self.max_val.shape == max_val.shape, (

                f"Can't update existing max_val - shape mismatch, self.max_val {self.max_val.shape} != max_val:{max_val.shape}"

            )

            min_val = self.min_val + self.averaging_constant * (min_val - self.min_val)

            max_val = self.max_val + self.averaging_constant * (max_val - self.max_val)

            self.min_val.copy_(min_val)

            self.max_val.copy_(max_val)



                                  

        return input



    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:

        assert hasattr(self, "min_val") and hasattr(self, "max_val"), (

            "Expecting the observer has min_val and max_val, please run the observer before calling calculate_qparams"

        )



        return choose_qparams_affine_with_min_max(

            self.min_val,

            self.max_val,

            self.mapping_type,

            [],                                                                   

            self.target_dtype,

            self.quant_min,

            self.quant_max,

            self.eps,

            self.scale_dtype,

            self.zero_point_dtype,

            self.preserve_zero,

            self.zero_point_domain,

        )





class AffineQuantizedPlaceholderObserver(AffineQuantizedObserverBase):

    def __init__(

        self,

        mapping_type: MappingType,

        target_dtype: torch.dtype,

        granularity: Granularity,

        quant_min: Optional[int] = None,

        quant_max: Optional[int] = None,

        eps: Optional[float] = None,

        is_dynamic=False,

        scale_dtype: Optional[torch.dtype] = None,

        zero_point_dtype: Optional[torch.dtype] = None,

        preserve_zero: bool = True,

        zero_point_domain: Optional[ZeroPointDomain] = ZeroPointDomain.INT,

                                                       

        **kwargs,

    ):

        self.is_dynamic = is_dynamic



        super().__init__(

            mapping_type=mapping_type,

            target_dtype=target_dtype,

            granularity=granularity,

            quant_min=quant_min,

            quant_max=quant_max,

            eps=eps,

            scale_dtype=scale_dtype,

            zero_point_dtype=zero_point_dtype,

            preserve_zero=preserve_zero,

            zero_point_domain=zero_point_domain,

        )



    def forward(self, input):

        self.block_size = get_block_size(input.shape, self.granularity)

        self.original_dtype = input.dtype

        return input



    def calculate_qparams(self):

        raise Exception(                

            "calculate_qparams should not be called for PlaceholderObserver"

        )

