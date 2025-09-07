                            

                    

"""Test op correctness by comparing with PyTorch results.

## Usage

1. Set the env var CATCH_ORT_SEGFAULT to catch segfaults from ONNX Runtime.

## How to add a new operator test

This test use PyTorch's OpInfo mechanism to generate test cases for each operator.
You may find all OpInfos in https://github.com/pytorch/pytorch/blob/7ec0d6f006fdd2c9b978dc6aa4923144684a3f51/torch/testing/_internal/common_methods_invocations.py#L8804

1. To enable test cases for an operator
    Add a `TorchLibOpInfo` entry to `TORCH_LIB_OPINFO` in `ops_test_data.py`.
    Specify `complex` if the function is designed for complex inputs.

    The `op_info_name` in `TorchLibOpInfo` needs to be unique in the TORCH_LIB_OPINFO
    list, but complex=True ops can share the same name with non-complex ops
    because they are tested separately.

2. Add `.skip` and/or `.xfail` to skip or xfail tests.
    Prefer xfail over skip when possible because that allows us to monitor the behavior
    and update the test will it passes.

    2a. If a test is now failing because of xpass, because some previous errors
    are now fixed, removed the corresponding xfail.

3. If sample inputs of the OpInfo needs to be adjusted to fit the aten signature, create an input
wrangler function. See `_mean_input_wrangler` for an example.

4. To test different ONNX functions that are registered as overloads of the same
    op, use `ops_test_common.duplicate_opinfo` to create new OpInfo with new names and map each
    to one overload.
"""



from __future__ import annotations



import copy

import dataclasses

import functools

from typing import Any, Callable, Optional, TYPE_CHECKING

from typing_extensions import Self



import numpy as np

import ops_test_common



import torch

from torch.onnx._internal.exporter._torchlib.ops import core as core_ops, nn as nn_ops

from torch.testing._internal import common_methods_invocations

from torch.testing._internal.opinfo import definitions as opinfo_definitions





if TYPE_CHECKING:

    from collections.abc import Collection





                                      

OPS_DB = copy.deepcopy(common_methods_invocations.op_db)



                                                     

OPS_DB.extend(opinfo_definitions.signal.op_db)





@dataclasses.dataclass

class TorchLibOpInfo:

    



                                         

    op_info_name: str

                                        

    op: Callable[..., Any]

                                                                               

    input_wrangler: Optional[

        Callable[[list[Any], dict[str, Any]], tuple[list[Any], dict[str, Any]]]

    ] = None

                                         

    nondeterministic: bool = False

                                                             

                                                                                          

                                                                     

    compare_shape_only_for_output: tuple[int, ...] = ()

                                                         

    complex: bool = False

                                                                  

                                                                                

                                                                                  

                                                                                  

                                                                                 

    opset_introduced: int = 18

                                                                                          

                                    

                                                

    tolerance: dict[torch.dtype, tuple[float, float]] = dataclasses.field(

        default_factory=dict

    )

                                                          

    skips_or_fails: list[ops_test_common.DecorateMeta] = dataclasses.field(

        default_factory=list

    )



    def get_tolerance(self, dtype: torch.dtype) -> tuple[float | None, float | None]:

        

        if (tolerance := self.tolerance.get(dtype)) is not None:

            return tolerance



                                                  

                                                      

        return (None, None)



    def skip(

        self,

        variant_name: str = "",

        *,

        reason: str,

        dtypes: Optional[Collection[torch.dtype]] = None,

        device_type: Optional[str] = None,

        matcher: Optional[Callable[[Any], Any]] = None,

        enabled_if: bool = True,

        test_class_name: Optional[str] = None,

    ) -> Self:

        

        self.skips_or_fails.append(

            ops_test_common.skip(

                self.op_info_name,

                variant_name,

                reason=reason,

                dtypes=dtypes,

                device_type=device_type,

                matcher=matcher,

                enabled_if=enabled_if,

                test_class_name=test_class_name,

            )

        )

        return self



    def xfail(

        self,

        variant_name: str = "",

        *,

        reason: str,

        dtypes: Optional[Collection[torch.dtype]] = None,

        device_type: Optional[str] = None,

        matcher: Optional[Callable[[Any], Any]] = None,

        enabled_if: bool = True,

        test_class_name: Optional[str] = None,

    ) -> Self:

        

        self.skips_or_fails.append(

            ops_test_common.xfail(

                self.op_info_name,

                variant_name,

                reason=reason,

                dtypes=dtypes,

                device_type=device_type,

                matcher=matcher,

                enabled_if=enabled_if,

                test_class_name=test_class_name,

            )

        )

        return self





                                                                                





def _amin_amax_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if "dim" not in kwargs:

                                                         

        kwargs["dim"] = np.array([], dtype=np.int64)

    else:

                                      

        kwargs["dim"] = np.array(kwargs["dim"], dtype=np.int64).reshape((-1,))

    return args, kwargs





def _avg_pool_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if "dim" not in kwargs:

        if len(args) > 6:

            kwargs["divisor_override"] = args.pop(6)

        if len(args) > 5:

            kwargs["count_include_pad"] = args.pop(5)

        if len(args) > 4:

            kwargs["ceil_mode"] = args.pop(4)

        if len(args) > 3:

            padding = args.pop(3)

            if isinstance(padding, np.ndarray):

                                                                                                         

                padding = padding.tolist()

            kwargs["padding"] = padding

        if len(args) > 2:

            stride = args.pop(2)

            if isinstance(stride, np.ndarray):

                stride = stride.tolist()

            kwargs["stride"] = stride

        kernel_size = args.pop(1)

        if isinstance(kernel_size, np.ndarray):

            kernel_size = kernel_size.tolist()

        kwargs["kernel_size"] = kernel_size

    return args, kwargs





def _cross_entropy_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if "reduction" in kwargs:

        reduction_vals = ["none", "mean", "sum"]

        value = kwargs["reduction"]

        idx = reduction_vals.index(value)

        kwargs["reduction"] = idx

    return args, kwargs





def _dropout_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if "training" in kwargs:

        kwargs["train"] = kwargs["training"]

        kwargs.pop("training")

    return args, kwargs





def _einsum_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                                                                                

    return [args[1], args[0]], kwargs





def _embedding_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    

    kwargs.pop("max_norm", None)

    kwargs.pop("norm_type", None)

    return args, kwargs





def _empty_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    

    kwargs.pop("requires_grad", None)

    return args, kwargs





def _grid_sample_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                                             

    inter_mode_options = {"bilinear": 0, "nearest": 1, "bicubic": 2}

    padding_mode_options = {"zeros": 0, "border": 1, "reflection": 2}

    args.append(inter_mode_options[kwargs["mode"]])

    args.append(padding_mode_options[kwargs["padding_mode"]])

    args.append(kwargs["align_corners"])

    kwargs.clear()

    return args, kwargs





def _im2col_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                                                                        

    if len(args) == 5:

                       

        stride = args.pop()

        if isinstance(stride, np.ndarray):                               

            stride = stride.tolist()

        kwargs["stride"] = stride

                        

        padding = args.pop()

        if isinstance(padding, np.ndarray):                                

            padding = padding.tolist()

        kwargs["padding"] = padding

                         

        dilation = args.pop()

        if isinstance(dilation, np.ndarray):                                 

            dilation = dilation.tolist()

        kwargs["dilation"] = dilation

                        

    kernel_size = args.pop()

    if isinstance(kernel_size, np.ndarray):                                    

        kernel_size = kernel_size.tolist()

    kwargs["kernel_size"] = kernel_size



    return args, kwargs





def _index_put_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    args[1] = [np.array(elem) for elem in args[1]]

    return args, kwargs





def _max_pool_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                                                                      

    kwargs.pop("return_indices", None)

    return args, kwargs





def _mean_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                             

    if "dim" in kwargs:

        kwargs["dim"] = np.array(kwargs["dim"], dtype=np.int64)

    return args, kwargs





def _mse_loss_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if "reduction" in kwargs:

        reduction_vals = ["none", "mean", "sum"]                      

        value = kwargs["reduction"]

        idx = reduction_vals.index(value)

        kwargs["reduction"] = idx

    return args, kwargs





def _nll_loss_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if "reduction" in kwargs:

                                                                          

        reduction_vals = ["none", "mean", "sum"]

        value = kwargs["reduction"]

        kwargs["reduction"] = reduction_vals.index(value)

    return args, kwargs





def _nonzero_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    kwargs.pop("as_tuple", None)

    return args, kwargs





def _reflection_pad2d_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    args.pop(2)                        

    return args, kwargs





def _replication_pad2d_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    args.pop(2)                          

    return args, kwargs





def _replication_pad3d_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    args.pop(2)                          

    return args, kwargs





def _roll_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if len(args) >= 3:

        if isinstance(args[2], np.ndarray):                             

                                                                     

            dims = args.pop(2)

            kwargs["dims"] = dims.tolist()

        elif isinstance(args[2], int):                             

            dims = args.pop(2)

            kwargs["dims"] = []

            kwargs["dims"].append(dims)

    if len(args) >= 2:

        if isinstance(args[1], np.ndarray):                              

            shifts = args.pop(1)

            kwargs["shifts"] = shifts.tolist()

        elif isinstance(args[1], int):

            shifts = args.pop(1)

            kwargs["shifts"] = []

            kwargs["shifts"].append(shifts)

    return args, kwargs





def _scalar_tensor_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    kwargs.pop("requires_grad", None)

    return args, kwargs





def _scatter_reduce_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                                                                                               

    kwargs["reduce"] = args.pop(4)

    return args, kwargs





def _sum_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    if kwargs.get("dim") is not None:

        kwargs["dim"] = np.array(kwargs["dim"], dtype=np.int64)

    return args, kwargs





def _unflatten_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

    args[1] = np.array(args[1], dtype=np.int64)

    return args, kwargs





def _where_input_wrangler(

    args: list[Any], kwargs: dict[str, Any]

) -> tuple[list[Any], dict[str, Any]]:

                                                        

                               

    args[0], args[1] = args[1], args[0]

    return args, kwargs





                                                                     

                                                                                        

TESTED_TORCHLIB_OPS: tuple[TorchLibOpInfo, ...] = (

    TorchLibOpInfo("abs", core_ops.aten_abs),

    TorchLibOpInfo("abs", core_ops.aten_abs_complex, complex=True),

    TorchLibOpInfo("add", core_ops.aten_add, tolerance={torch.float16: (1e-3, 1e-3)}),

    TorchLibOpInfo("add", core_ops.aten_add_complex, complex=True),

    TorchLibOpInfo("gelu_op20", nn_ops.aten_gelu_opset20, opset_introduced=20),

)





ops_test_common.duplicate_opinfo(OPS_DB, "all", ("all_dim", "all_dims"))

ops_test_common.duplicate_opinfo(OPS_DB, "any", ("any_dim", "any_dims"))

ops_test_common.duplicate_opinfo(

    OPS_DB, "arange", ("arange_start", "arange_start_step")

)

ops_test_common.duplicate_opinfo(OPS_DB, "atleast_1d", ("atleast_1d_Sequence",))

ops_test_common.duplicate_opinfo(OPS_DB, "atleast_2d", ("atleast_2d_Sequence",))

ops_test_common.duplicate_opinfo(OPS_DB, "atleast_3d", ("atleast_3d_Sequence",))

ops_test_common.duplicate_opinfo(

    OPS_DB,

    "bitwise_left_shift",

    (

        "bitwise_left_shift_int8",

        "bitwise_left_shift_int16",

        "bitwise_left_shift_int32",

        "bitwise_left_shift_int64",

    ),

)

ops_test_common.duplicate_opinfo(

    OPS_DB,

    "bitwise_right_shift",

    (

        "bitwise_right_shift_int8",

        "bitwise_right_shift_int16",

        "bitwise_right_shift_int32",

        "bitwise_right_shift_int64",

    ),

)

ops_test_common.duplicate_opinfo(OPS_DB, "cat", ("concat", "concatenate"))

ops_test_common.duplicate_opinfo(OPS_DB, "clone", ("lift_fresh_copy",))

ops_test_common.duplicate_opinfo(OPS_DB, "diagonal", ("diagonal_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "div", ("div_mode", "div_mode_int"))

ops_test_common.duplicate_opinfo(OPS_DB, "ge", ("ge_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "gt", ("gt_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "index_put", ("index_put_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "le", ("le_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "lt", ("lt_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "max", ("max_dim",))

ops_test_common.duplicate_opinfo(OPS_DB, "maximum", ("maximum_bool",))

ops_test_common.duplicate_opinfo(OPS_DB, "mean", ("mean_dim",))

ops_test_common.duplicate_opinfo(OPS_DB, "min", ("min_dim",))

ops_test_common.duplicate_opinfo(OPS_DB, "minimum", ("minimum_bool",))

ops_test_common.duplicate_opinfo(

    OPS_DB,

    "nn.functional.pad",

    (

        "nn.functional.reflection_pad2d",

        "nn.functional.replication_pad2d",

        "nn.functional.replication_pad3d",

    ),

)

ops_test_common.duplicate_opinfo(OPS_DB, "nn.functional.gelu", ("gelu_op20",))

ops_test_common.duplicate_opinfo(

    OPS_DB,

    "nn.functional.scaled_dot_product_attention",

    ("nn.functional.scaled_dot_product_attention_bool_mask",),

)

ops_test_common.duplicate_opinfo(

    OPS_DB,

    "nn.functional.celu",

    ("nn.functional.celu_type_promoted",),

)

ops_test_common.duplicate_opinfo(

    OPS_DB, "ops.aten._log_softmax", ("ops.aten._log_softmax_half",)

)

ops_test_common.duplicate_opinfo(

    OPS_DB, "ops.aten._softmax", ("ops.aten._softmax_half",)

)

ops_test_common.duplicate_opinfo(OPS_DB, "prod", ("prod_dim_int",))

ops_test_common.duplicate_opinfo(OPS_DB, "round", ("round_decimals",))

ops_test_common.duplicate_opinfo(OPS_DB, "squeeze", ("squeeze_dim",))

ops_test_common.duplicate_opinfo(OPS_DB, "view_as_complex", ("view_as_complex_copy",))

ops_test_common.duplicate_opinfo(OPS_DB, "view_as_real", ("view_as_real_copy",))



                      





                                                                   

NONDETERMINISTIC_OPS: frozenset[str] = frozenset(

    info.op_info_name for info in TESTED_TORCHLIB_OPS if info.nondeterministic

)



COMPARE_SHAPE_ONLY_OPS: dict[

    str,

    set,

] = {

    info.op_info_name: set(info.compare_shape_only_for_output)

    for info in TESTED_TORCHLIB_OPS

}



TORCHLIB_OPINFO_MAPPING: dict[

    str,

    TorchLibOpInfo,

] = {info.op_info_name: info for info in TESTED_TORCHLIB_OPS if not info.complex}



TESTED_OPS = frozenset(TORCHLIB_OPINFO_MAPPING)



EXPECTED_SKIPS_OR_FAILS: tuple[ops_test_common.DecorateMeta, ...] = tuple(

    functools.reduce(

                          

        lambda a, b: [*a, *b],

        [

            [meta for meta in info.skips_or_fails if meta.matcher is None]

            for info in TESTED_TORCHLIB_OPS

        ],

    )

)



SKIP_XFAIL_SUBTESTS: tuple[ops_test_common.DecorateMeta, ...] = tuple(

    functools.reduce(

                          

        lambda a, b: [*a, *b],

        [

            [meta for meta in info.skips_or_fails if meta.matcher is not None]

            for info in TESTED_TORCHLIB_OPS

        ],

    )

)



                                   

COMPLEX_FUNCTION_MAPPING: dict[

    str,

    TorchLibOpInfo,

] = {info.op_info_name: info for info in TESTED_TORCHLIB_OPS if info.complex}





                                                                                                         

PRIMS_OPS_WITH_OP_INFO = (

    "abs",

    "acos",

    "acosh",

    "add",

    "amax",

    "amin",

    "as_strided",

    "as_strided_scatter",

    "asin",

    "asinh",

    "atan",

    "atan2",

    "atanh",

    "bitwise_and",

    "bitwise_not",

    "bitwise_or",

    "bitwise_xor",

    "cat",

    "ceil",

    "clone",

    "conj",

    "conj_physical",

    "cos",

    "cosh",

    "digamma",

    "div",

    "empty",

    "eq",

    "erf",

    "erfc",

    "exp",

    "exp2",

    "expm1",

    "fill",

    "floor",

    "fmax",

    "fmin",

    "fmod",

    "full",

    "full_like",

    "gcd",

    "ge",

    "gt",

    "hypot",

    "igamma",

    "igammac",

    "imag",

    "isfinite",

    "le",

    "lgamma",

    "log",

    "log10",

    "log1p",

    "log2",

    "lt",

    "maximum",

    "minimum",

    "mul",

    "ne",

    "neg",

    "nextafter",

    "normal",

    "pow",

    "prod",

    "real",

    "reciprocal",

    "remainder",

    "reshape",

    "round",

    "rsqrt",

    "scalar_tensor",

    "sign",

    "signbit",

    "sin",

    "sinh",

    "sqrt",

    "squeeze",

    "sub",

    "sum",

    "svd",

    "tan",

    "tanh",

    "transpose",

    "trunc",

    "uniform",

    "where",

)



for op in PRIMS_OPS_WITH_OP_INFO:

                                                                                                      

    ops_test_common.duplicate_opinfo_for_prims(OPS_DB, op)



                                                                             

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "i0", "bessel_i0")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.bessel_j0", "bessel_j0")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.bessel_j1", "bessel_j1")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.erfcx", "erfcx")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.i0e", "bessel_i0e")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.i1", "bessel_i1")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.i1e", "bessel_i1e")

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.ndtri", "ndtri")

ops_test_common.duplicate_opinfo_for_prims(

    OPS_DB, "special.spherical_bessel_j0", "spherical_bessel_j0"

)

ops_test_common.duplicate_opinfo_for_prims(OPS_DB, "special.zeta", "zeta")



OP_WITH_SKIPPED_XFAIL_SUBTESTS = frozenset(meta.op_name for meta in SKIP_XFAIL_SUBTESTS)

ALL_OPS_IN_DB = frozenset(op_info.name for op_info in OPS_DB)

                                                             

assert TESTED_OPS.issubset(ALL_OPS_IN_DB), f"{TESTED_OPS - ALL_OPS_IN_DB} not in OPS_DB"

assert NONDETERMINISTIC_OPS.issubset(TESTED_OPS), (

    f"{NONDETERMINISTIC_OPS - TESTED_OPS} not in TESTED_OPS"

)

