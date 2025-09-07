                          

"""
CuteDSL-specific operation overrides for pointwise operations.

This module provides CuteDSL implementations of common operations used in
template kernels, particularly for flex attention modifications.
"""



import math

from typing import Optional, Union



import sympy



import torch

from torch._inductor.codegen.common import CSEVariable, OpOverrides

from torch._inductor.virtualized import OpsValue, V

from torch.utils._sympy.value_ranges import ValueRanges





CuteDSLArg = Union[CSEVariable, str]





def upcast_compute_type(dtype: torch.dtype) -> torch.dtype:

    

    if dtype in (torch.float16, torch.bfloat16):

        return torch.float32

    return dtype





class CuteDSLOpOverrides(OpOverrides):

    



    TORCH_TO_CUTE_DTYPE = {

        torch.float16: "cutlass.Float16",

        torch.bfloat16: "cutlass.BFloat16",

        torch.float32: "cutlass.Float32",

        torch.float64: "cutlass.Float64",

        torch.int8: "cutlass.Int8",

        torch.int16: "cutlass.Int16",

        torch.int32: "cutlass.Int32",

        torch.int64: "cutlass.Int64",

        torch.bool: "cutlass.Boolean",

        torch.float8_e4m3fn: "cutlass.Float8E4M3FN",

        torch.float8_e5m2: "cutlass.Float8E5M2",

    }



                    

    LOG2_E = 1.4426950408889634                                                    



    @staticmethod

    def _ensure_tensor_ssa(arg: CuteDSLArg, template_tensor: CuteDSLArg) -> str:

        

        if isinstance(arg, CSEVariable):

            return str(arg)



        if isinstance(arg, OpsValue) and isinstance(arg.value, CSEVariable):

            return str(arg.value)



        if isinstance(template_tensor, CSEVariable):

            return f"cute.full_like({template_tensor}, {arg})"



        return str(arg)



    @staticmethod

    def _extract_dtype_and_bounds(

        *args: CuteDSLArg,

    ) -> tuple[Optional[torch.dtype], ValueRanges[sympy.Expr]]:

        

        for arg in args:

            if isinstance(arg, CSEVariable):

                return arg.dtype, arg.bounds

        return None, ValueRanges.unknown()



    @staticmethod

    def _apply_binary_op(a: CuteDSLArg, b: CuteDSLArg, op_format: str) -> CuteDSLArg:

        

        tensor_arg = (

            a

            if isinstance(a, CSEVariable)

            else b

            if isinstance(b, CSEVariable)

            else None

        )

        if tensor_arg is not None:

            a_ssa = CuteDSLOpOverrides._ensure_tensor_ssa(a, tensor_arg)

            b_ssa = CuteDSLOpOverrides._ensure_tensor_ssa(b, tensor_arg)

            result_expr = op_format.format(a=a_ssa, b=b_ssa)



            dtype, bounds = CuteDSLOpOverrides._extract_dtype_and_bounds(a, b)



                                                                            

            return V.kernel.cse.generate(

                V.kernel.body, result_expr, bounds=bounds, dtype=dtype

            )



        return op_format.format(a=a, b=b)



    @staticmethod

    def _apply_unary_op(x: CuteDSLArg, op_format: str) -> CuteDSLArg:

        

        if isinstance(x, CSEVariable):

            result_expr = op_format.format(x=str(x))

            return V.kernel.cse.generate(

                V.kernel.body, result_expr, bounds=x.bounds, dtype=x.dtype

            )



        return op_format.format(x=x)



    @staticmethod

    def constant(value: Union[bool, float, int], dtype: torch.dtype) -> str:

        

        if value == float("-inf"):

            return "float('-inf')"

        elif value == float("inf"):

            return "float('inf')"

        elif math.isnan(value):

            return "float('nan')"

        return repr(value)



    @staticmethod

    def add(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} + {b})")



    @staticmethod

    def mul(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} * {b})")



    @staticmethod

    def sub(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} - {b})")



    @staticmethod

    def truediv(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} / {b})")



    @staticmethod

    def mod(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} % {b})")



    @staticmethod

    def remainder(a, b):

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} % {b})")



    @staticmethod

    def exp(x: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(

            x, f"cute.math.exp2({ x}  * {CuteDSLOpOverrides.LOG2_E})"

        )



    @staticmethod

    def sqrt(x: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.sqrt({x})")



    @staticmethod

    def log(x: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.log({x})")



    @staticmethod

    def cos(x: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.cos({x})")



    @staticmethod

    def sin(x: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.sin({x})")



    @staticmethod

    def erf(x: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.erf({x})")



    @staticmethod

    def maximum(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        raise NotImplementedError("TODO: maximum is not supported yet for TensorSSA")



    @staticmethod

    def minimum(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        raise NotImplementedError("TODO: minimum is not supported yet for TensorSSA")



    @staticmethod

    def where(

        condition: CuteDSLArg,

        a: CuteDSLArg,

        b: CuteDSLArg,

    ) -> CuteDSLArg:

        

                                                                 

                                                                          

        tensor_arg = (

            a

            if isinstance(a, CSEVariable)

            else (

                b

                if isinstance(b, CSEVariable)

                else condition

                if isinstance(condition, CSEVariable)

                else None

            )

        )



        if tensor_arg is not None:

            a_ssa = CuteDSLOpOverrides._ensure_tensor_ssa(a, tensor_arg)

            b_ssa = CuteDSLOpOverrides._ensure_tensor_ssa(b, tensor_arg)

            result_expr = f"cute.where({condition}, {a_ssa}, {b_ssa})"



            dtype, bounds = CuteDSLOpOverrides._extract_dtype_and_bounds(

                a, b, condition

            )



            return V.kernel.cse.generate(

                V.kernel.body, result_expr, bounds=bounds, dtype=dtype

            )



        return f"cute.where({condition}, {a}, {b})"



    @staticmethod

    def pow(a: CuteDSLArg, b: CuteDSLArg):

        return CuteDSLOpOverrides._apply_binary_op(a, b, "({a} ** {b})")



    @staticmethod

    def abs(x: CuteDSLArg) -> CuteDSLArg:

        

        if isinstance(x, CSEVariable):

            x_dtype = x.dtype

        elif isinstance(x, OpsValue) and isinstance(x.value, CSEVariable):

            x_dtype = x.value.dtype

        else:

            x_dtype = torch.float32



        abs_op = (

            "mlir_math.absf"

            if x_dtype in (torch.float16, torch.bfloat16, torch.float32)

            else "mlir_math.absi"

        )

        return CuteDSLOpOverrides._apply_unary_op(

            x, f"cute.TensorSSA({abs_op}({ x} ), { x} .shape, { x} .dtype)"

        )



    @staticmethod

    def neg(x: CuteDSLArg) -> CuteDSLArg:

        

                                                                 

        return CuteDSLOpOverrides._apply_unary_op(

            x, "cute.TensorSSA(-{x}, {x}.shape, {x}.dtype)"

        )



    @staticmethod

    def to_dtype(

        x: CuteDSLArg, dtype: torch.dtype, src_dtype=None, use_compute_types=True

    ) -> CuteDSLArg:

        

                                                                  

        dtype = upcast_compute_type(dtype)



        cute_type = CuteDSLOpOverrides.TORCH_TO_CUTE_DTYPE.get(dtype)

        if cute_type is None:

            raise NotImplementedError(

                f"CuteDSL dtype cast not implemented for torch dtype: {dtype}"

            )



        if isinstance(x, CSEVariable):

            result_expr = f"{str(x)}.to({cute_type})"

            return V.kernel.cse.generate(

                V.kernel.body, result_expr, bounds=x.bounds, dtype=dtype

            )



        return f"{x}.to({cute_type})"



    @staticmethod

    def tanh(x0: CuteDSLArg) -> CuteDSLArg:

        

        return CuteDSLOpOverrides._apply_unary_op(x0, "cute.math.tanh({x})")



                        

    @staticmethod

    def logical_and(x0: CuteDSLArg, x1: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(x0, x1, "({a} and {b})")



    @staticmethod

    def logical_or(x0: CuteDSLArg, x1: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(x0, x1, "({a} or {b})")



    @staticmethod

    def logical_not(a):

        

        return CuteDSLOpOverrides._apply_unary_op(a, "({x} == 0)")



                           

    @staticmethod

    def eq(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "operator.eq({a}, {b})")



    @staticmethod

    def ne(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "operator.ne({a}, {b})")



    @staticmethod

    def lt(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "operator.lt({a}, {b})")



    @staticmethod

    def le(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "operator.le({a}, {b})")



    @staticmethod

    def gt(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "operator.gt({a}, {b})")



    @staticmethod

    def ge(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:

        return CuteDSLOpOverrides._apply_binary_op(a, b, "operator.ge({a}, {b})")

