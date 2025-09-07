                          

from __future__ import annotations



import inspect

import itertools

import re

import warnings

from io import StringIO

from typing import Any, Callable, Generic, Literal, NamedTuple, Optional, TypeVar, Union

from unittest.mock import patch



import sympy



import torch

import torch.utils._pytree as pytree



from ..utils._ordered_set import OrderedSet

from .utils import IndentedBuffer, reduction_num_outputs, sympy_index_symbol, sympy_str





T = TypeVar("T")

StoreMode = Optional[Literal["atomic_add"]]

ReductionType = Literal[

    "argmax",

    "argmin",

    "welford_reduce",

    "welford_combine",

    "any",

    "max",

    "min",

    "prod",

    "sum",

    "xor_sum",

    "online_softmax_reduce",

]





def _arg_str(a: object) -> str:

    if isinstance(a, sympy.Expr):

        return sympy_str(a)

    return str(a)





                                                                                      

class OpsHandler(Generic[T]):

    



    def constant(self, value: Union[bool, float, int], dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def load_seed(self, name: str, offset: T) -> T:

        

        raise NotImplementedError



    def rand(self, seed: T, offset: T) -> T:

        

        raise NotImplementedError



    def randn(self, seed: T, offset: T) -> T:

        

        raise NotImplementedError



    def randint64(self, seed: T, offset: T, low: T, high: T) -> T:

        

        raise NotImplementedError



    def masked(self, mask: T, body: Callable[[], T], other: T) -> T:

        

        raise NotImplementedError



    def where(self, condition: T, input: T, other: T) -> T:

        

        raise NotImplementedError



    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def to_dtype(

        self,

        x: T,

        dtype: torch.dtype,

        src_dtype: Optional[torch.dtype] = None,

        use_compute_types: bool = True,

    ) -> T:

        

        raise NotImplementedError



    def trunc_to_int(self, x: T, dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def ceil_to_int(self, x: T, dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def floor_to_int(self, x: T, dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def round_to_int(self, x: T, dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def to_dtype_bitcast(self, x: T, dtype: torch.dtype, src_dtype: torch.dtype) -> T:

        

        raise NotImplementedError



    def identity(self, x: T) -> T:

        

        raise NotImplementedError



                                                                       

                                                                       

                                                                              

                                                                              

              

     

                                                                             

                                                                



    def indirect_indexing(

        self, x: T, size: sympy.Expr, check: bool = True, wrap_neg=True

    ) -> sympy.Expr:

        

        raise NotImplementedError



    def load(self, name: str, index: sympy.Expr) -> T:

        

        raise NotImplementedError



    def store(

        self,

        name: str,

        index: sympy.Expr,

        value: T,

        mode: StoreMode = None,

    ) -> None:

        

        raise NotImplementedError



                                                                       

                                                                              

                        

    def reduction(

        self,

        dtype: torch.dtype,

        src_dtype: torch.dtype,

        reduction_type: ReductionType,

        value: T,

    ) -> Union[T, tuple[T, ...]]:

        

        raise NotImplementedError



                                                                              

                                                                            

                                         

    def store_reduction(self, name: str, index: sympy.Expr, value: T) -> None:

        

        raise NotImplementedError



    def scan(

        self,

        dtypes: tuple[torch.dtype, ...],

        combine_fn: Callable[[tuple[T, ...], tuple[T, ...]], tuple[T, ...]],

        values: tuple[T, ...],

    ) -> tuple[T, ...]:

        

                                                            

        raise NotImplementedError



    def sort(

        self,

        dtypes: tuple[torch.dtype, ...],

        values: tuple[T, ...],

        stable: bool,

        descending: bool,

    ) -> tuple[T, ...]:

        

        raise NotImplementedError



    def bucketize(

        self,

        values: T,

        boundaries: tuple[str, sympy.Expr, sympy.Expr, sympy.Expr],

        boundary_indices: T,

        indexing_dtype: torch.dtype,

        right: bool,

        sorter: Optional[tuple[str, sympy.Expr]] = None,

        sorter_indices: Optional[T] = None,

    ) -> T:

                                           

        raise NotImplementedError



                                                                       

                                                                           

                                                 



    def abs(self, x0: T) -> T:

        raise NotImplementedError



    def exp(self, x0: T) -> T:

        raise NotImplementedError



    def exp2(self, x0: T) -> T:

        raise NotImplementedError



    def expm1(self, x0: T) -> T:

        raise NotImplementedError



    def sqrt(self, x0: T) -> T:

        raise NotImplementedError



    def relu(self, x0: T) -> T:

        raise NotImplementedError



    def minimum(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def maximum(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def cos(self, x0: T) -> T:

        raise NotImplementedError



    def sin(self, x0: T) -> T:

        raise NotImplementedError



    def lgamma(self, x0: T) -> T:

        raise NotImplementedError



    def erf(self, x0: T) -> T:

        raise NotImplementedError



    def cosh(self, x0: T) -> T:

        raise NotImplementedError



    def sinh(self, x0: T) -> T:

        raise NotImplementedError



    def acos(self, x0: T) -> T:

        raise NotImplementedError



    def acosh(self, x0: T) -> T:

        raise NotImplementedError



    def asin(self, x0: T) -> T:

        raise NotImplementedError



    def asinh(self, x0: T) -> T:

        raise NotImplementedError



    def atan2(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def atan(self, x0: T) -> T:

        raise NotImplementedError



    def atanh(self, x0: T) -> T:

        raise NotImplementedError



    def copysign(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def erfc(self, x0: T) -> T:

        raise NotImplementedError



    def erfinv(self, x0: T) -> T:

        raise NotImplementedError



    def frexp(self, x0: T):

        raise NotImplementedError



    def hypot(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def log10(self, x0: T) -> T:

        raise NotImplementedError



    def log2(self, x0: T) -> T:

        raise NotImplementedError



    def nextafter(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def logical_and(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def logical_not(self, x0: T) -> T:

        raise NotImplementedError



    def logical_or(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def logical_xor(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def bitwise_and(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def bitwise_not(self, x0: T) -> T:

        raise NotImplementedError



    def bitwise_or(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def bitwise_xor(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def bitwise_left_shift(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def bitwise_right_shift(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def rsqrt(self, x0: T) -> T:

        raise NotImplementedError



    def log1p(self, x0: T) -> T:

        raise NotImplementedError



    def tan(self, x0: T) -> T:

        raise NotImplementedError



    def tanh(self, x0: T) -> T:

        raise NotImplementedError



    def sigmoid(self, x0: T) -> T:

        raise NotImplementedError



    def signbit(self, x0: T) -> T:

        raise NotImplementedError



    def fmod(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def log(self, x0: T) -> T:

        raise NotImplementedError



    def isinf(self, x0: T) -> T:

        raise NotImplementedError



    def isnan(self, x0: T) -> T:

        raise NotImplementedError



                                                        

                                            

    def round(self, x0: T) -> T:

        raise NotImplementedError



                                                        

    def floor(self, x0: T) -> T:

        raise NotImplementedError



    def sign(self, x0: T) -> T:

        raise NotImplementedError



                                                        

    def trunc(self, x0: T) -> T:

        raise NotImplementedError



                                                        

    def ceil(self, x0: T) -> T:

        raise NotImplementedError



    def neg(self, x0: T) -> T:

        raise NotImplementedError



    def reciprocal(self, x0: T) -> T:

        raise NotImplementedError



    def eq(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def ne(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def lt(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def gt(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def le(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def ge(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def add(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def sub(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def mul(self, x0: T, x1: T) -> T:

        raise NotImplementedError



                                                        

    def pow(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def and_(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def or_(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def xor(self, x0: T, x1: T) -> T:

        raise NotImplementedError



                                                       

    def lshift(self, x0: T, x1: T) -> T:

        raise NotImplementedError



    def rshift(self, x0: T, x1: T) -> T:

        raise NotImplementedError



                                                                       

                                                                    

                                                                      

                               



    def airy_ai(self, x: T) -> T:

        raise NotImplementedError



    def bessel_j0(self, x: T) -> T:

        raise NotImplementedError



    def bessel_j1(self, x: T) -> T:

        raise NotImplementedError



    def bessel_y0(self, x: T) -> T:

        raise NotImplementedError



    def bessel_y1(self, x: T) -> T:

        raise NotImplementedError



    def digamma(self, x: T) -> T:

        raise NotImplementedError



    def erfcx(self, x: T) -> T:

        raise NotImplementedError



    def fma(self, x: T, y: T, z: T) -> T:

        raise NotImplementedError



    def igamma(self, x: T, y: T) -> T:

        raise NotImplementedError



    def igammac(self, x: T, y: T) -> T:

        raise NotImplementedError



    def gammainc(self, x: T, y: T) -> T:

        raise NotImplementedError



    def gammaincc(self, x: T, y: T) -> T:

        raise NotImplementedError



    def i0(self, x: T) -> T:

        raise NotImplementedError



    def i0e(self, x: T) -> T:

        raise NotImplementedError



    def i1(self, x: T) -> T:

        raise NotImplementedError



    def i1e(self, x: T) -> T:

        raise NotImplementedError



    def log_ndtr(self, x: T) -> T:

        raise NotImplementedError



    def modified_bessel_i0(self, x: T) -> T:

        raise NotImplementedError



    def modified_bessel_i1(self, x: T) -> T:

        raise NotImplementedError



    def modified_bessel_k0(self, x: T) -> T:

        raise NotImplementedError



    def modified_bessel_k1(self, x: T) -> T:

        raise NotImplementedError



    def ndtr(self, x: T) -> T:

        raise NotImplementedError



    def ndtri(self, x: T) -> T:

        raise NotImplementedError



    def polygamma(self, x: T, y: T) -> T:

        raise NotImplementedError



    def scaled_modified_bessel_k0(self, x: T) -> T:

        raise NotImplementedError



    def scaled_modified_bessel_k1(self, x: T) -> T:

        raise NotImplementedError



    def spherical_bessel_j0(self, x: T) -> T:

        raise NotImplementedError



    def zeta(self, x: T, y: T) -> T:

        raise NotImplementedError



    def chebyshev_polynomial_t(self, x: T, y: T) -> T:

        raise NotImplementedError



    def chebyshev_polynomial_u(self, x: T, y: T) -> T:

        raise NotImplementedError



    def chebyshev_polynomial_v(self, x: T, y: T) -> T:

        raise NotImplementedError



    def chebyshev_polynomial_w(self, x: T, y: T) -> T:

        raise NotImplementedError



    def legendre_polynomial_p(self, x: T, y: T) -> T:

        raise NotImplementedError



    def shifted_chebyshev_polynomial_t(self, x: T, y: T) -> T:

        raise NotImplementedError



    def shifted_chebyshev_polynomial_u(self, x: T, y: T) -> T:

        raise NotImplementedError



    def shifted_chebyshev_polynomial_v(self, x: T, y: T) -> T:

        raise NotImplementedError



    def shifted_chebyshev_polynomial_w(self, x: T, y: T) -> T:

        raise NotImplementedError



    def hermite_polynomial_h(self, x: T, y: T) -> T:

        raise NotImplementedError



    def hermite_polynomial_he(self, x: T, y: T) -> T:

        raise NotImplementedError



    def laguerre_polynomial_l(self, x: T, y: T) -> T:

        raise NotImplementedError



                                                                       

                                                                        

                                                                          

                        



    def truncdiv(self, x0: T, x1: T) -> T:

        

        raise NotImplementedError



    def floordiv(self, x0: T, x1: T) -> T:

        

        raise NotImplementedError



    def truediv(self, x0: T, x1: T) -> T:

        

        raise NotImplementedError



    def int_truediv(self, x0: T, x1: T) -> T:

        

        raise NotImplementedError



    def mod(self, x0: T, x1: T) -> T:

        

        raise NotImplementedError



    def remainder(self, x0: T, x1: T) -> T:

        

        raise NotImplementedError



    def square(self, x0: T) -> T:

        raise NotImplementedError



    def check_bounds(

        self, expr: sympy.Expr, size: sympy.Expr, lower: bool, upper: bool

    ) -> None:

        raise NotImplementedError



                 

    def halide_clamp(self, value: T, size: sympy.Expr, check: bool) -> T:

        raise NotImplementedError



                 

    def inline_asm_elementwise(

        self,

        *inputs: T,

        asm: str,

        constraints: Optional[str] = None,

        dtype: torch.dtype = torch.float32,

        is_pure: bool = True,

        pack: int = 1,

    ) -> T:

        raise NotImplementedError



    def output(self, *args: T) -> None:

        

        raise NotImplementedError



    def placeholder(self, index: int) -> T:

        

        raise NotImplementedError



    def device_assert_async(self, cond: T, msg: str) -> T:

        raise NotImplementedError





_ignore_op_re = re.compile(r"_.*|paren").fullmatch





def list_ops(cls: type[Any]):

    return OrderedSet([x for x in dir(cls) if not _ignore_op_re(x)])





OP_NAMES = list_ops(OpsHandler)





class DefaultHandler(OpsHandler[Any]):

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        

        raise NotImplementedError



    def __getattr__(self, name: str) -> Any:

        def fallback(*args: Any, **kwargs: Any) -> Any:

            return self._default(name, args, kwargs)



                                                                                    

        warnings.warn(f"undefined OpHandler.{name}, please add missing op schema")

        return fallback



    @staticmethod

    def _call_default(target: str):

        def call_default(self, *args, **kwargs):

            return self._default(target, args, kwargs)



        call_default.__name__ = target

        return call_default



    @classmethod

    def _init_cls(cls):

        

        code = StringIO()

        for target in OP_NAMES:

            sig = inspect.signature(getattr(OpsHandler, target))

            if all(

                p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD

                and p.default is inspect.Parameter.empty

                for p in sig.parameters.values()

            ):

                self_arg, *args = sig.parameters.keys()

                assert self_arg == "self"

                code.write(

                    f"""
                    def {target}(self, {", ".join(args)}):
                        return self._default({target!r}, ({", ".join(args)}, ), { } )
                    """.strip()

                )

                code.write("\n\n")

            else:

                                                                            

                setattr(cls, target, cls._call_default(target))



        ctx: dict[str, Any] = {}

        exec(code.getvalue(), ctx)

        for target, impl in ctx.items():

            if target in OP_NAMES:

                setattr(cls, target, impl)



    def device_assert_async(self, cond, msg):

        return None





DefaultHandler._init_cls()





class NoopHandler(DefaultHandler):

    name = "NoopHandler"



    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        return None



    @staticmethod

    def masked(mask, body, other) -> None:

        return None



    @staticmethod

    def frexp(x) -> tuple[None, None]:

        return (None, None)



    @staticmethod

    def scan(dtypes, combine_fn, values) -> tuple[None, ...]:

        return (None,) * len(values)



    @staticmethod

    def sort(dtypes, values, stable, descending) -> tuple[None, ...]:

        return (None,) * len(values)



    @staticmethod

    def indirect_indexing(index_var, size, check=True, wrap_neg=True) -> sympy.Symbol:

        return sympy.S.Zero





class BasicMathOpsMixin:

    @staticmethod

    def add(a, b):

        return f"{a} + {b}"



    @staticmethod

    def sub(a, b):

        return f"{a} - {b}"



    @staticmethod

    def mul(a, b):

        return f"{a} * {b}"



    @staticmethod

    def floordiv(a, b):

        return f"{a} // {b}"



    @staticmethod

    def truediv(a, b):

        return f"{a} / {b}"



    @staticmethod

    def mod(a, b):

                                                       

        return f"{a} % {b}"



    @staticmethod

    def pow(a, b):

        return f"{a} ** {b}"



    @staticmethod

    def lshift(a, b):

        return f"{a} << {b}"



    @staticmethod

    def rshift(a, b):

        return f"{a} >> {b}"



    @staticmethod

    def and_(a, b):

        return f"{a} & {b}"



    @staticmethod

    def or_(a, b):

        return f"{a} | {b}"



    @staticmethod

    def xor(a, b):

        return f"{a} ^ {b}"



    @staticmethod

    def eq(a, b):

        return f"{a} == {b}"



    @staticmethod

    def ne(a, b):

        return f"{a} != {b}"



    @staticmethod

    def lt(a, b):

        return f"{a} < {b}"



    @staticmethod

    def gt(a, b):

        return f"{a} > {b}"



    @staticmethod

    def le(a, b):

        return f"{a} <= {b}"



    @staticmethod

    def ge(a, b):

        return f"{a} >= {b}"



    @staticmethod

    def neg(a):

        return f"-{a}"





class MockHandler(BasicMathOpsMixin, DefaultHandler):

    name = "MockHandler"



    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        fargs = [*map(_arg_str, args)]

        for k, v in kwargs.items():

            fargs.append(f"{k}={_arg_str(v)}")

        return f"ops.{name}({', '.join(fargs)})"



    @staticmethod

    def masked(mask, body, other) -> str:

        return f"ops.masked({mask}, {body()}, {other})"



    @staticmethod

    def frexp(x):

        return (f"ops.frexp({x})[0]", f"ops.frexp({x})[1]")



    @staticmethod

    def scan(dtypes, combine_fn, values):

        return tuple(

            f"ops.scan({dtypes}, {combine_fn}, {values})[{i}]"

            for i in range(len(values))

        )



    @staticmethod

    def sort(dtypes, values, stable, descending):

        return tuple(

            f"ops.sort({dtypes}, {values}, stable={stable}, descending={descending})[{i}]"

            for i in range(len(values))

        )



    @staticmethod

    def indirect_indexing(index_var, size, check=True, wrap_neg=True) -> sympy.Symbol:

        return sympy_index_symbol(str(index_var))



    def device_assert_async(self, cond, msg):

        return None





class KernelFormatterHandler(DefaultHandler):

    def __init__(self, parent_handler: OpsHandler[Any]):

        self.parent_handler = parent_handler

        self._output = IndentedBuffer(1)

        self.var_counter = itertools.count()



    @staticmethod

    def ir_to_string(ir_fn, index, rindex=None) -> str:

        from .ir import FlexibleLayout

        from .virtualized import V



        args = [index, rindex] if rindex is not None else [index]

        names = ["index", "rindex"] if rindex is not None else ["index"]

        formatter = KernelFormatterHandler(MockHandler())



        with formatter._output.indent(-1):

            formatter._output.writeline(f"def inner_fn({', '.join(names)}):")

        for name, arg in zip(names, args):

            if arg:

                lhs = ", ".join(

                    [

                        str("_" if isinstance(v, (int, sympy.Integer)) else v)

                        for v in arg

                    ]

                )

                formatter._output.writeline(f"{lhs} = {name}")



        with (

            V.set_ops_handler(formatter),

            patch.object(FlexibleLayout, "allow_indexing", True),

        ):

            result = ir_fn(*args)

            return formatter.getvalue(result)



    def indirect_indexing(self, *args, **kwargs) -> sympy.Symbol:

        return self.parent_handler.indirect_indexing(*args, **kwargs)



    def _write(self, line):

                                               

        varname = f"tmp{next(self.var_counter)}"

        self._output.writeline(f"{varname} = {line}")

        return varname



    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        return pytree.tree_map(

            self._write, getattr(self.parent_handler, name)(*args, **kwargs)

        )



    def reduction(

        self,

        dtype: torch.dtype,

        src_dtype: torch.dtype,

        reduction_type: ReductionType,

        value: Union[str, tuple[str, ...]],

    ) -> Union[str, tuple[str, ...]]:

        line = self.parent_handler.reduction(dtype, src_dtype, reduction_type, value)

        num_values = reduction_num_outputs(reduction_type)

        varnames = [f"tmp{next(self.var_counter)}" for _ in range(num_values)]

        self._output.writeline(f"{','.join(varnames)} = {line}")

        return tuple(varnames) if num_values > 1 else varnames[0]



    def getvalue(self, result):

        self._output.writeline(f"return {result}")

        return self._output.getvalue()



    def device_assert_async(self, cond, msg: str):

        return f"ops.device_assert_async({cond}, {msg})"





class WrapperHandler(DefaultHandler):

    def __init__(self, inner: OpsHandler[Any]):

        self._inner = inner



    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        return getattr(self._inner, name)(*args, **kwargs)





class AddParenHandler(WrapperHandler):

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        val = getattr(self._inner, name)(*args, **kwargs)

        if not val or isinstance(val, (sympy.Expr, tuple, list)):

            return val

        return f"({val})"





class OpCountResult(NamedTuple):

    num_ops: int

    used_ops: OrderedSet[str]

    read_buffers: list[str]

    nontrivial_read_count: int





class OpCounterCSE(DefaultHandler):

    



    def __init__(self, inner: OpsHandler[Any]):

        super().__init__()

        self.parent_handler = inner

        self.op_count = 0

        self.var_names: dict[str, str] = {}

        self._used_ops: OrderedSet[str] = OrderedSet()

        self._read_names: list[str] = []

        self._nontrivial_read_count = 0



    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        self._used_ops.add(name)

        return pytree.tree_map(

            self._update_count, getattr(self.parent_handler, name)(*args, **kwargs)

        )



    def _update_count(self, val):

        varname = self.var_names.get(val)

        if not varname:

            varname = f"tmp{self.op_count}"

            self.op_count += 1

            self.var_names[val] = varname

        return varname



    def indirect_indexing(self, *args, **kwargs):

        self._used_ops.add("indirect_indexing")

        return self.parent_handler.indirect_indexing(*args, **kwargs)



    def load(self, name: str, index: sympy.Expr) -> str:

        val = self.parent_handler.load(name, index)

        if val not in self.var_names:

            self._used_ops.add("load")

            self._read_names.append(name)

            if not isinstance(index, (sympy.Integer, int)):

                self._nontrivial_read_count += 1

        return self._update_count(val)



    def load_seed(self, name: str, offset: T):

        val = self.parent_handler.load_seed(name, offset)

        if val not in self.var_names:

            self._used_ops.add("load_seed")

            self._read_names.append(name)

        return self._update_count(val)



    def bucketize(

        self,

        values: T,

        boundaries: tuple[str, sympy.Expr, sympy.Expr, sympy.Expr],

        boundary_indices: T,

        indexing_dtype: torch.dtype,

        right: bool,

        sorter: Optional[tuple[str, sympy.Expr]] = None,

        sorter_indices: Optional[T] = None,

    ) -> T:

        

        val = self.parent_handler.bucketize(

            values,

            boundaries,

            boundary_indices,

            indexing_dtype,

            right,

            sorter,

            sorter_indices,

        )

        if val not in self.var_names:

            self._used_ops.add("bucketize")

            self._read_names.append(boundaries[0])

            if sorter is not None:

                self._read_names.append(sorter[0])

        return self._update_count(val)



    def getvalue(self):

        return OpCountResult(

            self.op_count, self._used_ops, self._read_names, self._nontrivial_read_count

        )





class ExtractConstantsHandler(NoopHandler):

    def __init__(self, device: Optional[torch.device]):

        self.device = device



    def constant(self, value: Any, dtype: torch.dtype) -> torch._inductor.ir.Constant:

        from torch._inductor import ir



        return ir.Constant(

            value=value, dtype=dtype, device=self.device or torch.get_default_device()

        )





class SimpleCSEHandler(WrapperHandler):

    



    def __init__(self, inner: Any):

        super().__init__(inner)

        self.cse_cache: dict[str, Union[Any, tuple[Any, ...]]] = {}

        self.mock = MockHandler()



    def indirect_indexing(self, *args, **kwargs) -> sympy.Expr:

        return super().indirect_indexing(*args, **kwargs)                      



    def store(self, *args, **kwargs) -> None:

        raise NotImplementedError("store not implemented")



    def store_reduction(self, *args, **kwargs) -> None:

        raise NotImplementedError("store not implemented")



    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:

        key = getattr(self.mock, name)(*args, **kwargs)

        val = self.cse_cache.get(key)

        if val is not None:

            return val



        val = getattr(self._inner, name)(*args, **kwargs)

        self.cse_cache[key] = val

        return val

