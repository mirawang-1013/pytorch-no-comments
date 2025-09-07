                          

from __future__ import annotations



import dataclasses

import functools

import itertools

import logging

import math

import operator

from typing import (

    Callable,

    Generic,

    Optional,

    overload,

    SupportsFloat,

    TYPE_CHECKING,

    TypeVar,

    Union,

)

from typing_extensions import TypeGuard



import sympy

from sympy.logic.boolalg import Boolean as SympyBoolean, BooleanAtom



import torch

from torch._logging import LazyString

from torch._prims_common import dtype_to_type



from .functions import (

    _keep_float,

    FloatTrueDiv,

    FloorDiv,

    IntTrueDiv,

    OpaqueUnaryFn_exp,

    OpaqueUnaryFn_log,

    OpaqueUnaryFn_log2,

    OpaqueUnaryFn_sqrt,

    PowByNatural,

    RoundDecimal,

    RoundToInt,

    safe_pow,

    ToFloat,

    TruncToFloat,

    TruncToInt,

)

from .interp import sympy_interp

from .numbers import int_oo, IntInfinity, NegativeIntInfinity





log = logging.getLogger(__name__)



__all__ = ["ValueRanges", "bound_sympy"]



_T = TypeVar("_T", sympy.Expr, SympyBoolean)





class ValueRangeError(RuntimeError):

    pass





                                                                     

                                             

def simple_sympify(e):

    if isinstance(e, bool):

        return sympy.true if e else sympy.false

    elif isinstance(e, int):

        return sympy.Integer(e)

    elif isinstance(e, float):

                                                                    

        if math.isinf(e):

            return sympy.oo if e > 0 else -sympy.oo

        return sympy.Float(e)

    elif isinstance(e, sympy.Expr):

        assert e.is_number, e

                                                                              

                                                                              

                                                                              

                                                        

        assert e != sympy.nan

        return e

    elif isinstance(e, BooleanAtom):

        return e

    else:

        raise AssertionError(f"not simple sympy type {type(e)}: {e}")





                                                              

def sympy_generic_le(lower, upper):

    if isinstance(lower, sympy.Expr):

        assert isinstance(upper, sympy.Expr)

                                                                                      

                                              

        return upper >= lower

    else:

                                                 

        assert isinstance(lower, SympyBoolean) and isinstance(upper, SympyBoolean), (

            lower,

            upper,

        )

        return not (lower and not upper)





def vr_is_bool(vr: ValueRanges[_T]) -> TypeGuard[ValueRanges[SympyBoolean]]:

    return vr.is_bool





def vr_is_expr(vr: ValueRanges[_T]) -> TypeGuard[ValueRanges[sympy.Expr]]:

    return not vr.is_bool





ExprIn = Union[int, float, sympy.Expr]

BoolIn = Union[bool, SympyBoolean]

AllIn = Union[ExprIn, BoolIn]

ExprFn = Callable[[sympy.Expr], sympy.Expr]

ExprFn2 = Callable[[sympy.Expr, sympy.Expr], sympy.Expr]

BoolFn = Callable[[SympyBoolean], SympyBoolean]

BoolFn2 = Callable[[SympyBoolean, SympyBoolean], SympyBoolean]

AllFn = Union[ExprFn, BoolFn]

AllFn2 = Union[ExprFn2, BoolFn2]





@dataclasses.dataclass(frozen=True)

class ValueRanges(Generic[_T]):

    if TYPE_CHECKING:

                                                                   

        ExprVR = ValueRanges[sympy.Expr]              

        BoolVR = ValueRanges[SympyBoolean]              

        AllVR = Union[ExprVR, BoolVR]



                                                                

                                                                

                                     

    lower: _T

    upper: _T

    is_bool: bool

    is_int: bool

    is_float: bool



    def __repr__(self) -> str:

        return f"VR[{self.lower}, {self.upper}]"



    @overload

    def __init__(

        self: ValueRanges[sympy.Expr],

        lower: ExprIn,

        upper: ExprIn,

    ) -> None: ...



    @overload

    def __init__(                      

        self: ValueRanges[SympyBoolean],

        lower: BoolIn,

        upper: BoolIn,

    ) -> None: ...



    def __init__(self, lower: AllIn, upper: AllIn) -> None:

        lower = simple_sympify(lower)

        upper = simple_sympify(upper)

                                                                

                                       

        try:

            if not sympy_generic_le(lower, upper):

                raise ValueRangeError(f"Invalid ranges [{lower}:{upper}]")

        except TypeError as e:

            raise TypeError(f"Could not compare {lower} <= {upper}") from e



        is_bool_lower = isinstance(lower, SympyBoolean)

        is_bool_upper = isinstance(upper, SympyBoolean)

        assert is_bool_lower == is_bool_upper, (lower, upper)



                                                                        

                                                                             

                                                                            

                                                                            

                                                                          

                                                           

        if isinstance(lower, sympy.Integer) and upper == sympy.oo:

            upper = int_oo

        if isinstance(upper, sympy.Integer) and lower == -sympy.oo:

            lower = -int_oo

                                                                 

        integer_types = (sympy.Integer, NegativeIntInfinity, IntInfinity)

        is_int_lower = isinstance(lower, integer_types)

        is_int_upper = isinstance(upper, integer_types)



                                        

        object.__setattr__(self, "lower", lower)

        object.__setattr__(self, "upper", upper)

                                                                   

         

                                                                          

        object.__setattr__(self, "is_bool", is_bool_lower)

        object.__setattr__(

            self,

            "is_int",

            not self.is_bool and is_int_lower and is_int_upper,

        )

        """
        # This assert is just impossible right now, too many sympy bugs
        if self.is_int:
            # NB: sympy will sometimes randomly lose the float-ness of zero,
            # so we also need to account for that in the assertion here.
            # See also https://github.com/sympy/sympy/issues/26620
            assert isinstance(lower, sympy.Integer) or lower in [-sympy.oo, 0], (
                lower,
                upper,
            )
            assert isinstance(upper, sympy.Integer) or upper in [sympy.oo, 0], (lower, upper)
        """

                                                   

        object.__setattr__(self, "is_float", not self.is_bool and not self.is_int)

        assert self.is_bool or self.is_int or self.is_float, (lower, upper)



    def boolify(self) -> ValueRanges[SympyBoolean]:

        if vr_is_bool(self):

            return self

        elif self == ValueRanges.unknown():

            return ValueRanges.unknown_bool()

        else:

            raise AssertionError(f"not bool like {self}")



    def __contains__(self, x: AllIn) -> bool:

        return ValueRanges.wrap(x).issubset(self)



    def issubset(self, other):

        if other is self.unknown_int():

            return True

        return sympy_generic_le(other.lower, self.lower) and sympy_generic_le(

            self.upper, other.upper

        )



    def tighten(self, other) -> ValueRanges:

        

        return self & other



                  

    @overload

    def __and__(

        self: ValueRanges[sympy.Expr],

        other: ValueRanges[sympy.Expr],

    ) -> ValueRanges[sympy.Expr]: ...



    @overload

    def __and__(                      

        self: ValueRanges[SympyBoolean],

        other: ValueRanges[SympyBoolean],

    ) -> ValueRanges[SympyBoolean]: ...



    def __and__(self: AllVR, other: AllVR) -> AllVR:

        if other in (ValueRanges.unknown(), ValueRanges.unknown_int()):

            return self

        if self in (ValueRanges.unknown(), ValueRanges.unknown_int()):

            return other

        assert self.is_bool == other.is_bool, (self, other)

        assert self.is_int == other.is_int, (self, other)

        assert self.is_float == other.is_float, (self, other)

        if self.is_bool:

            return ValueRanges(

                sympy.Or(self.lower, other.lower), sympy.And(self.upper, other.upper)

            )

        else:

            return ValueRanges(

                sympy.Max(self.lower, other.lower), sympy.Min(self.upper, other.upper)

            )



           

    @overload

    def __or__(

        self: ValueRanges[sympy.Expr],

        other: ValueRanges[sympy.Expr],

    ) -> ValueRanges[sympy.Expr]: ...



    @overload

    def __or__(                      

        self: ValueRanges[SympyBoolean],

        other: ValueRanges[SympyBoolean],

    ) -> ValueRanges[SympyBoolean]: ...



    def __or__(self: AllVR, other: AllVR) -> AllVR:

        if ValueRanges.unknown() in (self, other):

            return ValueRanges.unknown()

        assert self.is_bool == other.is_bool, (self, other)

        assert self.is_int == other.is_int, (self, other)

        assert self.is_float == other.is_float, (self, other)

        if self.is_bool:

            return ValueRanges(

                sympy.And(self.lower, other.lower), sympy.Or(self.upper, other.upper)

            )

        else:

            return ValueRanges(

                sympy.Min(self.lower, other.lower), sympy.Max(self.upper, other.upper)

            )



    def is_singleton(self) -> bool:

        return self.lower == self.upper



    @staticmethod

    @functools.cache

    def unknown() -> ValueRanges[sympy.Expr]:

        return ValueRanges(-sympy.oo, sympy.oo)



    @staticmethod

    @functools.cache

    def unknown_int() -> ValueRanges[sympy.Expr]:

        return ValueRanges(-int_oo, int_oo)



    @staticmethod

    @functools.cache

    def unknown_bool() -> ValueRanges[SympyBoolean]:

        return ValueRanges(sympy.false, sympy.true)



    @overload

    @staticmethod

                                                    

    def wrap(arg: Union[ExprIn, ExprVR]) -> ExprVR:                                  

        ...



    @overload

    @staticmethod

    def wrap(arg: Union[BoolIn, BoolVR]) -> BoolVR:                      

        ...



    @staticmethod

    def wrap(arg: Union[AllIn, AllVR]) -> AllVR:

        if isinstance(arg, ValueRanges):

            return arg

        if isinstance(arg, float) and math.isnan(arg):

            return ValueRanges.unknown()

                                                                   

        return ValueRanges(arg, arg)                          



    @staticmethod

    def increasing_map(x: Union[ExprIn, ExprVR], fn: ExprFn) -> ExprVR:

        

        x = ValueRanges.wrap(x)

        return ValueRanges(fn(x.lower), fn(x.upper))



    @overload

    @staticmethod

    def decreasing_map(x: Union[ExprIn, ExprVR], fn: ExprFn) -> ExprVR: ...



    @overload

    @staticmethod

    def decreasing_map(x: Union[BoolIn, BoolVR], fn: BoolFn) -> BoolVR:                      

        ...



    @staticmethod

    def decreasing_map(x: Union[AllIn, AllVR], fn: AllFn) -> AllVR:

        

        x = ValueRanges.wrap(x)

                                                                     

        return ValueRanges(fn(x.upper), fn(x.lower))                          



    @staticmethod

    def monotone_map(x: Union[ExprIn, ExprVR], fn: ExprFn) -> ExprVR:

        

        x = ValueRanges.wrap(x)

        l = fn(x.lower)

        u = fn(x.upper)

        return ValueRanges(min(l, u), max(l, u))



    @staticmethod

    def convex_min_zero_map(x: Union[ExprIn, ExprVR], fn: ExprFn) -> ExprVR:

        

        x = ValueRanges.wrap(x)

        if 0 in x:

            upper = max(fn(x.lower), fn(x.upper))

            upper = simple_sympify(upper)

            if isinstance(upper, sympy.Float) or upper == sympy.oo:

                return ValueRanges(0.0, upper)

            return ValueRanges(0, upper)

        return ValueRanges.monotone_map(x, fn)



    @overload

    @staticmethod

    def coordinatewise_increasing_map(

        x: Union[ExprIn, ExprVR],

        y: Union[ExprIn, ExprVR],

        fn: ExprFn2,

    ) -> ExprVR: ...



    @overload

    @staticmethod

    def coordinatewise_increasing_map(                      

        x: Union[BoolIn, BoolVR],

        y: Union[BoolIn, BoolVR],

        fn: BoolFn2,

    ) -> BoolVR: ...



    @staticmethod

    def coordinatewise_increasing_map(

        x: Union[AllIn, AllVR],

        y: Union[AllIn, AllVR],

        fn: AllFn2,

    ) -> AllVR:

        

        x, y = ValueRanges.wrap(x), ValueRanges.wrap(y)

        return ValueRanges(

            fn(x.lower, y.lower),                          

            fn(x.upper, y.upper),                          

        )



    @classmethod

    def coordinatewise_monotone_map(cls, x, y, fn):

        

        x, y = cls.wrap(x), cls.wrap(y)

        products = [

            fn(a, b)

            for a, b in itertools.product([x.lower, x.upper], [y.lower, y.upper])

        ]

        return ValueRanges(min(products), max(products))





class SymPyValueRangeAnalysis:

    



    @staticmethod

    def constant(value, dtype):

        if isinstance(value, ValueRanges):

            assert value.is_singleton()

            value = value.lower

                                                               

        is_python = isinstance(value, (int, float, bool))

        assert is_python or isinstance(

            value, (BooleanAtom, sympy.Integer, sympy.Number)

        )



                                                                                            

                                                                   

        if isinstance(value, SupportsFloat) and math.isnan(value):

            if dtype == torch.bool:

                return ValueRanges.unknown_bool()

            elif dtype.is_floating_point:

                return ValueRanges.unknown()

            else:

                return ValueRanges.unknown_int()



        if is_python:

            type_ = dtype_to_type(dtype)

            value = type_(value)

        else:

                                                       

                                                                                                             

            if dtype == torch.bool:

                assert isinstance(value, BooleanAtom)

            elif dtype.is_floating_point:

                assert not value.is_finite or value.is_real

            else:

                                

                assert value.is_integer



        r = ValueRanges.wrap(value)

        return r



    @staticmethod

    def to_dtype(a, dtype, src_dtype=None):

        if dtype == torch.float64:

            return ValueRanges.increasing_map(a, ToFloat)

        elif dtype == torch.bool:

            return ValueRanges.unknown_bool()

        elif not dtype.is_floating_point:

            return ValueRanges.unknown_int()

        return ValueRanges.unknown()



    @staticmethod

    def trunc_to_int(a, dtype):

        return ValueRanges.increasing_map(a, TruncToInt)



    @staticmethod

    def not_(a):

        a = ValueRanges.wrap(a)

        a = a.boolify()

        assert a.is_bool

        return ValueRanges.decreasing_map(a, sympy.Not)



    @staticmethod

    def or_(a, b):

        return ValueRanges.coordinatewise_increasing_map(a, b, sympy.Or)



    @staticmethod

    def and_(a, b):

        return ValueRanges.coordinatewise_increasing_map(a, b, sympy.And)



    @staticmethod

    def _bool_to_int(x):

        if x.is_singleton():

            return ValueRanges.wrap(sympy.Integer(1 if x.lower else 0))

        else:

            return ValueRanges(sympy.Integer(0), sympy.Integer(1))



    @classmethod

    def bitwise_and(cls, a, b):

        a, b = ValueRanges.wrap(a), ValueRanges.wrap(b)

        if a.is_bool and b.is_bool:

            return cls.and_(a, b)

        if a.is_bool:

            a = cls._bool_to_int(a)

        if b.is_bool:

            b = cls._bool_to_int(b)

        lower = min(a.lower, b.lower)

        if lower < 0 and lower != -sympy.oo and lower != -int_oo:

                                                                     

                                                                       

                                                                             

            try:

                lower = -(1 << int(-lower - 1).bit_length())

            except Exception:

                lower = -int_oo

        else:

            lower = 0

        return ValueRanges(lower, max(a.upper, b.upper))



    @classmethod

    def bitwise_or(cls, a, b):

        a, b = ValueRanges.wrap(a), ValueRanges.wrap(b)

        if a.is_bool and b.is_bool:

            return cls.or_(a, b)

        if a.is_bool:

            a = cls._bool_to_int(a)

        if b.is_bool:

            b = cls._bool_to_int(b)

        upper = max(a.upper, b.upper)

        if upper == 0:

            upper = 0

        elif upper > 0 and upper != sympy.oo and upper != int_oo:

                                                                 

                                                          

                                                          

            try:

                upper = (1 << int(upper).bit_length()) - 1

            except Exception:

                upper = int_oo

        elif upper < 0:

            upper = -1

        return ValueRanges(min(a.lower, b.lower), upper)



    @staticmethod

    def eq(a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        if a.is_singleton() and b.is_singleton() and a.lower == b.lower:

            return ValueRanges.wrap(sympy.true)

        elif a.lower > b.upper or b.lower > a.upper:                   

            return ValueRanges.wrap(sympy.false)

        return ValueRanges(sympy.false, sympy.true)



    @classmethod

    def ne(cls, a, b):

        return cls.not_(cls.eq(a, b))



    @classmethod

    def identity(cls, a):

        return ValueRanges.wrap(a)



    @classmethod

    def lt(cls, a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        assert a.is_bool == b.is_bool

        if a.is_bool:

            return cls.and_(cls.not_(a), b)

        else:

            if a.upper < b.lower:

                return ValueRanges.wrap(sympy.true)

            elif a.lower >= b.upper:

                return ValueRanges.wrap(sympy.false)

            return ValueRanges(sympy.false, sympy.true)



    @classmethod

    def gt(cls, a, b):

        return cls.lt(b, a)



    @classmethod

    def le(cls, a, b):

        return cls.not_(cls.gt(a, b))



    @classmethod

    def ge(cls, a, b):

        return cls.not_(cls.lt(a, b))



    @staticmethod

    def add(a, b):

        return ValueRanges.coordinatewise_increasing_map(

            a, b, _keep_float(operator.add)

        )



    @classmethod

    def mul(cls, a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)



        assert a.is_bool == b.is_bool

        if a.is_bool:

            return cls.and_(a, b)



        def safe_mul(a, b):

                                                     

            if a == 0.0 or a == 0:

                return a

            elif b == 0.0 or b == 0:

                return b

            else:

                return a * b



        return ValueRanges.coordinatewise_monotone_map(a, b, _keep_float(safe_mul))



    @staticmethod

    def int_truediv(a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        if 0 in b or ((-int_oo in a or int_oo in a) and (-int_oo in b or int_oo in b)):

            return ValueRanges.unknown()

        else:

            return ValueRanges.coordinatewise_monotone_map(

                a, b, _keep_float(IntTrueDiv)

            )



    @staticmethod

    def truediv(a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        if 0 in b or (

            (-sympy.oo in a or sympy.oo in a) and (-sympy.oo in b or sympy.oo in b)

        ):

            return ValueRanges.unknown()

        else:

            return ValueRanges.coordinatewise_monotone_map(

                a, b, _keep_float(FloatTrueDiv)

            )



    @staticmethod

    def floordiv(a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        if 0 in b:

            return ValueRanges.unknown_int()

        products = []

        for x, y in itertools.product([a.lower, a.upper], [b.lower, b.upper]):

            r = FloorDiv(x, y)

            if r is sympy.nan:

                products.append((sympy.sign(x) * sympy.sign(y)) * int_oo)

            else:

                products.append(r)



        return ValueRanges(min(products), max(products))



    @classmethod

    def mod(cls, x, y):

        x = ValueRanges.wrap(x)

        y = ValueRanges.wrap(y)

                                      



        def c_mod(a, b):

            ret = abs(a) % abs(b)

            if a < 0:

                ret *= -1

            return ret



        def c_div(a, b):

            x = a / b

            return sympy.Integer(x) if x.is_finite and x not in (int_oo, -int_oo) else x



        if 0 in y:

            return ValueRanges.unknown_int()

        elif y.is_singleton():

            y_val = abs(y.lower)

                                                             



                                                                          

            if c_div(x.lower, y_val) == c_div(x.upper, y_val):

                return ValueRanges.increasing_map(x, lambda u: c_mod(u, y_val))

            if x.upper < 0:

                               

                return ValueRanges(-y_val + 1, 0)

            elif x.lower > 0:

                               

                return ValueRanges(0, y_val - 1)

            else:

                            

                lower = max(-y_val + 1, x.lower)

                upper = min(y_val - 1, x.upper)

                return ValueRanges(lower, upper)

        else:

                                        

            upper = cls.abs(y).upper - 1

            return ValueRanges(-upper, upper)



    @classmethod

    def modular_indexing(cls, a, b, c):

        return cls.mod(cls.floordiv(a, b), c)



    @classmethod

    def is_non_overlapping_and_dense_indicator(cls, *args):

        return ValueRanges.unknown_int()



    @classmethod

    def pow_by_natural(cls, a, b):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        if a.is_singleton() and b.is_singleton():

            return ValueRanges.wrap(safe_pow(a.lower, b.lower))

                                                   

        elif a.lower >= 1:

                                                                                

                                                                             

                                 

            return ValueRanges.coordinatewise_increasing_map(

                a, b & ValueRanges(0, int_oo), PowByNatural

            )

        elif b.is_singleton():

            if b.lower % 2 == 0:

                                     

                return ValueRanges.convex_min_zero_map(

                    a, lambda x: safe_pow(x, b.lower)

                )

            else:

                                    

                return ValueRanges.increasing_map(a, lambda x: safe_pow(x, b.lower))

        else:

                                                                             

                                                                          

                                                                              

                        

            max_base = max(a.upper, -a.lower)

            return ValueRanges(

                -(safe_pow(max_base, b.upper)), safe_pow(max_base, b.upper)

            )



    @classmethod

    def pow(cls, a, b):

        return ValueRanges.unknown()



                                                                           

                         

        """
        a = ValueRanges.wrap(a)
        b = ValueRanges.wrap(b)

        # Not implemented yet. It's a bit tricky
        # If you want to implement it, compute the partial derivatives of a ** b
        # and check the ranges where the function is increasing / decreasing
        # Another non-tight way of doing this is defaulting to doing noting that for a > 0,  a ** b == exp(b * log(a))
        # If this second option is implemented, by carefult about the types and possible infinities here and there.
        if not b.is_singleton():
            return ValueRanges.unknown()

        b = b.lower
        if a.is_singleton():
            a = a.lower
            r = a**b
            if not r.is_finite:
                return ValueRanges.unknown()
            return ValueRanges.wrap(r)

        if b == 0:
            if not a.lower.is_finite:
                return ValueRanges.unknown()
            return ValueRanges.wrap(1.0)

        if b < 0:
            a = cls.reciprocal(a)
            b = -b

        if a == ValueRanges.unknown():
            return ValueRanges.unknown()

        # If the base is positive, then we're good, otherwise nothing's defined
        if a.lower >= 0:
            return ValueRanges.increasing_map(a, lambda x: x**b)
        else:
            return ValueRanges.unknown()
        """



    @staticmethod

    def reciprocal(x):

        

        x = ValueRanges.wrap(x)

        if 0 in x:

            return ValueRanges.unknown()

        else:

            return ValueRanges.decreasing_map(x, lambda y: FloatTrueDiv(1.0, y))                          



    @staticmethod

    def abs(x):

        return ValueRanges.convex_min_zero_map(x, abs)



    @staticmethod

    def exp(x):

        return ValueRanges.increasing_map(x, OpaqueUnaryFn_exp)



    @staticmethod

    def log(x):

        x = ValueRanges.wrap(x)

        if x.lower <= 0:

            return ValueRanges.unknown()

        return ValueRanges.increasing_map(x, OpaqueUnaryFn_log)



    @staticmethod

    def log2(x):

        x = ValueRanges.wrap(x)

        if x.lower <= 0:

            return ValueRanges.unknown()

        return ValueRanges.increasing_map(x, OpaqueUnaryFn_log2)



    @classmethod

    def minimum(cls, a, b):

        return cls.min_or_max(a, b, sympy.Min)



    @classmethod

    def maximum(cls, a, b):

        return cls.min_or_max(a, b, sympy.Max)



    @staticmethod

    def min_or_max(a, b, fn):

        a = ValueRanges.wrap(a)

        b = ValueRanges.wrap(b)

        return ValueRanges.coordinatewise_increasing_map(a, b, fn)



    @classmethod

    def floor_to_int(cls, x, dtype):

        return ValueRanges.increasing_map(x, sympy.functions.elementary.integers.floor)



    @classmethod

    def ceil_to_int(cls, x, dtype):

        return ValueRanges.increasing_map(

            x, sympy.functions.elementary.integers.ceiling

        )



                                                                             

                                                                            

                                                  

     

                                                                              

                                                                              

                                                        

     

                                                                       

                                                                          

                                                               

                                                                           

                                                                              

                                                                         

                                                                       

                                                                              

                                                                            



    @classmethod

    def floor(cls, x):

        return ValueRanges.increasing_map(

            x, _keep_float(sympy.functions.elementary.integers.floor)

        )



    @classmethod

    def ceil(cls, x):

        return ValueRanges.increasing_map(

            x, _keep_float(sympy.functions.elementary.integers.ceiling)

        )



    @classmethod

    def round_decimal(cls, number, ndigits):

        if not ndigits.is_singleton():

            return ValueRanges.unknown()



        ndigits = ndigits.lower

                                                                                                                

                               

        fn = lambda number: RoundDecimal(number, ndigits)                                                



        return ValueRanges.increasing_map(number, fn)



    @classmethod

    def round_to_int(cls, number, dtype):

        return ValueRanges.increasing_map(number, RoundToInt)



                                         

    @staticmethod

    def sqrt(x):

        x = ValueRanges.wrap(x)

        if x.lower < 0:

            return ValueRanges.unknown()

        return ValueRanges.increasing_map(x, OpaqueUnaryFn_sqrt)



    @staticmethod

    def where(a, b, c):

        b = ValueRanges.wrap(b)

        c = ValueRanges.wrap(c)

        a = a.boolify()

                                                                          

                                                                                       

        assert b.is_bool == c.is_bool or ValueRanges.unknown() in (b, c)

        if b.is_bool:

            return ValueRanges(sympy.And(b.lower, c.lower), sympy.Or(b.upper, c.upper))

        else:

            return ValueRanges(sympy.Min(b.lower, c.lower), sympy.Max(b.upper, c.upper))



                                                                                       

                                                                                                 

                                         

    @staticmethod

    def expr_cond_pair(a, b):

        b = b.boolify()

        return (a, b)



                                                                    

                                                                                                               

     

                                                                                                                   

                                                                                                        

    @staticmethod

    def piecewise(*ranges):

        init_range = None

        for expr_range, cond_range in ranges:

            if sympy.true in cond_range:

                if init_range is None:

                    init_range = expr_range

                else:

                    init_range = init_range | expr_range

        return init_range



    @staticmethod

    def cos(x):

                                              

                                                                          

                                                                            

        return ValueRanges(-1.0, 1.0)



    @staticmethod

    def cosh(x):

        return ValueRanges(0.0, sympy.oo)

        """
        x = ValueRanges.wrap(x)
        if x.lower > 0:
            return ValueRanges.increasing_map(x, OpaqueUnaryFn_cosh)
        elif x.upper < 0:
            return ValueRanges.decreasing_map(x, OpaqueUnaryFn_cosh)
        return ValueRanges(0.0, sympy.oo)
        """



    @staticmethod

    def sin(x):

                                              

                            

        return ValueRanges(-1.0, 1.0)



    @staticmethod

    def sinh(x):

                                                                  

        return ValueRanges(-sympy.oo, sympy.oo)



    @staticmethod

    def tan(x):

        return ValueRanges(-sympy.oo, sympy.oo)



    @staticmethod

    def tanh(x):

                                                                  

        return ValueRanges(-sympy.oo, sympy.oo)



    @staticmethod

    def asin(x):

        return ValueRanges(-sympy.oo, sympy.oo)

        """
        x = ValueRanges.wrap(x)
        if -1 <= x.lower and x.upper <= 1:
            return ValueRanges.increasing_map(x, OpaqueUnaryFn_asinh)
        return ValueRanges.unknown()
        """



    @staticmethod

    def acos(x):

        return ValueRanges(-sympy.oo, sympy.oo)

        """
        x = ValueRanges.wrap(x)
        if -1 <= x.lower and x.upper <= 1:
            return ValueRanges.decreasing_map(x, OpaqueUnaryFn_acos)
        return ValueRanges.unknown()
        """



    @staticmethod

    def atan(x):

        return ValueRanges(-sympy.oo, sympy.oo)

                                                                  



    @staticmethod

    def trunc(x):

        return ValueRanges.increasing_map(x, TruncToFloat)





def bound_sympy(

    expr: sympy.Expr, ranges: Optional[dict[sympy.Symbol, ValueRanges]] = None

) -> ValueRanges:

    log.debug(

        "bound_sympy(%s)%s",

        expr,

        LazyString(

            lambda: (

                "\n"

                + "\n".join(

                    f"  {k}: {r}" for k, r in ranges.items() if k in expr.free_symbols

                )

                if ranges

                else ""

            )

        ),

    )

    if isinstance(expr, sympy.Number):

        return ValueRanges.wrap(expr)



    ranges = ranges or {}



                                                                         

    context = torch._guards.TracingContext.try_get()

    if context and context.fake_mode and context.fake_mode.shape_env:

        if ranges:

            ranges = {**context.fake_mode.shape_env.var_to_range, **ranges}

        else:

            ranges = context.fake_mode.shape_env.var_to_range



    def missing_handler(s):

        if s.is_integer:                              

            if s.is_positive:                              

                vr = ValueRanges(1, int_oo)

            elif s.is_nonnegative:                              

                vr = ValueRanges(0, int_oo)

            else:

                vr = ValueRanges.unknown_int()

        else:

                                                

            vr = ValueRanges.unknown()

        return vr



    return sympy_interp(

        SymPyValueRangeAnalysis, ranges, expr, missing_handler=missing_handler

    )

