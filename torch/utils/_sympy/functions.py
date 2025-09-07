                          

import functools

import math

import operator

import sys

from typing import Callable, Optional, SupportsFloat, TYPE_CHECKING, TypeVar, Union

from typing_extensions import TypeVarTuple, Unpack



import sympy

from sympy import S

from sympy.core import sympify

from sympy.core.expr import Expr

from sympy.core.function import Application

from sympy.core.logic import _torf, fuzzy_and, fuzzy_or

from sympy.core.numbers import equal_valued

from sympy.core.operations import LatticeOp, ShortCircuit

from sympy.core.sorting import ordered

from sympy.core.traversal import walk

from sympy.printing.precedence import PRECEDENCE

from sympy.utilities.iterables import sift



from .numbers import int_oo





if TYPE_CHECKING:

    from collections.abc import Iterable





_T = TypeVar("_T", bound=SupportsFloat)

_Ts = TypeVarTuple("_Ts")



                                                                      

                      

 

                                                  

 

                        

 

                                                                      

                                                                               

 

                                                                               

                                                              

                                                                          

                                                                            

                                                                             

                                                                    

                                                                              

                                                   

 

                                                                               

                                                                             

                                                                              

                                                                               

                                                                          

                                                                              

                                                                              

                                                                      

                                                                             

                                                                               

           



__all__ = [

    "FloorDiv",

    "ModularIndexing",

    "Where",

    "PythonMod",

    "Mod",

    "CleanDiv",

    "CeilToInt",

    "FloorToInt",

    "CeilDiv",

    "IntTrueDiv",

    "FloatTrueDiv",

    "LShift",

    "RShift",

    "IsNonOverlappingAndDenseIndicator",

    "TruncToFloat",

    "TruncToInt",

    "RoundToInt",

    "RoundDecimal",

    "ToFloat",

    "FloatPow",

    "PowByNatural",

    "Identity",

]





def _is_symbols_binary_summation(expr: sympy.Expr) -> bool:

                                                                                                      

    return (

        expr.is_Add

        and len(expr._args) == 2

        and expr._args[0].is_symbol

        and expr._args[1].is_symbol

        and expr._args[0] is not expr._args[1]

    )





def _keep_float(

    f: Callable[[Unpack[_Ts]], _T],

) -> Callable[[Unpack[_Ts]], Union[_T, sympy.Float]]:

    @functools.wraps(f)

    def inner(*args: Unpack[_Ts]) -> Union[_T, sympy.Float]:

        r: Union[_T, sympy.Float] = f(*args)

        if any(isinstance(a, sympy.Float) for a in args) and not isinstance(

            r, sympy.Float

        ):

            r = sympy.Float(float(r))

        return r



    return inner





def fuzzy_eq(x: Optional[bool], y: Optional[bool]) -> Optional[bool]:

    if None in (x, y):

        return None

    return x == y





def simple_floordiv_gcd(p: sympy.Basic, q: sympy.Basic) -> sympy.Basic:

    



    def integer_coefficient(x: sympy.Basic) -> int:

        integer_coefficients: list[int] = [

            abs(int(arg))

            for arg in sympy.Mul.make_args(x)

            if isinstance(arg, (int, sympy.Integer))

        ]

        return math.prod(integer_coefficients)



    def integer_factor(expr: sympy.Basic) -> int:

        integer_factors: Iterable[int] = map(

            integer_coefficient, sympy.Add.make_args(expr)

        )

        return functools.reduce(math.gcd, integer_factors)



    gcd: int = math.gcd(integer_factor(p), integer_factor(q))

    p, q = p / gcd, q / gcd                                                          



    base_splits: list[tuple[sympy.Basic, ...]] = list(

        map(sympy.Mul.make_args, sympy.Add.make_args(p))

    )

    divisor_split: tuple[sympy.Basic, ...] = sympy.Mul.make_args(q)

    for x in divisor_split:

        if all(x in base_split for base_split in base_splits):

            gcd = gcd * x                                              

    return gcd                                                  





                                                                         

                                                                           

                                                      

 

                                                                  

                                                                  

                                                                   

                   





                                                                          

                                                                          

                                                                           

                                                                         

            

 

                                                                            

                                                     

class FloorDiv(sympy.Function):

    



    nargs: tuple[int, ...] = (2,)

    precedence: int = 35                             

    is_integer: bool = True



    @property

    def base(self) -> sympy.Basic:

        return self.args[0]



    @property

    def divisor(self) -> sympy.Basic:

        return self.args[1]



    def _sympystr(self, printer: sympy.printing.StrPrinter) -> str:

        base = printer.parenthesize(self.base, PRECEDENCE["Atom"] - 0.5)

        divisor = printer.parenthesize(self.divisor, PRECEDENCE["Atom"] - 0.5)

        return f"({base}//{divisor})"



                           

                                                                                        

    @classmethod

    def eval(

        cls, base: sympy.Integer, divisor: sympy.Integer

    ) -> Union[sympy.Basic, None]:

                                                                                                  

                                               

                                      

                                            



                                                                            

                                                

        if divisor.is_zero:

            raise ZeroDivisionError("division by zero")

        if base in (int_oo, -int_oo, sympy.oo, -sympy.oo) and divisor in (

            int_oo,

            -int_oo,

            sympy.oo,

            -sympy.oo,

        ):

            return sympy.nan

        if base is sympy.nan or divisor is sympy.nan:

            return sympy.nan



        if base.is_zero:

            return sympy.S.Zero

        if base.is_integer and equal_valued(divisor, 1):

            return base

        if base.is_integer and equal_valued(divisor, -1):

            return sympy.Mul(base, -1)

        if (

            isinstance(base, sympy.Number)

            and isinstance(divisor, sympy.Number)

            and (

                base in (int_oo, -int_oo, sympy.oo, -sympy.oo)

                or divisor in (int_oo, -int_oo, sympy.oo, -sympy.oo)

            )

        ):

            r = float(base) / float(divisor)

            if r == math.inf:

                return int_oo

            elif r == -math.inf:

                return -int_oo

            elif math.isnan(r):

                return sympy.nan

            else:

                return sympy.Integer(math.floor(r))

        if isinstance(base, sympy.Integer) and isinstance(divisor, sympy.Integer):

            return sympy.Integer(int(base) // int(divisor))

        if isinstance(base, FloorDiv):

            return FloorDiv(base.args[0], base.args[1] * divisor)



                                                    

                                                                            

        if isinstance(divisor, sympy.Integer):

            quotients = 0

            terms = []

            for term in sympy.Add.make_args(base):

                quotient = term / divisor



                if quotient.is_integer:

                    terms.append(term)

                    quotients += quotient



            if len(terms) != 0:

                                                                                                                           

                return (

                    FloorDiv(base - sympy.Add(*terms, evaluate=False), divisor)

                    + quotients

                )



        try:

            gcd = simple_floordiv_gcd(base, divisor)

            if equal_valued(gcd, 1) and isinstance(divisor, sympy.Add):

                gcd = sympy.gcd(base, divisor)

            if not equal_valued(gcd, 1):

                return FloorDiv(

                    sympy.simplify(base / gcd), sympy.simplify(divisor / gcd)

                )

        except sympy.PolynomialError:

            pass                                                    



        return None



    def _ccode(self, printer):

        base = printer.parenthesize(self.base, PRECEDENCE["Atom"] - 0.5)

        divisor = printer.parenthesize(self.divisor, PRECEDENCE["Atom"] - 0.5)

        return f"floor({base}/{divisor})"





class ModularIndexing(sympy.Function):

    



    nargs: tuple[int, ...] = (3,)

    is_integer: bool = True

    precedence: int = 35                             



    @classmethod

    def eval(

        cls, base: sympy.Integer, divisor: sympy.Integer, modulus: sympy.Integer

    ) -> Optional[sympy.Basic]:

        if base == 0 or modulus == 1:

            return sympy.S.Zero



        if (

            isinstance(base, sympy.Integer)

            and isinstance(divisor, sympy.Integer)

            and isinstance(modulus, sympy.Integer)

        ):

            return (base // divisor) % modulus



        try:

            if divisor != 1:

                gcd = sympy.gcd(base, divisor)

                if gcd != 1:

                    return ModularIndexing(

                        sympy.simplify(base / gcd),

                        sympy.simplify(divisor / gcd),

                        modulus,

                    )

        except sympy.PolynomialError:

            pass                                                    



        if isinstance(base, sympy.Add):

            new_terms: list[sympy.Integer] = []

            all_positive: bool = True

            for term in base.args:

                if sympy.gcd(term, modulus * divisor) != modulus * divisor:

                    if (isinstance(term, sympy.Integer) and term < 0) or (

                        isinstance(term, sympy.Mul)

                        and isinstance(term.args[0], sympy.Integer)

                        and term.args[0] < 0

                    ):

                                                                                          

                                                                               

                                                                                           

                                                              

                        all_positive = False

                        break

                    else:

                        new_terms.append(term)



            if len(new_terms) != len(base.args) and all_positive:

                return ModularIndexing(sum(new_terms), divisor, modulus)



        if isinstance(base, FloorDiv):

            return ModularIndexing(base.args[0], base.args[1] * divisor, modulus)



        return None



    def _eval_is_nonnegative(self) -> Optional[bool]:

        p, q = self.args[:2]

        return fuzzy_eq(p.is_nonnegative, q.is_nonnegative)                              





class Where(sympy.Function):

    



    nargs: tuple[int, ...] = (3,)

    precedence: int = 35                             



    def _eval_is_integer(self) -> Optional[bool]:

        return True if self.args[1].is_integer and self.args[2].is_integer else None                              



    def _eval_is_nonnegative(self) -> Optional[bool]:

        return (

            True

            if self.args[1].is_nonnegative and self.args[2].is_nonnegative                              

            else None

        )



    def _eval_is_positive(self) -> Optional[bool]:

        return True if self.args[1].is_positive and self.args[2].is_positive else None                              



    @classmethod

    def eval(

        cls, c: sympy.Basic, p: sympy.Basic, q: sympy.Basic

    ) -> Optional[sympy.Basic]:

        if c == sympy.true:

            return p

        elif c == sympy.false:

            return q

        return None





                                          

class PythonMod(sympy.Function):

    nargs: tuple[int, ...] = (2,)



    precedence: int = 35                             

    is_integer: bool = True



    @classmethod

    def eval(cls, p: sympy.Expr, q: sympy.Expr) -> Optional[sympy.Expr]:

                                                                                  

                                                                     

                                

                                



        if q.is_zero:

            raise ZeroDivisionError("Modulo by zero")



                      

                     

                                  

                                      

        if p is S.Zero or p in (q, -q) or q == 1:

            return S.Zero



                                             

        if q.is_Number and p.is_Number:

            return p % q



                                                               

        if q.is_Number and q == 2:

            if p.is_even:

                return S.Zero

            if p.is_odd:

                return S.One



                                  

        r = p / q

        if r.is_integer:

            return S.Zero



                                                   

                              

                                              

        less = p < q

        if less.is_Boolean and bool(less) and r.is_positive:

            return p



        if sympy.Mod(p, q) == 0:

            return S.Zero



        return None



                               

    def _eval_is_nonnegative(self) -> Optional[bool]:

        return True if self.args[1].is_positive else None                              



    def _eval_is_nonpositive(self) -> Optional[bool]:

        return True if self.args[1].is_negative else None                              



    def _ccode(self, printer):

        p = printer.parenthesize(self.args[0], PRECEDENCE["Atom"] - 0.5)

        q = printer.parenthesize(self.args[1], PRECEDENCE["Atom"] - 0.5)

        abs_q = str(q) if self.args[1].is_positive else f"abs({q})"

        return f"({p} % {q}) < 0 ? {p} % {q} + {abs_q} : {p} % {q}"





                                                         

class Mod(sympy.Function):

    nargs = (2,)

    precedence: int = 35                             



    is_integer = True

    is_nonnegative = True



    @classmethod

    def eval(cls, p, q):

                                                  



                      

                                                                                                  

                                

                                



        if q.is_zero:

            raise ZeroDivisionError("Modulo by zero")



                      

                     

                                  

                                      

        if p is S.Zero or p in (q, -q) or q == 1:

            return S.Zero



                                             

        if q.is_Number and p.is_Number:

            assert p >= 0, p

            assert q >= 1, q

            return p % q



                                                               

        if q.is_Number and q == 2:

            if p.is_even:

                return S.Zero

            if p.is_odd:

                return S.One



                                  

        r = p / q

        if r.is_integer:

            return S.Zero



                                                   

                              

                                              

        less = p < q

        if less.is_Boolean and bool(less) and r.is_positive:

            return p





class CleanDiv(FloorDiv):

    





                                                                              

      

class CeilToInt(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, number):

                                                      

        if number in (sympy.oo, int_oo):

            return int_oo

        if number in (-sympy.oo, -int_oo):

            return -int_oo

        if isinstance(number, sympy.Number):

            return sympy.Integer(math.ceil(float(number)))



    def _ccode(self, printer):

        number = printer.parenthesize(self.args[0], self.args[0].precedence - 0.5)

        return f"ceil({number})"





class FloorToInt(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, number):

        if number in (sympy.oo, int_oo):

            return int_oo

        if number in (-sympy.oo, int_oo):

            return -int_oo

        if isinstance(number, sympy.Integer):

            return number

        if isinstance(number, sympy.Number):

            return sympy.Integer(math.floor(float(number)))





class CeilDiv(sympy.Function):

    



    is_integer = True



    def __new__(cls, base, divisor):

        base = sympy.sympify(base)

        divisor = sympy.sympify(divisor)

        if sympy.gcd(base, divisor) == divisor:

            return CleanDiv(base, divisor)

        else:

            return FloorDiv(base + (divisor - 1), divisor)





class LShift(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, base, shift):

        if shift < 0:

            raise ValueError("negative shift count")

        return base * 2**shift





class RShift(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, base, shift):

        if shift < 0:

            raise ValueError("negative shift count")

        return FloorDiv(base, 2**shift)





class MinMaxBase(Expr, LatticeOp):                      

    def __new__(cls, *original_args, **assumptions):

        from sympy.core.parameters import global_parameters



        evaluate = assumptions.pop("evaluate", global_parameters.evaluate)

        args = (sympify(arg) for arg in original_args)



                                                                

        unique_summations_symbols = (

            None

            if not evaluate

            else cls._satisfy_unique_summations_symbols(original_args)

        )



        if evaluate:

            try:

                                                                      

                                                                

                args = frozenset(cls._new_args_filter(args))                            

            except ShortCircuit:

                return cls.zero                              



                                                                                      

                                                    

            if unique_summations_symbols is None:

                                                                  

                args = cls._collapse_arguments(args, **assumptions)



                                  

                args = cls._find_localzeros(args, **assumptions)



        args = frozenset(args)



        if not args:

            return cls.identity                              



        if len(args) == 1:

            return list(args).pop()



                       

        obj = Expr.__new__(cls, *ordered(args), **assumptions)

        obj._argset = args



        obj.unique_summations_symbols = unique_summations_symbols

        return obj



    @classmethod

    def _satisfy_unique_summations_symbols(

        cls, args

    ) -> Optional[set[sympy.core.symbol.Symbol]]:

        

        if len(args) != 2:

            return None



        (lhs, rhs) = (

            (args[1], args[0])

            if isinstance(args[1], MinMaxBase)

            else (args[0], args[1])

        )



        if not _is_symbols_binary_summation(rhs):

            return None



                                                                                               

        if _is_symbols_binary_summation(lhs):

            return cls._unique_symbols(args)



                                                                                                          

        if isinstance(lhs, MinMaxBase):

            lhs_unique_summations_symbols = getattr(

                lhs, "unique_summations_symbols", None

            )

            if lhs_unique_summations_symbols is not None:

                return cls._unique_symbols([rhs], lhs_unique_summations_symbols)



        return None



    @classmethod

    def _unique_symbols(

        cls, args, initial_set: Optional[set[sympy.core.symbol.Symbol]] = None

    ) -> Optional[set[sympy.core.symbol.Symbol]]:

        

        seen_symbols = set() if initial_set is None else initial_set

        for arg in args:

            for element in arg.atoms():

                if not isinstance(element, sympy.core.symbol.Symbol):

                    return None

                elif element in seen_symbols:

                    return None

                else:

                    seen_symbols.add(element)

        return seen_symbols



    @classmethod

    def _collapse_arguments(cls, args, **assumptions):

        

        if not args:

            return args

        args = list(ordered(args))

        if cls is Min:

            other = Max

        else:

            other = Min                            



                                                                   

                                                                  

                          

        if args[0].is_number:

            sifted = mins, maxs = [], []                               

            for i in args:

                for v in walk(i, Min, Max):

                    if v.args[0].is_comparable:

                        sifted[isinstance(v, Max)].append(v)

            small = Min.identity

            for i in mins:

                v = i.args[0]

                if v.is_number and (v < small) == True:              

                    small = v

            big = Max.identity

            for i in maxs:

                v = i.args[0]

                if v.is_number and (v > big) == True:              

                    big = v

                                                                     

                                                                  

                                                                    

                                     

            if cls is Min:

                for arg in args:

                    if not arg.is_number:

                        break

                    if (arg < small) == True:              

                        small = arg

            elif cls == Max:

                for arg in args:

                    if not arg.is_number:

                        break

                    if (arg > big) == True:              

                        big = arg

            T = None

            if cls is Min:

                if small != Min.identity:

                    other = Max

                    T = small

            elif big != Max.identity:

                other = Min                            

                T = big

            if T is not None:

                                             

                for i in range(len(args)):

                    a = args[i]

                    if isinstance(a, other):

                        a0 = a.args[0]

                        if (              

                            (a0 > T) if other == Max else (a0 < T)              

                        ) == True:              

                            args[i] = cls.identity                              



                                        

        def do(ai, a):

            if not isinstance(ai, (Min, Max)):

                return ai

            cond = a in ai.args

            if not cond:

                return ai.func(*[do(i, a) for i in ai.args], evaluate=False)

            if isinstance(ai, cls):

                return ai.func(*[do(i, a) for i in ai.args if i != a], evaluate=False)

            return a



        for i, a in enumerate(args):

            args[i + 1 :] = [do(ai, a) for ai in args[i + 1 :]]



                                           

                                                        

                                                                      

                                                                    

                                                                    

                  



        def factor_minmax(args):

            is_other = lambda arg: isinstance(arg, other)              

            other_args, remaining_args = sift(args, is_other, binary=True)

            if not other_args:

                return args



                                                                       

            arg_sets = [set(arg.args) for arg in other_args]

            common = set.intersection(*arg_sets)

            if not common:

                return args



            new_other_args = list(common)

            arg_sets_diff = [arg_set - common for arg_set in arg_sets]



                                                                       

                                                                      

            if all(arg_sets_diff):

                other_args_diff = [other(*s, evaluate=False) for s in arg_sets_diff]

                new_other_args.append(cls(*other_args_diff, evaluate=False))



            other_args_factored = other(*new_other_args, evaluate=False)

            return remaining_args + [other_args_factored]



        if len(args) > 1:

            args = factor_minmax(args)



        return args



    @classmethod

    def _new_args_filter(cls, arg_sequence):

        

        for arg in arg_sequence:

                                                             

            if (

                not isinstance(arg, Expr)

                or arg.is_extended_real is False

                or (arg.is_number and not arg.is_comparable)

            ):

                raise ValueError(f"The argument '{arg}' is not comparable.")



            if arg == cls.zero:                              

                raise ShortCircuit(arg)

            elif arg == cls.identity:                              

                continue

            elif arg.func == cls:

                yield from arg.args

            else:

                yield arg



    @classmethod

    def _find_localzeros(cls, values, **options):

        



                                               

        other_values = set()

        num_value = None

        for arg in values:

            if arg.is_Number:

                if num_value is None:

                    num_value = arg

                else:

                    if cls is Max:

                        num_value = max(num_value, arg)

                    elif cls is Min:

                        num_value = min(num_value, arg)

                    else:

                        raise AssertionError(f"impossible {cls}")

            else:

                other_values.add(arg)



                                                             

        if num_value is None:

            return other_values



        if len(other_values) == 0:

            return {num_value}



        if len(other_values) == 1:

            other_value = next(iter(other_values))

            if num_value in (0.0, 0) and other_value.is_nonnegative:

                return other_values if cls is Max else {num_value}

            if num_value == 1 and other_value.is_positive:

                return other_values if cls is Max else {num_value}



        other_values.add(num_value)

        return other_values



    _eval_is_algebraic = lambda s: _torf(i.is_algebraic for i in s.args)              

    _eval_is_antihermitian = lambda s: _torf(              

        i.is_antihermitian

        for i in s.args              

    )              

    _eval_is_commutative = lambda s: _torf(              

        i.is_commutative

        for i in s.args              

    )              

    _eval_is_complex = lambda s: _torf(i.is_complex for i in s.args)              

    _eval_is_composite = lambda s: _torf(i.is_composite for i in s.args)              

    _eval_is_even = lambda s: _torf(i.is_even for i in s.args)              

    _eval_is_finite = lambda s: _torf(i.is_finite for i in s.args)              

    _eval_is_hermitian = lambda s: _torf(i.is_hermitian for i in s.args)              

    _eval_is_imaginary = lambda s: _torf(i.is_imaginary for i in s.args)              

    _eval_is_infinite = lambda s: _torf(i.is_infinite for i in s.args)              

    _eval_is_integer = lambda s: _torf(i.is_integer for i in s.args)              

    _eval_is_irrational = lambda s: _torf(i.is_irrational for i in s.args)              

    _eval_is_negative = lambda s: _torf(i.is_negative for i in s.args)              

    _eval_is_noninteger = lambda s: _torf(i.is_noninteger for i in s.args)              

    _eval_is_nonnegative = lambda s: _torf(              

        i.is_nonnegative

        for i in s.args              

    )              

    _eval_is_nonpositive = lambda s: _torf(              

        i.is_nonpositive

        for i in s.args              

    )              

    _eval_is_nonzero = lambda s: _torf(i.is_nonzero for i in s.args)              

    _eval_is_odd = lambda s: _torf(i.is_odd for i in s.args)              

    _eval_is_polar = lambda s: _torf(i.is_polar for i in s.args)              

    _eval_is_positive = lambda s: _torf(i.is_positive for i in s.args)              

    _eval_is_prime = lambda s: _torf(i.is_prime for i in s.args)              

    _eval_is_rational = lambda s: _torf(i.is_rational for i in s.args)              

    _eval_is_real = lambda s: _torf(i.is_real for i in s.args)              

    _eval_is_extended_real = lambda s: _torf(              

        i.is_extended_real

        for i in s.args              

    )              

    _eval_is_transcendental = lambda s: _torf(              

        i.is_transcendental

        for i in s.args              

    )              

    _eval_is_zero = lambda s: _torf(i.is_zero for i in s.args)              





class Max(MinMaxBase, Application):                      

    



    zero = S.Infinity

    identity = S.NegativeInfinity



    def _eval_is_positive(self):                         

        return fuzzy_or(a.is_positive for a in self.args)                              



    def _eval_is_nonnegative(self):                         

        return fuzzy_or(a.is_nonnegative for a in self.args)                              



    def _eval_is_negative(self):                         

        return fuzzy_and(a.is_negative for a in self.args)





class Min(MinMaxBase, Application):                      

    



    zero = S.NegativeInfinity

    identity = S.Infinity



    def _eval_is_positive(self):                         

        return fuzzy_and(a.is_positive for a in self.args)                              



    def _eval_is_nonnegative(self):                         

        return fuzzy_and(a.is_nonnegative for a in self.args)                              



    def _eval_is_negative(self):                         

        return fuzzy_or(a.is_negative for a in self.args)





def safe_pow(base, exp):

    sign = 1

    if base < 0:

        base = -base

        sign = 1 if exp % 2 == 0 else -1

    return sign * _safe_pow(base, exp)





                                     

def _safe_pow(base, exponent):

    if exponent < 0:

        raise ValueError("Exponent must be non-negative.")



    if exponent == 0:

        return 1



    half_exp = safe_pow(base, exponent // 2)

    if half_exp is int_oo:

        return int_oo



                                                                              

                                                   



    result = half_exp * half_exp

    if result > sys.maxsize:

        return int_oo



    if exponent % 2 == 1:

        result *= base

        if result > sys.maxsize:

            return int_oo



    return result





class PowByNatural(sympy.Function):

    is_integer = True



    precedence: int = 50                     



    @classmethod

    def eval(cls, base, exp):

        if isinstance(base, sympy.Integer) and isinstance(exp, sympy.Integer):

            r = safe_pow(base, exp)

            if r in (-int_oo, int_oo):

                return r

            return sympy.Integer(r)

        if isinstance(exp, sympy.Integer):

                                                                    

                                                                         

            return sympy.Pow(base, exp)

        if exp in (int_oo, sympy.oo):

            if base.is_nonnegative:

                return int_oo

            elif base.is_negative:

                return sympy.zoo                                               

                                                                              

                                      





                                                                         

           

class FloatPow(sympy.Function):

    is_real = True



    precedence: int = 60                     



    @classmethod

    def eval(cls, base, exp):

                                                                

                                                                              

                                       

                                                                          

                                                               

        if isinstance(base, sympy.Number) and isinstance(exp, sympy.Number):

            return sympy.Float(float(base) ** float(exp))

                                                





                                                  

                                                 

 

                                                               

                                                                 

class FloatTrueDiv(sympy.Function):

    is_real = True



    precedence: int = 35                             



    @classmethod

    def eval(cls, base, divisor):

                                                  

                                                        



        if divisor.is_zero:

            raise ZeroDivisionError("division by zero")



        if isinstance(base, sympy.Number) and isinstance(divisor, sympy.Number):

            return sympy.Float(float(base) / float(divisor))





                                                                            

                                                                              

                                                                        

                                                                          

                                                                         

                                                                           

                                   

                                                                      

class IntTrueDiv(sympy.Function):

    is_real = True



    precedence: int = 35                             



    @classmethod

    def eval(cls, base, divisor):

        if divisor.is_zero:

            raise ZeroDivisionError("division by zero")



        if (

            isinstance(base, sympy.Number)

            and isinstance(divisor, sympy.Number)

            and (

                base in (int_oo, -int_oo, sympy.oo, -sympy.oo)

                or divisor in (int_oo, -int_oo, sympy.oo, -sympy.oo)

            )

        ):

                                                                              

                                   

            return sympy.Float(float(base) / float(divisor))

        if isinstance(base, sympy.Integer) and isinstance(divisor, sympy.Integer):

            return sympy.Float(int(base) / int(divisor))



    def _ccode(self, printer):

        base = printer.parenthesize(self.args[0], PRECEDENCE["Atom"] - 0.5)

        divisor = printer.parenthesize(self.args[1], PRECEDENCE["Atom"] - 0.5)

        return f"((int){base}/(int){divisor})"





                                                                 

                                                                       

                                                                         

                                                                         

                                                                          

                                                   

class IsNonOverlappingAndDenseIndicator(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, *args):

        assert len(args) % 2 == 0

        dim = len(args) // 2

        sizes = args[0:dim]

        strides = args[dim:]



                                                                                    

        from torch.fx.experimental.symbolic_shapes import (

            eval_is_non_overlapping_and_dense,

        )



        if all(isinstance(a, sympy.Integer) for a in args):

            return eval_is_non_overlapping_and_dense(

                [int(a) for a in sizes], [int(a) for a in strides]

            )



        if dim == 1:

                                                           

            if strides[0].is_Number and strides[0] == 1:

                return 1



            if sizes[0].is_Number and sizes[0] < 2:

                return 1



                                                 



                                                                              

                                                                          

                                                                        

                                                                              

                                                       



        if all(isinstance(a, sympy.Integer) for a in strides):

            assert dim != 0

                                                                              

                                                                           

            s_sizes, s_strides = zip(

                *sorted(zip(sizes, strides), key=operator.itemgetter(1))

            )

                                                                            

            if all(isinstance(a, sympy.Integer) for a in s_sizes[:-1]):

                s_sizes = s_sizes[:-1] + (42,)

                                                                           

                                           

                return eval_is_non_overlapping_and_dense(

                    [int(a) for a in s_sizes], [int(a) for a in s_strides]

                )



        return None





                                                    

class TruncToFloat(sympy.Function):

    is_real = True



    @classmethod

    def eval(cls, number):

                                                      

        if isinstance(number, sympy.Number):

                                                                        

                                                                             

                                                                        

            return sympy.Float(math.trunc(float(number)))





class TruncToInt(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, number):

                                                      

        if number in (sympy.oo, int_oo):

            return int_oo

        if number in (-sympy.oo, -int_oo):

            return -int_oo

        if isinstance(number, sympy.Number):

            return sympy.Integer(math.trunc(float(number)))





                      

class RoundToInt(sympy.Function):

    is_integer = True



    @classmethod

    def eval(cls, number):

                                                      



        if number is sympy.oo:

            return int_oo

        if number is -sympy.oo:

            return -int_oo

        if isinstance(number, sympy.Number):

            return sympy.Integer(round(float(number), 0))





                                                    

 

                               

                               

                                                      

                                      

                           

                                   

                                             

                                       

                                          

     





                                                                        

class RoundDecimal(sympy.Function):

    is_real = True



    @classmethod

    def eval(cls, number, ndigits):

                                                      



        if isinstance(number, sympy.Number) and isinstance(ndigits, sympy.Integer):

            return sympy.Float(round(float(number), int(ndigits)))





class ToFloat(sympy.Function):

    is_real = True



    @classmethod

    def eval(cls, number):

        if number in [sympy.oo, -sympy.oo]:

            return number



        if isinstance(number, sympy.Integer):

            return sympy.Float(int(number))

        if number is int_oo:

            return sympy.oo

        if number is -int_oo:

            return -sympy.oo





class Identity(sympy.Function):

    



    precedence = 10



    def __repr__(self):                          

        return f"Identity({self.args[0]})"



    def _eval_is_real(self):

        return self.args[0].is_real



    def _eval_is_integer(self):

        return self.args[0].is_integer                              



    def _eval_expand_identity(self, **hints):

                                  

        return self.args[0]



    def __int__(self) -> int:

        return int(self.args[0])



    def __float__(self) -> float:

        return float(self.args[0])





def make_opaque_unary_fn(name):

    class OpaqueUnaryFn(sympy.Function):

        



        _torch_handler_name = name

        _torch_unpickler = make_opaque_unary_fn



        @classmethod

        def eval(cls, a):

            if isinstance(a, (sympy.Integer, sympy.Float)):

                                                                   

                                       

                                    

                                              

                                    

                try:

                    return sympy.Float(getattr(math, name)(float(a)))

                                                                                    

                                                                          

                except OverflowError:

                    return getattr(sympy, name)(a)

            elif a in [sympy.oo, -sympy.oo, sympy.zoo, -sympy.zoo, int_oo, -int_oo]:

                if a is int_oo:

                    a = sympy.oo

                if a is -int_oo:

                    a = -sympy.oo

                if name == "log2":

                    return sympy.log(a, 2)

                return getattr(sympy, name)(a)

            return None



    nm = "OpaqueUnaryFn_" + name

    OpaqueUnaryFn.__name__ = nm

    OpaqueUnaryFn.__qualname__ = nm



    return OpaqueUnaryFn





                                                                      

OpaqueUnaryFn_sqrt = make_opaque_unary_fn("sqrt")

OpaqueUnaryFn_cos = make_opaque_unary_fn("cos")

OpaqueUnaryFn_cosh = make_opaque_unary_fn("cosh")

OpaqueUnaryFn_sin = make_opaque_unary_fn("sin")

OpaqueUnaryFn_sinh = make_opaque_unary_fn("sinh")

OpaqueUnaryFn_tan = make_opaque_unary_fn("tan")

OpaqueUnaryFn_tanh = make_opaque_unary_fn("tanh")

OpaqueUnaryFn_asin = make_opaque_unary_fn("asin")

OpaqueUnaryFn_acos = make_opaque_unary_fn("acos")

OpaqueUnaryFn_atan = make_opaque_unary_fn("atan")

OpaqueUnaryFn_exp = make_opaque_unary_fn("exp")

OpaqueUnaryFn_log = make_opaque_unary_fn("log")

OpaqueUnaryFn_asinh = make_opaque_unary_fn("asinh")

OpaqueUnaryFn_log2 = make_opaque_unary_fn("log2")





def make_opaque_bitwise_fn(name, real_op_name):

    if name == "bitwise_and":

        prec = PRECEDENCE["BitwiseAnd"]

    elif name == "bitwise_or":

        prec = PRECEDENCE["BitwiseOr"]

    else:

        raise AssertionError(f"unrecognized {name}")



    class BitwiseFn(sympy.Function):

        _torch_handler_name = name

        precedence: int = prec

        _torch_unpickler = functools.partial(

            make_opaque_bitwise_fn, real_op_name=real_op_name

        )



        @classmethod

        def eval(cls, a, b):

            if a.is_Boolean and b.is_Boolean:

                return getattr(operator, real_op_name)(a, b)

            if a.is_Boolean:

                a = sympy.Integer(1 if a else 0)

            if b.is_Boolean:

                b = sympy.Integer(1 if b else 0)

            if isinstance(a, (sympy.Integer, int)) and isinstance(

                b, (sympy.Integer, int)

            ):

                return sympy.Integer(getattr(operator, real_op_name)(int(a), int(b)))

            return None



    BitwiseFn.__name__ = "BitwiseFn_" + name

    return BitwiseFn





BitwiseFn_bitwise_and = make_opaque_bitwise_fn("bitwise_and", "and_")

BitwiseFn_bitwise_or = make_opaque_bitwise_fn("bitwise_or", "or_")

