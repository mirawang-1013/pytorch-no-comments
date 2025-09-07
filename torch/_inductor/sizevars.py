                          

import functools

import itertools

import logging

from collections.abc import Iterable, Sequence

from typing import Any, Callable, cast, Optional, Union



import sympy

from sympy import Expr



from torch.fx.experimental.symbolic_shapes import (

    free_symbols,

    has_free_unbacked_symbols,

    ShapeEnv,

)

from torch.utils._ordered_set import OrderedSet

from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch.utils._sympy.symbol import symbol_is_type, SymT

from torch.utils._sympy.value_ranges import bound_sympy, IntInfinity, ValueRanges



from .runtime.runtime_utils import is_power_of_2

from .utils import (

    has_free_symbols,

    sympy_index_symbol,

    sympy_index_symbol_with_prefix,

    sympy_subs,

    VarRanges,

)

from .virtualized import V





log = logging.getLogger(__name__)





def statically_known_true(

    shape_env: ShapeEnv,

    expr: Union[sympy.Basic, bool],

    axioms: Optional[tuple[sympy.Expr]] = None,

    var_to_range: Optional[tuple[tuple[sympy.Symbol, ValueRanges[Any]]]] = None,

) -> bool:

    if expr in (True, False):

        return bool(expr)



    try:

        simplified = shape_env._maybe_evaluate_static(

            expr,

            axioms=axioms,

            var_to_range=var_to_range,

        )

        if simplified is not None:

            return bool(simplified)

    except Exception:

        log.debug("Could not simplify  %s", expr, exc_info=True)



    return False





                                                                             

                                                                              

                                                                      

class SizeVarAllocator:

    



    def __init__(self, shape_env=None) -> None:

        super().__init__()

        if shape_env is None:

            shape_env = ShapeEnv()

        self.shape_env = shape_env

        self.var_to_val = self.shape_env.var_to_val

        self.replacements: dict[sympy.Symbol, Expr] = self.shape_env.replacements

        self.unbacked_replacements: Optional[dict[Expr, Expr]] = None

                                                                                           

                                                                        

                                                                            

                                                                            

                                                                    

                                                                       

                                                                         

                                                                            

                                                                        

                                         

        self.precomputed_replacements: dict[Expr, sympy.Symbol] = {}

        self.inv_precomputed_replacements: dict[sympy.Symbol, Expr] = {}

        self.stride_vars = self.make_stride_vars_cache()

        self.simplify_with_ranges = self.make_simplify_with_ranges_cache()

        self._simplify_loops = self.make_simplify_loops_cache()



    def simplify(self, expr: Expr):

        return sympy.expand(expr).xreplace(self.replacements)



    def make_simplify_with_ranges_cache(self) -> Callable[[Expr, VarRanges], Expr]:

        

        cache: dict[tuple[Any, ...], Expr] = {}

        replacement_count = len(self.replacements)



        def simplify_with_ranges(expr: Expr, var_ranges: VarRanges) -> Expr:

            nonlocal replacement_count

            if replacement_count != len(self.replacements):

                                                             

                cache.clear()

                replacement_count = len(self.replacements)

            key = (expr, *var_ranges.items())

            result = cache.get(key, None)

            if result is None:

                result = self._simplify_with_ranges(expr, var_ranges)

                cache[key] = result

                if result != expr:

                    cache[(result, *var_ranges.items())] = result

            return result



        return simplify_with_ranges



    def make_simplify_loops_cache(self):

        

        cache: dict[tuple[Any, ...], Any] = {}

        replacement_count = len(self.replacements)



        def simplify_loops(index_vars, sizes, index_formulas):

            nonlocal replacement_count

            if replacement_count != len(self.replacements):

                                                             

                cache.clear()

                replacement_count = len(self.replacements)

            key = (*index_vars, *sizes, *index_formulas)

            result = cache.get(key, None)

            if result is None:

                result = self._simplify_loops_impl(index_vars, sizes, index_formulas)

                cache[key] = result

            return result



        return simplify_loops



    def _simplify_with_ranges(self, expr: Expr, var_ranges: VarRanges) -> Expr:

        



        expr = join_dimensions(self.simplify(expr))

        original_expr = expr



        var_to_range = dict(self.shape_env.var_to_range)

        var_to_range.update(

            {

                k: ValueRanges(

                    0, max(0, v - 1) if not has_free_symbols([v]) else IntInfinity()

                )

                for k, v in var_ranges.items()

            }

        )

        for var in expr.free_symbols:

            if var not in var_to_range:

                var_to_range[var] = ValueRanges(0, IntInfinity())



        var_to_range_tuple = cast(

            tuple[tuple[sympy.Symbol, ValueRanges[sympy.Expr]]],

            tuple(var_to_range.items()),

        )



        axioms = []

        for var, upper_bound in var_ranges.items():

            axioms.append(0 <= var)

            axioms.append(var < upper_bound)

        axioms = tuple(axioms) + self.shape_env.get_axioms()



        def statically_known(expr):

            evaluated = self.shape_env._maybe_evaluate_static(

                expr,

                axioms=axioms,

                var_to_range=var_to_range_tuple,

            )

            return bool(evaluated)



        def remove_zero_terms(base, divisor):

            

            if not statically_known(base >= 0):

                return base



            for v in base.free_symbols:

                if v in var_ranges:

                                                             

                                                                         

                    rest = sympy.Wild("_rest", exclude=[v])

                    m = base.match(v + rest)

                    if m and v not in m[rest].free_symbols:

                        gcd = sympy.gcd(m[rest], divisor)

                        if gcd == divisor:

                            if statically_known(v < divisor):

                                base = m[rest]

            return base



        def visit_indexing_div(base, divisor):

            return FloorDiv(remove_zero_terms(base, divisor), divisor)



        def visit_modular_indexing(base, divisor, modulus):

            base = remove_zero_terms(base, divisor)



            can_remove_mod = statically_known(base >= 0) and statically_known(

                base < modulus * divisor

            )



            if can_remove_mod:

                return FloorDiv(base, divisor)

            return ModularIndexing(base, divisor, modulus)



        if expr.has(ModularIndexing):

            expr = expr.replace(

                ModularIndexing(

                    sympy.Wild("base", integer=True),

                    sympy.Wild("divisor", integer=True),

                    sympy.Wild("modulus", integer=True),

                ),

                visit_modular_indexing,

            )



        if expr.has(FloorDiv):

            expr = expr.replace(

                FloorDiv(

                    sympy.Wild("base", integer=True),

                    sympy.Wild("divisor", integer=True),

                ),

                visit_indexing_div,

            )



        if expr != original_expr:

            return self._simplify_with_ranges(expr, var_ranges)

        return expr



    def _simplify_loops_impl(

        self, index_vars: list[sympy.Symbol], sizes, index_formulas

    ):

        

        sizes = list(map(self.simplify, sizes))



        strides = [

                                                                            

                                                                          

                                                                               

                                                            

            (

                self.stride_vars(x, index_vars)

                if isinstance(x, sympy.Expr)

                else [0] * len(index_vars)

            )

            for x in index_formulas

        ]

        assert len(sizes) == len(strides[0]), (len(sizes), len(strides[0]))



        for i in range(len(sizes)):

            if sizes[i] == 1:

                            

                sizes[i] = None



        def can_merge_dims(a, b):

            for k in range(len(strides)):

                if self.simplify(strides[k][a] * sizes[a]) == self.simplify(

                    strides[k][b]

                ):

                                                                

                    va = index_vars[a]

                    vb = index_vars[b]

                    m1 = sympy_index_symbol("_merge_tester1")

                    m2 = sympy_index_symbol("_merge_tester2")

                                                                                          

                                                                       

                    expr1 = sympy_subs(index_formulas[k], {va: m1 * sizes[a], vb: m2})

                    expr2 = sympy_subs(index_formulas[k], {va: 0, vb: (m1 + m2)})

                    if self.simplify(expr1) == self.simplify(expr2):

                        continue

                return False

            return True



        changed = True

        while changed:

            changed = False

            for i, j in itertools.product(

                reversed(range(len(sizes))), reversed(range(len(sizes)))

            ):

                if i == j or sizes[i] is None or sizes[j] is None:

                    continue

                if can_merge_dims(i, j):

                    changed = True

                    sizes[i] = sizes[i] * sizes[j]

                    sizes[j] = None



        def reindex(index):

            it = list(reversed(index))

            new_index = []

            for size in sizes:

                if size is None:

                    new_index.append(sympy.S.Zero)

                else:

                    new_index.append(it.pop())

            assert not it

            return new_index



        def prune(index):

            assert len(index) == len(sizes)

            return [i for i, s in zip(index, sizes) if s is not None]



        return [x for x in sizes if x is not None], reindex, prune



                                  

                                                                                                 

                                                                                   

                                                                                           

                                      

    def statically_known_true(self, expr: Union[sympy.Basic, bool]) -> bool:

        

        return statically_known_true(self.shape_env, expr)



    def statically_known_equals(

        self, left: Union[Expr, int], right: Union[Expr, int]

    ) -> bool:

        

        return self.statically_known_true(sympy.Eq(left, right))                          



    def statically_known_list_equals(

        self, left: Sequence[Expr], right: Sequence[Expr]

    ) -> bool:

        

        return len(left) == len(right) and all(

            self.statically_known_equals(l, r) for l, r in zip(left, right)

        )



    def statically_known_leq(self, left: Expr, right: Union[Expr, int]) -> bool:

        

        expr = left <= right

        return self.statically_known_true(expr)



    def statically_known_geq(self, left: Expr, right: Union[Expr, int]) -> bool:

        

        expr = left >= right

        return self.statically_known_true(expr)



    def statically_known_lt(self, left: Expr, right: Union[Expr, int]) -> bool:

        

        expr = left < right

        return self.statically_known_true(expr)



    def statically_known_gt(self, left: Expr, right: Union[Expr, int]) -> bool:

        

        expr = left > right

        return self.statically_known_true(expr)



    def statically_known_multiple_of(

        self, numerator: Expr, denominator: Union[Expr, int]

    ) -> bool:

        

                                                                                                   

                                                         

        if has_free_unbacked_symbols(numerator) or has_free_unbacked_symbols(

            denominator

        ):

            return False



        if len(free_symbols(numerator)) > 20:

            return False



        expr = sympy.Eq(numerator % denominator, 0)

        return self.statically_known_true(expr)                          



    def statically_known_power_of_2(self, expr: Expr) -> bool:

        

        return isinstance(expr, sympy.Integer) and is_power_of_2(int(expr))



                                                                              

                                                                                

                                                                        

    def expect_true(self, expr: Expr) -> bool:

        

        if not self.statically_known_true(expr):

            return self.shape_env.guard_or_defer_runtime_assert(

                expr, "sizevars.expect_true"

            )

        return True



    def check(self, expr: Expr) -> None:

        

        expr = sympy_subs(expr, self.inv_precomputed_replacements)

        assert self.expect_true(expr)



    def check_equals(self, left: Expr, right: Expr) -> None:

        

        self.check(sympy.Eq(left, right))

        return left



    def check_equals_and_simplify(self, left: Expr, right: Expr) -> Expr:

        

        self.check(sympy.Eq(left, right))

        return sympy_subs(left, self.inv_precomputed_replacements)



    def check_leq(self, left: Expr, right: Expr) -> None:

        self.check(sympy.Le(left, right))



    def check_lt(self, left: Expr, right: Expr) -> None:

        self.check(sympy.Lt(left, right))



                                                                                 

                                                                                  

    def guard_or_false(self, left):

        return self.evaluate_expr(left, fallback_value=False)



    def guard_or_true(self, left):

        return self.evaluate_expr(left, fallback_value=True)



                                                                    

                                                                       

                                                      



                                                                              

                                                                          

                                                                         

                                                                

    def evaluate_expr(

        self,

        left: Union[Expr, sympy.logic.boolalg.Boolean],

        size_oblivious: bool = False,

        fallback_value: Optional[bool] = None,

    ) -> bool:

        assert isinstance(left, (Expr, sympy.logic.boolalg.Boolean)), type(left)

        return self.shape_env.evaluate_expr(

            sympy.sympify(left),

            size_oblivious=size_oblivious,

            fallback_value=fallback_value,

        )



    def evaluate_min(self, left: Expr, right: Expr) -> Expr:

        

        if isinstance(left, Expr):

            left = sympy_subs(left, self.inv_precomputed_replacements)                          

        if isinstance(right, Expr):

            right = sympy_subs(right, self.inv_precomputed_replacements)                          

        try:

            lv = self.size_hint_or_throw(left)

            rv = self.size_hint_or_throw(right)

        except TypeError:                    

            if left == right or self.statically_known_leq(left, right):

                return left

            if self.statically_known_leq(right, left):

                return right

            gcd = sympy.gcd(left, right)

            if left == gcd:                               

                return left

            if right == gcd:

                return right

            raise TypeError(

                f"evaluate_min({left}, {right}) with unbacked symints"

            ) from None

        if lv <= rv:

            self.check_leq(left, right)

            return left

        else:

            self.check_leq(right, left)

            return right



    def evaluate_max(self, left: Expr, right: Expr) -> Expr:

        

                                                                

                                                                    

        min_val = self.evaluate_min(left, right)

        return right if min_val is left else left



    def guard_int(self, expr: Union[Expr, int]) -> int:

        

        if isinstance(expr, int):

            return expr

        val = self.size_hint_or_throw(expr)

        self.check_equals(expr, sympy.Integer(val))

        return int(val)



    def guard_int_seq(self, left: Sequence[Union[Expr, int]]) -> list[int]:

        

        return [self.guard_int(x) for x in left]



    def remove_precomputed_replacements(self, expr: Expr) -> Expr:

        if any(symbol_is_type(s, SymT.PRECOMPUTED_SIZE) for s in expr.free_symbols):                              

            return sympy_subs(expr, self.inv_precomputed_replacements)                          

        return expr



    def symbolic_hint(

        self, expr: Union[Expr, int], hint_override: Optional[int] = None

    ) -> Union[Expr, int]:

        if isinstance(expr, int):

            return expr

                                                                          

        expr = self.simplify(expr)

        if not isinstance(expr, Expr):

            assert isinstance(expr, int)

            return expr

        free_symbols = expr.free_symbols

        if not free_symbols:

            try:

                return int(expr)                              

            except TypeError:

                return expr             



        if hint_override:

            return hint_override



        expr = self.remove_precomputed_replacements(expr)

        return sympy_subs(expr, self.var_to_val)



    def size_hint(

        self,

        expr: Union[Expr, int],

        *,

        fallback: Optional[int] = None,

        hint_override: Optional[int] = None,

    ) -> int:

        out = self.symbolic_hint(expr, hint_override=hint_override)

        if not isinstance(out, (int, sympy.Integer)) and fallback is not None:

                                                      

            unbacked_sym_vrs = {

                s: self.shape_env.var_to_range.get(s, None) for s in out.free_symbols

            }

            if all(vr is not None for vr in unbacked_sym_vrs.values()):

                hint_vr = bound_sympy(out, unbacked_sym_vrs)                          

                if isinstance(hint_vr.lower, (int, sympy.Integer)):

                    fallback = max(fallback, int(hint_vr.lower))

                if isinstance(hint_vr.upper, (int, sympy.Integer)):

                    fallback = min(fallback, int(hint_vr.upper))

            return fallback



        try:

            return int(out)

        except Exception:

            log.debug("failed on: %s", out)

            raise



    def size_hint_or_throw(self, expr: Union[Expr, int]) -> int:

                                                                                    

        out = self.symbolic_hint(expr)

        try:

            return int(out)

        except Exception:

            log.debug("failed on: %s", out, exc_info=True)

            raise



    def size_hints(

        self,

        exprs: Iterable[Union[Expr, int]],

        *,

        fallback: Optional[int] = None,

        hint_override: Optional[int] = None,

    ) -> tuple[int, ...]:

        return tuple(

            self.size_hint(x, fallback=fallback, hint_override=hint_override)

            for x in exprs

        )



    def size_hints_or_throw(

        self,

        exprs: Iterable[Union[Expr, int]],

    ) -> tuple[int, ...]:

                                                                                     

        return tuple(self.size_hint_or_throw(x) for x in exprs)



    def _lru_cache(self, fn, maxsize=None):

        

        fn_cache = functools.lru_cache(maxsize)(fn)

        prior_len = len(self.replacements)



        @functools.wraps(fn)

        def wrapper(*args, **kwargs):

            nonlocal prior_len

            if prior_len != len(self.replacements):

                prior_len = len(self.replacements)

                fn_cache.cache_clear()

            return fn_cache(*args, **kwargs)



        return wrapper



    def make_stride_vars_cache(self):

        cache = self._lru_cache(self._stride_vars)



        def stride_vars(

            index: Expr,

            vars: Sequence[sympy.Symbol],

            support_vars: Optional[Sequence[sympy.Symbol]] = None,

        ) -> list[Expr]:

            if not support_vars:

                support_vars = vars

            return cache(index, tuple(vars), tuple(support_vars))



        return stride_vars



    def _stride_vars(

        self,

        index: Expr,

        vars: Sequence[sympy.Symbol],

        support_vars: Sequence[sympy.Symbol],

    ) -> list[Expr]:

        

        strides = []

        index = self.simplify(index)

                           

        index = index - sympy_subs(

            index, {v: sympy.S.Zero for v in support_vars if v != 0}

        )

        for i in range(len(vars)):

                                     

            index_dim = sympy_subs(

                index,

                {

                    support_vars[j]: sympy.S.Zero

                    for j in range(len(support_vars))

                    if vars[i] != support_vars[j] and support_vars[j] != 0

                },

            )

            v = vars[i]

            if v == 0:

                strides.append(sympy.S.Zero)

            else:

                                                              

                strides.append(

                    sympy_subs(index_dim, {v: sympy.S.One})

                    - sympy_subs(index_dim, {v: sympy.S.Zero})

                )

        return strides



    def _get_unbacked_replacements(self) -> dict[Expr, Expr]:

        

        if self.unbacked_replacements is not None:

            return self.unbacked_replacements



        self.unbacked_replacements = {}

        for assertions in self.shape_env.deferred_runtime_asserts.values():

            for assertion in assertions:

                if not isinstance(assertion.expr, sympy.Equality):

                    continue



                lhs, rhs = assertion.expr.lhs, assertion.expr.rhs

                l2r = lhs.compare(rhs) == 1                           

                src = lhs if l2r else rhs

                dst = rhs if l2r else lhs



                existing_replacement = self.unbacked_replacements.get(src, None)

                if existing_replacement and isinstance(

                    existing_replacement, sympy.Symbol

                ):

                                                               

                    continue

                self.unbacked_replacements[src] = dst

        return self.unbacked_replacements



    @functools.lru_cache              

    def _sub_unbacked_exprs(self, expr: Expr) -> Expr:

                                                              

        replacements = self._get_unbacked_replacements()

        while True:

            new_expr = expr.subs(replacements)

            if new_expr == expr:

                return new_expr

            expr = sympy.factor(new_expr)



    def atomically_apply_size_hint(

        self, expr: Union[Expr, int], *, fallback: Optional[int] = None

    ) -> Union[Expr, int]:

        if isinstance(expr, (int, sympy.Integer)):

            return int(expr)



        if has_free_unbacked_symbols(expr):

                                                               

                                                        

            expr = self._sub_unbacked_exprs(sympy.factor(expr))



                                                                     

                                                                              

                                                                                  

                                                                

        assert isinstance(expr, Expr), type(expr)

        free_symbols = expr.free_symbols

        size_dict = {

            symbol: V.graph.sizevars.size_hint(symbol, fallback=fallback)

            for symbol in free_symbols

        }

        return expr.subs(size_dict)



    def offset_var(self, index: Expr, vars: Sequence[sympy.Symbol]) -> Expr:

        

        index = self.simplify(index)

        return sympy_subs(index, {v: sympy.S.Zero for v in vars if v != 0})



    def stride_hints(

        self,

        index: Expr,

        vars: Sequence[sympy.Symbol],

        support_vars: Optional[Sequence[sympy.Symbol]] = None,

    ) -> list[int]:

        for v in index.free_symbols:

            if symbol_is_type(v, SymT.INDIRECT):                              

                index = sympy_subs(index, {v: 0})                           

        result = []

        for s in self.stride_vars(index, vars, support_vars):

            try:

                result.append(self.size_hint_or_throw(s))

            except TypeError:

                result.append(0)

        return result



    def stride_order(self, index: Expr, vars: list[sympy.Symbol]) -> list[int]:

        strides = tuple(map(abs, self.stride_hints(index, vars)))

        order = list(range(len(strides)))

        order.sort(key=lambda x: (strides[x] == 0, strides[x]))

        return order



    def lookup_precomputed_size(self, expr: Expr) -> Expr:

        if (

            isinstance(expr, (int, sympy.Symbol, sympy.Number))

            or expr.is_number

            or expr.is_symbol

        ):

            return expr

        expr = self.remove_precomputed_replacements(expr)

        if expr not in self.precomputed_replacements:

            sym = sympy_index_symbol_with_prefix(

                SymT.PRECOMPUTED_SIZE, len(self.precomputed_replacements)

            )

            self.precomputed_replacements[expr] = sym

            self.inv_precomputed_replacements[sym] = expr

        return self.precomputed_replacements[expr]



    def free_symbols(self) -> OrderedSet[sympy.Symbol]:

        return OrderedSet(self.var_to_val.keys()) - OrderedSet(self.replacements.keys())



    def combine_modular_indexing_pairs(self, index: sympy.Expr) -> sympy.Expr:

        



        def _check_args(x, div, mod, is_first):

            if not isinstance(div, sympy.Integer) or not isinstance(mod, sympy.Integer):

                return False

            if div != 1:

                return False

            if mod <= 0:

                return False



            if is_first:

                                                                             

                if not isinstance(x, ModularIndexing):

                    return False

            else:

                                                                       

                        

                if not isinstance(x, sympy.Symbol) or not self.statically_known_geq(

                    x, 0

                ):

                    return False

            return True



        if isinstance(index, ModularIndexing):

            x, div, mod = index.args



            if not _check_args(x, div, mod, True):

                return index



            x2, div2, mod2 = x.args



            if not _check_args(x2, div2, mod2, False):

                return index



            if mod2 % mod != 0:

                return index



            return ModularIndexing(x2, 1, mod)



        return index



    def expand_floor_div(

        self, index: sympy.Expr

    ) -> Union[bool, tuple[sympy.Expr, sympy.Expr]]:

        

        if not isinstance(index, sympy.Add):

            return False

        terms = index.args



        if len(terms) < 2:

            return False

        floor_div_index = -1

        varlist = []

        factorlist = []

        for idx, term in enumerate(terms):

            if isinstance(term, sympy.Mul):

                                                                           

                                   

                                   

                                   

                               

                if len(term.args) != 2:

                    return False

                factor, var = term.args

                varlist.append(var)

                factorlist.append(factor)

                if not isinstance(factor, sympy.Integer) or not isinstance(

                    var, sympy.Symbol

                ):

                    return False

                                                                                   

                                            

                if not self.statically_known_geq(var, 0):

                    return False

            elif isinstance(term, FloorDiv):

                var, factor = term.args

                if not isinstance(factor, sympy.Integer) or not isinstance(

                    var, sympy.Symbol

                ):

                    return False

                if not self.statically_known_geq(var, 0):

                    return False

                if floor_div_index >= 0:

                                                       

                    return False



                floor_div_index = idx

                varlist.append(var)

                                            

                factorlist.append(factor)

            else:

                return False



        if floor_div_index < 0:

            return False



                                                                   

        denominator = factorlist[floor_div_index]

        new_index = sympy.S.Zero



        for var, factor, idx in zip(varlist, factorlist, itertools.count()):

            if idx == floor_div_index:

                new_index += var

            else:

                new_index += (factor * denominator) * var



        return new_index, denominator





def join_dimensions(expr: Expr) -> Expr:

    if not isinstance(expr, sympy.Add) or not expr.has(ModularIndexing):

        return expr                  

    return _join_dimensions_cached(expr)





@functools.lru_cache(256)

def _join_dimensions_cached(expr: Expr) -> Expr:

    

    assert isinstance(expr, sympy.Add)



    scale = sympy.Wild("scale", exclude=[0], integer=True)

    base = sympy.Wild("base", integer=True)

    divisor = sympy.Wild("divisor", integer=True)

    mod1 = sympy.Wild("modulus", integer=True)

    mod2 = sympy.Wild("modulus2", integer=True)

    for term1 in expr.args:

        m1 = term1.match(scale * ModularIndexing(base, divisor, mod1))

        if m1:

            for term2 in expr.args:

                m2 = term2.match(

                    m1[scale]

                    * m1[mod1]

                    * ModularIndexing(m1[base], m1[divisor] * m1[mod1], mod2)

                )

                if m2 and term1 != term2:

                    expr = join_dimensions(

                        expr

                        - term1

                        - term2

                        + m1[scale]

                        * ModularIndexing(m1[base], m1[divisor], m1[mod1] * m2[mod2])

                    )

                    return expr

    for term1 in expr.args:

        m1 = term1.match(scale * ModularIndexing(base, divisor, mod1))

        if m1:

            for term2 in expr.args:

                m2 = term2.match(

                    m1[scale] * m1[mod1] * FloorDiv(m1[base], m1[divisor] * m1[mod1])

                )

                if m2 is not None:                                                

                    expr = join_dimensions(

                        expr

                        - term1

                        - term2

                        + m1[scale] * FloorDiv(m1[base], m1[divisor])

                    )

                    return expr

    return expr





class SimplifyIndexing(V.WrapperHandler):                              

    



    def __init__(self, inner, var_ranges: VarRanges) -> None:

        super().__init__(inner)

        self.name = "SimplifyIndexing"

        self._simplify: Callable[[Expr], Expr] = (

            lambda index: V.graph.sizevars.simplify_with_ranges(index, var_ranges)

        )



    def load(self, name: str, index: sympy.Expr):

        return self._inner.load(name, self._simplify(index))



    def store(self, name, index, value, mode=None):

        return self._inner.store(name, self._simplify(index), value, mode=mode)



    def store_reduction(self, name, index, value):

        return self._inner.store_reduction(name, self._simplify(index), value)



    def index_expr(self, index, dtype):

        return self._inner.index_expr(self._simplify(index), dtype)



    def check_bounds(self, index, size, lower, upper):

        return self._inner.check_bounds(self._simplify(index), size, lower, upper)

