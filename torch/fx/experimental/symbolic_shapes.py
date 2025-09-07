from __future__ import annotations



import sympy

from sympy import S



from torch._prims_common import BoolLike, FloatLike, IntLike





"""
``torch.fx.experimental.symbolic_shapes`` provides interfaces for interacting with
our symbolic shapes reasoning system that is used heavily in torch.compile.  Although
this is not generally considered public API, when writing framework code in PyTorch
as well as extensions to PyTorch (e.g., in custom operator implementations), you may
need to make use of these APIs to setup dynamic shapes support appropriately.
"""



import abc

import atexit

import collections

import dis

import functools

import hashlib

import inspect

import itertools

import logging

import math

import operator

import os

import re

import sys

import threading

import traceback

from collections import Counter, defaultdict

from collections.abc import Generator, Iterator, Mapping, Sequence

from contextlib import _GeneratorContextManager, contextmanager

from dataclasses import asdict, dataclass, field

from enum import Enum

from typing import (

    Any,

    Callable,

    cast,

    Generic,

    NamedTuple,

    NoReturn,

    Optional,

    TYPE_CHECKING,

    TypeVar,

    Union,

)

from typing_extensions import deprecated, ParamSpec, TypeAlias, TypeGuard



import torch

import torch.fx

import torch.fx.traceback as fx_traceback

import torch.utils._pytree as pytree



                                                                           

from torch import SymBool, SymFloat, SymInt

from torch._C._functorch import get_unwrapped, is_batchedtensor

from torch._guards import ShapeGuard, SLoc, Source, TracingContext

from torch._logging import dtrace_structured, LazyString, structured, trace_structured

from torch._subclasses.meta_utils import is_sparse_any

from torch._utils_internal import signpost_event

from torch.fx.experimental import _config as config

from torch.fx.experimental.recording import (

    FakeTensorMeta,

    record_shapeenv_event,

    replay_shape_env_events,

    shape_env_check_state_equal,

    ShapeEnvEvent,

)

from torch.fx.experimental.sym_node import SymNode, SymTypes

from torch.types import py_sym_types

from torch.utils._ordered_set import OrderedSet

from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from torch.utils._sympy.functions import (

    Application,

    CeilToInt,

    CleanDiv,

    FloorDiv,

    FloorToInt,

    IntTrueDiv,

    IsNonOverlappingAndDenseIndicator,

    Max,

    Min,

    Mod,

    PythonMod,

    TruncToInt,

)

from torch.utils._sympy.numbers import int_oo

from torch.utils._sympy.printers import CppPrinter, PythonPrinter

from torch.utils._sympy.singleton_int import SingletonInt

from torch.utils._sympy.solve import try_solve

from torch.utils._sympy.symbol import make_symbol, symbol_is_type, SymT

from torch.utils._sympy.value_ranges import (

    bound_sympy,

    SymPyValueRangeAnalysis,

    ValueRangeError,

    ValueRanges,

)

from torch.utils._traceback import CapturedTraceback, format_frame





if TYPE_CHECKING:

    import types



    from torch import Tensor

    from torch._dynamo.source import TensorPropertySource

    from torch._subclasses.fake_tensor import FakeTensor

    from torch.types import BoolLikeType, FloatLikeType, IntLikeType





InputList = list

DimList = list



log = logging.getLogger(__name__)





class GuardOnDataDependentSymNode(RuntimeError):

    cond: sympy.Basic



    def __init__(self, cond: sympy.Basic, *args: Any) -> None:

        super().__init__(*args)

        self.cond = cond





class PendingUnbackedSymbolNotFound(RuntimeError):

    pass





aten = torch._ops.ops.aten                          



__all__ = [

    "guard_or_false",

    "guard_or_true",

    "has_symbolic_sizes_strides",

    "create_contiguous",

    "ShapeEnv",

    "is_concrete_int",

    "is_concrete_float",

    "is_concrete_bool",

    "has_static_value",

    "guard_int",

    "guard_float",

    "guard_scalar",

    "canonicalize_bool_expr",

    "hint_int",

    "SYMPY_INTERP",

    "free_symbols",

    "is_symbol_binding_fx_node",

    "is_nested_int",

    "SHAPEENV_EVENT_KEY",

    "CURRENT_NODE_KEY",

    "has_free_symbols",

    "has_free_unbacked_symbols",

    "sym_and",

    "sym_eq",

    "sym_or",

    "SymbolicContext",

    "StatelessSymbolicContext",

    "StatefulSymbolicContext",

    "SubclassSymbolicContext",

    "SymIntSymbolicContext",

    "TrackedFake",

    "statically_known_true",

    "statically_known_false",

    "guard_size_oblivious",

    "check_consistent",

    "compute_unbacked_bindings",

    "ConvertIntKey",

    "rebind_unbacked",

    "resolve_unbacked_bindings",

    "is_accessor_node",

    "ValueRangesSLoc",

    "SymIntEqByExpr",

    "Specialization",

]



                                                    

SHAPEENV_EVENT_KEY = "shapeenv_event"

CURRENT_NODE_KEY = "current_node"





def log_lru_cache_stats(wrapped_f: functools._lru_cache_wrapper[object]) -> None:

    log.debug(

        "lru_cache_stats %s: %s",

        wrapped_f.__name__,                              

        wrapped_f.cumulative_cache_info(),                              

    )





                                                                         

 

         

            

                    

                      

 

                                                                        

                                                                        

                                                        

 

                                                                                

                                                      

                                                 

SympyBoolean: TypeAlias = "sympy.logic.boolalg.Boolean"





_T = TypeVar("_T")

_SympyT = TypeVar("_SympyT", sympy.Expr, SympyBoolean, sympy.Basic)





class SymIntEqByExpr:

    



    val: Union[torch.SymInt, int]



    def __init__(self, val: Union[torch.SymInt, int]) -> None:

        self.val = val



    def __repr__(self) -> str:

        return repr(self.val)



    def _extract(self) -> sympy.Expr:

        if isinstance(self.val, torch.SymInt):

            return self.val.node.expr

        else:

            return sympy.Integer(self.val)



    def __eq__(self, other: object) -> bool:

        assert isinstance(other, SymIntEqByExpr)



                               

        if type(self.val) is int and type(other.val) is int:

            return self.val == other.val



        return self._extract() == other._extract()



    def __hash__(self) -> int:

        return hash(self._extract())





def _nested_int_aware_sort(

    tup: tuple[IntLikeType, int],

) -> tuple[int, IntLikeType, int]:

    return (

                                                  

                                                            

        (1, tup[0].node.nested_int_coeff(), tup[1])

        if is_nested_int(tup[0])

        else (0, *tup)

    )





                                                             

def lru_cache(

    maxsize: Optional[int],

) -> Callable[[Callable[..., _T]], functools._lru_cache_wrapper[_T]]:

    def inner(f: Callable[..., _T]) -> functools._lru_cache_wrapper[_T]:

        wrapped_f = functools.lru_cache(maxsize)(f)

        old_cache_clear = wrapped_f.cache_clear

        prev_hits = 0

        prev_misses = 0



                                                                            

                                                                             

                                                 



        def cumulative_cache_info() -> functools._CacheInfo:

            cur = wrapped_f.cache_info()

            return functools._CacheInfo(

                prev_hits + cur.hits,

                prev_misses + cur.misses,

                cur.maxsize,

                cur.currsize,

            )



        def new_cache_clear() -> None:

            nonlocal prev_hits, prev_misses

            cur = wrapped_f.cache_info()

            prev_hits += cur.hits

            prev_misses += cur.misses

            old_cache_clear()



        wrapped_f.cache_clear = new_cache_clear                                             

        wrapped_f.cumulative_cache_info = cumulative_cache_info                                             

        if log.isEnabledFor(logging.DEBUG):

            atexit.register(log_lru_cache_stats, wrapped_f)                          

        return wrapped_f



    return inner





                                                                           

                                                                         

@lru_cache(None)

def uninteresting_files() -> set[str]:

    import torch._compile

    import torch._dynamo.eval_frame

    import torch._inductor.sizevars

    import torch._library.custom_ops

    import torch._library.fake_impl

    import torch._logging

    import torch._subclasses.fake_tensor

    import torch._subclasses.meta_utils

    import torch.export._trace



    mods = [

        sys.modules[__name__],

        torch.export._trace,

        torch.fx.experimental.recording,

        torch.fx.experimental.sym_node,

        torch.fx.interpreter,

        torch.fx._symbolic_trace,

        torch,

        torch._compile,

        torch._dynamo.eval_frame,

        torch._inductor.sizevars,

        torch._library.custom_ops,

        torch._library.fake_impl,

        torch._subclasses.meta_utils,

        torch._subclasses.fake_tensor,

        torch._logging._internal,

        torch._logging.structured,

    ]

    import torch._dynamo.guards



    return (

        {inspect.getfile(m) for m in mods}

        | torch._dynamo.guards.uninteresting_files()

        | {"<string>"}

    )





class ConstraintViolationError(RuntimeError):

    pass





def has_symbolic_sizes_strides(elem: torch.Tensor) -> bool:

    return elem._has_symbolic_sizes_strides





Int: TypeAlias = Union[torch.SymInt, int]





def create_contiguous(shape: Sequence[Int]) -> list[Int]:

    strides: list[Int] = [1]

    for dim in reversed(shape[:-1]):

        strides.append(dim * strides[-1])                          

    return list(reversed(strides))





def hint_int(a: Union[torch.SymInt, int], fallback: Optional[int] = None) -> int:

    

    if isinstance(a, torch.SymInt):

        return a.node.require_hint(fallback)

    assert type(a) is int, a

    return a





Scalar: TypeAlias = Union[torch.SymInt, torch.SymFloat, torch.SymBool, int, float, bool]





def has_hint(a: Scalar) -> bool:

    if isinstance(a, SymTypes):

        return a.node.has_hint()

    return True





def is_concrete_int(a: IntLikeType) -> bool:

    

    assert isinstance(a, (SymInt, int))



    if isinstance(a, int):

        return True



    if isinstance(a.node.expr, sympy.core.numbers.Integer):

        return True



    return False





def is_concrete_float(a: FloatLikeType) -> bool:

    

    assert isinstance(a, (SymFloat, float))



    if isinstance(a, float):

        return True



    if isinstance(a.node.expr, sympy.core.numbers.Float):

        return True



    return False





def is_concrete_bool(a: BoolLikeType) -> bool:

    

    assert isinstance(a, (SymBool, bool))



    if isinstance(a, bool):

        return True



    if isinstance(

        a.node.expr, (sympy.logic.boolalg.BooleanTrue, sympy.logic.boolalg.BooleanFalse)

    ):

        return True



    return False





def has_static_value(a: Union[SymBool, SymFloat, SymInt, bool, float, int]) -> bool:

    

    assert isinstance(a, BoolLike + FloatLike + IntLike)

    if (

        isinstance(a, BoolLike)

        and is_concrete_bool(a)                          

        or isinstance(a, FloatLike)

        and is_concrete_float(a)                          

        or isinstance(a, IntLike)

        and is_concrete_int(a)                          

    ):

        return True



    assert isinstance(a, py_sym_types)

    return a.node.shape_env.bound_sympy(a.node.expr).is_singleton()                            





def guard_size_oblivious(expr: Union[torch.SymBool, bool]) -> bool:

    

    if isinstance(expr, torch.SymBool):

        return expr.node.guard_size_oblivious("", 0)

    else:

        assert isinstance(expr, bool), expr

        return expr





def check_consistent(new: _T, old: _T) -> None:

    

                                             

                                                      

    scalar_types = (torch.SymInt, torch.SymFloat, int, float)



    if isinstance(new, torch.Tensor):

        assert isinstance(old, torch.Tensor)

        torch._check(

            old.dim() == new.dim(), lambda: f"{old.shape} != {new.shape} (old != new)"

        )

                                                                      

                                                                 

                                                            

                               

        for i, j in zip(old.shape, new.shape):

            torch._check(i == j, lambda: f"{old.shape} != {new.shape} (old != new)")

                                 

    elif isinstance(new, scalar_types) and not isinstance(new, bool):

        assert isinstance(old, scalar_types) and not isinstance(old, bool), (

            f"{old} != {new}"

        )

        torch._check(old == new, lambda: f"{old} != {new} (old != new)")





def resolve_unbacked_bindings(

    shape_env: Optional[ShapeEnv],

    bindings: Optional[dict[sympy.Symbol, pytree.KeyPath]],

) -> Optional[dict[sympy.Symbol, pytree.KeyPath]]:

    

    if bindings is None:

        return None

    assert shape_env is not None

    return {shape_env.unbacked_renamings.get(k, k): v for k, v in bindings.items()}





Result: TypeAlias = Union[torch.Tensor, tuple[torch.Tensor, ...]]





def rebind_unbacked(

    shape_env: Optional[ShapeEnv], n: torch.fx.Node, result: Result

) -> None:

    



                                 

    if n.op == "placeholder":

        return



    if bindings := resolve_unbacked_bindings(

        shape_env, n.meta.get("unbacked_bindings")

    ):

        assert shape_env is not None

        for raw_u0, path in bindings.items():

            u1 = pytree.key_get(result, path)

                                                                                   

                                                       

             

                                                                    

                                                                          

                                                                        

                                                                          

                                                                          

             

                                                                           

                                                                          

                                                                       

                            

             

                                                                          

                                                                         

                                                                         

                                                                         

                                                                    

             

                                                                           

                                                                         

                                           

                                                                          

                                                                            

                                                                    

                                                                             

                                                   

             

                                                                          

                                                                         

                                                                            

                                                                         

                                  

             

                                          

                                                                            

                                                                          

                                                                            

                                                                          

                                                                         

            if isinstance(u1, int):

                log.info(

                    "rebind_unbacked: discard %s %s %s -> %s",

                    n.target,

                    raw_u0,

                    path,

                    u1,

                )

                continue



                                                          

            if u1.node.hint is not None:

                continue



            raw_u1 = u1.node.expr

                                      

            if (

                isinstance(raw_u1, sympy.Piecewise)

                and len(raw_u1.args) == 2

                and (

                    raw_u1_args0 := cast(

                        tuple[sympy.Basic, sympy.Basic], raw_u1.args[0]

                    )

                )

                and raw_u1_args0[0] == 1

                and isinstance(eq := raw_u1_args0[1], sympy.Eq)

                and isinstance(new_raw_u1 := eq.lhs, sympy.Symbol)

                and shape_env.var_to_range[new_raw_u1].issubset(ValueRanges(0, 1))

                and eq.rhs == 1

                and cast(tuple[sympy.Basic, sympy.Basic], raw_u1.args[1]) == (0, True)

            ):

                                                                 

                repacked = _sympy_cast_symbool_to_symint_guardless(

                    sympy.Eq(new_raw_u1, 1)

                )

                assert repacked == raw_u1, f"{repacked} != {raw_u1}"

                                                                           

                        

                raw_u1 = new_raw_u1



            if not isinstance(raw_u1, sympy.Symbol):

                assert not raw_u1.free_symbols, (

                    f"should have been constant, but got {raw_u1}"

                )

                continue



                                                                              

                                                                          

            assert raw_u0 != raw_u1, f"{raw_u0} possible memo disaster"

                                       

            shape_env._rename_unbacked_to(raw_u1, raw_u0)





                                                                

                                                              

                                                                      

                                           

def is_accessor_node(node: torch.fx.Node) -> bool:

    



                                     

    if (

        node.op == "call_method"

        and isinstance(node.args[0], torch.fx.Node)

        and isinstance(node.args[0].meta.get("example_value"), torch.Tensor)

        and node.target in ["size", "stride", "storage_offset", "item"]

    ):

        return True



    if node.op == "call_function" and node.target in [

        torch.ops.aten.sym_size,

        torch.ops.aten.sym_size.default,

        torch.ops.aten.sym_size.int,

        torch.ops.aten.sym_stride,

        torch.ops.aten.sym_stride.default,

        torch.ops.aten.sym_stride.int,

        torch.ops.aten.sym_storage_offset,

        torch.ops.aten.sym_storage_offset.default,

        torch.ops.aten.sym_numel.default,

    ]:

        return True



    return False





def canonicalize_bool_expr(expr: _T) -> _T:

    

                                                                  

                                                                 

                                             

                                                 

                                                 



    if not isinstance(

        expr, (sympy.Rel, sympy.And, sympy.Or, sympy.Not, sympy.Eq, sympy.Ne)

    ):

        return expr



    if isinstance(expr, (sympy.And, sympy.Or, sympy.Not)):

        expr = sympy.logic.boolalg.to_cnf(expr)

    return _canonicalize_bool_expr_impl(expr)                                        





def _sympy_from_args(

    cls: type[Union[sympy.Add, sympy.Mul]],

    args: list[sympy.Expr],

    sort: bool = True,

    is_commutative: Optional[bool] = None,

) -> sympy.Expr:

    



    if not args:

        return cls.identity                            



                                                                   

                                                         

    if sort:

        if cls is sympy.Add:

            sort_fn = sympy.core.add._addsort

        elif cls is sympy.Mul:

            sort_fn = sympy.core.mul._mulsort

        else:

            raise ValueError(f"Unknown cls: {cls}")



                                                    

        assert is_commutative is True

        if args[0].is_Number:

            rest = args[1:]

            sort_fn(rest)

            return cls._from_args([args[0]] + rest, is_commutative=is_commutative)                              

        else:

            args = args.copy()

            sort_fn(args)

            return cls._from_args(args, is_commutative=is_commutative)                              

    else:

                                                            

        return cls._from_args(args, is_commutative=is_commutative)                              





def _canonicalize_bool_expr_impl(expr: SympyBoolean) -> SympyBoolean:

    

    if isinstance(expr, (sympy.And, sympy.Or)):

        return type(expr)(*map(canonicalize_bool_expr, expr.args))



    opposite = {sympy.Gt: sympy.Lt, sympy.Ge: sympy.Le}

    t: Union[type[Any]]

    if isinstance(expr, tuple(opposite.keys())):

        rhs = expr.lhs - expr.rhs                              

        t = opposite[type(expr)]                       

    else:

        assert isinstance(expr, (sympy.Lt, sympy.Le, sympy.Eq, sympy.Ne))

        rhs = expr.rhs - expr.lhs

        t = type(expr)



    def is_neg(t: sympy.Expr) -> bool:

        return (t.is_Number and t.is_negative) or (

            isinstance(t, sympy.Mul) and t.args[0].is_Number and t.args[0].is_negative

        )



    lhs = S.Zero

    rhs = _reduce_to_lowest_terms(rhs)

    if isinstance(rhs, sympy.Add):

        pos = []

        neg = []

        for term in rhs.args:

            if is_neg(term):

                neg.append(-term)

            else:

                pos.append(term)

                                  

        rhs = _sympy_from_args(sympy.Add, pos, sort=False, is_commutative=True)

                                                    

        lhs = _sympy_from_args(sympy.Add, neg, sort=True, is_commutative=True)

    elif is_neg(rhs):

                  

        lhs, rhs = -rhs, S.Zero

                                                                         

                                   

    return t(lhs, rhs, evaluate=False)





def _reduce_to_lowest_terms(expr: sympy.Expr) -> sympy.Expr:

    



    def integer_coefficient(x: sympy.Expr) -> int:

        if x.is_Integer:

            return abs(int(x))

        elif x.is_Mul:

                                                                  

                                                       

            return abs(int(x.args[0])) if x.args[0].is_Integer else 1                               

        else:

            return 1



    def div_by_factor(x: sympy.Expr, factor: int) -> sympy.Expr:

        if x.is_Integer:

            return x / factor

        elif x.is_Mul:

            if x.args[0] != factor:

                args = [x.args[0] / sympy.Integer(factor), *x.args[1:]]

            else:

                                                                 

                                                                             

                args = list(x.args[1:])

            return _sympy_from_args(sympy.Mul, args, is_commutative=x.is_commutative)

        else:

            raise AssertionError(f"illegal arg to div_by_factor: {x}")



    if expr.is_Add:

        atoms = cast(Sequence[sympy.Expr], expr.args)

        factor = functools.reduce(math.gcd, map(integer_coefficient, atoms))

        if factor == 1:

            return expr

        atoms = [div_by_factor(x, factor) for x in atoms]

        return _sympy_from_args(

            sympy.Add, atoms, sort=True, is_commutative=expr.is_commutative

        )

    elif expr.is_Integer:

        return S.One

    elif expr.is_Mul:

        return div_by_factor(expr, integer_coefficient(expr))

    return expr





def is_nested_int(s: IntLikeType) -> TypeGuard[SymInt]:

    return isinstance(s, torch.SymInt) and s.node.is_nested_int()





IterateExprsAtom: TypeAlias = Union[

    SymInt, SymFloat, SymBool, int, float, bool, sympy.Basic, torch.Tensor

]

IterateExprs: TypeAlias = Union[IterateExprsAtom, Sequence[IterateExprsAtom]]





def _iterate_exprs(val: IterateExprs) -> Iterator[sympy.Basic]:

    

    if isinstance(val, SymTypes):

                                                                      

                                      

        if is_symbolic(val):

            yield val.node.expr

    elif isinstance(val, sympy.Basic):

        yield val

    elif isinstance(val, (int, float, bool)):

        pass

    elif isinstance(val, (tuple, list)):

        for s in val:

            yield from _iterate_exprs(s)

    elif is_sparse_any(val):

        yield from _iterate_exprs(val.size())

    elif isinstance(val, torch.Tensor):

        yield from _iterate_exprs(val.size())

        yield from _iterate_exprs(val.stride())

        yield from _iterate_exprs(val.storage_offset())

    elif val is None:

        pass

                                                      

    elif isinstance(val, torch.Generator):

        pass

    else:

        raise AssertionError(f"cannot extract sympy expressions from {val} {type(val)}")





def free_symbols(val: IterateExprs) -> OrderedSet[sympy.Symbol]:

    

    if val is None:

        return OrderedSet()



    itr = _iterate_exprs(val)



                                                                    

    try:

        first_expr = next(itr)

    except StopIteration:

        return OrderedSet()



                                                           

                                                                                                    

    return first_expr.free_symbols.union(*(e.free_symbols for e in itr))                              





def has_free_symbols(val: IterateExprs) -> bool:

    

    return not all((e.is_number or e.is_Boolean) for e in _iterate_exprs(val))





def has_free_unbacked_symbols(x: IterateExprs) -> bool:

    

    from sympy.core.traversal import iterargs



    for s in _iterate_exprs(x):

        for arg in iterargs(s):

            if arg.is_Symbol and symbol_is_type(

                arg, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT)

            ):

                return True

    return False





def free_unbacked_symbols(x: IterateExprs) -> OrderedSet[sympy.Symbol]:

    



                                             

    return OrderedSet(

        s

        for s in free_symbols(x)

        if symbol_is_type(s, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT))

    )





                                                                         

        

def is_symbol_binding_fx_node(node: torch.fx.Node) -> Optional[sympy.Symbol]:

    

    if (

        "val" in node.meta

        and isinstance(node.meta["val"], torch.SymInt)

        and isinstance(node.meta["val"].node.expr, sympy.Symbol)

        and (

            node.op == "placeholder"

            or free_unbacked_symbols(node.meta["val"].node.expr)

        )

    ):

        return node.meta["val"].node.expr

    return None





def find_symbol_binding_fx_nodes(

    graph: torch.fx.Graph,

) -> dict[sympy.Symbol, torch.fx.Node]:

    

    r = {}

                                           

    for node in graph.nodes:

        if (s := is_symbol_binding_fx_node(node)) is not None and s not in r:

            r[s] = node

    return r





@dataclass(frozen=True)

class Specialization:

    



    source: TensorPropertySource

    check_fn: Callable





                               

@dataclass(frozen=True)

class ConvertIntKey:

    def __str__(self) -> str:

        return ".cast_symbool_to_symint_guardless()"



    def get(self, b: bool) -> IntLikeType:

        

        return cast_symbool_to_symint_guardless(b)





@dataclass(frozen=True)

class CallMethodKey:

    name: str



    def __str__(self) -> str:

        return f".{self.name}()"



    def get(self, o: Any) -> Any:

        

        return getattr(o, self.name)()





@dataclass(frozen=True)

class InnerTensorKey:

    inner_name: str



    def __str__(self) -> str:

        return f".{self.inner_name}"



    def get(self, o: Any) -> Any:

        

        return getattr(o, self.inner_name)





@dataclass(frozen=True)

class DivideByKey:

    divisor: IntLikeType



    def __str__(self) -> str:

        return f".__floordiv__({self.divisor})"



    def get(self, o: int) -> int:

        

        return o // self.divisor





def _free_unbacked_symbols_with_path(

    a: object,

    path: pytree.KeyPath,

    real: Optional[object] = None,

    shape_env: Optional[ShapeEnv] = None,

    pending: Optional[set[sympy.Symbol]] = None,

    simplify: bool = False,

) -> dict[sympy.Symbol, pytree.KeyPath]:

    

    go = functools.partial(

        _free_unbacked_symbols_with_path,

        shape_env=shape_env,

        pending=pending,

        simplify=simplify,

    )



    def expr(s: Union[SymInt, SymFloat, SymBool]) -> sympy.Expr:

        if simplify:

            return s.node.expr

                                                      

                                                               

                         

        return s.node._expr



    if pending is None:

        pending = set()

    r = {}

    if isinstance(a, (tuple, list)):

                                                             

                                                                                                                 

        for i in range(len(a)):

            r.update(

                go(

                    a[i],

                    path + (pytree.SequenceKey(i),),

                    real=real[i] if real is not None else None,                       

                )

            )

    elif is_traceable_wrapper_subclass(a):

                                            

        attrs, _ = a.__tensor_flatten__()

        for attr in attrs:

            sub = getattr(a, attr)

            r.update(go(sub, path + (InnerTensorKey(attr),)))

    elif isinstance(a, torch.Tensor) and is_batchedtensor(a):

        unwrapped_tensor = get_unwrapped(a)

        r.update(go(unwrapped_tensor, path))

    elif isinstance(a, torch.Tensor) and not is_batchedtensor(a):

        from torch._subclasses.fake_tensor import FakeTensor



        assert isinstance(a, FakeTensor)

        r.update(

            go(

                a.size(),

                path + (CallMethodKey("size"),),

                real=a.real_tensor.size() if a.real_tensor is not None else None,

            )

        )

        if a.layout not in [

            torch.sparse_csr,

            torch.sparse_csc,

            torch.sparse_bsr,

            torch.sparse_bsc,

        ]:

            r.update(

                go(

                    a.stride(),

                    path + (CallMethodKey("stride"),),

                    real=a.real_tensor.stride() if a.real_tensor is not None else None,

                )

            )

        r.update(

            go(

                a.storage_offset(),

                path + (CallMethodKey("storage_offset"),),

                real=(

                    a.real_tensor.storage_offset()

                    if a.real_tensor is not None

                    else None

                ),

            )

        )



    elif (

        isinstance(a, (torch.SymInt, torch.SymFloat))

        and isinstance(s := expr(a), sympy.Symbol)

        and s in pending

    ):

        r[s] = path

        if shape_env and real is not None:

            assert isinstance(real, (int, float))

            shape_env.set_unbacked_var_to_val(s, real)

        pending.remove(s)

                                                                  

                                                                  

                                                                    

                                                                  

                                                 

    elif (

        isinstance(a, torch.SymInt)

        and isinstance(s := expr(a), sympy.Mul)

        and len(s.args) == 2

        and isinstance(lhs := s.args[0], (sympy.Integer, sympy.Symbol))

        and isinstance(rhs := s.args[1], sympy.Symbol)

                                              

        and ((rhs in pending) ^ (lhs in pending))

                                                                     

        and (

            isinstance(coeff := lhs if lhs not in pending else rhs, sympy.Integer)

            or shape_env

            and coeff in shape_env.var_to_val

        )

    ):



        def _symint_wrap(s: sympy.Symbol) -> SymInt:

            return shape_env.create_symintnode(                            

                s,

                hint=int(shape_env.var_to_val[s]),                            

                source=shape_env.var_to_sources.get(s, [None])[0],                            

            )



        unbacked = lhs if lhs in pending else rhs

        divisor: IntLikeType = (

            int(coeff)

            if shape_env and isinstance(coeff, sympy.Integer)

            else _symint_wrap(coeff)

        )

                                                                  

        r[unbacked] = path + (DivideByKey(divisor),)

        if real is not None:

            assert isinstance(real, int)

            val = (

                real // int(coeff)

                if isinstance(coeff, sympy.Integer)

                else CleanDiv(real, coeff)

            )

            if shape_env:

                shape_env.set_unbacked_var_to_val(unbacked, val)

        pending.remove(unbacked)

                                                             

                                                                     

                                                                     

    elif (

        isinstance(a, torch.SymBool)

        and isinstance(s := expr(a), sympy.Eq)

                                                         

        and isinstance(s.lhs, sympy.Symbol)

        and s.rhs == 1

        and s.lhs in pending

    ):

        r[s.lhs] = path + (ConvertIntKey(),)

        if real is not None:

            assert type(real) is bool

            if shape_env:

                shape_env.set_unbacked_var_to_val(s, int(real))

        pending.remove(s.lhs)



    return r





def compute_unbacked_bindings(

    shape_env: Optional[ShapeEnv],

    example_value: object,

    old_example_value: Optional[object] = None,

    peek: bool = False,

) -> Optional[dict[sympy.Symbol, pytree.KeyPath]]:

    

    if shape_env is None:

        return None



    fs = shape_env.pending_fresh_unbacked_symbols



    pending = set(fs)

    if not pending:

        return None



    if not peek:

        log.info("compute_unbacked_bindings %s", fs)

        fs.clear()



    symbol_to_path = _free_unbacked_symbols_with_path(

        example_value, (), shape_env=shape_env, pending=pending, simplify=False

    )

    if not peek and pending:

        extra = (

            repr((example_value.stride(), example_value.storage_offset()))

            if isinstance(example_value, torch.Tensor)

            else ""

        )

        raise PendingUnbackedSymbolNotFound(

            f"Pending unbacked symbols {pending} not in returned outputs {example_value} {extra}.\n"

            "Did you accidentally call new_dynamic_size() or item() more times "

            "than you needed to in your fake implementation?\n"

            "For more help, see https://docs.google.com/document/d/1RWrH-3wLEpzR9kCS6gGBNen_-Fs-8PVbWWFE5AcgeWE/edit"

        )



                                                                        

                                                                

                                                                          

                                                                        

                                                                     

     

                                                             

                                                                    

                                                                          

                                                                        

                                                                         

                                                                         

                                                                      

    if old_example_value is not None:

        for keypath in symbol_to_path.values():

            old_sym = pytree.key_get(old_example_value, keypath)

            new_sym = pytree.key_get(example_value, keypath)

            if isinstance(new_sym, SymTypes) and isinstance(

                new_s := new_sym.node.expr, sympy.Symbol

            ):

                if (

                    isinstance(old_sym, SymTypes)

                    and (old_s := old_sym.node.expr) != new_s

                ):

                                                         

                                                                             

                                                                 

                                                                              

                                                                                 

                                                                          

                                                            

                    if isinstance(old_s, sympy.Symbol) and free_unbacked_symbols(old_s):

                        shape_env._rename_unbacked_to(new_s, old_s)

                    else:

                        shape_env._eliminate_unbacked(new_s, old_s)

                elif not isinstance(old_sym, SymTypes):

                    shape_env._eliminate_unbacked(new_s, sympy.sympify(old_sym))



    return symbol_to_path





                  

                                                                                         

                                                                                           

                                                                                            

                                               

 

                   

                                                                                                                              

 

                                                                                                  

                                                               

 

                                                                                          

                                                                                               

                                                                                                  

                                                                         

 

                                                                                        

                                                                                              

                                                                                        

 

def _guard_or(a: BoolLikeType, default: bool) -> bool:

    

    if not isinstance(a, SymBool):

        assert isinstance(a, bool)

        return a



                                                                        

    if torch.fx.experimental._config.backed_size_oblivious:

        result = _static_eval_sym_bool(a)

        return result if result is not None else default



    shape_env = getattr(a.node, "shape_env", None)



                       

    if shape_env is None:

        return guard_bool(a)



    sym_node = a.node

    r = sym_node.shape_env.evaluate_sym_node(

        sym_node, size_oblivious=False, fallback_value=default

    )

    return bool(r)





def guard_or_false(a: BoolLikeType) -> bool:

    

    return _guard_or(a, False)





def guard_or_true(a: BoolLikeType) -> bool:

    

    return _guard_or(a, True)





def _static_eval_sym_bool(x: SymBool) -> Optional[bool]:

    assert isinstance(x, SymBool)

    expr = x.node.expr



    try:

                                                                             

                                    

        shape_env = x.node.shape_env

        simplified = shape_env._maybe_evaluate_static(expr)

        if simplified is not None:

            return bool(simplified)

        else:

            return None

    except Exception:

        log.debug("Could not simplify %s", expr)

        return None





def statically_known_false(x: BoolLikeType) -> bool:

    

    if not isinstance(x, SymBool):

        assert isinstance(x, bool)

        return not x



    result = _static_eval_sym_bool(x)

    if result is None:

        return False



    return not result





def statically_known_true(x: BoolLikeType) -> bool:

    

    if not isinstance(x, SymBool):

        assert isinstance(x, bool)

        return x

    result = _static_eval_sym_bool(x)

    if result is None:

        return False



    return result





def sym_and(x: BoolLikeType, *others: BoolLikeType) -> BoolLikeType:

    

    if len(others) == 0:

        return x

    for y in others:

        x = operator.and_(x, y)

    return x





def sym_eq(x: _T, y: _T) -> BoolLikeType:

    

    if isinstance(x, (tuple, list)) and isinstance(y, (list, tuple)):

        if len(x) != len(y):

            return False

        return functools.reduce(operator.and_, map(sym_eq, x, y), True)

    elif isinstance(x, (int, torch.SymInt)) and isinstance(y, (int, torch.SymInt)):

        return x == y

    else:

        raise AssertionError(f"unexpected sym_eq between {type(x)} {type(y)}")





def sym_or(x: BoolLikeType, *others: BoolLikeType) -> BoolLikeType:

    

    if len(others) == 0:

        return x

    for y in others:

        x = operator.or_(x, y)

    return x





def guard_scalar(

    a: Union[SymBool, SymInt, SymFloat, int, bool, float],

) -> Union[bool, int, float]:

    

    if isinstance(a, (SymBool, bool)):

        return guard_bool(a)

    elif isinstance(a, (SymInt, int)):

        return guard_int(a)

    elif isinstance(a, (SymFloat, float)):

        return guard_float(a)

    else:

        raise AssertionError(f"unrecognized scalar {a}")





def _advise_is_size(a: SymInt) -> None:

    



                                                                              

                                              

                                                                               

                   



                                                                              

                                                                          

                                                                            

                                                                       

                                 

    if (

        isinstance(a, SymInt)

        and isinstance(a.node, SymNode)

        and isinstance(a.node.expr, sympy.Symbol)

        and a.node.shape_env.is_unbacked_symint(a.node.expr)

    ):

        _constrain_range_for_size(a)





def _advise_is_bounded(a: SymInt, upper_bound: IntLikeType) -> None:

    if (

        isinstance(a, SymInt)

        and isinstance(a.node, SymNode)

        and isinstance(a.node.expr, sympy.Symbol)

        and a.node.shape_env.is_unbacked_symint(a.node.expr)

        and isinstance(upper_bound, int)               

    ):

        a.node.shape_env._constrain_is_bounded(a.node.expr, upper_bound)





def _constrain_range_for_size(

    a: SymInt, min: Optional[int] = None, max: Optional[int] = None

) -> None:

    



    if isinstance(a, (SymFloat, SymBool)):

        raise ValueError("Constraining SymFloat/SymBool is nyi")



    assert isinstance(a, SymInt), "can only constrain range for SymInt"

    assert isinstance(a.node.expr, sympy.Symbol), f"constraining non-Symbols NYI: {a}"



    a.node.shape_env._constrain_range_for_size(a.node.expr, min, max)





                     

def constrain_range(

    a: SymInt, *, min: Optional[int], max: Optional[int] = None

) -> None:

    

    if min is None:

        min = -int_oo

    if max is None:

        max = int_oo



    if max < min:

        raise ValueError(

            "Maximum value to constrain_as_size can't be less than the specified min value, "

            "received min={min} and max={max}"

        )



    if isinstance(a, int):

        if not (min <= a <= max):

            raise ValueError(f"Invalid value {a} for range [{min}:{max}]")

        return



    a.node.shape_env._constrain_range(a.node.expr, min, max)





def constrain_unify(a: torch.SymInt, b: torch.SymInt) -> None:

    

    if not isinstance(a, SymInt):

        if not isinstance(b, SymInt):

            assert a == b

            return

        else:

            shape_env = b.node.shape_env

    else:

        shape_env = a.node.shape_env



    shape_env._constrain_unify(a, b)





                                                                       

                                                                            

                                                                           

                                                                      

 

                                           

 

                                                                 

                                                                     

                                                                   

                                                                      

                                                                     

                                                                 

                                                                    

                        

 

                                                                          

                                                                   

                                                                       

                                       

 

                                                                       

                                                                      

                                                                     

                                                                        

                                                          

 

                                                               

                                                                     

                                                                     

                                                                    

                                      

def expect_true(a: BoolLikeType, skip: int = 0) -> bool:

    if isinstance(a, SymBool):

                                               

        frame = inspect.currentframe()

        for _ in range(skip + 1):                                      

            if frame is None:

                break

            frame = frame.f_back

        return a.node.expect_true(

            frame.f_code.co_filename if frame else "", frame.f_lineno if frame else 0

        )

    assert type(a) is bool, a

    return a





def guard_bool(a: BoolLikeType) -> bool:

    if isinstance(a, SymBool):

        return a.node.guard_bool("", 0)                             

    assert type(a) is bool, a

    return a





def guard_int(a: IntLikeType) -> int:

    if isinstance(a, SymInt):

        return a.node.guard_int("", 0)                             

    assert type(a) is int, a

    return a





def guard_float(a: FloatLikeType) -> float:

    if isinstance(a, SymFloat):

        return a.node.guard_float("", 0)                             

    assert isinstance(a, float), a

    return a





                                                                          

def fx_placeholder_vals(gm: torch.fx.GraphModule) -> list[object]:

    return [n.meta["val"] for n in gm.graph.nodes if n.op == "placeholder"]





def fx_placeholder_targets(gm: torch.fx.GraphModule) -> list[str]:

    return [n.target for n in gm.graph.nodes if n.op == "placeholder"]





                                                                            

                                                                          

                             

def eval_guards(

    gm: torch.fx.GraphModule, *args: Tensor, ignore_static: bool = True

) -> bool:

    return gm.shape_env.evaluate_guards_for_args(                                      

        fx_placeholder_vals(gm), args, ignore_static=ignore_static

    )





def bind_symbols(gm: torch.fx.GraphModule, *args: Tensor) -> dict[sympy.Symbol, int]:

    return gm.shape_env.bind_symbols(fx_placeholder_vals(gm), args)                                      





class DimDynamic(Enum):

    



                                      

    DYNAMIC = 0

                                                                       

                                                              

    DUCK = 1

                                                      

    STATIC = 2

                                                 

    SIZE_LIKE_UNBACKED = 3

                                                                                       

    INFER_STRIDE = 4

                                                 

    OBLIVIOUS_SIZE = 5





                                                                    

                                                                        

                                                                   

                                                                             

                  

 

                                                                            

                                                                          

                                                            

 

                                                                            

                                                                           

                                                                            

                                                                      

                                                                         





@dataclass(frozen=True)

class Constraint:

    warn_only: bool





@dataclass(frozen=True)

class StrictMinMaxConstraint(Constraint):

    



    vr: ValueRanges



    def render(self, source: Source) -> str:

        

                                              

        return f"{self.vr.lower} <= {source.name()} <= {self.vr.upper}"





@dataclass(frozen=True)

class RelaxedUnspecConstraint(Constraint):

    



    def render(self, source: Source) -> str:

        return f"RelaxedUnspecConstraint({source.name()})"





                                                                         

                                                                             

                                                    

DimConstraint = Union[StrictMinMaxConstraint, RelaxedUnspecConstraint, None]





@dataclass(frozen=True)

class EqualityConstraint(Constraint):

    



    source_pairs: list[tuple[Source, Source]]

    derived_equalities: list[

        tuple[Source, Union[Source, sympy.Symbol], Callable[[sympy.Expr], sympy.Expr]]

    ]

    phantom_symbols: list[sympy.Symbol]

    relaxed_sources: set[Source]



    _parents: dict[Source, Source] = field(init=False)

    _defs: dict[Source, sympy.Expr] = field(init=False)



    def __post_init__(self) -> None:

        



                                                                                         

                                                         

        _parents: dict[Source, Source] = {}

        object.__setattr__(self, "_parents", _parents)

                                                                                     

                                                                                      

                           

        _defs: dict[Source, sympy.Expr] = {}

        object.__setattr__(self, "_defs", _defs)



        for source1, source2 in self.source_pairs:

                                                 

            self._union(self._find(source1), self._find(source2))

        for source, root, fn in self.derived_equalities:

                                                       

                                                                                         

            if isinstance(root, sympy.Symbol):

                self._defs[self._find(source)] = fn(root)

            else:

                self._defs[self._find(source)] = fn(self._rewrite(root))



    def _find(self, source: Source) -> Source:

                                                                

        if source in self._parents:

            return self._find(self._parents[source])

        else:

            return source



    def _union(self, root1: Source, root2: Source) -> None:

                                                                                    

        if root1 != root2:

            self._parents[root1] = root2



    def _rewrite(self, src: Source) -> sympy.Expr:

                                                                                

        src = self._find(src)

        if src in self._defs:

                                                        

                                                                                        

                                                                

            return self._defs[src]

        else:

                                                                

            return sympy.Symbol(src.name())



    def is_equal(self, source1: Source, source2: Source) -> bool:

        return (

                                                                  

                            

            (src1 := self._find(source1)) in self.relaxed_sources

            or (src2 := self._find(source2)) in self.relaxed_sources

            or src1 == src2

                                                               

            or self.is_derived(source1, source2, lambda x: x)

        )



    def is_derived(

        self, src: Source, symbol_src: Source, fn: Callable[[sympy.Expr], sympy.Expr]

    ) -> bool:

                                                                        

        return self._rewrite(src) == fn(self._rewrite(symbol_src))





def _assert_symbol_context(symbolic_context: object) -> TypeGuard[SymbolicContext]:

    assert isinstance(symbolic_context, SymbolicContext), (

        "Invalid symbolic_context object"

    )

    assert type(symbolic_context) is not SymbolicContext, (

        "Illegal usage of symbolic_context ABC"

    )

    return True





def _is_supported_equivalence(expr: sympy.Expr) -> bool:

                                                                                   

                                                                                       

                                                             

    if isinstance(expr, (sympy.Add, sympy.Mul)):

        if len(expr.args) > 2:

            return False

        lhs, rhs = expr.args

        return (_is_supported_equivalence(lhs) and isinstance(rhs, sympy.Integer)) or (

            isinstance(lhs, sympy.Integer) and _is_supported_equivalence(rhs)

        )

    return isinstance(expr, sympy.Symbol)





def _has_uninterpretable_sympy_function(expr: sympy.Basic) -> bool:

    

    return expr.has(

        torch.utils._sympy.functions.ToFloat,

        torch.utils._sympy.functions.TruncToInt,

        torch.utils._sympy.functions.CeilToInt,

    )





@dataclass(frozen=True)

class SymbolicContext:

    





@dataclass(frozen=True)

class SymIntSymbolicContext(SymbolicContext):

    



    constraint: DimConstraint





_P1 = ParamSpec("_P1")

_T1 = TypeVar("_T1")





@dataclass(frozen=True)

class StatelessSymbolicContext(Generic[_P1, _T1], SymbolicContext):

    



    dynamic_sizes: DimList[DimDynamic]

    dynamic_strides: DimList[DimDynamic] = None                            

    constraint_sizes: DimList[DimConstraint] = None                            

    constraint_strides: DimList[DimConstraint] = None                            

    specialize_on: Optional[list[list[Callable[_P1, _T1]]]] = None

                                                                                 

                                                                                 

                                 

    view_base_context: Optional[SymbolicContext] = None

                                                          



    def __post_init__(self) -> None:

        if self.specialize_on is None:

            object.__setattr__(

                self,

                "specialize_on",

                [[]] * len(self.dynamic_sizes),

            )

        if self.dynamic_strides is None:

            object.__setattr__(

                self,

                "dynamic_strides",

                [DimDynamic.INFER_STRIDE] * len(self.dynamic_sizes),

            )

        if self.constraint_sizes is None:

            object.__setattr__(

                self, "constraint_sizes", [None] * len(self.dynamic_sizes)

            )

        if self.constraint_strides is None:

            object.__setattr__(

                self, "constraint_strides", [None] * len(self.dynamic_sizes)

            )

        assert all(

            stride in (DimDynamic.INFER_STRIDE, DimDynamic.DYNAMIC, DimDynamic.DUCK)

            for stride in self.dynamic_strides

        )





                                               

 

                                                                                    

                                                                                   

                                                                                           

                                                                                             

                                                                                                       

                          

 

                                                                                            

                                                                                       

                                                                                             

                                                                                                       

                 

 

                                                                                             

                                                                                                        

                                                                                                          

                                                                                            

                                                                                                                 

          

                                 

@dataclass(frozen=True)

class StatefulSymbolicContext(StatelessSymbolicContext):

    



    tensor_source: Source = None                            

                                     

                                                                                        

                                                                                              

                                                                                                     

                                                                                                       

                                                                                               

                                                                                                     

                                      

                                                         

    shape_env_to_source_to_symbol_cache: dict[int, dict[str, sympy.Expr]] = None                            



    def __post_init__(self) -> None:

        super().__post_init__()

                                                                                     

        assert self.tensor_source is not None

        if not self.shape_env_to_source_to_symbol_cache:

            object.__setattr__(self, "shape_env_to_source_to_symbol_cache", {})





@dataclass(frozen=True)

class SubclassSymbolicContext(StatefulSymbolicContext):

    



    inner_contexts: dict[str, SymbolicContext] = None                            



    def __post_init__(self) -> None:

        super().__post_init__()

        if self.inner_contexts is None:

            self.inner_contexts = {}





@dataclass

class TrackedFake:

    



    fake: Union[FakeTensor, SymInt]

    source: Source

    symbolic_context: Optional[SymbolicContext]



    def __hash__(self) -> int:

        return hash((self.fake, self.source.name()))



    def __eq__(self, other: object) -> bool:

        if isinstance(other, TrackedFake):

            return self.fake is other.fake and self.source.name() == other.source.name()

        return False





def is_symbolic(

    val: Union[int, SymInt, float, SymFloat, bool, SymBool],

) -> TypeGuard[Union[SymInt, SymFloat, SymBool]]:

    if isinstance(val, (int, float, bool)):

        return False

    return val.node.is_symbolic()





IndicatorTypes = (IsNonOverlappingAndDenseIndicator,)





def _expandsums(args: list[sympy.Expr]) -> tuple[sympy.Expr, bool]:

    

    adds, other = [], []

    for arg in args:

        if arg.is_Add:

            adds.append(arg)

        else:

            other.append(arg)



    result = [sympy.Mul(*other)]

    for add in adds:

        result = [a * b for a, b in itertools.product(result, add.args)]



    result = sympy.Add(*result)

    return result, len(adds) > 1 or (len(adds) > 0 and len(other) > 0)





def _fast_expand(expr: _SympyT) -> _SympyT:

    



                                                                               

                                                                           

                                                                                

                                                                             

                                                                              

                                      

    new_args = [_fast_expand(arg) for arg in expr.args]                          

    if any(arg is not new_arg for arg, new_arg in zip(expr.args, new_args)):

        return _fast_expand(expr.func(*new_args))



    if expr.is_Pow:

        base: sympy.Expr

        exp: sympy.Expr

        base, exp = expr.args                            

        if exp.is_Integer and base.is_Add:

            if exp > 1:

                return sympy.expand_multinomial(expr, deep=False)

            elif exp < 0:

                return S.One / sympy.expand_multinomial(S.One / expr, deep=False)

    elif expr.is_Mul:

        num: list[sympy.Expr] = []

        den: list[sympy.Expr] = []

        for arg in expr.args:

            if arg.is_Pow and arg.args[1] == -1:

                den.append(S.One / arg)                                    

            else:

                num.append(arg)                          



        num, num_changed = _expandsums(num)

        den, den_changed = _expandsums(den)

        if num_changed or den_changed:

            return num / den



    return expr





@lru_cache(256)

def safe_expand(r: _SympyT) -> _SympyT:

    

    if hasattr(r, "expand"):

        try:

            return _fast_expand(r)

        except RecursionError:

            log.warning("RecursionError in _fast_expand(%s)", r)

            return r

    else:

        return r





class _SymbolInfo(NamedTuple):

    k: sympy.Symbol

    vr: Optional[ValueRanges]

    val: Optional[sympy.Integer]

    is_size_like: bool





@lru_cache(None)

def _maybe_evaluate_static_worker(

    expr: _SympyT,

                                                        

    symbol_info: tuple[_SymbolInfo, ...],

    unbacked_only: bool,

    size_oblivious: bool,

) -> Optional[_SympyT]:

    



                                                    

    new_shape_env = {}

    new_range_env = {}

    for idx, sinfo in enumerate(symbol_info):

        k, vr, val, is_size_like = sinfo

        if isinstance(val, SingletonInt):

                                                                       

                                                   

            continue

        assert vr is not None

        if size_oblivious and is_size_like:

            lower = max(2, vr.lower)

                                                                        

                                                                      

                                                                         

                                                                       

                                                                      

                                                            

            upper = min(2**48, vr.upper)

                                                           

            if upper > lower:

                upper = upper - 1

                                                                      

                                                                    

                                 

            if lower <= upper:

                vr = ValueRanges(lower, upper)

        else:

            lower = vr.lower

                                                                     

                                                                      

                

        if lower is -int_oo or (unbacked_only and val is not None) or not vr.is_int:

            new_range_env[k] = vr

            continue

                                                                         

                                                                          

                                                                          

                                                                         

                                                  

         

                             

                                 

                                             

                                                                      

                                                                   

                                                                     

               

        s = sympy.Symbol(f"evaluate_static_shape_{idx}", positive=True, integer=True)



               

                                                                                               

                                                                                            

                                                  

                        

                                                                              

                                                 

                                         

        offset = int(lower - 1)

        new_shape_env[k] = s + offset

        new_range_env[s] = SymPyValueRangeAnalysis.add(vr, -offset)



                                                         

    try:

        new_expr = expr.xreplace(new_shape_env)

    except RecursionError:

        log.warning("RecursionError in sympy.xreplace(%s, %s)", expr, new_shape_env)

        return None



                                                                                         

                                                                                              

                               

    new_expr = canonicalize_bool_expr(safe_expand(new_expr))

    if new_expr.is_number:

        return new_expr



                                                

    out = bound_sympy(new_expr, new_range_env)

    if out.is_singleton():

        return out.lower



    return new_expr if unbacked_only else None





def error() -> NoReturn:

    raise AssertionError("shouldn't be hit")





                                                             

def eval_is_non_overlapping_and_dense(

    sizes: Sequence[int], strides: Sequence[int]

) -> int:

    return int(guard_bool(_eval_is_non_overlapping_and_dense(sizes, strides)))





def _eval_is_non_overlapping_and_dense(

    sizes: Sequence[int], strides: Sequence[int]

) -> bool:

    

    dim = len(sizes)



                                                       

                                                        

                                   

    if dim == 1:

        return strides[0] == 1 or sizes[0] < 2



                                                                                               

                                            

    lengths_and_strides = sorted(zip(sizes, strides), key=operator.itemgetter(1))



                                                                       

                                                   

    expected_stride = 1

    for length, stride in lengths_and_strides:

        if length == 1:

            continue



        if stride != expected_stride:

            return False



        expected_stride *= length



    return True





def _sympy_cast_symbool_to_symint_guardless(x: SympyBoolean) -> sympy.Expr:

    return sympy.Piecewise((1, x), (0, True))





def cast_symbool_to_symint_guardless(

    symbool: Union[bool, torch.SymBool],

) -> Union[int, torch.SymInt]:

    

    if isinstance(symbool, bool):

        return 1 if symbool else 0

    int_sym = _sympy_cast_symbool_to_symint_guardless(symbool.node.expr)

    return symbool.node.shape_env.create_symintnode(

        int_sym, hint=int(symbool.node.require_hint()) if has_hint(symbool) else None

    )





SYMPY_INTERP = {

    "IsNonOverlappingAndDenseIndicator": eval_is_non_overlapping_and_dense,

    "cast_symbool_to_symint_guardless": cast_symbool_to_symint_guardless,

    "math": math,

    "torch": torch,

}





def _lru_cache(

    fn: Callable[..., _T], maxsize: Optional[int] = None

) -> functools._lru_cache_wrapper[_T]:

    

    fn_cache = lru_cache(maxsize)(fn)

    prior_version = 0



    if config.validate_shape_env_version_key:

        prior_key = None



        @functools.wraps(fn)

        def wrapper(self: ShapeEnv, *args: Any, **kwargs: Any) -> _T:

            nonlocal prior_version, prior_key

            if prior_key is None:

                prior_key = self._get_key()



            if prior_version != self._version_counter:

                fn_cache.cache_clear()

                prior_version = self._version_counter

                prior_key = self._get_key()

            else:

                assert prior_key == self._get_key(), (

                    "ShapeEnv cache key changed without version being updated!"

                )



            return fn_cache(self, *args, **kwargs)



    else:



        @functools.wraps(fn)

        def wrapper(self: ShapeEnv, *args: Any, **kwargs: Any) -> _T:                      

            nonlocal prior_version

            if prior_version != self._version_counter:

                fn_cache.cache_clear()

                prior_version = self._version_counter



            return fn_cache(self, *args, **kwargs)



    wrapper.cache_clear = fn_cache.cache_clear                              

    wrapper.cache_info = fn_cache.cache_info                              

    return wrapper                              





@dataclass(frozen=True)

class RuntimeAssert:

    



    expr: SympyBoolean

    msg: str = field(repr=False)

    stack: CapturedTraceback = field(repr=False)





                                          

class SymExprPrinter(PythonPrinter):

    def _print_Float(self, expr: sympy.Float) -> str:

        return str(float(expr))





class _ShapeGuardPrinter(abc.ABC):

    



    def __init__(

        self,

        symbol_to_source: Mapping[sympy.Symbol, list[Source]],

        source_ref: Callable[[Source], str],

        var_to_sources: Mapping[sympy.Symbol, list[Source]],

    ) -> None:

        self.symbol_to_source = symbol_to_source

        self.source_ref = source_ref

        self.var_to_sources = var_to_sources

        super().__init__()



    def _print_Float(self, expr: sympy.Float) -> str:

        

        return str(float(expr))



    def _print_Symbol(self, expr: sympy.Symbol) -> str:

        

        assert isinstance(expr, sympy.Symbol), str(type(expr))



        def repr_symbol_to_source() -> str:

            return repr(

                {

                    symbol: [s.name() for s in sources]

                    for symbol, sources in self.symbol_to_source.items()

                }

            )



        assert self.symbol_to_source.get(expr), (

            f"{expr} (could be from {[s.name() for s in self.var_to_sources[expr]]}) "

            f"not in {repr_symbol_to_source()}.  If this assert is failing, it could be "

            "due to the issue described in https://github.com/pytorch/pytorch/pull/90665"

        )

        return self.print_source(self.symbol_to_source[expr][0])



    @abc.abstractmethod

    def print_source(self, source: Source) -> str:

        

        ...



    @abc.abstractmethod

    def doprint(self, expr: sympy.Expr) -> str:

        

        ...





class ShapeGuardPythonPrinter(_ShapeGuardPrinter, PythonPrinter):

    



    def __init__(self, *args: Any) -> None:

        super().__init__(*args)

        self._print_cache: dict[sympy.Expr, str] = {}



    def print_source(self, source: Source) -> str:

        

        return self.source_ref(source)



    def doprint(self, expr: sympy.Expr) -> str:

        

        val = self._print_cache.get(expr, None)

        if val is not None:

            return val

        else:

            res = PythonPrinter.doprint(self, expr)

            self._print_cache[expr] = res

            return res





@deprecated(

    "`torch.fx.experimental.symbolic_shapes.ShapeGuardPrinter` is deprecated, "

    "please use `torch.fx.experimental.symbolic_shapes.ShapeGuardPythonPrinter` instead.",

    category=FutureWarning,

)

class ShapeGuardPrinter(ShapeGuardPythonPrinter):

    pass





class _ShapeGuardCppPrinter(_ShapeGuardPrinter, CppPrinter):

    def __init__(self, *args: Any) -> None:

        self.all_symbols: set[str] = set()

        self.source_to_symbol: dict[Source, sympy.Symbol] = {}

        super().__init__(*args)



    def print_source(self, source: Source) -> str:

        if source in self.source_to_symbol:

            return self.source_to_symbol[source].name



        source_name = source.name()

        mangled_name = re.sub("[^0-9a-zA-Z_]+", "_", source_name)

        old_mangled_name = mangled_name

        count = 0

        while mangled_name in self.all_symbols:

            mangled_name = f"{old_mangled_name}_{count}"

            count += 1

        self.source_to_symbol[source] = sympy.Symbol(mangled_name)

        self.all_symbols.add(mangled_name)

        return mangled_name



    def doprint(self, expr: sympy.Expr) -> str:

        return CppPrinter.doprint(self, expr)





                                      

@dataclass(frozen=True)

class _ShapeGuardsHelper:

    exprs: list[str]





                                                              

@dataclass(frozen=True)

class _CppShapeGuardsHelper(_ShapeGuardsHelper):

    source_to_symbol: dict[Source, sympy.Symbol]





class LoggingShapeGuardPrinter(ShapeGuardPythonPrinter):

    def __init__(self, var_to_sources: Mapping[sympy.Symbol, list[Source]]):

        super().__init__(var_to_sources, lambda n: n.name(), var_to_sources)





class DynamicDimConstraintPrinter(PythonPrinter):

    



    def __init__(

        self,

        symbol_to_source: dict[sympy.Symbol, list[Source]],

        source_name_to_debug_name: Mapping[str, str],

    ):

        super().__init__()

        self.symbol_to_source = symbol_to_source

        self.source_name_to_debug_name = source_name_to_debug_name



    def _print_Symbol(self, expr: sympy.Symbol) -> str:

        assert isinstance(expr, sympy.Symbol), str(type(expr))

        assert self.symbol_to_source.get(expr), (

            f"Unknown symbol {expr} created by constraints solver"

        )

        return self.symbol_to_source[expr][0].name()





class DimConstraints:

    



    def __init__(

        self,

        symbol_to_source: dict[sympy.Symbol, list[Source]],

        var_to_val: Mapping[sympy.Symbol, sympy.Integer],

        marked_dynamic: set[sympy.Symbol],

        source_name_to_debug_name: Mapping[str, str],

    ) -> None:

                                                                       

        self._univariate_inequalities: dict[sympy.Symbol, set[SympyBoolean]] = (

            defaultdict(set)

        )

                                                                                    

                                                                                              

                                                                               

        self._symbols_with_equalities: set[sympy.Symbol] = set()

                                                                               

                                                                   

                                                                                               

        self._substitutions: dict[sympy.Symbol, sympy.Integer] = {}



                                                               

                                                             

                                                                                          

                                                                           

                                                                                         

        self._var_to_val: Mapping[sympy.Symbol, sympy.Integer] = var_to_val

        self._congruences: defaultdict[sympy.Symbol, set[sympy.Expr]] = defaultdict(set)



                                                                                 

                                                                                      

        self._multivariate_inequalities: set[SympyBoolean] = set()



                                                                  

        self._symbolic_equivalences: list[tuple[Source, sympy.Expr]] = []



                                      

                                    

                                                

        self._static_results: set[str] = set()

        self._dynamic_results: set[str] = set()



                               

        self._dcp = DynamicDimConstraintPrinter(

            symbol_to_source, source_name_to_debug_name

        )



                                                                                       

        self._inconsistencies: list[str] = []



                                         

        self._marked_dynamic = marked_dynamic



                                                                                       

        self._supported_sympy_functions: set[sympy.Function] = {

            Application,

            Mod,

            PythonMod,

            FloorDiv,

        }

        self._enumerate_sympy_functions()



    def rewrite_with_congruences(self, s: sympy.Symbol, expr: _SympyT) -> _SympyT:

        



        def mod_handler(*args: sympy.Expr) -> sympy.Expr:

                                                                                        

                                                                                   

                                                                               



                                                                                                            

                                                                                                           

                             

                                                                                                          

                                        

                                                                                                         

                                                                                                             

                                                         

             

                                                                                                   

                                                                                                           

                                                                      

                                                                                                              

                                                                                                              

                                                                                                      

             

                                                                                                           

                                                                                                            

                                                                                             

            base, divisor = args

            base, divisor = (

                self.rewrite_with_congruences(s, base),

                self.rewrite_with_congruences(s, divisor),

            )

            mod_reduced = base.xreplace(self._var_to_val) % divisor.xreplace(

                self._var_to_val

            )

            congruence = (base - mod_reduced) % divisor

            if congruence != 0:

                self._congruences[s].add(congruence)

            return mod_reduced



        def floor_div_handler(*args: sympy.Expr) -> sympy.Expr:

                                                                                         

                                                                       

                                                                                           



                                                                                             

                                             

            base, divisor = args

            base, divisor = (

                self.rewrite_with_congruences(s, base),

                self.rewrite_with_congruences(s, divisor),

            )

            mod_reduced = base.xreplace(self._var_to_val) % divisor.xreplace(

                self._var_to_val

            )

            congruence = (base - mod_reduced) % divisor

            if congruence != 0:

                self._congruences[s].add(congruence)

                                                                             

                                                                          

                                          

            return (base - mod_reduced) / divisor



        if expr.has(Mod):

            expr = expr.replace(Mod, mod_handler)

                                                                            

                                 

        if expr.has(PythonMod):

            expr = expr.replace(PythonMod, mod_handler)

        if expr.has(FloorDiv):

            expr = expr.replace(FloorDiv, floor_div_handler)

        return expr



    def _enumerate_sympy_functions(self) -> None:

        module = torch.utils._sympy.functions

        all_functions = set()

        for attr in dir(module):

            if isinstance(func := getattr(module, attr), sympy.FunctionClass):

                all_functions.add(func)

        self._unsupported_sympy_functions = all_functions.difference(

            self._supported_sympy_functions

        )



    def _has_unsupported_sympy_function(self, expr: sympy.Basic) -> bool:

        

        return expr.has(*self._unsupported_sympy_functions)



    def add(self, expr: SympyBoolean) -> bool:

        

        if expr == sympy.true:

            return True

        orig_expr = expr

        orig_reduced = orig_expr.xreplace(self._var_to_val)

                                                                      

                                                                               

                                                                               

                                                                                

                                                                            

        if orig_reduced == sympy.false:

            self._inconsistencies.append(f"{orig_expr} is inconsistent!")

        if isinstance(

            expr, (sympy.Ne, sympy.Or, sympy.And)

        ) or self._has_unsupported_sympy_function(expr):

                                                                            

            return False

        free_symbols = expr.free_symbols

        assert free_symbols, f"Did not expect constraint with no free variables: {expr}"

        if len(free_symbols) > 1:

                                              

            self._multivariate_inequalities.add(expr)

        else:

                                                     

            s = next(iter(free_symbols))

                                                                                        

            old_n_congruences = len(self._congruences[s])

            expr = self.rewrite_with_congruences(s, expr)

            new_n_congruences = len(self._congruences[s])

            if expr == sympy.true:

                return old_n_congruences == new_n_congruences

            reduced = expr.xreplace(self._var_to_val)

            if reduced == sympy.false:

                self._inconsistencies.append(

                    f"{expr}, obtained by rewriting {orig_expr} with congruences, "

                    "is inconsistent!"

                )

            if isinstance(expr, sympy.Eq):

                                                                                     

                self._symbols_with_equalities.add(s)

            self._univariate_inequalities[s].add(expr)

        return False



    def add_equality(self, source: Source, expr: sympy.Expr) -> None:

        

        if expr.is_number:

                                        

            self._static_results.add(f"{source.name()} == {expr}")

        else:

                                                                                          

            self._symbolic_equivalences.append((source, expr))



    def _reduce_congruences(self) -> dict[sympy.Symbol, set[sympy.Expr]]:

        reduced_congruences: dict[sympy.Symbol, set[sympy.Expr]] = {}

        for s, congruences in self._congruences.items():

            remainder_modulus_pairs = []

            congruences_to_check = set()

            for congruence in congruences:

                base, divisor = congruence.args

                                                                                                       

                                                                                        

                                                                                                 

                tmp = sympy.Symbol("reduce_congruences_tmp", integer=True)

                symbol, solution = sympy.solve_linear(base - divisor * tmp, symbols=[s])

                                                                                                                   

                                                   

                if s == symbol:

                                                                                         

                    modulus, remainder = sympy.polys.polytools.div(solution, tmp)

                    if isinstance(modulus, sympy.Integer) and isinstance(

                        remainder, sympy.Integer

                    ):

                                                              

                        remainder = remainder % modulus

                        remainder_modulus_pairs.append((remainder, modulus))

                        continue

                                                                                   

                                               

                congruences_to_check.add(congruence)

                                                                                                

                                                                        

                                                                                                 

            if remainder_modulus_pairs:

                remainder, modulus = sympy.ntheory.modular.solve_congruence(

                    *remainder_modulus_pairs

                )

                reduced_congruences[s] = {(s - remainder) % modulus}

                substitution = {

                    s: modulus * sympy.Symbol("tmp", integer=True) + remainder

                }

                reduced_congruences[s].update(

                    congruence

                    for congruence in congruences_to_check

                    if not sympy.checksol(congruence, substitution)

                )

            else:

                reduced_congruences[s] = congruences_to_check



        return reduced_congruences



    def _raise_inconsistencies(self) -> None:

        if self._inconsistencies:

            msg = "\n".join(self._inconsistencies)

            self._inconsistencies.clear()

            raise ValueError(f"The following inconsistencies were found:\n{msg}")



    def solve(self) -> None:

        

        self._raise_inconsistencies()

                                                                      

                                                                               

        while self._symbols_with_equalities:

            s = self._symbols_with_equalities.pop()

            exprs = self._univariate_inequalities.pop(s)

            solution = sympy.solvers.inequalities.reduce_inequalities(exprs, s)

            if isinstance(solution, sympy.And):

                solution = next(

                    (arg for arg in solution.args if isinstance(arg, sympy.Eq)),

                    solution,

                )

            assert isinstance(solution, sympy.Eq), (

                f"Expected an equality constraint for {s}, got {solution}"

            )

            symbol, val = solution.args

            assert symbol == s, f"Expected a constraint on {s} instead of on {symbol}"

                                                                          

            self._static_results.add(

                f"{self._dcp.symbol_to_source[s][0].name()} == {val}"

            )

                                                                      

            self._substitutions[s] = val                            



                                                                                          

            multivariate_inequalities = self._multivariate_inequalities

            self._multivariate_inequalities = set()

            for expr in multivariate_inequalities:

                self.add(expr.xreplace({s: self._substitutions[s]}))

            self._raise_inconsistencies()



                                  

                                                                                                  

        reduced_congruences = self._reduce_congruences()

        for s, congruences in reduced_congruences.items():

            for congruence in congruences:

                                                                                            

                if s not in self._substitutions or not sympy.checksol(

                    congruence, {s: self._substitutions[s]}

                ):

                    if self._is_supported_congruence(congruence):

                        base, divisor = congruence.args

                        tmp_name = "_" + str(

                            self._dcp.source_name_to_debug_name.get(

                                self._dcp.symbol_to_source[s][0].name(),

                                self._dcp.symbol_to_source[s][0].name(),

                            )

                        )

                        tmp = sympy.Symbol(tmp_name, integer=True)

                        from torch._dynamo.source import ConstantSource



                        self._dcp.symbol_to_source[tmp] = [ConstantSource(tmp_name)]

                        r = try_solve(sympy.Eq(base, divisor * tmp), s)

                        assert r is not None

                        self._dynamic_results.add(self._dcp.doprint(sympy.Eq(s, r[1])))



                                                                       

        for s, exprs in self._univariate_inequalities.items():

            try:

                solution = sympy.solvers.inequalities.reduce_inequalities(exprs, s)

                                                                                          

                if isinstance(solution, sympy.Or):

                    solution = next(

                        iter(

                            arg

                            for arg in solution.args

                            if arg.xreplace(self._var_to_val)

                        )

                    )

                if isinstance(solution, sympy.And):

                    for arg in solution.args:

                        self._dynamic_results.add(self._dcp.doprint(arg))

                else:

                    self._dynamic_results.add(self._dcp.doprint(solution))

            except (NotImplementedError, AssertionError) as e:

                log.warning("Failed to reduce inequalities: %s", e)

                for expr2 in exprs:

                    self._dynamic_results.add(self._dcp.doprint(expr2))



                                                                                       

        symbolic_equivalences = self._symbolic_equivalences

        self._symbolic_equivalences = []

        for source, expr3 in symbolic_equivalences:

            self.add_equality(source, expr3.xreplace(self._substitutions))



                                                                             

        for source, expr3 in self._symbolic_equivalences:

            self._dynamic_results.add(f"{source.name()} == {self._dcp.doprint(expr3)}")



    @classmethod

    def _is_supported_congruence(cls, congruence: sympy.Expr) -> bool:

        base, divisor = congruence.args

                                                                                

                                                                                   

                                                               

                                                                 

        if isinstance(base, sympy.Add):

            lhs, rhs = base.args

            cond = (

                isinstance(lhs, sympy.Symbol) and isinstance(rhs, sympy.Integer)

            ) or (isinstance(lhs, sympy.Integer) and isinstance(rhs, sympy.Symbol))

        else:

            cond = isinstance(base, sympy.Symbol)

        cond = cond and isinstance(divisor, sympy.Integer)

        return cond



    def forced_specializations(self) -> dict[str, sympy.Expr]:

        



        def debug_name(src: Source) -> str:

            name = src.name()

            if self._dcp.source_name_to_debug_name:

                return f"{self._dcp.source_name_to_debug_name[name]} = {name}"

            else:

                return name



        return {

            debug_name(self._dcp.symbol_to_source[s][0]): val

            for s, val in self._substitutions.items()

            if s in self._marked_dynamic

        }



    def _is_derived_dim(

        self, dim: object

    ) -> TypeGuard[torch.export.dynamic_shapes._DerivedDim]:

        return isinstance(dim, torch.export.dynamic_shapes._DerivedDim)



    def _is_dim(self, dim: object) -> TypeGuard[torch.export.dynamic_shapes.Dim]:

        return isinstance(dim, torch.export.dynamic_shapes.Dim) and not isinstance(

            dim, torch.export.dynamic_shapes._DerivedDim

        )



    def _process_derived_dim_roots(

        self,

        results: dict[str, dict[str, Any]],

        name_to_dim: dict[str, Any],

    ) -> None:

        

        from torch.export.dynamic_shapes import Dim



        def _check_same_range(c: Mapping[str, int], dim: object) -> bool:

                                                                              

            return (

                self._is_dim(dim)

                and ("min" in c or "max" in c)

                and (

                    (dim.min < 2 and c.get("min", 2) == 2) or dim.min == c.get("min", 2)                              

                )                                                        

                and dim.max == c.get("max", int_oo)                              

            )



                                   

                                                           

                                                            

                                                      

                                                          

         

                                         

                                                                              

                          

                                                                                    

        introduced_roots: dict[str, str] = {}                            

        for k, c in list(results.items()):

            if "eq" in c and isinstance(c["eq"], sympy.Expr):               

                root = next(iter(c["eq"].free_symbols))

                if str(root) not in name_to_dim:

                    introduced_roots[str(root)] = k

                                                   

                    modulus, remainder = sympy.polys.polytools.div(c["eq"], root)

                    c_min = c.get("min", 2)

                    min_ = math.ceil((c_min - remainder) / modulus)

                    c_max = c.get("max", int_oo)

                    max_ = math.floor((c_max - remainder) / modulus)

                                         

                    results[str(root)] = {"min": min_, "max": max_}

                    name_to_dim[str(root)] = Dim(str(root), min=min_, max=max_)

                                                    

                    c.pop("min", None)

                    c.pop("max", None)



                                                                         

                                                

        for old_root in introduced_roots.values():

            for k, c in list(results.items()):

                if (

                    "eq" in c

                    and isinstance(c["eq"], sympy.Expr)

                    and str(symbol := next(iter(c["eq"].free_symbols))) == old_root

                ):                                    

                    new_root_expr = results[str(old_root)]["eq"]              

                    new_expr = c["eq"].subs({symbol: new_root_expr})                  

                    c["eq"] = new_expr



                          

                                                                                                

                           

                                                                     

                                                           

        modified_roots: set[str] = set()

        for k, c in results.items():

            if k not in name_to_dim:                                               

                continue

            if self._is_dim(name_to_dim[k]) and ("min" in c or "max" in c):           

                modified_roots.add(k)

            elif "eq" in c and isinstance(c["eq"], sympy.Expr):           

                root = next(iter(c["eq"].free_symbols))

                assert root is not None

                modified_roots.add(str(root))



                                                                       

        modified_roots = modified_roots.difference(introduced_roots)



                                              

                                                                       

                                               

        modified_root_values: dict[str, dict[str, Any]] = {}

        for mroot in modified_roots:

            swapped_root = True

            if mroot in results:

                c = results[mroot]

                if ("min" in c or "max" in c) or isinstance(         

                    c["eq"], int

                ):               

                                                                                         

                                                                                      

                    if not _check_same_range(

                        c, name_to_dim[mroot]

                    ):                       

                        modified_root_values[mroot] = c

                    swapped_root = False



            if swapped_root:

                                                                                           

                                                                                       

                                                                              

                for k, c in results.items():

                    if k not in name_to_dim:

                        continue

                    dim = name_to_dim[k]

                    if (

                        dim.__class__.__name__ == "_DerivedDim"

                        and dim.root.__name__ == mroot

                    ):

                                                                                           

                        if "min" in c or "max" in c:

                            expr = sympy.sympify(k)

                            s = next(iter(expr.free_symbols))

                            result = {

                                "min": try_solve(sympy.Eq(expr, c["min"]), s)[1],                                 

                                "max": try_solve(sympy.Eq(expr, c["max"]), s)[1],                                 

                            }

                            if not _check_same_range(

                                result,

                                name_to_dim[mroot],                                 

                            ):                       

                                modified_root_values[mroot] = result                       

                                break



                                                                                 

                                                                             

                                                                                                      

                                             

        for k in list(results.keys()):

            if k not in name_to_dim:

                continue

            if self._is_derived_dim(name_to_dim[k]) or k in modified_roots:

                del results[k]



                                                  

                                                   

                                                

                                                                                               

        results.update(modified_root_values)



    def prettify_results(

        self,

        original_signature: inspect.Signature,

        dynamic_shapes: Union[dict[str, Any], tuple[Any], list[Any]],

        constraint_violation_error: object,

        forced_specializations: dict[str, str],

    ) -> str:

        

        from torch.export.dynamic_shapes import _get_dim_name_mapping



        if not self._dcp.source_name_to_debug_name:

                           

            return ""



        def transform(s: str, inverse: bool = False) -> str:

            for k, v in self._dcp.source_name_to_debug_name.items():

                s = s.replace(k, v) if not inverse else s.replace(v, k)

            return s



        results: defaultdict[str, dict[str, Any]] = defaultdict(dict)

        if dynamic_shapes is None:

            dynamic_shapes = {}



        def flip(op: str) -> str:

            if op == "<=":

                return ">="

            if op == ">=":

                return "<="

            if op == "<":

                return ">"

            if op == ">":

                return "<"

            assert op == "=="

            return op



        def relation_with_digit(expr: str, op: str, digit: int) -> None:

            if op == "<=":

                results[expr]["max"] = digit

            elif op == "<":

                results[expr]["max"] = digit - 1

            elif op == ">=":

                results[expr]["min"] = digit

            elif op == ">":

                results[expr]["min"] = digit + 1

            else:

                assert op == "=="

                results[expr]["eq"] = digit



                                 

        name_to_dim = _get_dim_name_mapping(dynamic_shapes)



        for s in self._static_results.union(self._dynamic_results):

            t = transform(s)

            if t == s:

                continue

            left, op, right = re.split(r"( == | <= | >= | < | > )", t)

            op = op.strip()

            if op == "==" and left == right:

                continue

            if right.isdigit():

                relation_with_digit(left, op, int(right))

            elif left.isdigit():

                relation_with_digit(right, flip(op), int(left))

            else:

                assert op == "==", t

                try:

                    results[left]["eq"] = sympy.sympify(right)

                except TypeError:                                        

                    pass



                                                    

        forced_specializations = {

            k: forced_specializations[k]

            for k in sorted(

                forced_specializations.keys(),

                key=lambda x: x.split(" = ")[1],

            )

        }



        buf = ""

        if forced_specializations:

            debug_names = set()

            for k in forced_specializations:

                dim = name_to_dim[k.split(" = ")[0]]

                if self._is_derived_dim(dim):

                    debug_names.add(dim.root.__name__)                              

                else:

                    debug_names.add(dim.__name__)



            buf += (

                f"Specializations unexpectedly required ({', '.join(sorted(debug_names))})! "

                'For more information, run with TORCH_LOGS="+dynamic".\n'

            )

            for s, val in forced_specializations.items():

                buf += f"  - solving the guards generated for {s} resulted in a specialized value of {val}.\n"



        self._process_derived_dim_roots(results, name_to_dim)



        dims = []

        others = []



                                      

        results2 = {

            k: results[k]

            for k in sorted(

                results.keys(),

                key=lambda x: transform(x, inverse=True),

            )

        }

        for k, c in results2.items():

            if "eq" in c:

                other = c["eq"]

                if isinstance(other, int):

                    others.append(f"{k} = {other}")

                elif _is_supported_equivalence(other):

                    others.append(f"{k} = {other}")

            else:

                min_ = c.get("min", None)

                if min_ == 2:

                    min_ = None

                max_ = c.get("max", None)

                if min_ is not None and max_ is not None:

                    dims.append(f"{k} = Dim('{k}', min={min_}, max={max_})")

                elif min_ is not None:

                    dims.append(f"{k} = Dim('{k}', min={min_})")

                elif max_ is not None:

                    dims.append(f"{k} = Dim('{k}', max={max_})")

                else:

                    dims.append(f"{k} = Dim('{k}')")



                                                               

                                                    

                                        

        if dims or others:

            buf += "\nSuggested fixes:\n  "

            buf += "\n  ".join(dims + others)



        return buf





TLS = threading.local()





@dataclass(frozen=True)

class ShapeEnvSettings:

    



    allow_scalar_outputs: bool

    allow_dynamic_output_shape_ops: bool

    assume_static_by_default: bool

    specialize_zero_one: bool

    duck_shape: bool

    prefer_deferred_runtime_asserts_over_guards: bool

    allow_complex_guards_as_runtime_asserts: bool

    trace_asserts: bool





@dataclass

class ValueRangesSLoc:

    



    lower: SLoc

    upper: SLoc





@contextmanager

def _suppress_guards(shape_env: ShapeEnv) -> Iterator[None]:

    shape_env._suppress_guards_enter()

    try:

        yield

    finally:

        shape_env._suppress_guards_exit()





@dataclass

class _FrameLocalResult:

    loc: Optional[str] = None

    locals: dict[str, Any] = field(default_factory=dict)

    symbols: dict[str, str] = field(default_factory=dict)





class ShapeEnv:

                                                          

     

                                                           

                                                           

                                                                                           

                                                                                             

                                    

     

                                                                                       

                                             

    def __init__(

        self,

        *,

        should_record_events: Optional[bool] = None,

        tracked_fakes: Optional[list[Any]] = None,

        **kwargs: Any,

    ) -> None:

        self._init(**kwargs)



                                                 

        kwargs["should_record_events"] = False



        from torch.fx.experimental.validator import translation_validation_enabled



        self._translation_validation_enabled = translation_validation_enabled()



                                                           

                                          

                                                              

        self.should_record_events = (

            should_record_events

            if should_record_events is not None

            else (

                self._translation_validation_enabled

                and not config.translation_validation_no_bisect

            )

        )



                                               

                                     

                                            

        self.check_recorded_events = (

            self.should_record_events and config.check_shape_env_recorded_events

        )



                                                                         

        self.is_recording = False

                                                  

        self.tracked_fakes = tracked_fakes

                                                                                 

        self.events: list[ShapeEnvEvent] = (

            [ShapeEnvEvent(ShapeEnv, kwargs=kwargs)]

            if self.should_record_events

            else []

        )



                                                                           

                                                                          

                                               

         

                                                                              

                                                                             

                      

        self.fake_tensor_cache: dict[

            torch._subclasses.fake_tensor._DispatchCacheKey,

            torch._subclasses.fake_tensor._DispatchCacheEntry,

        ] = {}



                                                                         

                                       

     

                                                                                             

     

    def _init(

        self,

        *,

        allow_scalar_outputs: bool = True,

        allow_dynamic_output_shape_ops: bool = True,

                                                                           

                                                                           

                                                                        

                                                                    

        assume_static_by_default: bool = False,

                                      

         

                                                                    

                                                                            

                                                                             

                                                                         

                                                                            

                                                          

         

                                                                   

        specialize_zero_one: bool = True,

                                                                    

                             

        duck_shape: Optional[bool] = None,

                       

        co_fields: Optional[dict[str, str]] = None,

                                                                              

                                                                              

                                                                           

                                                                            

                                                                             

                                                                           

                                                                              

        prefer_deferred_runtime_asserts_over_guards: bool = False,

                                                                          

                                                                            

                                           

        allow_complex_guards_as_runtime_asserts: bool = False,

                                                                          

                                                             

        trace_asserts: bool = False,

    ) -> None:

        if duck_shape is None:

            duck_shape = config.use_duck_shape



        self.settings = ShapeEnvSettings(

                                                                          

            allow_scalar_outputs=allow_scalar_outputs,

            allow_dynamic_output_shape_ops=allow_dynamic_output_shape_ops,

                 

            assume_static_by_default=assume_static_by_default,

            specialize_zero_one=specialize_zero_one,

            duck_shape=duck_shape,

            prefer_deferred_runtime_asserts_over_guards=prefer_deferred_runtime_asserts_over_guards,

            allow_complex_guards_as_runtime_asserts=allow_complex_guards_as_runtime_asserts,

            trace_asserts=trace_asserts,

        )



        self.guards: list[ShapeGuard] = []

        self.axioms: dict[sympy.Expr, sympy.Expr] = {}



                                                                     

                                                                      

                                                                     

        self.unique_ids: set[int] = set()

                                                              

                                          

        self.var_to_val: dict[sympy.Symbol, sympy.Integer] = {}

                                                                          

                                                                 

        self.unbacked_var_to_val: dict[sympy.Symbol, sympy.Integer] = {}

                                                                     

                                                                          

                                                    

        self.oblivious_var_to_val: dict[sympy.Symbol, sympy.Integer] = {}

                                                                  

                                                                   

                                                                 

                  

        self.var_to_range: dict[sympy.Symbol, ValueRanges] = {}

        self.var_to_range_sloc: dict[sympy.Symbol, ValueRangesSLoc] = {}

        self.source_name_to_debug_name: dict[str, str] = {}

        self.var_to_sources: dict[sympy.Symbol, list[Source]] = {}

        self.var_to_stack: dict[sympy.Symbol, CapturedTraceback] = {}

                                                                        

        self.source_to_var: dict[str, sympy.Symbol] = {}

                                                               

                                                                        

        self.replacements: dict[sympy.Symbol, sympy.Expr] = {}

                                                                           

        self.replacements_slocs: dict[sympy.Symbol, SLoc] = {}

        self.unbacked_renamings: dict[sympy.Symbol, sympy.Symbol] = {}

                                                         

        self.divisible: set[sympy.Expr] = set()

                                                              

                                                                  

        self.size_like: set[sympy.Symbol] = set()

                                                                         

                                                      

        self.val_to_var: dict[int, sympy.Symbol] = {}

        self.unbacked_symfloat_counter = itertools.count()

        self.unbacked_symint_counter = itertools.count()

                                                                    

                                                                        

                                   

         

                                                                                  

                                                                              

                                                                            

                                                  

         

                                                          

         

                                                                       

                                                                      

                                                                         

                                                                       

                                                                        

                       

         

                                                                       

                                                                        

                                                                    

                                                                       

                                                                          

                                                                       

                                                                           

                                                                          

                                                                        

                                         

        self.deferred_runtime_asserts: dict[

            Optional[sympy.Symbol], list[RuntimeAssert]

        ] = {}

                                                                              

                                                                        

                                                        

        self.num_deferred_runtime_asserts = 0

        self.log = log

        self.log.info("create_env")

        self.frozen = False

        self.runtime_asserts_frozen = False

        self.dim_constraints: Optional[DimConstraints] = None

        self.counter: Counter[str] = collections.Counter()

                                                                              

                

        self.symbol_guard_counter: Counter[sympy.Symbol] = collections.Counter()

                                                                      

                        

        self.co_fields = co_fields if co_fields else {}



                                                                         

                                                                              

                                                                      

                                                                           

                                                                            

                                                                             

                                                                           

                                                    

         

                                                                       

                                                                            

                                                                              

                                                                              

                                                                          

                      

         

                                                                             

                                 

        self.pending_fresh_unbacked_symbols: list[sympy.Symbol] = []



                                                          

        self._prev_cache_key = self._get_key()

        self._version_counter = 0



                                                                                                            

        self._resimplify_floor_div_axioms = True



                             

                                                

                            

                                

                                                                     

                           

        self.fx_node_cache: dict[tuple[Callable, tuple[Any, ...]], torch.fx.Node] = {}

        self.source_to_symbol: dict[str, sympy.Symbol] = {}



                                                                     

                                                                     

                                                                         

         

                       

                           

                       

                       

                                     

         

                                                                

                                                                    

                  

         

                                                                  

                                                                      

                                                                     

                                                                         

                

         

                                                                      

                                                                          

                                                                           

                                                                        

                                                    

        self.unbacked_alloc_order: dict[sympy.Symbol, int] = {}



        self.specialization_stacks: dict[Source, traceback.StackSummary] = {}



        self.trace_asserts = trace_asserts



        self.specializations: OrderedSet[Specialization] = OrderedSet()



        from torch.fx.experimental.validator import translation_validation_enabled



        self._translation_validation_enabled = translation_validation_enabled()



        if self._translation_validation_enabled:

            from torch.fx.experimental.validator import TranslationValidator



            self.validator = TranslationValidator()

            self.graph = torch.fx.Graph()

                                                                     

                                                             

            self.graph.inserting_before(self.graph.output(None))



                                                           

             

                                                                                   

                                                                         

             

                                                                                   

                                                                                   

                           

            self.name_to_node: dict[str, torch.fx.Node] = {}



    @property

    def allow_scalar_outputs(self) -> bool:

        return self.settings.allow_scalar_outputs



    @property

    def allow_dynamic_output_shape_ops(self) -> bool:

        return self.settings.allow_dynamic_output_shape_ops



    @property

    def assume_static_by_default(self) -> bool:

        return self.settings.assume_static_by_default



    @property

    def specialize_zero_one(self) -> bool:

        return self.settings.specialize_zero_one



    @property

    def duck_shape(self) -> bool:

        return self.settings.duck_shape



    @property

    def prefer_deferred_runtime_asserts_over_guards(self) -> bool:

        return self.settings.prefer_deferred_runtime_asserts_over_guards



    @property

    def allow_complex_guards_as_runtime_asserts(self) -> bool:

        return self.settings.allow_complex_guards_as_runtime_asserts



    @contextmanager

    def patch_source_specialization(

        self, source: Source, check_fn: Callable[[sympy.Symbol], sympy.Expr]

    ) -> Iterator[None]:

        

        name = source.name()

        sym = self.source_to_var[name]

        expr = check_fn(SymInt(SymNode(sym, self, int, None))).node._expr

        new_axioms = dict(self.get_implications(self.simplify(expr)))

        added_replacements = {}



        for axiom in new_axioms:

            if (

                isinstance(axiom, sympy.Eq)

                and isinstance(axiom.lhs, sympy.Symbol)

                and isinstance(axiom.rhs, sympy.Integer)

                and axiom.lhs not in self.replacements

            ):

                self.replacements[axiom.lhs] = axiom.rhs

                added_replacements[axiom.lhs] = axiom.rhs

        self.axioms.update(new_axioms)



                                                                               

                                                                                  

        self.frozen = True

        try:

            yield

        finally:

            for k in new_axioms:

                self.axioms.pop(k, None)

            for k in added_replacements:

                self.replacements.pop(k, None)

            self.frozen = False



    def check_equal(self, other: ShapeEnv) -> None:

        

                                                                  

                                       

                                 

                                                      

                                                

        non_state_variable_names = (

            "counter",

            "log",

            "var_to_stack",

            "fx_node_cache",

            "graph",

            "validator",

            "check_recorded_events",

            "should_record_events",

            "is_recording",

            "tracked_fakes",

            "events",

            "source_name_to_debug_name",

            "_prev_cache_key",

            "_version_counter",

            "dim_constraints",

                                                

            "var_to_range_sloc",

            "replacements_slocs",

            "_resimplify_floor_div_axioms",

            "_expr_sym_node_id",

            "specialization_stacks",

        )



                                                                                

                                      

         

                                                                                

                                                                                    

                                                                                   

                                                  

        def map_value(key: str, value: Any) -> Any:

            if key in ("unbacked_symfloat_counter", "unbacked_symint_counter"):

                from copy import copy



                                                                             

                                                                               

                                                              

                return next(copy(value))

            elif key == "guards":

                                                                              

                return [g.expr for g in value]

            elif key == "deferred_runtime_asserts":

                                                                                  

                return {s: [ra.expr for ra in ras] for s, ras in value.items()}

            elif key == "name_to_node":

                                                           

                return set(value.keys())

            elif key in (

                "symbol_guard_counter",

                "pending_fresh_unbacked_symbols",

                "fake_tensor_cache",

            ):

                                           

                return None

            return value



        shape_env_check_state_equal(self, other, non_state_variable_names, map_value)



    def _snapshot_tracked_fakes(self) -> Optional[list[Any]]:

        if self.tracked_fakes is None:

            return None



        from torch._dynamo.variables.builder import TrackedFake



        def maybe_transform_fake(fake: TrackedFake) -> TrackedFake:

            inner_fake = (

                fake.fake

                if isinstance(fake.fake, (torch.SymInt, torch.SymFloat))

                else FakeTensorMeta.from_fake(fake.fake)

            )

                                                                                                   

                                             

                                                                                     

                                                                          

            return TrackedFake(inner_fake, fake.source, fake.symbolic_context)                          



        return [maybe_transform_fake(fake) for fake in self.tracked_fakes]



    def _last_event_index(self) -> int:

        return len(self.events) - 1



    @contextmanager

    def _recording(self) -> Iterator[None]:

        self.is_recording = True

        try:

            yield

        finally:

            self.is_recording = False



    @record_shapeenv_event()

    def _eliminate_unbacked(self, orig_s: sympy.Symbol, new_s: sympy.Expr) -> None:

        self._set_replacement(orig_s, new_s, "eliminate_unbacked")



    @record_shapeenv_event()

    def set_unbacked_var_to_val(self, k: sympy.Symbol, v: int) -> None:

        

        log.info("set_unbacked_var_to_val %s = %s", k, v)

        self.unbacked_var_to_val[k] = sympy.sympify(v)



                                                           

    @record_shapeenv_event()

    def _rename_unbacked_to(self, orig_s: sympy.Symbol, new_s: sympy.Symbol) -> None:

        assert isinstance(orig_s, sympy.Symbol), orig_s

        assert isinstance(new_s, sympy.Symbol), new_s

        assert free_unbacked_symbols(new_s), new_s

        assert free_unbacked_symbols(orig_s), orig_s

        dest = self.replacements.get(orig_s)

        if dest is not None:

            assert not free_unbacked_symbols(dest), f"{orig_s} -> {dest}"

        self._set_replacement(orig_s, new_s, "rename_unbacked_to")

        self.unbacked_renamings[orig_s] = new_s

        if dest is not None:

            self._set_replacement(new_s, dest, "rename_unbacked_to_dest")



    @record_shapeenv_event()

    def _constrain_is_bounded(self, a: sympy.Symbol, upper_bound: int) -> None:

                                                                      

        pass



    @record_shapeenv_event()

    def _constrain_range_for_size(

        self, a: sympy.Symbol, min: Optional[int] = None, max: Optional[int] = None

    ) -> None:

        if min is None:

            min = 0

        if max is None:

            max = int_oo



        if max < min:

            raise ValueError(

                "Maximum value to constrain_as_size can't be less than the specified min value, "

                "received min={min} and max={max}"

            )



        self.constrain_symbol_range(

            a,

            compiler_min=min,

            compiler_max=max,

        )

        self.size_like.add(a)



    @record_shapeenv_event()

    def _constrain_range(self, a: sympy.Expr, min: int, max: int) -> None:

        if isinstance(a, sympy.Integer):

            if not (min <= int(a) <= max):

                raise ValueRangeError(f"Invalid value {int(a)} for range [{min}:{max}]")

            return



                                                                                

                                                                            

                                                                          

                  

        if isinstance(a, sympy.Symbol):

            self.constrain_symbol_range(

                a,

                compiler_min=min,

                compiler_max=max,

            )



    @record_shapeenv_event()

    def _constrain_unify(self, a: SymInt, b: SymInt) -> None:

        

                                                                   



                                                        

                                                                             

                                                                              

                 

        if not isinstance(a, SymInt):

            if not isinstance(b, SymInt):

                assert a == b

            else:

                assert isinstance(b.node.expr, sympy.Symbol), (

                    "constraining non-Symbols NYI"

                )

                assert b.node.shape_env is self

                self.replacements[b.node.expr] = sympy.Integer(a)

        else:

                                                                                     

                                                                             

                       

            assert isinstance(a.node.expr, sympy.Symbol), "constraining non-Symbols NYI"

            assert a.node.shape_env is self

            if not isinstance(b, SymInt):

                self.replacements[a.node.expr] = sympy.Integer(b)

            else:

                assert a.node.shape_env is b.node.shape_env

                assert isinstance(b.node.expr, sympy.Symbol), (

                    "constraining non-Symbols NYI"

                )

                new_var = self._find(a.node.expr)

                self.replacements[b.node.expr] = new_var



    def _ignore_fresh_unbacked_symbols_tls(self) -> bool:

        return getattr(TLS, "ignore_fresh_unbacked_symbols", False)



    @record_shapeenv_event()

    def _ignore_fresh_unbacked_symbols_set(self, b: bool) -> bool:

        prev = self._ignore_fresh_unbacked_symbols_tls()

        TLS.ignore_fresh_unbacked_symbols = b

        return prev



    @contextmanager

    def ignore_fresh_unbacked_symbols(self) -> Iterator[None]:

        

        prev = self._ignore_fresh_unbacked_symbols_set(True)

        try:

            yield

        finally:

            self._ignore_fresh_unbacked_symbols_set(prev)



    @record_shapeenv_event()

    def freeze(self) -> None:

        

        self.frozen = True



    @record_shapeenv_event()

    def freeze_runtime_asserts(self) -> None:

        

                                                                  

        self.runtime_asserts_frozen = True



    def _create_symbol_for_source(self, source: Source) -> Optional[sympy.Symbol]:

        if not self._translation_validation_enabled:

            return None

        srcname = source.name()

        if source not in self.source_to_symbol:

            self.source_to_symbol[srcname] = sympy.Symbol(srcname, integer=True)

        return self.source_to_symbol[srcname]



    def _add_z3var(self, symbol: sympy.Symbol, type: type) -> None:

        if self._translation_validation_enabled:

            self.validator.add_var(symbol, type)



    def _add_target_expr(self, expr: SympyBoolean) -> None:

        if self._translation_validation_enabled:

            self.validator.add_target_expr(expr)



    def _add_assertion(self, expr: SympyBoolean) -> None:

        if self._translation_validation_enabled:

            self.validator.add_assertion(expr)



    def _check_translation_validate(self) -> None:

        if self._translation_validation_enabled:

            self.validator.validate()



    @record_shapeenv_event()

    def _create_fx_call_function(

        self,

        op: Callable,

        args: tuple,

    ) -> tuple[Optional[torch.fx.Node], bool]:

                                                              

        node_key = (op, args)

                                                            

        fresh = False



        if self._translation_validation_enabled and node_key not in self.fx_node_cache:

                                                                                             

            if any(a is None for a in args):

                                                                                  

                                                                                 

                assert all(not isinstance(a, torch.fx.Node) for a in args)

                return None, fresh



            fresh = True



                                                                               

                          

            assert all(a is not None for a in args), (

                f"missing arg in FX graph ({op.__name__}): {args}"

            )

            node = self.fx_node_cache[node_key] = self.graph.call_function(op, args)

            self.name_to_node[node.name] = node



        return self.fx_node_cache.get(node_key, None), fresh



    def _create_fx_placeholder_and_z3var(

        self,

        symbol: sympy.Symbol,

        type: type,

    ) -> Optional[torch.fx.Node]:

        if not self._translation_validation_enabled:

            return None



        node_key = (self.graph.placeholder, (symbol,))



                                                        

                                                     

                                        

        if node_key not in self.fx_node_cache:

                                                    

            self._add_z3var(symbol, type)

                                                              

            mangled_name = re.sub(

                r"[^a-zA-Z0-9]", "_", re.sub(r"[()]", "", symbol.name)

            )

            node = self.fx_node_cache[node_key] = self.graph.placeholder(mangled_name)

            self.name_to_node[node.name] = node

                                                                            

                                    

            node.meta["symbol"] = symbol



        return self.fx_node_cache[node_key]



    def _remove_fx_node(self, node: Optional[torch.fx.Node]) -> None:

        if self._translation_validation_enabled and node is not None:

            self.name_to_node.pop(node.name)

            self.graph.erase_node(node)



    def _add_fx_node_metadata(self, node: torch.fx.Node) -> None:

        from torch._dynamo.utils import get_current_node



        if self.should_record_events:

            node.meta[SHAPEENV_EVENT_KEY] = self._last_event_index()

            node.meta[CURRENT_NODE_KEY] = get_current_node()



    @staticmethod

    def _suppress_guards_tls() -> bool:

        return getattr(TLS, "suppress_guards", False)



    @record_shapeenv_event()

    def _suppress_guards_enter(self) -> None:

        if not hasattr(TLS, "suppress_guards_stack"):

            TLS.suppress_guards_stack = []

        old = self._suppress_guards_tls()

        TLS.suppress_guards_stack.append(old)

        TLS.suppress_guards = True



    @record_shapeenv_event()

    def _suppress_guards_exit(self) -> None:

        old = (

            TLS.suppress_guards_stack.pop()

            if len(TLS.suppress_guards_stack) > 0

            else False

        )

        TLS.suppress_guards = old



    def suppress_guards(self) -> _GeneratorContextManager[None]:

        

        return _suppress_guards(self)



    def _get_key(self) -> tuple[int, int, int, int]:

        

        return (

            len(self.replacements),

            len(self.divisible),

            self.num_deferred_runtime_asserts,

            len(self.unbacked_var_to_val),

        )



    def _update_version_counter(self) -> None:

                                                               

                                       

                                                                           

                                                                  

        if len(self.divisible) != self._prev_cache_key[1]:

            self._resimplify_floor_div_axioms = True



                                                                              

                                                                      

                                                                            



                                                                   

        cur_key = self._get_key()



        if self._prev_cache_key != cur_key:

            self._prev_cache_key = cur_key

            self._version_counter += 1



    def _produce_dyn_sizes(

        self,

        ex_size: Sequence[IntLikeType],

        source: Source,

        symbolic_context: SymbolicContext,

    ) -> list[sympy.Expr]:

        return self._produce_dyn_sizes_from_int_tuple(

            tuple(ex_size), source, symbolic_context

        )



    def _produce_dyn_sizes_from_int_tuple(

        self,

        tensor_size: Sequence[IntLikeType],

        source: Source,

        symbolic_context: SymbolicContext,

        hint_overrides: Optional[dict[int, int]] = None,

    ) -> list[sympy.Expr]:

        assert all(not is_symbolic(val) for val in tensor_size), (

            f"Expect size to be a plain tuple of ints but got {tensor_size}"

        )

        from torch._dynamo.source import TensorProperty, TensorPropertySource



        if not hint_overrides:

            hint_overrides = {}



        _assert_symbol_context(symbolic_context)

        dynamic_dims = symbolic_context.dynamic_sizes                              

        constraint_dims = symbolic_context.constraint_sizes                              

        size = []

        for i, val in enumerate(tensor_size):

            sym = self.create_symbol(

                val if i not in hint_overrides else hint_overrides[i],

                TensorPropertySource(source, TensorProperty.SIZE, i),

                dynamic_dims[i],

                constraint_dims[i],

                do_not_specialize_zero_one=config.backed_size_oblivious,

                symbolic_context=symbolic_context,

            )

            if (

                isinstance(symbolic_context, StatelessSymbolicContext)

                and symbolic_context.specialize_on

            ):

                for specialization in symbolic_context.specialize_on[i]:

                    self.specializations.add(

                        Specialization(

                            TensorPropertySource(source, TensorProperty.SIZE, i),

                            specialization,

                        )

                    )

            if (

                config.backed_size_oblivious

                and isinstance(sym, sympy.Symbol)                   

                and symbol_is_type(sym, SymT.SIZE)

            ):

                self.size_like.add(sym)

            size.append(sym)

        return size



    def create_symbolic_sizes_strides_storage_offset(

        self,

        ex: torch.Tensor,

        source: Source,

        *,

        symbolic_context: Optional[SymbolicContext] = None,

    ) -> tuple[

        tuple[IntLikeType, ...],

        tuple[IntLikeType, ...],

        IntLikeType,

    ]:

        



        ex_size = tuple(

            self._maybe_specialize_sym_int_with_hint(sz) for sz in ex.size()

        )

        ex_stride = tuple(

            self._maybe_specialize_sym_int_with_hint(sd) for sd in ex.stride()

        )

        ex_storage_offset = self._maybe_specialize_sym_int_with_hint(

            ex.storage_offset()

        )



        return self._create_symbolic_sizes_strides_storage_offset(

            ex_size,

            ex_stride,

            ex_storage_offset,

            [_is_dim_dynamic(ex, i) for i in range(ex.dim())],

            source,

            symbolic_context=symbolic_context,

        )



                                                                                                              

                                                                          



                                                                                                  

                                                                    



                                                                                                   

     

                                                                                                   

                                                                     



              

               

                                                 



                      

                                    

                     

                                     

             

                  

                                                                                        



                         

                                                     



                        

                                                             

                                           

                                                



                                                                         

                                                                                                               

                                                            

    def _maybe_specialize_sym_int_with_hint(

        self, maybe_sym: IntLikeType

    ) -> IntLikeType:

        assert isinstance(maybe_sym, (int, torch.SymInt))

        if is_symbolic(maybe_sym):

            assert maybe_sym.node.shape_env is not self, (

                "expect the symbol is created from an shape env other than current one."

            )

            return maybe_sym.node.require_hint()

        return maybe_sym



    @record_shapeenv_event()

    def _create_symbolic_sizes_strides_storage_offset(

        self,

                                                                          

                                                            

        ex_size: Sequence[IntLikeType],

        ex_stride: Sequence[IntLikeType],

        ex_storage_offset: IntLikeType,

        is_dim_dynamic: Sequence[bool],

        source: Source,

        *,

        symbolic_context: Optional[SymbolicContext] = None,

        hint_overrides: Optional[dict[int, int]] = None,

    ) -> tuple[

        tuple[IntLikeType, ...],

        tuple[IntLikeType, ...],

        IntLikeType,

    ]:

        dim = len(ex_size)



        if not hint_overrides:

            hint_overrides = {}



                                         

        if symbolic_context is None:

            constraint_sizes: list[DimConstraint] = [None] * dim

            constraint_strides: list[DimConstraint] = [None] * dim

            dynamic_dims = []

            dynamic_strides = []

            for i in range(dim):

                                                                          

                      

                if is_dim_dynamic[i]:

                    r = DimDynamic.DYNAMIC

                elif self.assume_static_by_default:

                    r = DimDynamic.STATIC

                else:

                    r = DimDynamic.DUCK

                dynamic_dims.append(r)

                dynamic_strides.append(r)

            dynamic_dims = [DimDynamic.DUCK] * dim

            dynamic_strides = [DimDynamic.INFER_STRIDE] * dim

                                                

            symbolic_context = StatelessSymbolicContext(

                dynamic_sizes=dynamic_dims,

                dynamic_strides=dynamic_strides,

                constraint_sizes=constraint_sizes,

                constraint_strides=constraint_strides,

            )

                                           

        _assert_symbol_context(symbolic_context)

        constraint_sizes = symbolic_context.constraint_sizes                              

        constraint_strides = symbolic_context.constraint_strides                              

        dynamic_sizes = symbolic_context.dynamic_sizes                              

        dynamic_strides = symbolic_context.dynamic_strides                              



                                                                                                

                                                                      

                                                                          

                                                                          

                        

                                                         

        dynamic_offset = (

            DimDynamic.STATIC

            if all(r == DimDynamic.STATIC for r in dynamic_sizes)

            else DimDynamic.DUCK

        )

        are_sizes_static = all(r == DimDynamic.STATIC for r in dynamic_sizes)



        assert len(dynamic_sizes) == dim, f"{len(dynamic_sizes)} != {dim}"

        assert len(dynamic_strides) == dim, f"{len(dynamic_sizes)} != {dim}"

        assert len(constraint_sizes) == dim

        assert len(constraint_strides) == dim



        from torch._dynamo.source import TensorProperty, TensorPropertySource



        size: list[sympy.Expr] = self._produce_dyn_sizes_from_int_tuple(

            ex_size, source, symbolic_context, hint_overrides=hint_overrides

        )

        stride = self._compute_symbolic_stride(

            source,

            size,

            ex_size,

            ex_stride,

            dynamic_strides,

            constraint_strides,

            are_sizes_static,

            symbolic_context,

        )



        sym_sizes = [

            self.create_symintnode(

                sym,

                hint=hint if i not in hint_overrides else hint_overrides[i],

                source=TensorPropertySource(source, TensorProperty.SIZE, i),

            )

            for i, (sym, hint) in enumerate(zip(size, ex_size))

        ]

        sym_stride = []

        for i, stride_expr in enumerate(stride):

                                                                        

                         

            assert stride_expr is not None

            sym_stride.append(

                self.create_symintnode(

                    stride_expr,

                    hint=ex_stride[i],

                    source=TensorPropertySource(source, TensorProperty.STRIDE, i),

                )

            )

        sym_storage_offset = self.create_symintnode(

            self.create_symbol(

                ex_storage_offset,

                TensorPropertySource(source, TensorProperty.STORAGE_OFFSET),

                dynamic_dim=dynamic_offset,

                constraint_dim=None,

                symbolic_context=symbolic_context,

            ),

            hint=ex_storage_offset,

            source=TensorPropertySource(source, TensorProperty.STORAGE_OFFSET),

        )

        return tuple(sym_sizes), tuple(sym_stride), sym_storage_offset



    def _compute_symbolic_stride(

        self,

        source: Source,

        size: Sequence[sympy.Expr],

        ex_size: Sequence[IntLikeType],

        ex_stride: Sequence[IntLikeType],

        dynamic_strides: Sequence[DimDynamic],

        constraint_strides: Sequence[

            Optional[Union[StrictMinMaxConstraint, RelaxedUnspecConstraint]]

        ],

        are_sizes_static: bool,

        symbolic_context: SymbolicContext,

    ) -> list[sympy.Expr]:

        from torch._dynamo.source import TensorProperty, TensorPropertySource



        stride: list[Optional[sympy.Expr]] = [None] * len(size)

        candidates: dict[IntLikeType, sympy.Expr] = {}



                                                                  

                                                                

                                                             

                       

        val_list = [(val, -i) for i, val in enumerate(ex_stride)]

        val_list.sort(key=_nested_int_aware_sort)



        for val, neg_i in val_list:

            i = -neg_i

            contiguous_stride = (

                i != len(ex_stride) - 1

                and ex_stride[i] == ex_size[i + 1] * ex_stride[i + 1]

            )

            if val in (0, 1) and not contiguous_stride:

                out_stride = sympy.Integer(val)

            else:

                dynamic_stride = dynamic_strides[i]

                if dynamic_stride == DimDynamic.INFER_STRIDE and val in candidates:

                                                                                

                    out_stride = candidates[val]

                else:

                                                                           

                    dyn_stride = dynamic_stride

                    if dynamic_stride == DimDynamic.INFER_STRIDE:

                        dyn_stride = (

                            DimDynamic.STATIC if are_sizes_static else DimDynamic.DUCK

                        )

                    out_stride = self.create_symbol(

                        val,

                        TensorPropertySource(source, TensorProperty.STRIDE, i),

                        dynamic_dim=dyn_stride,

                        constraint_dim=constraint_strides[i],

                        symbolic_context=symbolic_context,

                    )

            stride[i] = out_stride

            candidates[ex_size[i] * val] = size[i] * out_stride



        assert all(x is not None for x in stride)

        return stride



    @record_shapeenv_event()

    def create_symintnode(

        self,

        sym: sympy.Expr,

        *,

        hint: Optional[int],

        source: Optional[Source] = None,

    ) -> IntLikeType:

        

        if self._translation_validation_enabled and source is not None:

                                                  

            symbol = self._create_symbol_for_source(source)

            assert symbol is not None



                                                                       

            fx_node = self._create_fx_placeholder_and_z3var(symbol, int)



                                                                               

            self._add_assertion(sympy.Eq(symbol, sym))

        else:

            fx_node = None



        out: IntLikeType

        if isinstance(sym, sympy.Integer):

            if hint is not None:

                assert int(sym) == hint

            out = int(sym)

        else:

                                                                              

                                                                           

                                                                              

                                                                             

                                                     

            if free_unbacked_symbols(sym):

                hint = None

            out = SymInt(SymNode(sym, self, int, hint, fx_node=fx_node))

        return out



    @record_shapeenv_event()

    def create_symfloatnode(

        self,

        sym: sympy.Expr,

        *,

        hint: Optional[int | float | bool],

        source: Optional[Source] = None,

    ) -> FloatLikeType:

        

        if self._translation_validation_enabled and source is not None:

                                                  

            symbol = self._create_symbol_for_source(source)

            assert symbol is not None



                                                                       

            fx_node = self._create_fx_placeholder_and_z3var(symbol, float)



                                                                               

            self._add_assertion(sympy.Eq(symbol, sym))

        else:

            fx_node = None



        out: FloatLikeType

        if isinstance(sym, sympy.Float):

            if hint is not None:

                assert float(sym) == hint

            out = float(sym)

        else:

                                                                       

                                                                        

                                                                     

                                   

            if free_unbacked_symbols(sym):

                assert hint is None, sym

            out = SymFloat(SymNode(sym, self, float, hint, fx_node=fx_node))

        return out



    @record_shapeenv_event()

    def create_unspecified_symint_and_symbol(

        self, value: int, source: Source, dynamic_dim: DimDynamic

    ) -> IntLikeType:

        

        return self.create_symintnode(

            self.create_unspecified_symbol(

                value,

                source=source,

                dynamic_dim=dynamic_dim,

            ),

            hint=value,

            source=source,

        )



    def create_symboolnode(self, sym: sympy.Expr) -> SymBool:

        

                                                                                  

                         

        return SymBool(SymNode(sym, self, bool, None))



    def _log_create_unbacked_symbol(

        self,

        prefix: str,

        symbol: sympy.Symbol,

        vr: ValueRanges,

        source: Optional[Source] = None,

        sym_node: Optional[SymNode] = None,

    ) -> None:

        is_debug = config.extended_debug_create_symbol is not None and str(

            symbol

        ) in config.extended_debug_create_symbol.split(",")

        sloc: Union[str, SLoc]

        if source is None:

            sloc, maybe_extra_debug = self._get_stack_summary(is_debug)

        else:

            sloc, maybe_extra_debug = source.name(), ""

        log.info(

            "%s %s [%s, %s] %s%s",

            prefix,

            symbol,

            vr.lower,

            vr.upper,

            sloc,

            maybe_extra_debug,

            stack_info=is_debug,

        )

        trace_structured(

            "create_unbacked_symbol",

            metadata_fn=lambda: {

                "symbol": str(symbol),

                "node_id": id(sym_node),

                "vr": f"[{vr.lower}, {vr.upper}]",

                "user_stack": structured.get_user_stack(3),

                "stack": structured.get_framework_stack(),

            },

        )



    @record_shapeenv_event()

    def create_unbacked_symfloat(self) -> SymFloat:

        

        symbol: sympy.Symbol = make_symbol(

            SymT.UNBACKED_FLOAT, next(self.unbacked_symfloat_counter)

        )

        self.counter["create_unbacked_symbol"] += 1

        if not self._ignore_fresh_unbacked_symbols_tls():

            self.pending_fresh_unbacked_symbols.append(symbol)

        self.var_to_stack[symbol] = CapturedTraceback.extract(skip=1)

        vr = self.var_to_range[symbol] = ValueRanges.unknown()

        assert vr.is_float

        sloc = self._get_sloc()

        self.var_to_range_sloc[symbol] = ValueRangesSLoc(sloc, sloc)



                                                                   

        fx_node = self._create_fx_placeholder_and_z3var(symbol, float)



        sym_node = SymNode(symbol, self, float, None, fx_node=fx_node)

        self._log_create_unbacked_symbol(

            "create_unbacked_symfloat", symbol, vr, sym_node=sym_node

        )



        return SymFloat(sym_node)



    @record_shapeenv_event()

    def create_unbacked_symint(self, source: Optional[Source] = None) -> SymInt:

        

        symbol: sympy.Symbol = make_symbol(

            SymT.UNBACKED_INT, next(self.unbacked_symint_counter), integer=True

        )

        if not self._ignore_fresh_unbacked_symbols_tls():

            self.pending_fresh_unbacked_symbols.append(symbol)

        self.counter["create_unbacked_symbol"] += 1

        self.var_to_stack[symbol] = CapturedTraceback.extract(skip=1)

        vr = self.var_to_range[symbol] = self._default_unspecified_value_range()

        assert vr.is_int

        sloc = self._get_sloc()

        self.var_to_range_sloc[symbol] = ValueRangesSLoc(sloc, sloc)



                                                                   

        fx_node = self._create_fx_placeholder_and_z3var(symbol, int)



        sym_node = SymNode(symbol, self, int, None, fx_node=fx_node)

        self._log_create_unbacked_symbol(

            "create_unbacked_symint", symbol, vr, source, sym_node=sym_node

        )



        return SymInt(sym_node)



    def is_unbacked_symint(self, symbol: sympy.Symbol) -> bool:

        

        return symbol_is_type(symbol, SymT.UNBACKED_INT)



    @record_shapeenv_event()

    def create_unbacked_symbool(self) -> SymBool:

        

        symbol: sympy.Symbol = make_symbol(

            SymT.UNBACKED_INT, next(self.unbacked_symint_counter), integer=True

        )

        if not self._ignore_fresh_unbacked_symbols_tls():

            self.pending_fresh_unbacked_symbols.append(symbol)

        self.counter["create_unbacked_symbol"] += 1

        self.var_to_stack[symbol] = CapturedTraceback.extract(skip=1)

        vr = self.var_to_range[symbol] = ValueRanges(0, 1)

        assert vr.is_int

        sloc = self._get_sloc("default value range for unbacked SymBool")

        self.var_to_range_sloc[symbol] = ValueRangesSLoc(sloc, sloc)



                                                                   

        fx_node = self._create_fx_placeholder_and_z3var(symbol, bool)



        sym_node = SymNode(sympy.Eq(symbol, 1), self, bool, None, fx_node=fx_node)

        self._log_create_unbacked_symbol(

            "create_unbacked_symbool", symbol, vr, sym_node=sym_node

        )



        return SymBool(sym_node)



    @record_shapeenv_event()

    def create_unspecified_symbol(

        self,

        val: Union[int, SymInt, float, SymFloat],

        source: Source,

        dynamic_dim: DimDynamic = DimDynamic.DUCK,

        constraint_dim: DimConstraint = None,                     

        symbolic_context: Optional[StatelessSymbolicContext] = None,

    ) -> sympy.Expr:

        

                                                                    

                                                               



                                                                         

                                                             

        return self.create_symbol(

            val,

            source,

            dynamic_dim,

            constraint_dim,

            positive=None,

            do_not_specialize_zero_one=True,

            symbolic_context=symbolic_context,

        )



    @record_shapeenv_event()

    def create_symbol(

        self,

        val: int,

        source: Source,

        dynamic_dim: DimDynamic = DimDynamic.DUCK,

        constraint_dim: DimConstraint = None,                     

        positive: Optional[bool] = True,

        do_not_specialize_zero_one: bool = False,

        symbolic_context: Optional[StatelessSymbolicContext] = None,

    ) -> sympy.Expr:

        

                                                            

        if (

            isinstance(constraint_dim, StrictMinMaxConstraint)

            and constraint_dim.vr.lower == constraint_dim.vr.upper

        ):

            dynamic_dim = DimDynamic.STATIC

            if constraint_dim.vr.lower != val:

                raise ConstraintViolationError(

                    f"Static shape constraint of {constraint_dim.vr.lower} does not match input size of {val}, "

                    f"for {source.name()}"

                )

            if symbolic_context:

                from torch._dynamo.source import TensorPropertySource



                assert isinstance(source, TensorPropertySource)

                                                

                assert source.idx is not None

                symbolic_context.dynamic_sizes[source.idx] = dynamic_dim

                symbolic_context.constraint_sizes[source.idx] = None

            constraint_dim = None



                                                           

        source_name = source.name()

        if (

            isinstance(symbolic_context, StatefulSymbolicContext)

            and id(self) not in symbolic_context.shape_env_to_source_to_symbol_cache

        ):

            symbolic_context.shape_env_to_source_to_symbol_cache[id(self)] = {}



        if (

            isinstance(symbolic_context, StatefulSymbolicContext)

            and source_name

            and (

                source_name

                in symbolic_context.shape_env_to_source_to_symbol_cache[id(self)]

            )

        ):

            return symbolic_context.shape_env_to_source_to_symbol_cache[id(self)][

                source_name

            ]



        if dynamic_dim in (DimDynamic.SIZE_LIKE_UNBACKED, DimDynamic.OBLIVIOUS_SIZE):

            out = self.create_unbacked_symint(source).node.expr

            self._constrain_range_for_size(out)

            if isinstance(symbolic_context, StatefulSymbolicContext) and source_name:

                symbolic_context.shape_env_to_source_to_symbol_cache[id(self)][

                    source_name

                ] = out

            if dynamic_dim is DimDynamic.OBLIVIOUS_SIZE:

                self.oblivious_var_to_val[out] = val

            return out



        if do_not_specialize_zero_one:

            specialize_zero_one = False

        else:

            specialize_zero_one = self.specialize_zero_one



        assert isinstance(source, Source), f"{type(source)} {source}"

        assert not (positive and val < 0), f"positive set for negative value: {val}"

                                                                         

                                                                                    

                                                                        

        if constraint_dim is not None:

            dynamic_dim = DimDynamic.DYNAMIC



        if dynamic_dim is DimDynamic.STATIC:

            out = sympy.Integer(val)

            if isinstance(symbolic_context, StatefulSymbolicContext) and source_name:

                symbolic_context.shape_env_to_source_to_symbol_cache[id(self)][

                    source_name

                ] = out

            return out



        elif dynamic_dim is DimDynamic.DUCK:

                                                                            

                                 

            duck = self.duck_shape

        elif dynamic_dim is DimDynamic.DYNAMIC:

            duck = False

        else:

            raise AssertionError(f"unhandled dynamic_dim {dynamic_dim}")



        sloc = self._get_sloc()



        if val in (0, 1) and specialize_zero_one:

            if val == 0:

                return sympy.S.Zero

            else:

                return sympy.S.One

        elif not duck or val not in self.val_to_var:

                                                                      

                                                                            

                                                       

            symbol_id = self._generate_unique_id(source.name())

            if type(val) is int or is_nested_int(val):

                sympy_expr = make_symbol(

                    SymT.SIZE, symbol_id, positive=positive, integer=True

                )

            else:

                sympy_expr = make_symbol(

                    SymT.FLOAT, symbol_id, positive=positive, real=True

                )

            self.source_to_var[source_name] = sympy_expr

                                              

            if isinstance(val, int):

                self.var_to_val[sympy_expr] = sympy.Integer(val)

            elif isinstance(val, float):

                self.var_to_val[sympy_expr] = sympy.Float(val)

            else:

                                                            

                self.var_to_val[sympy_expr] = SingletonInt(

                    val.node.nested_int(), coeff=val.node.nested_int_coeff()

                )



                                                                             

            self.var_to_sources[sympy_expr] = []

                                                      

            self._add_z3var(sympy_expr, int)



            if duck:

                                                                            

                self.val_to_var[val] = sympy_expr



            if isinstance(val, int):

                if positive:

                                                                  

                    self._add_assertion(sympy_expr > 1)



                                                                     

                    self.var_to_range[sympy_expr] = self._default_value_range(

                        do_not_specialize_zero_one

                    )

                    self.var_to_range_sloc[sympy_expr] = ValueRangesSLoc(

                        self._get_sloc(

                            "user code shown is first use of this value--the guard itself is not "

                            "due user code but due to 0/1 specialization in the framework; to "

                            "avoid specialization try torch._dynamo.mark_unbacked(tensor, dim)"

                            if self.specialize_zero_one

                            else None

                        ),

                        sloc,

                    )

                else:

                    self.var_to_range[sympy_expr] = (

                        self._default_unspecified_value_range()

                    )

                    self.var_to_range_sloc[sympy_expr] = ValueRangesSLoc(sloc, sloc)



                                                                                  

                                                         

                if isinstance(constraint_dim, StrictMinMaxConstraint):

                    assert not duck

                    self._update_var_to_range(

                        sympy_expr, constraint_dim.vr, is_constraint=True

                    )



                vr = self.var_to_range[sympy_expr]

                assert vr.is_int



                if val not in vr:

                    raise ConstraintViolationError(

                        f"{val} not in range [{vr.lower}, {vr.upper}]"

                    )



                range_str = f"[{vr.lower}, {vr.upper}]"

            elif isinstance(val, float):

                self.var_to_range[sympy_expr] = vr = ValueRanges(-sympy.oo, sympy.oo)

                self.var_to_range_sloc[sympy_expr] = ValueRangesSLoc(sloc, sloc)

                range_str = f"[{vr.lower}, {vr.upper}]"

                assert vr.is_float

            else:

                                                       

                                                            

                range_str = ""



            r = sympy_expr



            is_debug = config.extended_debug_create_symbol is not None and str(

                sympy_expr

            ) in config.extended_debug_create_symbol.split(",")

            maybe_more_info = ""

            if not is_debug and os.getenv("TORCHDYNAMO_EXTENDED_ADVICE", "1") not in (

                "0",

                "",

            ):

                maybe_more_info = (

                    ", for more info run with "

                    f'TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL="{sympy_expr}" '

                    "or to suppress this message run with "

                    'TORCHDYNAMO_EXTENDED_ADVICE="0"'

                )

            sloc, maybe_extra_debug = self._get_stack_summary(is_debug)

            self.log.info(

                "create_symbol %s = %s for %s %s %s%s%s",

                sympy_expr,

                val,

                source.name(),

                range_str,

                sloc,

                maybe_more_info,

                maybe_extra_debug,

                stack_info=is_debug,

            )

            trace_structured(

                "create_symbol",

                metadata_fn=lambda: {

                    "symbol": str(sympy_expr),

                    "val": repr(val),

                    "vr": range_str,

                    "source": source.name(),

                    "user_stack": structured.from_traceback(

                        TracingContext.extract_stack()

                    ),

                    "stack": structured.from_traceback(

                        CapturedTraceback.extract(skip=1).summary()

                    ),

                },

            )



            self.counter["create_symbol"] += 1

        else:

                                                                               

                             

            r = self.val_to_var[val]

            self.source_to_var[source_name] = r

            self.log.debug("create_symbol %s duck sized %s", r, source.name())



        if isinstance(r, sympy.Symbol):

            r_sources = self.var_to_sources[r]

            r_sources.append(source)

            if not source.is_ephemeral() and r_sources[0].is_ephemeral():

                                                                                    

                r_sources[0], r_sources[-1] = r_sources[-1], r_sources[0]



                                                                           

                                                                           

                  

            self.symbol_guard_counter[r] = 0



        if isinstance(symbolic_context, StatefulSymbolicContext) and source_name:

            symbolic_context.shape_env_to_source_to_symbol_cache[id(self)][

                source_name

            ] = r

        return r



    def add_var_to_val(self, expr: sympy.Symbol, val: int) -> None:

        

        log.debug("add_var_to_val %s %s", expr, val, stack_info=True)

        assert expr not in self.var_to_val, f"{expr} already exists"

        self.var_to_val[expr] = sympy.Integer(val)



    def _debug_name(self, source: Source) -> str:

        src_name = source.name()

        return self.source_name_to_debug_name.get(src_name, src_name)



    def _render_range_for_constraint_violation(

        self, source: Source, c: Union[StrictMinMaxConstraint, RelaxedUnspecConstraint]

    ) -> str:

        if isinstance(c, StrictMinMaxConstraint):

            lower, upper = c.vr.lower, c.vr.upper

            default = self._default_value_range()

            if lower <= default.lower:

                lower = None

            if upper >= default.upper:

                upper = None

            c_render = (

                f"{self._debug_name(source)} = {source.name()} in the specified range"

            )

            if lower is not None and upper is not None:

                c_render += f" {lower} <= {self._debug_name(source)} <= {upper}"

            elif lower is None and upper is not None:

                c_render += f" {self._debug_name(source)} <= {upper}"

            elif lower is not None and upper is None:

                c_render += f" {lower} <= {self._debug_name(source)}"

            return c_render

        return c.render(source)



    def produce_guards(self, *args: Any, **kwargs: Any) -> list[str]:

        

        return self.produce_guards_verbose(*args, **kwargs, langs=("python",))[0].exprs



    def produce_guards_verbose(

        self,

        placeholders: Sequence[FakeTensor],

        sources: Sequence[Source],

        source_ref: Callable[[Source], str] = lambda n: n.name(),

        *,

        guards: Optional[list[ShapeGuard]] = None,

        input_contexts: Optional[DimList[SymbolicContext]] = None,

                                                                                         

                                                                       

        equalities_inputs: Optional[EqualityConstraint] = None,

        _simplified: bool = False,

                                                                        

        ignore_static: bool = True,

        langs: tuple[str, ...] = ("python", "verbose_python"),

    ) -> list[_ShapeGuardsHelper]:

        

        self.log.info("produce_guards")



                                                                                      

                                                                                  

                                                                                      

                          

         

                                                                                           

                                                                                        

                                                                                         

                                                                                      

                                              

        if self.check_recorded_events:

            shape_env = replay_shape_env_events(self.events)

            self.check_equal(shape_env)



        assert len(placeholders) == len(sources), (

            f"len({placeholders}) != len({sources})"

        )

        Tensorlike = (torch.Tensor, FakeTensorMeta)



        def _create_no_constraints_context(t: Tensor) -> StatelessSymbolicContext:

            return StatelessSymbolicContext(

                                                                       

                dynamic_sizes=[DimDynamic.DYNAMIC] * t.dim(),

                dynamic_strides=[DimDynamic.INFER_STRIDE] * t.dim(),

                constraint_sizes=[None] * t.dim(),

                constraint_strides=[None] * t.dim(),

            )



                                                                 

        if input_contexts is None:

            input_contexts = [

                _create_no_constraints_context(t) if isinstance(t, Tensorlike) else None

                for t in placeholders

            ]

        else:

            assert len(input_contexts) == len(placeholders)

            for i, (t, context) in enumerate(zip(placeholders, input_contexts)):

                if isinstance(t, Tensorlike):

                    if context is None:

                        input_contexts[i] = _create_no_constraints_context(t)

                else:

                    assert isinstance(t, (SymInt, int, SymFloat, float))

                    assert not isinstance(context, list)



                                                                         

                               

         

                                                           

         

                                                                            

                                                                   

                                                                            

                                                                       

                                                                      

                                                                      

                                                                     

                                                                       

                                                                           

                                                             

         

                                                                   

                                                                       

                                                                            

                                                                       

                                                                    

                                                                       

                                                                        

                    

         

                                                                       

                                                                           

                                                                      

         

                                                                            

                                                                             

                                                                     

                                                                      

                                                                           

                                                                               

                                                                     

                                      

         

                                                                           

                                                                         

                                                                              

                                                                      

                                                                           

                                                                         

                                                                            

                                                                        

                                                                          

                                                                          

                                                                       

                             

         

                                                                          

                                                                          

                                                                           

                     



                                                                               

                                                    



        from torch._dynamo.source import TensorProperty, TensorPropertySource



                                                                          

                               

        input_guards = []



        symbol_to_source: dict[sympy.Symbol, list[Source]] = collections.defaultdict(

            list

        )

        symbol_to_constraints: defaultdict[sympy.Symbol, set[Constraint]] = (

            collections.defaultdict(set)

        )

        constraint_violations: list[tuple[bool, str, Callable[[], str]]] = []



        printers: list[_ShapeGuardPrinter] = []

        py_printer = ShapeGuardPythonPrinter(

            symbol_to_source, source_ref, self.var_to_sources

        )

        for lang in langs:

            if lang in ["python", "verbose_python"]:

                printers.append(py_printer)

            elif lang == "cpp":

                printers.append(

                    _ShapeGuardCppPrinter(

                        symbol_to_source, source_ref, self.var_to_sources

                    )

                )

            else:

                raise NotImplementedError(f"Unknown lang: {lang}")



        def record_constraint_violation(

            warn_only: bool,

            debug_name: str,

            msg: str,

            hint: Optional[Callable[[], str]] = None,

        ) -> None:

            constraint_violations.append(

                (warn_only, debug_name, lambda: f"{msg}{hint()}" if hint else msg)

            )



        def is_dim(src: object) -> TypeGuard[TensorPropertySource]:

            return (

                isinstance(src, TensorPropertySource)

                and src.prop is TensorProperty.SIZE

            )



        if equalities_inputs:

            source_index = {}

            for i, src in enumerate(sources):

                source_index[src.name()] = i



            def get_expression(tensor_dim_src: Source) -> sympy.Expr:

                fake = placeholders[source_index[tensor_dim_src.base.name()]]                              

                assert tensor_dim_src.idx is not None                              

                symint = fake.shape[tensor_dim_src.idx]                              

                if isinstance(symint, torch.SymInt):

                    return symint.node.expr

                else:

                    assert type(symint) is int, f"Expected int, got {type(symint)}"

                    return sympy.Integer(symint)



            for src1, src2 in equalities_inputs.source_pairs:

                expr1, expr2 = get_expression(src1), get_expression(src2)                  

                                                                                             

                                                                                         

                                                              

                concrete_val = self.evaluate_expr(sympy.Eq(expr1, expr2))

                if not concrete_val:

                    raise ConstraintViolationError(

                        f"{src1.name()} = {expr1 if isinstance(expr1, int) else expr1.xreplace(self.var_to_val)}"

                        " is not equal to "

                        f"{src2.name()} = {expr2 if isinstance(expr2, int) else expr2.xreplace(self.var_to_val)}"

                    )



            for srcEq, root, fn in equalities_inputs.derived_equalities:

                expr1 = get_expression(srcEq)

                                                                                

                expr2, debug_name = (

                    (root, self.var_to_sources[root][0].name())

                    if isinstance(root, sympy.Symbol)

                    else (get_expression(root), self._debug_name(root))

                )

                expr2_ = fn(expr2)

                                                                                                 

                                                                                         

                                                              

                concrete_val = self.evaluate_expr(sympy.Eq(expr1, expr2_))

                if not concrete_val:

                    raise ConstraintViolationError(

                        f"Expected input {srcEq.name()} to be equal to "

                        f"{fn(sympy.Symbol(debug_name))}, "

                        f"where {debug_name} = {expr2.xreplace(self.var_to_val)}, "

                        f"but got {expr1.xreplace(self.var_to_val)}"

                    )



            for phantom_symbol in equalities_inputs.phantom_symbols:

                                                                                           

                symbol_to_source[phantom_symbol].extend(

                    self.var_to_sources[phantom_symbol]

                )



                                                                              

                                                                            

                                                                       

                                                                              

                                         

         

                                                                             

                                                                            

                                                                             

                                                                      

                                                                          

        def track_symint(

            source: Source, val: IntLikeType, constraint: DimConstraint = None

        ) -> None:

            log.debug("track_symint %s %s %s", LazyString(source.name), val, constraint)

            assert not isinstance(val, SymInt) or is_symbolic(val)



            if isinstance(val, SymInt) and val.node.maybe_as_int() is not None:

                val = val.node.maybe_as_int()



            if isinstance(val, SymInt):

                s = val.node.expr

                if isinstance(s, sympy.Symbol):

                    symbol_to_source[s].append(source)

                    if constraint is not None and not isinstance(

                        constraint, RelaxedUnspecConstraint

                    ):

                        symbol_to_constraints[s].add(constraint)

                else:

                    constraint_violated = False

                    if isinstance(constraint, StrictMinMaxConstraint):

                                                                

                        sym_vrs = {

                            x: self.var_to_range.get(x, None) for x in s.free_symbols

                        }

                        if any(vr is None for vr in sym_vrs.values()):

                                                                             

                            constraint_violated = True

                    elif isinstance(constraint, RelaxedUnspecConstraint):

                        if s.is_number:

                            i = int(s)

                                                                         

                                                                           

                            if i not in (0, 1):

                                constraint_violated = True

                    if constraint_violated:

                        assert constraint is not None



                        def hint(s: sympy.Expr) -> str:

                            sexpr = py_printer.doprint(s)

                            return f"{sexpr}."



                        var_with_range = self._render_range_for_constraint_violation(

                            source, constraint

                        )

                        msg = (

                            f"Not all values of {var_with_range} are valid because "

                            f"{self._debug_name(source)} was inferred to be equal to "

                        )

                        record_constraint_violation(

                            constraint.warn_only,

                            self._debug_name(source),

                            msg,

                            hint=functools.partial(hint, s),

                        )



                input_guards.append((source, s))

            else:

                s = sympy.Integer(val)

                input_guards.append((source, s))

                constraint_violated = False

                if isinstance(constraint, StrictMinMaxConstraint):

                    if not (

                        s == constraint.vr.lower == constraint.vr.upper

                    ):                            

                        constraint_violated = True

                elif isinstance(constraint, RelaxedUnspecConstraint):

                                                                 

                                                                   

                    if val not in (0, 1):

                        constraint_violated = True

                if constraint_violated:

                    assert constraint is not None

                    var_with_range = self._render_range_for_constraint_violation(

                        source, constraint

                    )

                    user_stack = self.specialization_stacks.get(source, None)

                    msg = (

                        f"You marked {self._debug_name(source)} as dynamic but your code "

                        f"specialized it to be a constant ({val}). If you're using mark_dynamic, "

                        f"either remove it or use maybe_mark_dynamic. If you're using Dim.DYNAMIC, "

                        f"replace it with either Dim.STATIC or Dim.AUTO."

                        + (

                            "\n\nUser stack:\n" + "".join(user_stack.format())

                            if user_stack

                            else ""

                        )

                    )

                    record_constraint_violation(

                        constraint.warn_only, self._debug_name(source), msg

                    )



        def track_symfloat(source: Source, val: FloatLikeType) -> None:

            log.debug("track_symfloat %s %s", LazyString(source.name), val)

            assert not isinstance(val, SymFloat) or is_symbolic(val)



            if isinstance(val, SymFloat) and val.node.maybe_as_float() is not None:

                val = val.node.maybe_as_float()



            if isinstance(val, SymFloat):

                s = val.node.expr

                if isinstance(s, sympy.Symbol):

                    symbol_to_source[s].append(source)

                input_guards.append((source, s))

            else:

                s = sympy.Float(val)

                input_guards.append((source, s))



        for t, source, context in zip(placeholders, sources, input_contexts):

            if isinstance(source, str):

                from torch._dynamo.source import LocalSource



                source = LocalSource(source)

            assert isinstance(source, Source)

            if t is None:

                continue

            if isinstance(t, (SymInt, int)):

                constraint = (

                    None if context is None else getattr(context, "constraint", None)

                )

                track_symint(source, t, constraint)

                continue

            elif isinstance(t, (SymFloat, float)):

                track_symfloat(source, t)

                continue

            assert isinstance(t, Tensorlike)

            if is_traceable_wrapper_subclass(t):

                from torch._dynamo.source import AttrSource



                assert isinstance(context, SubclassSymbolicContext)



                                                                            

                                    

                                        

                sources_tensors_constraints: list[tuple[Source, Any, Any, Any]] = [

                    (source, t, context.constraint_sizes, context.constraint_strides)

                ]

                attrs, _ = t.__tensor_flatten__()

                for attr in attrs:

                    inner_t = getattr(t, attr)

                    inner_context = context.inner_contexts[attr]

                    sources_tensors_constraints.append(

                        (

                            AttrSource(source, attr),

                            inner_t,

                            inner_context.constraint_sizes,                              

                            inner_context.constraint_strides,                              

                        )

                    )

            else:

                sources_tensors_constraints = [

                    (source, t, context.constraint_sizes, context.constraint_strides)                              

                ]



            for (

                src,

                curr_t,

                constraint_size,

                constraint_stride,

            ) in sources_tensors_constraints:

                if is_sparse_any(curr_t):

                    for i, ss in enumerate(curr_t.size()):

                        property_source = TensorPropertySource(

                            src, TensorProperty.SIZE, i

                        )

                        track_symint(property_source, ss, constraint_size[i])

                else:

                    for i, ss in enumerate(curr_t.size()):

                        property_source = TensorPropertySource(

                            src, TensorProperty.SIZE, i

                        )

                        track_symint(property_source, ss, constraint_size[i])

                    for i, ss in enumerate(curr_t.stride()):

                        property_source = TensorPropertySource(

                            src, TensorProperty.STRIDE, i

                        )

                        track_symint(property_source, ss, constraint_stride[i])

                    track_symint(

                        TensorPropertySource(src, TensorProperty.STORAGE_OFFSET),

                        curr_t.storage_offset(),

                    )



                                                                            

                                                                        

                                                                            

                                                                                

        all_exprs: list[list[str]] = [[] for _ in langs]

        self.dim_constraints = DimConstraints(

            symbol_to_source,

            self.var_to_val,

            set(symbol_to_constraints.keys()),

            self.source_name_to_debug_name,

        )



        if not _simplified:

            for source, expr in input_guards:

                srcname = source.name()

                if self._translation_validation_enabled:

                                                                       

                    if srcname in self.source_to_symbol:

                        self._add_target_expr(

                            sympy.Eq(self.source_to_symbol[srcname], expr)

                        )



                                    

                if (

                    isinstance(expr, sympy.Symbol)

                    and symbol_to_source.get(expr)

                    and source == symbol_to_source[expr][0]

                ):

                    continue



                                                                                           

                                                                      

                                                                               

                if ignore_static and isinstance(source, TensorPropertySource):

                    if expr.is_number:

                        self.log.debug(

                            "Skipping guard %s", f"{source_ref(source)} == {expr}"

                        )

                        continue



                if is_dim(source):

                    self.dim_constraints.add_equality(source, expr)



                for exprs, printer, lang in zip(all_exprs, printers, langs):

                    res = f"{printer.print_source(source)} == {printer.doprint(expr)}"



                    if lang == "verbose_python":

                        if (s0 := self.source_to_var.get(srcname)) is not None:

                            if source != self.var_to_sources[s0][0]:

                                res = (

                                    f"{res}  # duck sizing added this equality because these "

                                    f"variables had the same size {self.var_to_val[s0]} "

                                    "(to avoid this specialization, set torch.fx.experimental._config.use_duck_shape = False)"

                                )

                            elif (sloc := self.replacements_slocs.get(s0)) is not None:

                                res = f"{res}  # {sloc}"

                            else:

                                res = f"{res}  # (unknown var {s0}, please file a bug)"

                        else:

                            res = f"{res}  # (unknown source {srcname}, please file a bug)"

                    exprs.append(res)



                if (

                    isinstance(source, TensorPropertySource)

                    and source.prop is TensorProperty.SIZE

                    and equalities_inputs

                    and len(expr.free_symbols) == 1

                ):

                    symbol = next(iter(expr.free_symbols))

                    if (

                        isinstance(expr, sympy.Symbol)

                        and expr in symbol_to_constraints

                        and not equalities_inputs.is_equal(

                            source, symbol_to_source[expr][0]

                        )

                    ):

                        msg = (

                            f"The values of {self._debug_name(source)} = {source.name()} and "

                            f"{self._debug_name(symbol_to_source[expr][0])} = {symbol_to_source[expr][0].name()} "

                            "must always be equal."

                        )

                        record_constraint_violation(

                            equalities_inputs.warn_only, self._debug_name(source), msg

                        )



                    if (

                        not isinstance(expr, sympy.Symbol)

                        and symbol in symbol_to_constraints

                        and not equalities_inputs.is_derived(

                            source,

                            symbol_to_source[symbol][0],

                            lambda x: expr.xreplace({symbol: x}),

                        )

                    ):

                        src = symbol_to_source[symbol][0]

                        msg = (

                            f"The values of {self._debug_name(source)} = {source.name()} must always be related to "

                            f"the values of {self._debug_name(src)} = {src.name()} by "

                            f"{self._debug_name(source)} = {expr.xreplace({symbol: sympy.sympify(self._debug_name(src))})}."

                        )

                        record_constraint_violation(

                            equalities_inputs.warn_only, self._debug_name(source), msg

                        )



                                                                         

                                                                            

                                                                          

                                                                         

                               



                                                                        

                                                                   

        issued = set()



        def issue_guard(guard: ShapeGuard) -> None:

            expr = self.simplify(guard.expr)



                                               

            if expr in issued:

                return



            issued.add(expr)



            try:

                is_trivial = False

                if any(

                    is_dim(source)

                    for s in expr.free_symbols

                    for source in symbol_to_source[s]

                ):

                    assert self.dim_constraints is not None

                    is_trivial = self.dim_constraints.add(expr)



                for exprs, printer, lang in zip(all_exprs, printers, langs):

                    guard_expr = printer.doprint(expr)

                    if lang == "verbose_python":

                        guard_expr = f"{guard_expr}  # {guard.sloc}"

                    exprs.append(guard_expr)



                self._add_target_expr(expr)

                                                                             

                              

                if not is_trivial and len(expr.free_symbols) == 1:

                    symbol = next(iter(expr.free_symbols))

                    source = symbol_to_source[symbol][0]

                    constraints = symbol_to_constraints[symbol]

                    for c in constraints:

                        if isinstance(c, StrictMinMaxConstraint):

                            var_with_range = (

                                self._render_range_for_constraint_violation(source, c)

                            )

                            msg = (

                                f"Not all values of {var_with_range} "

                                f"satisfy the generated guard {py_printer.doprint(expr)}."

                            )

                            record_constraint_violation(

                                c.warn_only, self._debug_name(source), msg

                            )

                        elif isinstance(c, RelaxedUnspecConstraint):

                                                                              

                                                                         

                                                                     

                                                               

                            pass

                        else:

                            raise AssertionError(f"unrecognized constraint {c}")

            except Exception:

                self.log.warning("Failing guard allocated at %s", guard.sloc)

                raise



                                  

                                                             

                                                                                 

        for guard in guards if guards is not None else self.guards:

            if (

                self._maybe_evaluate_static(

                    guard.expr, axioms=(), size_oblivious=guard.size_oblivious

                )

                is not None

            ):

                continue

            issue_guard(guard)



                                                                                                               

                                                                                                                        

                                                                                                                           

                                                                                                                     

                                                                                                   

        for ra in self.deferred_runtime_asserts.get(None, []):

            if self._maybe_evaluate_static(ra.expr, axioms=()) is not None:

                continue

            expr = self.simplify(ra.expr)

            self.dim_constraints.add(expr)



                                                                          

                              

        for symbol, sources in symbol_to_source.items():

            r = self.var_to_range.get(symbol)

            if r is None:

                continue

            vr_sloc = self.var_to_range_sloc[symbol]



            assert sources

            bounds = []

            rf = source_ref(sources[0])

            verbose_expr = ""

            if r.lower not in (-sympy.oo, -int_oo):

                if any(is_dim(source) for source in sources):

                    self.dim_constraints.add(sympy.Ge(symbol, r.lower))

                                                                            

                         

                if not _simplified or r.lower != self._default_value_range().lower:

                    bounds.append(sympy.Le(r.lower, symbol, evaluate=False))

                verbose_expr = f"{r.lower} <= {rf}  # {vr_sloc.lower}"

            if r.upper not in (sympy.oo, int_oo):

                if any(is_dim(source) for source in sources):

                    self.dim_constraints.add(sympy.Le(symbol, r.upper))

                                                              

                bounds.append(sympy.Le(symbol, r.upper, evaluate=False))

                if verbose_expr:

                    verbose_expr = f"{r.lower} <= {rf} <= {r.upper}  # {vr_sloc.lower} and {vr_sloc.upper}"

                else:

                    verbose_expr = f"{rf} <= {r.upper}  # {vr_sloc.upper}"

            if bounds:

                bound = sympy.And(*bounds, evaluate=False)



                for exprs, printer, lang in zip(all_exprs, printers, langs):

                    if lang == "verbose_python":

                        exprs.append(verbose_expr)

                    else:

                        exprs.append(printer.doprint(bound))

                                                  



                                   

                constraints = symbol_to_constraints[symbol]

                for c in constraints:

                    if isinstance(c, StrictMinMaxConstraint):

                                                                             

                             

                        if not (c.vr & self._default_value_range()).issubset(r):

                            source = sources[0]



                            expr = sympy.And(

                                sympy.Le(r.lower, symbol), sympy.Le(symbol, r.upper)

                            )

                            guard_expr = py_printer.doprint(expr)

                            var_with_range = (

                                self._render_range_for_constraint_violation(source, c)

                            )

                            msg = f"Not all values of {var_with_range} satisfy the generated guard {guard_expr}"

                            record_constraint_violation(

                                c.warn_only,

                                self._debug_name(source),

                                msg,

                            )

                                                                             

                                                                            

                                                                         

                                            

            if symbol_is_type(symbol, SymT.FLOAT):

                res = f"not math.isnan({py_printer.print_source(sources[0])})"

                for exprs, printer, lang in zip(all_exprs, printers, langs):

                    if lang == "verbose_python":

                        exprs.append(

                            f"{res}  # implicit guard for float input due to NaN specialization in the framework"

                        )

                    elif lang == "python":

                        exprs.append(res)

                    elif lang == "cpp":

                        exprs.append(f"~std::isnan({printer.print_source(sources[0])})")

                    else:

                        raise NotImplementedError(f"Unimplemented for lang: {lang}")



        if constraint_violations:

            warn_msgs: list[str] = []

            error_msgs: list[str] = []

            debug_names = set()

            for warn_only, debug_name, msg_cb in constraint_violations:

                if warn_only:

                    str_msg = f"  {len(warn_msgs) + 1}. {msg_cb()}"

                    warn_msgs.append(str_msg)

                else:

                    str_msg = f"  - {msg_cb()}"

                    error_msgs.append(str_msg)

                    debug_names.add(debug_name)

            if len(error_msgs) > 0:

                debug_names_str = ", ".join(sorted(debug_names))

                err = "\n".join(error_msgs)

                raise ConstraintViolationError(

                    f"Constraints violated ({debug_names_str})! "

                    'For more information, run with TORCH_LOGS="+dynamic".\n'

                    f"{err}"

                )

            elif len(warn_msgs) > 0:

                log.debug("%s Warning only constraints violated", len(warn_msgs))



        signpost_event(

            "dynamic",

            "produce_guards",

            {

                **self.co_fields,

                **self.counter,

                "num_guards": len(all_exprs[0]),

                "free_symbols": sum(1 for v in symbol_to_source.values() if v),

                                                                            

                                                     

                "symbol_guard_counts": sorted(

                    self.symbol_guard_counter.values(), reverse=True

                ),

            },

        )



        if self._translation_validation_enabled:

            from torch.fx.experimental.validator import PopulateValidator



                                                                            

                                                                             

                 

            for ras in self.deferred_runtime_asserts.values():

                for ra in ras:

                    self._add_target_expr(ra.expr)



                                                                                  

                                                                                

                                   

            for sym, vr in self.var_to_range.items():

                if vr.lower not in (-sympy.oo, -int_oo):

                    self._add_target_expr(sympy.Le(vr.lower, sym))

                if vr.upper not in (sympy.oo, int_oo):

                    self._add_target_expr(sympy.Le(sym, vr.upper))



                                                                             

                             

            with fx_traceback.preserve_node_meta():

                PopulateValidator(self.graph, self.validator).run()



                                                                               

        if guards is None:

            self._check_translation_validate()



        helpers: list[_ShapeGuardsHelper] = []

        for exprs, printer, lang in zip(all_exprs, printers, langs):

            if lang == "cpp":

                assert isinstance(printer, _ShapeGuardCppPrinter)

                helpers.append(_CppShapeGuardsHelper(exprs, printer.source_to_symbol))

            else:

                helpers.append(_ShapeGuardsHelper(exprs))

        return helpers



    def produce_guards_expression(

        self,

        placeholders: Sequence[Union[SymInt, FakeTensor]],

        *,

        guards: Optional[list[ShapeGuard]] = None,

        ignore_static: bool = True,

    ) -> Optional[str]:

        

        from torch._dynamo.source import LocalSource



        arg_names = [f"t{i}" for i in range(len(placeholders))]

        produced_guards = self.produce_guards(

            placeholders,

            [LocalSource(a) for a in arg_names],

            guards=guards,

            ignore_static=ignore_static,

        )

        if produced_guards:

            return " and ".join(produced_guards)

        return None



    def evaluate_symexpr(self, code: str) -> Union[int, float, bool]:

        

        args = {str(e): val for e, val in self.var_to_val.items()}

        return eval(code, SYMPY_INTERP, args)



    def deserialize_symexpr(self, code: str) -> Union[SymInt, SymFloat, SymBool]:

        

        args = {

            str(e): SymInt(SymNode(e, self, int, int(val), fx_node=None))

            for e, val in self.var_to_val.items()

        }

        return eval(code, SYMPY_INTERP, args)



    def evaluate_guards_expression(self, code: str, args: Sequence[object]) -> bool:

        

        arg_names = [f"t{i}" for i in range(len(args))]

        return eval(code, SYMPY_INTERP, {"L": dict(zip(arg_names, args))})



    def evaluate_guards_for_args(

        self,

        placeholders: Sequence[FakeTensor],

        args: Sequence[Tensor],

        *,

        ignore_static: bool = True,

    ) -> bool:

        

        code = self.produce_guards_expression(placeholders, ignore_static=ignore_static)

        if code:

            return self.evaluate_guards_expression(code, args)

        return True



    def get_pruned_guards(self, symints: Sequence[torch.SymInt]) -> list[ShapeGuard]:

        

        symints = {

            s.node.expr for s in symints if isinstance(s.node.expr, sympy.Symbol)

        }

        guards = [

            g for g in self.guards if all(s in symints for s in g.expr.free_symbols)

        ]

        return guards



    def bind_symbols(

        self, placeholders: Sequence[FakeTensor], args: Sequence[Tensor]

    ) -> dict[sympy.Symbol, int]:

        

        bindings: dict[sympy.Symbol, int] = {}



        def bind_symint(arg: object, val: object) -> None:

            if isinstance(val, SymInt):

                assert isinstance(arg, int)

                s = val.node.expr



                if isinstance(s, sympy.Symbol):

                    if s in bindings:

                        assert bindings[s] == arg, f"{bindings[s]} != {arg}"

                    else:

                        bindings[s] = arg

                elif isinstance(-s, sympy.Symbol):

                    if -s in bindings:

                        assert bindings[-s] == -arg, f"{bindings[-s]} != {-arg}"

                    else:

                        bindings[-s] = -arg



        for t, arg in zip(placeholders, args):

            if t is None:

                continue

            if isinstance(t, SymInt):

                bind_symint(arg, t)

                continue

            assert isinstance(t, torch.Tensor)

            for i, s in enumerate(t.size()):

                bind_symint(arg.size(i), s)

            for i, s in enumerate(t.stride()):

                bind_symint(arg.stride(i), s)

            bind_symint(arg.storage_offset(), t.storage_offset())



        return bindings



    def get_nontrivial_guards(self) -> list[SympyBoolean]:

        

        return [

            self.simplify(guard.expr)

            for guard in self.guards

            if self._maybe_evaluate_static(

                guard.expr, axioms=(), size_oblivious=guard.size_oblivious

            )

            is None

        ]



    def format_guards(self, verbose: bool = False) -> str:

        



        return "\n".join(

            f" - {guard.expr}{' ' + str(guard.sloc) if verbose else ''}"

            for guard in self.guards

        )



    def bound_sympy(

        self, expr: sympy.Expr, size_oblivious: bool = False

    ) -> ValueRanges:

        

                                                           

        var_to_range = {x: self.var_to_range.get(x, None) for x in expr.free_symbols}

        if size_oblivious:

                                                 

                                                                    

                                                            

            for x in self.size_like & var_to_range.keys():

                if var_to_range[x] is not None:

                                                                              

                                                                          

                                                    

                    var_to_range[x] = ValueRanges(2, int_oo)

        return bound_sympy(expr, var_to_range)                          



    @_lru_cache

    def get_axioms(

        self,

        symbols: Optional[tuple[sympy.Symbol]] = None,

        compute_hint: bool = False,

    ) -> tuple[SympyBoolean, ...]:

        

        if symbols is None:

            runtime_asserts = (

                r.expr for rs in self.deferred_runtime_asserts.values() for r in rs

            )

        else:

            runtime_asserts = (

                r.expr

                for s in symbols

                if s not in self.var_to_val

                for r in self.deferred_runtime_asserts.get(s, ())

            )

        guards: Iterator[SympyBoolean] = (g.expr for g in self.guards)

        axioms: Iterator[SympyBoolean] = itertools.chain(guards, runtime_asserts)

        if compute_hint:

            axioms = (

                canonicalize_bool_expr(a.xreplace(self.var_to_val)) for a in axioms

            )

        return tuple(dict.fromkeys(axioms).keys())



    @lru_cache(None)

    def get_implications(

        self, e: SympyBoolean

    ) -> tuple[tuple[SympyBoolean, sympy.logic.boolalg.BooleanAtom], ...]:

        

        equiv: dict[SympyBoolean, sympy.logic.boolalg.BooleanAtom] = {}



        def add_expr(expr: SympyBoolean) -> None:

            expr = canonicalize_bool_expr(expr)

            if isinstance(expr, (sympy.Eq, sympy.Ne)):

                                         

                                                                                        

                                                                                

                opposite = sympy.Eq if isinstance(expr, sympy.Ne) else sympy.Ne

                                            

                equiv[type(expr)(expr.lhs, expr.rhs, evaluate=False)] = sympy.true

                equiv[type(expr)(expr.rhs, expr.lhs, evaluate=False)] = sympy.true

                equiv[opposite(expr.lhs, expr.rhs, evaluate=False)] = sympy.false

                equiv[opposite(expr.rhs, expr.lhs, evaluate=False)] = sympy.false

            else:

                                   

                equiv[expr] = sympy.true

                                                                            

                                                             

                equiv[canonicalize_bool_expr(sympy.Not(expr))] = sympy.false



        add_expr(e)

                                                              

        if isinstance(e, sympy.Eq):

            add_expr(sympy.Le(e.lhs, e.rhs, evaluate=False))

            add_expr(sympy.Ge(e.lhs, e.rhs, evaluate=False))

        elif isinstance(e, sympy.Lt):

            add_expr(sympy.Le(e.lhs, e.rhs, evaluate=False))

            add_expr(sympy.Ne(e.lhs, e.rhs, evaluate=False))

            if e.lhs.is_integer and e.rhs.is_integer:                              

                add_expr(sympy.Le(e.lhs, e.rhs - 1, evaluate=False))

        elif isinstance(e, sympy.Le):

            add_expr(sympy.Lt(e.lhs, e.rhs + 1, evaluate=False))



        return tuple(equiv.items())



    @_lru_cache

    def _maybe_evaluate_static(

        self,

        expr: sympy.Basic,

        *,

        unbacked_only: bool = False,

        compute_hint: bool = False,

        size_oblivious: bool = False,

        axioms: Optional[tuple[SympyBoolean]] = None,

        var_to_range: Optional[tuple[tuple[sympy.Symbol, ValueRanges]]] = None,

    ) -> Optional[sympy.Basic]:

        



                                      

        assert not compute_hint or not axioms

        expr = self.simplify(expr, size_oblivious)



        if compute_hint:

            expr = expr.xreplace(self.var_to_val).xreplace(self.unbacked_var_to_val)



        expr = canonicalize_bool_expr(expr)



        def resimplify_floor_div(axioms: dict[sympy.Expr, sympy.Expr]) -> None:

            if not self._resimplify_floor_div_axioms:

                return

            self._resimplify_floor_div_axioms = False

            new_items = {}

            for k, v in list(axioms.items()):

                                                                                                       

                                                                                                         

                                                                               

                                                                                                               

                                                                   

                if k.has(FloorDiv):

                    new_items.update({self.simplify(k): v})

            axioms.update(new_items)



                          

        if axioms is None:

            resimplify_floor_div(self.axioms)

            subst = self.axioms

        else:

            subst = {}

            for e in axioms:

                if e.free_symbols.issubset(expr.free_symbols):

                    subst.update(dict(self.get_implications(self.simplify(e))))



            resimplify_floor_div(subst)



        expr = expr.xreplace(subst)

                                                          



        fs = expr.free_symbols



        if not fs and (expr.is_number or expr.is_Boolean):

            return expr



        if var_to_range is None:

            var_ranges = self.var_to_range

        else:

            var_ranges = dict(var_to_range)



        symbol_info = tuple(

            _SymbolInfo(

                s,

                var_ranges.get(s),

                self.var_to_val.get(s),

                s in self.size_like,

            )

            for s in sorted(fs, key=str)                        

        )



        r = _maybe_evaluate_static_worker(

            expr, symbol_info, unbacked_only, size_oblivious

        )

        return r



    @_lru_cache

    def replace(self, expr: _SympyT) -> _SympyT:

        

        replacements = {}

        for s in expr.free_symbols:

            r = self._find(s)



                                                                               

                                                                           

                                                               

            if not r.is_Symbol or r != s:

                replacements[s] = r

        if replacements:

            return safe_expand(expr.xreplace(replacements))

        else:

            return expr



    @_lru_cache

    def _update_divisible(self) -> None:

        new_divisible = set()

        for k in self.divisible:

            res = self.replace(k)

            if not res.is_number:

                new_divisible.add(k)



        self.divisible = new_divisible

        self._update_version_counter()



    @_lru_cache

    def simplify(self, expr: _SympyT, size_oblivious: bool = False) -> _SympyT:

        

        expr = safe_expand(expr)

        expr = self.replace(expr)



                                                                                     

                                                      

        if not size_oblivious:

            min_max_replacements = {}

            for atom in expr.atoms(Max):                          

                if len(atom.args) > 2:

                    continue

                a, b = atom.args

                if b == 1 or b == 0:

                    a, b = b, a



                if a == 1 and self._maybe_evaluate_static(sympy.Ge(b, 1)):

                    min_max_replacements[atom] = b

                if a == 0 and self._maybe_evaluate_static(sympy.Ge(b, 0)):

                    min_max_replacements[atom] = b

            if min_max_replacements:

                expr = expr.xreplace(min_max_replacements)



        if size_oblivious and (expr.has(Max) or expr.has(Min)):                          

            min_max_replacements = {}

            for atom in (*expr.atoms(Max), *expr.atoms(Min)):                          

                if len(atom.args) > 2:

                    continue

                a, b = atom.args

                if b == 1 or b == 0:

                    a, b = b, a

                if a == 1 or a == 0:

                    vr = self.bound_sympy(b, size_oblivious=True)

                    if vr.lower >= a:

                        min_max_replacements[atom] = b if atom.func is Max else a

                    elif vr.upper <= a:

                        min_max_replacements[atom] = a if atom.func is Max else b

            if min_max_replacements:

                expr = expr.xreplace(min_max_replacements)



        if expr.has(TruncToInt):

            trunc_replacements = {}

            for atom in expr.atoms(TruncToInt):

                if isinstance(atom.args[0], IntTrueDiv):

                    base, divisor = atom.args[0].args

                    if base % divisor == 0:

                        trunc_replacements[atom] = base // divisor

            if trunc_replacements:

                expr = expr.xreplace(trunc_replacements)



                                                                      

                                                                  

                                                         

                                                          

                                                                      

                                                                     

        if expr.has(FloorDiv):

            self._update_divisible()

            div_replacements = {}

            for atom in expr.atoms(FloorDiv):

                base, divisor = atom.args

                if isinstance(divisor, FloorDiv):

                    base1, divisor1 = divisor.args

                    if (

                        self.replace(Mod(base, divisor)) in self.divisible

                        and base == base1

                        and self.replace(Mod(base1, divisor1)) in self.divisible

                    ):

                        div_replacements[atom] = divisor1

            if div_replacements:

                expr = expr.xreplace(div_replacements)

                expr = safe_expand(expr)

        if expr.has(FloorDiv):

            div_replacements = {}

            pows = expr.atoms(sympy.Pow)

            rationals = expr.atoms(sympy.Rational).difference(expr.atoms(sympy.Integer))

            for fd in expr.atoms(FloorDiv):

                base, divisor = fd.args

                if self.replace(Mod(base, divisor)) in self.divisible:

                    div_replacements[fd] = CleanDiv(base, divisor)

            if div_replacements:

                new_expr = expr.xreplace(div_replacements)

                new_expr = safe_expand(new_expr)

                new_pows = new_expr.atoms(sympy.Pow)

                new_rationals = new_expr.atoms(sympy.Rational).difference(

                    new_expr.atoms(sympy.Integer)

                )

                                           

                if new_pows.issubset(pows) and new_rationals.issubset(rationals):

                    expr = new_expr

        return expr



                                           

    @lru_cache(256)

    def size_hint(

        self, expr: sympy.Basic, *, allow_none: bool = False

    ) -> Optional[sympy.Basic]:

        

        result_expr = safe_expand(expr).xreplace(self.var_to_val)

        if not result_expr.is_number:

            from torch.utils._sympy.singleton_int import SingletonInt



            if isinstance(result_expr, SingletonInt):

                return None

            r = self._maybe_evaluate_static(result_expr, compute_hint=True)

            if r is not None:

                return r

            if allow_none:

                return None



            if self.oblivious_var_to_val:

                                                                                              

                correct_hint = result_expr.xreplace(self.oblivious_var_to_val)

                counterfactual_hint = result_expr.xreplace(

                    {k: max(v, 2) for k, v in self.oblivious_var_to_val.items()}

                )

                if (

                    not correct_hint.free_symbols

                    and not counterfactual_hint.free_symbols

                ):

                    if correct_hint == counterfactual_hint:

                        log.info("oblivious_size hit %s -> %s", expr, correct_hint)

                        return correct_hint

                    else:

                        log.info(

                            "oblivious_size counterfactual failed %s -> %s != %s",

                            expr,

                            correct_hint,

                            counterfactual_hint,

                        )

                else:

                    log.info(

                        "oblivious_size miss %s -> %s (counterfactual: %s)",

                        expr,

                        correct_hint,

                        counterfactual_hint,

                    )



            if self.unbacked_var_to_val:

                unsound_expr = result_expr.xreplace(self.unbacked_var_to_val)

                if not unsound_expr.free_symbols:

                    log.warning(

                        "propagate_real_tensors size_hint(%s) -> %s", expr, unsound_expr

                    )

                    trace_structured(

                        "propagate_real_tensors",

                        metadata_fn=lambda: {

                            "expr": repr(expr),

                            "result": repr(unsound_expr),

                            "stack": structured.from_traceback(

                                CapturedTraceback.extract(skip=1).summary()

                            ),

                        },

                    )

                    self.guard_or_defer_runtime_assert(

                        sympy.Eq(result_expr, unsound_expr),

                        f"propagate_real_tensors: {result_expr} == {unsound_expr}",

                    )

                    return unsound_expr



            raise self._make_data_dependent_error(result_expr, expr)

        return result_expr



                                     

    @lru_cache(256)

    def has_hint(self, expr: sympy.Expr) -> bool:

        result_expr = safe_expand(expr).xreplace(self.var_to_val)

        return (

            result_expr.is_number

            or self._maybe_evaluate_static(result_expr) is not None

        )



    def _make_data_dependent_error(

        self,

        expr: sympy.Basic,

        unhinted_expr: sympy.Basic,

        *,

        size_oblivious_result: Optional[sympy.Basic] = None,

        expr_sym_node_id: Optional[int] = None,

    ) -> GuardOnDataDependentSymNode:

                                                                     

                                                

        size_like_symbols = []

        for s in expr.free_symbols:

            stacktrace = "".join(self.var_to_stack[s].format())

            self.log.debug(

                "Data dependent variable '%s' allocated at:\n%s", s, stacktrace

            )

            if s in self.size_like:

                size_like_symbols.append(s)

        size_oblivious_result_msg = ""

        if size_oblivious_result is not None:

            size_oblivious_result_msg = (

                f"ATTENTION: guard_size_oblivious would fix the error, evaluating expression to {size_oblivious_result}.\n"

                "Maybe you need to add guard_size_oblivious to framework code, see doc below for more guidance.\n\n"

            )

        sloc, maybe_extra_debug = self._get_stack_summary(True)

        if expr.is_integer:                              

            desc = (

                "Could not extract specialized integer from data-dependent expression"

            )

        else:

            desc = "Could not guard on data-dependent expression"

        msg = (

            f"{desc} {expr} (unhinted: {unhinted_expr}).  "

            f"(Size-like symbols: {', '.join(map(str, size_like_symbols)) or 'none'})\n\n"

            f"{size_oblivious_result_msg}"

            f"Caused by: {sloc}\n"

            'For more information, run with TORCH_LOGS="dynamic"\n'

            "For extended logs when we create symbols, also add "

            f'TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL="{",".join(map(str, expr.free_symbols))}"\n'

            "If you suspect the guard was triggered from C++, add TORCHDYNAMO_EXTENDED_DEBUG_CPP=1\n"

            "For more debugging help, see "

            "https://docs.google.com/document/d/1HSuTTVvYH1pTew89Rtpeu84Ht3nQEFTYhAX3Ypa_xJs/edit?usp=sharing\n"

            + maybe_extra_debug

                                                                            

                     

        )



        dtrace_structured(

            "guard_on_data_dependent_error",

            metadata_fn=lambda: {

                "expr": repr(expr),

                "unhinted_expr": repr(unhinted_expr),

                "expr_id": self._expr_sym_node_id,

                "stack": structured.from_traceback(

                    CapturedTraceback.extract(skip=1).summary()

                ),

            },

        )

        return GuardOnDataDependentSymNode(expr, msg)



    def _update_var_to_range(

        self,

        symbol: sympy.Symbol,

        vr: ValueRanges,

        vr_sloc: Optional[ValueRangesSLoc] = None,

        *,

        is_constraint: bool = False,

    ) -> None:

        lower, upper = vr.lower, vr.upper



                                                                                  

                                                                      

                                                                    

                                                                   

                                                                             

                                                                     

                         

        if upper < 2 and symbol in self.size_like:

            vr = ValueRanges(lower, 2)



                                                                                     

        if symbol not in self.var_to_range:

            self.log.debug("_update_var_to_range %s = %s (new)", symbol, vr)

            self.var_to_range[symbol] = vr

            if vr_sloc is None:

                sloc = self._get_sloc()

                vr_sloc = ValueRangesSLoc(sloc, sloc)

            self.var_to_range_sloc[symbol] = vr_sloc

        else:

            old = self.var_to_range[symbol]

            new = old & vr

            if new != old:

                if vr_sloc is None:

                    sloc = self._get_sloc()

                    vr_sloc = ValueRangesSLoc(sloc, sloc)

                if new.lower != old.lower:

                    self.var_to_range_sloc[symbol].lower = vr_sloc.lower

                if new.upper != old.upper:

                    self.var_to_range_sloc[symbol].upper = vr_sloc.upper

                self.var_to_range[symbol] = new

                self.log.debug("_update_var_to_range %s = %s (update)", symbol, new)



        if (v := self.var_to_val.get(symbol)) is not None:

            r = self.var_to_range[symbol]

            if v not in r:

                                                              

                                                                        

                                                    

                if not is_constraint:

                    assert v in r, f"{v} not in {r}"



    def _set_replacement(self, a: sympy.Symbol, tgt: sympy.Expr, msg: str) -> None:

        

        if tgt == self.replacements.get(a, None):

            return



        if a in tgt.free_symbols:

            return



                                

        assert isinstance(a, sympy.Symbol)



        if (

            self.allow_complex_guards_as_runtime_asserts

            and not _is_supported_equivalence(tgt)

        ):

            return                                                                                           



                                                                   

                             

        tgt_bound = None

        if a in self.var_to_range:

            src_bound = self.var_to_range[a]



                                                                                  

                                                                               

                                                                               

                             

            tgt_bound = self.bound_sympy(tgt)

            self._update_var_to_range(a, tgt_bound)



                                                                           

                                                         

                                                                                

                                     

                                                                                   

            if not tgt_bound.issubset(src_bound) and len(tgt.free_symbols) == 1:

                b = next(iter(tgt.free_symbols))

                                            

                r = try_solve(sympy.Eq(a, tgt), b, floordiv_inequality=False)

                if r is not None:

                    self.log.debug(

                        "set_replacement: solve for %s in %s == %s gives %s",

                        b,

                        a,

                        tgt,

                        r,

                    )

                                                                            

                                                                            

                                                                            

                                                                           

                           

                    rat_b_bound = self.bound_sympy(r[1])

                    b_bound = ValueRanges(

                        CeilToInt(rat_b_bound.lower), FloorToInt(rat_b_bound.upper)

                    )

                    self._update_var_to_range(b, b_bound, self.var_to_range_sloc[a])

                    tgt_bound = self.bound_sympy(tgt)

                    assert tgt_bound.issubset(src_bound), (

                        f"{tgt_bound=} not a subset of {src_bound=}"

                    )



                                                       

             

                                                                            

                                  

             

                                                                           

                                                                                  

                                                                             

                                                                       

                                                                            

                                                                              

                                                                            

                                                                            

                                                                               

                           

             

                                                                            

                               

            if a in self.size_like and isinstance(tgt, sympy.Symbol):

                self.size_like.add(tgt)

            elif isinstance(tgt, sympy.Symbol) and tgt in self.size_like:

                self.size_like.add(a)



                                                         

             

                                                                          

                                                                          

                                                                              

                                                                           

                                                                          

                                                                        

                              

             

                                                                                 

                                                                                



            if not tgt_bound.issubset(src_bound):

                self.log.debug(

                    "skipped set_replacement %s = %s (%s) [%s not subset of %s]",

                    a,

                    tgt,

                    msg,

                    tgt_bound,

                    src_bound,

                )

                return

            elif a in self.size_like:

                tgt_bound_so = self.bound_sympy(tgt, size_oblivious=True)

                src_bound_so = self.bound_sympy(a, size_oblivious=True)

                if not tgt_bound_so.issubset(src_bound_so):

                    self.log.debug(

                        "skipped set_replacement %s = %s (%s) "

                        "[%s not subset of %s (size-oblivious conditions)]",

                        a,

                        tgt,

                        msg,

                        tgt_bound_so,

                        src_bound_so,

                    )

                    return



        if isinstance(tgt, (sympy.Integer, sympy.Float)):

                                                                            

                                         



            user_tb = TracingContext.extract_stack()

            trace_structured(

                "symbolic_shape_specialization",

                metadata_fn=lambda: {

                    "symbol": repr(a),

                    "sources": [s.name() for s in self.var_to_sources.get(a, [])],

                    "value": repr(tgt),

                    "reason": msg,

                    "stack": structured.from_traceback(

                        CapturedTraceback.extract(skip=1).summary()

                    ),

                    "user_stack": (

                        structured.from_traceback(user_tb) if user_tb else None

                    ),

                },

            )



            for source in self.var_to_sources.get(a, []):

                if user_tb:

                    self.specialization_stacks[source] = user_tb



            if config.print_specializations:

                self.log.warning(

                    "Specializing %s to %s", self.var_to_sources[a][0].name(), tgt

                )

                self.log.debug("SPECIALIZATION", stack_info=True)

        log.info("set_replacement %s = %s (%s) %s", a, tgt, msg, tgt_bound)

        self.replacements[a] = tgt

                                                                         

                                                                              

               

        if a not in self.replacements_slocs:

            self.replacements_slocs[a] = self._get_sloc()

        self._update_version_counter()



                                                                               

                                             

        self._add_target_expr(sympy.Eq(a, tgt, evaluate=False))



    def _add_divisible(self, expr: sympy.Expr) -> None:

        self.divisible.add(expr)

        self._update_version_counter()



    @_lru_cache

    @record_shapeenv_event()

    def _find(self, a: sympy.Symbol) -> sympy.Expr:

        

        if a not in self.replacements:

            return a

        res = self.replacements[a]

        cur_replace = {s: self._find(s) for s in res.free_symbols}

        replaced, changed = self.replacements[a]._xreplace(cur_replace)

        if changed:

            self._set_replacement(a, replaced, "find")

        return self.replacements[a]



    @lru_cache(256)

    def _maybe_guard_rel(self, expr: sympy.Expr) -> None:

        

        if isinstance(expr, sympy.And):

            for arg in expr.args:

                self._maybe_guard_rel(arg)

            return

        elif not isinstance(expr, sympy.Rel):

            log.warning(

                "_maybe_guard_rel() was called on non-relation expression %s", expr

            )

            return



                                                                   

                                                      

                                                                                

        if isinstance(expr, sympy.Ne):

            return



        free = list(expr.free_symbols)



        assert len(free) > 0, (

            f"The expression should not be static by this point: {expr}"

        )

                                                               

        if len(free) > 5:

            return



                                                                        

                                                                                                 

                                                                                               

                                                                

        def _smart_symbol_sort(x: sympy.Symbol) -> tuple[int, int, str]:

            has_only_ephemeral_sources = x in self.var_to_sources and all(

                s.is_ephemeral() for s in self.var_to_sources[x]

            )

                                                                          

            hint_size = self.size_hint(x, allow_none=True)

            if hint_size is None:

                size = sys.maxsize

            elif symbol_is_type(x, SymT.SIZE):

                assert isinstance(hint_size, sympy.Expr)

                size = int(hint_size)

            else:

                size = sys.maxsize

            name = x.name

                                                                            

            return (1 if has_only_ephemeral_sources else 0, size, name)



        free = sorted(free, key=_smart_symbol_sort, reverse=True)                              

        lhs = expr.lhs

        rhs = expr.rhs



        self._refine_ranges(expr)



                                                     

        if not isinstance(expr, sympy.Eq):

            return



        if not expr.has(Mod):

            try:

                floor_div_atoms = lhs.atoms(FloorDiv).union(rhs.atoms(FloorDiv))

                if len(floor_div_atoms) > 0 and any(

                    a.divisor != 1 for a in floor_div_atoms

                ):

                    raise NotImplementedError



                                                                             

                                                                         

                                                                   

                 

                               

                                   

                               

                               

                                             

                 

                                                                        

                                                                            

                                                                     

                                                                     

                def trivial_solve(lhs: sympy.Expr, rhs: sympy.Expr) -> bool:

                    if isinstance(lhs, sympy.Symbol):

                        if free_unbacked_symbols(lhs) and not free_unbacked_symbols(

                            rhs

                        ):

                            return True

                        if symbol_is_type(lhs, SymT.FLOAT):

                            return True

                                                                              

                               

                    return False



                                                         

                if trivial_solve(lhs, rhs):

                    self._set_replacement(lhs, self._find(rhs), "trivial_lhs")

                elif trivial_solve(rhs, lhs):

                    self._set_replacement(rhs, self._find(lhs), "trivial_rhs")

                else:

                    r = try_solve(expr, free[0], floordiv_inequality=False)

                    if r is not None and all(

                        t.is_integer for t in sympy.preorder_traversal(r[1])

                    ):

                        new_var = self._find(r[1])

                        ok = len(free_unbacked_symbols(new_var)) == 0

                        if ok:

                            self._set_replacement(free[0], new_var, "solve")

            except NotImplementedError:

                pass

        if expr.has(Mod):

            mod_expr = next(iter(expr.atoms(Mod)))

            try:

                r = try_solve(expr, mod_expr, floordiv_inequality=False)

                if r is not None and r[1] == 0:

                    self._add_divisible(mod_expr)

                                                                             

                                                                

                    p, q = mod_expr.args

                    if (

                        isinstance(q, sympy.Number)

                        and isinstance(p, sympy.Mul)

                        and len(p.args) == 2

                    ):

                        c, i0 = p.args

                                                   

                        if (

                            isinstance(c, sympy.Number)

                            and isinstance(i0, sympy.Symbol)

                            and self.is_unbacked_symint(i0)

                        ):

                                                                             

                                                                

                            d = q / sympy.gcd(q, c)                   

                            i1 = self.create_unbacked_symint().node.expr

                                                                            

                                                                              

                                                            

                            self._update_var_to_range(

                                i1,

                                SymPyValueRangeAnalysis.floordiv(

                                    self.var_to_range[i0], ValueRanges.wrap(d)

                                ),

                            )

                                                                   

                            if i0 in self.unbacked_var_to_val:

                                self.set_unbacked_var_to_val(

                                    i1, self.unbacked_var_to_val[i0] // d

                                )

                                                      

                            if i0 in self.size_like:

                                self.size_like.add(i1)

                            self._set_replacement(i0, d * i1, "divisibility")



            except NotImplementedError:

                pass

        return



                                       

    def _default_value_range(

        self, do_not_specialize_zero_one: bool = False

    ) -> ValueRanges:

        lower = 0 if (do_not_specialize_zero_one or not self.specialize_zero_one) else 2

        return ValueRanges(lower, int_oo)



    def _default_unspecified_value_range(self) -> ValueRanges:

        return ValueRanges.unknown_int()



    @_lru_cache

    def _simplify_floor_div(self, expr: sympy.Expr) -> sympy.Expr:

        floor_divs = tuple(expr.atoms(FloorDiv))

                                           

                                                          

                                                        

        for fd in reversed(floor_divs):

            base, divisor = fd.args

            mod_expr = Mod(base, divisor)

            eq_expr = sympy.Eq(mod_expr, 0)

                                      

            self.evaluate_expr(eq_expr)

        return self.simplify(expr)



                                                                                

                               

    def _check_frozen(self, expr: sympy.Basic, concrete_val: sympy.Basic) -> None:

        if self.frozen:

            self.counter["ignored_backward_guard"] += 1

            signpost_event(

                "dynamic",

                "evaluate_expr_frozen",

                {

                    **self.co_fields,

                    "ignored_guard": f"{expr} == {concrete_val}",

                                                                             

                                                                       

                    "version": 2,

                },

            )

            log.info(

                "Ignored guard %s == %s, this could result in accuracy problems",

                expr,

                concrete_val,

                                                                                          

                stack_info=True if log.getEffectiveLevel() < logging.WARNING else False,

            )



    def _get_user_frame(self) -> Optional[types.FrameType]:

        frame = inspect.currentframe()

        while frame is not None:

            if frame.f_code.co_filename not in uninteresting_files():

                return frame

            frame = frame.f_back

        return frame



    def _get_stack_summary(

        self, is_debug: bool = False, framework_loc: Optional[str] = None

    ) -> tuple[SLoc, str]:

        floc: Optional[Union[str, traceback.FrameSummary]] = framework_loc

        if floc is None:

            frame = self._get_user_frame()

            try:

                if frame is not None:

                    floc = traceback.FrameSummary(

                        frame.f_code.co_filename,

                        frame.f_lineno,

                        frame.f_code.co_name,

                    )

            finally:

                del frame



                                                                     

                                                                

        maybe_user_loc = None

        user_tb = TracingContext.extract_stack()

        if user_tb:

            idx = len(user_tb) - 1

            while idx > 0 and user_tb[idx].filename in uninteresting_files():

                idx -= 1

            maybe_user_loc = format_frame(user_tb[idx], line=True)



        maybe_extra_debug = ""

        if is_debug and user_tb:

            maybe_extra_debug = (

                "\nUser Stack (most recent call last):\n"

                + "  (snipped, see stack below for prefix)\n"

                + "".join(traceback.format_list(user_tb))

            )

        if is_debug and config.extended_debug_cpp:

            cpp_stack = CapturedTraceback.extract(cpp=True)

            maybe_extra_debug += "\nC++ stack trace:\n" + "".join(cpp_stack.format())

        elif is_debug:

            maybe_extra_debug += (

                "\nFor C++ stack trace, run with TORCHDYNAMO_EXTENDED_DEBUG_CPP=1"

            )



        return SLoc(floc, maybe_user_loc), maybe_extra_debug



                                                                   

    def _get_sloc(self, framework_loc: Optional[str] = None) -> SLoc:

        sloc, _ = self._get_stack_summary(framework_loc=framework_loc)

        return sloc



    def _generate_unique_id(self, source_name: str) -> int:

        attempt = int(hashlib.sha256(source_name.encode()).hexdigest(), 16) % 100

        while attempt in self.unique_ids:

            attempt += 1

        self.unique_ids.add(attempt)

        return attempt



    def _find_frame_locals(self) -> _FrameLocalResult:

        

        frame_locals: dict[str, Any] = {}

        frame_symbols: dict[str, str] = {}



        if (

            frame := _find_user_code_frame()

        ) is None or frame.f_code.co_filename == "<string>":

            return _FrameLocalResult()



                                                          

        instructions = list(dis.Bytecode(frame.f_code))

        co_lines, offset = inspect.getsourcelines(frame.f_code)

        start, end, cur = None, None, None

        for i, instr in enumerate(instructions):

            if instr.starts_line is not None:

                cur = instr.starts_line

            if cur != frame.f_lineno:

                continue

            if start is None:

                start = end = i

            else:

                end = i



        if start is None or end is None:                         

            return _FrameLocalResult()



                                                

        def go(x: Any) -> Optional[str]:

            if isinstance(x, torch.Tensor):

                for y in x.size():

                    go(y)

                for y in x.stride():

                    go(y)

                go(x.storage_offset())

                return (

                    f"Tensor(shape: {x.size()}, "

                    f"stride: {x.stride()}, "

                    f"storage_offset: {x.storage_offset()})"

                )

            elif isinstance(x, (SymBool, SymInt, SymFloat)):

                for s in x.node.expr.free_symbols:

                    if str(s) in frame_symbols:                          

                        continue

                    if s in self.var_to_sources:

                        frame_symbols[str(s)] = self.var_to_sources[s][0].name()                            

                return str(x)

            return None



                                                                   

        last_lineno = frame.f_lineno

        for instr in instructions[start : end + 1]:

            if (lineno := instr.starts_line) is not None:

                last_lineno = max(last_lineno, lineno)

            if isinstance(instr.argval, str) and instr.argval in frame.f_locals:

                flat_locals = pytree.tree_flatten(frame.f_locals[instr.argval])[0]

                frame_locals[instr.argval] = [

                    go(flat_local) for flat_local in flat_locals

                ]



                   

        locs = co_lines[frame.f_lineno - offset : last_lineno + 1 - offset]

        if not locs:

            return _FrameLocalResult()



        indent = len(locs[0]) - len(locs[0].lstrip())

        frame_loc = "".join([loc[indent:] for loc in locs]).strip()                            

        return _FrameLocalResult(

            loc=frame_loc, locals=frame_locals, symbols=frame_symbols

        )



    def _log_guard(self, prefix: str, g: SympyBoolean, forcing_spec: bool) -> None:

        dtrace_structured(

            "guard_added",

            metadata_fn=lambda: {

                "expr": str(g),

                "prefix": prefix,

                "expr_node_id": self._expr_sym_node_id,

                "user_stack": structured.get_user_stack(3),

                "stack": structured.get_framework_stack(3),

                "symbol_to_sources": {

                    str(v): k

                    for k, v in self.source_to_var.items()

                    if v in g.free_symbols

                },

                "frame_locals": asdict(self._find_frame_locals()),

            },

        )

        trace_structured(

            "guard_added_fast",

            metadata_fn=lambda: {

                "expr": str(g),

                "user_stack": structured.from_traceback(TracingContext.extract_stack()),

                "stack": structured.from_traceback(

                    CapturedTraceback.extract(skip=1).summary()

                ),

            },

        )

        if self.log.isEnabledFor(logging.INFO):

            str_g = str(g)

            is_debug = (

                config.extended_debug_guard_added is not None

                and str_g == config.extended_debug_guard_added

            )

            sloc, maybe_extra_debug = self._get_stack_summary(is_debug)

            maybe_more_info = ""

            if not is_debug:

                maybe_more_info = (

                    ", for more info run with "

                    f'TORCHDYNAMO_EXTENDED_DEBUG_GUARD_ADDED="{str_g}"'

                )

            self.log.info(

                "%s %s [guard added] %s%s%s",

                prefix if not forcing_spec else f"{prefix} (forcing_spec)",

                str_g,

                sloc,

                maybe_more_info,

                maybe_extra_debug,

                stack_info=is_debug,

            )



                                                                    

                                                                   

                                                            

    _expr_sym_node_id: Optional[int] = None



    def evaluate_sym_node(

        self,

        sym_node: SymNode,

        size_oblivious: bool = False,

        fallback_value: Optional[bool] = None,

    ) -> sympy.Basic:

        



        self._expr_sym_node_id = id(sym_node)

        return self.evaluate_expr(

            sym_node.expr,

            sym_node.hint,

            sym_node.fx_node,

            size_oblivious,

            fallback_value=fallback_value,

        )



    def _is_python_assert(self) -> bool:

                                                                             

                                                                               

                                        

                                                   

                                                             

                              

                                  

                           

        frame = self._get_user_frame()

        assert frame is not None



        insts = list(dis.get_instructions(frame.f_code))

        if sys.version_info >= (3, 11):

                                                                     

            from bisect import bisect_left



            cur = bisect_left(insts, frame.f_lasti, key=lambda x: x.offset)

        else:

                                                                  

            cur = frame.f_lasti // 2



        if sys.version_info >= (3, 13):

            if insts[cur].opname in ("TO_BOOL", "COMPARE_OP"):

                                             

                cur += 1

        inst = insts[cur]



        if inst.opname == "POP_JUMP_IF_TRUE" and inst.arg is not None:

            first = insts[cur + 1]



            starts_with_assert = (

                first.opname == "LOAD_GLOBAL"

                and first.argval == "AssertionError"

                or first.opname == "LOAD_ASSERTION_ERROR"

            )

            if starts_with_assert and insts[cur + 2].opname == "RAISE_VARARGS":

                return True

        return False



    def _log_real_tensor_propagation(

        self, orig_expr: sympy.Basic, unsound_result: sympy.Basic

    ) -> None:

        log.warning(

            "propagate_real_tensors evaluate_expr(%s) -> %s",

            orig_expr,

            unsound_result,

        )

        trace_structured(

            "propagate_real_tensors",

            metadata_fn=lambda: {

                "expr": repr(orig_expr),

                "result": repr(unsound_result),

                "stack": structured.from_traceback(

                    CapturedTraceback.extract(skip=1).summary()

                ),

            },

        )

        dtrace_structured(

            "propagate_real_tensors_provenance",

            metadata_fn=lambda: {

                "expr": repr(orig_expr),

                "result": repr(unsound_result),

                "expr_node_id": self._expr_sym_node_id,

                "user_stack": structured.get_user_stack(3),

                "stack": structured.get_framework_stack(3),

                "symbol_to_sources": {

                    str(v): k

                    for k, v in self.source_to_var.items()

                    if v in orig_expr.free_symbols

                },

                "frame_locals": asdict(self._find_frame_locals()),

            },

        )



    def evaluate_expr(

        self,

        orig_expr: sympy.Basic,

        hint: Optional[Union[int, bool, float]] = None,

        fx_node: Optional[torch.fx.Node] = None,

        size_oblivious: bool = False,

        fallback_value: Optional[bool] = None,

        *,

        forcing_spec: bool = False,

    ) -> sympy.Basic:

        



                                                          

        suppress_guards_tls = ShapeEnv._suppress_guards_tls()

        return self._inner_evaluate_expr(

            orig_expr,

            hint,

            fx_node,

            size_oblivious,

            forcing_spec,

            suppress_guards_tls,

            fallback_value,

        )



    @lru_cache(256)

    @record_shapeenv_event(save_tracked_fakes=True, name="evaluate_expr")

    def _inner_evaluate_expr(

        self,

        orig_expr: sympy.Basic,

        hint: Optional[Union[int, bool, float]],

        fx_node: Optional[torch.fx.Node],

        size_oblivious: bool,

        forcing_spec: bool,

        _suppress_guards_tls: bool,

        fallback_value: Optional[bool] = None,

    ) -> sympy.Basic:

        try:

            return self._evaluate_expr(

                orig_expr,

                hint,

                fx_node,

                size_oblivious,

                fallback_value,

                forcing_spec=forcing_spec,

            )

        except Exception as e:

            if isinstance(e, GuardOnDataDependentSymNode):

                pass

            else:

                self.log.warning(

                    "failed during evaluate_expr(%s, hint=%s, size_oblivious=%s, forcing_spec=%s",

                    orig_expr,

                    hint,

                    size_oblivious,

                    forcing_spec,

                )

            raise



    def _log_suppressed_dde(self, a: SymBool, assumed_value: bool) -> None:

        sloc, extra = self._get_stack_summary(True)

        log.info(

            "could not evaluate %s due to data dependency, it was assumed to be %s with no runtime assertions %s %s",

            a,

            assumed_value,

            sloc,

            extra,

        )



    def _evaluate_expr(

        self,

        orig_expr: sympy.Basic,

        hint: Optional[Union[bool, int, float]] = None,

        fx_node: Optional[torch.fx.Node] = None,

        size_oblivious: bool = False,

        fallback_value: Optional[bool] = None,

        *,

        forcing_spec: bool = False,

    ) -> sympy.Basic:

                                                               



        if isinstance(

            orig_expr,

            (sympy.logic.boolalg.BooleanTrue, sympy.logic.boolalg.BooleanFalse),

        ):

            return orig_expr



                                                                               

                                                                    

        @functools.cache

        def compute_concrete_val() -> sympy.Basic:

            if hint is None:

                                                                           

                         

                r = self.size_hint(orig_expr)

                assert r is not None

                return r

            else:

                return sympy.sympify(hint)



        concrete_val: Optional[sympy.Basic]



                   

                                              

                                                        

                                                 

                                                                

                                           

                                      

                                                                          

                                          

        node = None

        fresh = False

        if (

            self._translation_validation_enabled

            and fx_node is not None

            and not self._suppress_guards_tls()

            and not size_oblivious

            and not any(symbol_is_type(s, SymT.FLOAT) for s in orig_expr.free_symbols)

            and fallback_value is None

        ):

                                                               

            concrete_val = compute_concrete_val()

            if concrete_val is sympy.true:

                node, fresh = self._create_fx_call_function(torch._assert, (fx_node,))

            elif concrete_val is sympy.false:

                neg, _ = self._create_fx_call_function(operator.not_, (fx_node,))

                node, fresh = self._create_fx_call_function(torch._assert, (neg,))

            else:

                eql, _ = self._create_fx_call_function(

                    operator.eq, (fx_node, concrete_val)

                )

                node, fresh = self._create_fx_call_function(torch._assert, (eql,))



            assert node is not None

                                                                               

                                                 

                                                                                  

                                                                                   

            if fresh:

                self._add_fx_node_metadata(node)



                                                                                       

                                                                 

         

                                                                          

         

                                                                                      

                                           

        guard = None



        try:

            if orig_expr.is_number:

                self.log.debug("eval %s [trivial]", orig_expr)

                if hint is not None:

                    if isinstance(hint, bool):

                        assert orig_expr == hint, f"{orig_expr} != {hint}"

                    else:

                        assert sympy.Eq(orig_expr, hint), f"{orig_expr} != {hint}"

                return orig_expr



            expr = orig_expr



            static_expr = self._maybe_evaluate_static(

                expr, size_oblivious=size_oblivious

            )

            if static_expr is not None:

                self.log.debug(

                    "eval %s == %s [statically known]",

                    (

                        f"size_oblivious({orig_expr})"

                        if size_oblivious

                        else size_oblivious

                    ),

                    static_expr,

                )

                if (

                    not size_oblivious

                    and config.backed_size_oblivious

                    and hint is not None

                ):

                                                                                 

                                      

                    assert static_expr == hint, f"{static_expr} != {hint}"

                return static_expr



            transmute_into_runtime_assert = False



            concrete_val = None

            if not (expr.free_symbols <= self.var_to_val.keys()):

                                                               

                                                          

                new_expr = self._maybe_evaluate_static(expr, unbacked_only=True)

                assert new_expr is not None

                if not (new_expr.free_symbols <= self.var_to_val.keys()):

                    ok = False



                                                                                          

                    if not ok and fallback_value is not None:

                        self._log_suppressed_dde(orig_expr, fallback_value)

                        return fallback_value



                                                                                                                 

                                                                                                  

                    if (

                        self.oblivious_var_to_val

                        and not (

                            correct_hint := orig_expr.xreplace(

                                self.oblivious_var_to_val

                            )

                        ).free_symbols

                        and not (

                            counterfactual_hint := orig_expr.xreplace(

                                {

                                    k: max(2, v)

                                    for k, v in self.oblivious_var_to_val.items()

                                }

                            )

                        ).free_symbols

                        and correct_hint == counterfactual_hint

                    ):

                                              

                        log.info(

                            "oblivious_size %s -> %s (passed counterfactual)",

                            orig_expr,

                            correct_hint,

                        )

                        concrete_val = correct_hint

                                                                  

                        ok = True



                                                                                       

                                                                                                               

                                                                                

                    if (

                        not ok

                        and self.unbacked_var_to_val

                        and not (

                            unsound_result := orig_expr.xreplace(

                                self.unbacked_var_to_val

                            ).xreplace(self.var_to_val)

                        ).free_symbols

                    ):

                        self._log_real_tensor_propagation(orig_expr, unsound_result)

                        transmute_into_runtime_assert = True

                        concrete_val = unsound_result

                        ok = True



                                                                                                                      

                                         

                    if not ok and self.trace_asserts and self._is_python_assert():

                        concrete_val = sympy.true

                        transmute_into_runtime_assert = True

                        ok = True



                    if not ok:

                        size_oblivious_result = None

                                                                                                        

                        if not size_oblivious:

                            size_oblivious_result = self._maybe_evaluate_static(

                                expr, size_oblivious=True

                            )

                        raise self._make_data_dependent_error(

                            expr.xreplace(self.var_to_val),

                            expr,

                            size_oblivious_result=size_oblivious_result,

                            expr_sym_node_id=self._expr_sym_node_id,

                        )

                else:

                    expr = new_expr



            if concrete_val is None:

                concrete_val = compute_concrete_val()

            self._check_frozen(expr, concrete_val)



            if (

                config.inject_EVALUATE_EXPR_flip_equality_TESTING_ONLY

                and isinstance(hint, bool)

                and isinstance(expr, (sympy.Eq, sympy.Ne))

            ):

                expr = sympy.Not(expr)



                                                                            

                          

            if concrete_val is sympy.true:

                g = cast(SympyBoolean, expr)

            elif concrete_val is sympy.false:

                g = sympy.Not(expr)

            else:

                g = sympy.Eq(expr, concrete_val)                          



            if transmute_into_runtime_assert:

                self.guard_or_defer_runtime_assert(

                    g, f"propagate_real_tensors: {orig_expr} == {concrete_val}"

                )

                return concrete_val



            if not self._suppress_guards_tls():

                self._log_guard("eval", g, forcing_spec=forcing_spec)



                                                                              

                                                                             

                                                                           

                                                                        

                                                                         

                                                                            

                                         

                self._maybe_guard_rel(g)



                if not self.allow_complex_guards_as_runtime_asserts:

                                                                                      

                                                                                       

                                                    

                    guard = ShapeGuard(

                        g, self._get_sloc(), size_oblivious=size_oblivious

                    )

                    self.guards.append(guard)

                    self.axioms.update(dict(self.get_implications(self.simplify(g))))

                else:

                                                                             

                                                                                          

                                                                     

                    self.guard_or_defer_runtime_assert(g, f"evaluate_expr: {orig_expr}")

            else:

                self._log_guard("eval [guard suppressed]", g, forcing_spec=forcing_spec)



        except Exception:

            if fresh:

                self._remove_fx_node(node)

            raise



        if not self._suppress_guards_tls():

            if guard is not None:                                                 

                for s in g.free_symbols:

                    self.symbol_guard_counter[s] += 1

                                                              

                    if (

                        not forcing_spec

                        and config.symbol_guard_limit_before_specialize is not None

                        and self.symbol_guard_counter[s]

                        > config.symbol_guard_limit_before_specialize

                    ):

                                              

                        self.log.info(

                            "symbol_guard_limit_before_specialize=%s exceeded on %s",

                            config.symbol_guard_limit_before_specialize,

                            s,

                        )

                        self.evaluate_expr(s, forcing_spec=True)



        return concrete_val



    def cleanup(self) -> None:

        

        for s in self.var_to_stack.values():

            s.cleanup()

        for ras in self.deferred_runtime_asserts.values():

            for ra in ras:

                ra.stack.cleanup()



    @lru_cache(256)

    @record_shapeenv_event(save_tracked_fakes=True)

    def guard_or_defer_runtime_assert(

        self, orig_expr: SympyBoolean, msg: str, fx_node: Optional[torch.fx.Node] = None

    ) -> bool:

        

        expr = orig_expr



                                                               



        static_expr = self._maybe_evaluate_static(expr)

        if static_expr is not None:

            self.log.debug(

                "runtime_assert %s == %s [statically known]", orig_expr, static_expr

            )

                                            

            return bool(static_expr)



                                                  

        new_expr = self._maybe_evaluate_static(expr, unbacked_only=True)

        assert new_expr is not None

        if (

            not self.prefer_deferred_runtime_asserts_over_guards

            and new_expr.free_symbols <= self.var_to_val.keys()

        ):

                               

            return self.evaluate_expr(new_expr, fx_node=fx_node)

                                                                           

                                         



        if (

            self._translation_validation_enabled

            and fx_node is not None

            and not self._suppress_guards_tls()

        ):

            node, fresh = self._create_fx_call_function(torch._assert, (fx_node,))

            assert node is not None

            if fresh:

                self._add_fx_node_metadata(node)



        if not self._suppress_guards_tls():

            self._log_guard("runtime_assert", orig_expr, forcing_spec=False)

                                                                                          

                                         

            if self.runtime_asserts_frozen:

                log.debug("runtime_asserts_frozen but then got %s", expr)

            self._check_frozen(expr, sympy.true)

                                                                 

            self._maybe_guard_rel(expr)



                                                                       

            orig_expr = expr

            expr = canonicalize_bool_expr(expr)

            stack = CapturedTraceback.extract(skip=1)

            ra = RuntimeAssert(expr, msg, stack)

                                                                            

            cands = sorted(

                (s for s in expr.free_symbols if symbol_is_type(s, SymT.UNBACKED_INT)),

                key=lambda s: int(s.name[1:]),

            )

                                                                           

                                                                        

            ix = cands[-1] if cands else None

            self.deferred_runtime_asserts.setdefault(ix, []).append(ra)

            self.axioms.update(dict(self.get_implications(self.simplify(expr))))

            self.num_deferred_runtime_asserts += 1

            self._update_version_counter()

        else:

            self._log_guard(

                "runtime_assert [guard suppressed]", orig_expr, forcing_spec=False

            )



        return True



                                                             

     

                                                                     

                                                                    

                                   

     

                              

                                                            

                                                         

                                                            

    def _refine_ranges(self, expr: SympyBoolean) -> None:

        expr = self.simplify(expr)



        for symbol in expr.free_symbols:

            assert isinstance(symbol, sympy.Symbol)



            if isinstance(self.var_to_val.get(symbol, None), SingletonInt):

                                                                             

                                                       

                continue



            r = try_solve(expr, symbol)



            if r is None or not (symbol.is_integer and r[1].is_integer):

                                                                         

                                                                         

                                                              

                continue



            r_expr, rhs = r

            vr = self.var_to_range[symbol]

            lower, upper = vr.lower, vr.upper



            rhs_vr = bound_sympy(rhs, self.var_to_range)



                                                                            

                                                                              

                                                                                     

                                                                                     

                               

             

                                                              

                                                            

                                                            

            if lower < rhs_vr.lower and isinstance(

                r_expr, (sympy.Eq, sympy.Ge, sympy.Gt)

            ):

                                                                                 

                                                                     

                lower = rhs_vr.lower + int(isinstance(r_expr, sympy.Gt))

            if upper > rhs_vr.upper and isinstance(

                r_expr, (sympy.Eq, sympy.Le, sympy.Lt)

            ):

                upper = rhs_vr.upper - int(isinstance(r_expr, sympy.Lt))



                                                                                       

            if vr == ValueRanges(lower, upper):

                continue



                                                                                         

            self._update_var_to_range(symbol, ValueRanges(lower, upper))

                                                                   

            if self.var_to_range[symbol].is_singleton():

                self._set_replacement(

                    symbol,

                    self.var_to_range[symbol].lower,

                    "range_refined_to_singleton",

                )



                                                                        

            self._maybe_evaluate_static.cache_clear()



    @lru_cache(maxsize=None)

    @record_shapeenv_event()

    def constrain_symbol_range(

        self, s: sympy.Symbol, compiler_min: int, compiler_max: int

    ) -> None:

        upd_vr = ValueRanges(compiler_min, compiler_max)

        old_vr = self.var_to_range.get(s, ValueRanges.unknown())

        self._update_var_to_range(s, upd_vr)

        if (new_vr := self.var_to_range[s]) != old_vr:

            log.info(

                "constrain_symbol_range %s [%s, %s]", s, new_vr.lower, new_vr.upper

            )





def _is_int(expr: object) -> bool:

    return isinstance(expr, SymInt) and expr.node.expr.is_number





                                     

def _is_dim_dynamic(t: torch.Tensor, d: int) -> bool:

    return hasattr(t, "_dynamo_dynamic_indices") and d in t._dynamo_dynamic_indices





class PropagateUnbackedSymInts(torch.fx.Interpreter):

    def run_node(self, n: torch.fx.Node) -> Result:

        

        from torch._guards import detect_fake_mode



        result = super().run_node(n)

        fake_mode = detect_fake_mode()

        assert fake_mode is not None

        rebind_unbacked(fake_mode.shape_env, n, result)

        return result





def _find_user_code_frame() -> Optional[types.FrameType]:

    frame = inspect.currentframe()

    while frame is not None:

        if not frame.f_code.co_filename.startswith(

            os.path.dirname(inspect.getfile(torch)) + os.path.sep

        ):

            break

        frame = frame.f_back

    return frame





def _blame_user_code(e: Exception, frame: types.FrameType) -> None:

    frame_summary = traceback.FrameSummary(

        frame.f_code.co_filename,

        frame.f_lineno,

        frame.f_code.co_name,

    )

    msg = e.args[0]

    msg += "\n\nThe following call raised this error:\n" + "".join(

        traceback.StackSummary.from_list([frame_summary]).format()

    )

    e.args = (msg,)





class _PythonMsgPrinter(PythonPrinter):

    



    def __init__(self, src_map: dict[str, list[str]]) -> None:

        super().__init__()

        self.src_map = src_map



    def _print_Symbol(self, sym: sympy.Symbol) -> str:

        return self.src_map[sym.name][0]





def _is_non_negative_check(cond: sympy.Basic) -> Optional[str]:

    

    if isinstance(cond, sympy.Rel):

        if cond.rel_op == ">=" and cond.rhs == 0:

            return str(cond.lhs)

    return None





def _suggest_torch_checks(

    e: GuardOnDataDependentSymNode, src_map: defaultdict[str, list[str]]

) -> None:

    

                                                                       

    cond = e.cond

    diff = ", ".join(s.name for s in cond.free_symbols if s.name not in src_map)

    if diff:

        log.warning("Unable to find user code corresponding to {%s}", diff)

        return

    printer = _PythonMsgPrinter(src_map)

    msg = e.args[0]

    msg += "\nTo fix the error, insert one of the following checks before this call:"



    not_cond_str = printer.doprint(sympy.Not(cond))

    var_name = _is_non_negative_check(cond)



                                                                          

                                                                        

    suggested_fixes = []



    if var_name:

        suggested_fixes = [

            f"You can add either: torch._check_is_size({var_name}) or torch._check({var_name}>=0)"

            f" Note: torch._check_is_size({var_name}) could prevent data dependent errors that"

            + " happen in a guard_size_oblivious(..) context by opting into guard_size_oblivious reasoning."

            + " See documentation on guard_size_oblivious for more details:"

            + " https://pytorch.org/docs/stable/generated/torch.fx.experimental.symbolic_shapes.guard_size_oblivious.html",

            f"torch._check({not_cond_str})",

        ]

    else:

        suggested_fixes = [

            f"torch._check({printer.doprint(cond)})",

            f"torch._check({not_cond_str})",

        ]



    for i, fix in enumerate(suggested_fixes):

        msg += f"\n  {i + 1}. {fix}"

    src_mapped = ", ".join(

        f"`{s}` with {' or '.join(src_map[s])}"

        for s in sorted(s.name for s in cond.free_symbols)

    )

    msg += f"\n\n(These suggested fixes were derived by replacing {src_mapped} in {cond} and its negation.)"

    e.args = (msg,)





def _suggest_fixes_for_data_dependent_error_non_strict(

    e: GuardOnDataDependentSymNode,

) -> None:

    



                                                                                      

    frame = _find_user_code_frame()

    if frame is not None:

                                         

        _blame_user_code(e, frame)



                                                                                 

        src_map = defaultdict(list)

        for var, val in frame.f_locals.items():

            try:

                tree_leaves_with_path = pytree.tree_leaves_with_path(val)

            except ValueError:

                log.warning(

                    "pytree.tree_leaves_with_path failed for value of type {%s} in local variable {%s}",

                    type(val),

                    var,

                )

                continue

                                                                            

            for path, leaf in tree_leaves_with_path:

                name = var + pytree.keystr(path)

                if isinstance(leaf, torch.SymInt):

                    src_map[str(leaf.node.expr)].append(name)

                elif isinstance(leaf, torch.Tensor):

                    for i, dim in enumerate(leaf.shape):

                        if isinstance(dim, torch.SymInt):

                            src_map[str(dim.node.expr)].append(f"{name}.shape[{i}]")



                                                                              

                                                                             

        if isinstance(e.cond, sympy.logic.boolalg.Boolean):

            _suggest_torch_checks(e, src_map)





@contextmanager

def _remove_effect_token_unbacked_bindings(

    node: torch.fx.Node,

) -> Generator[None, None, None]:

    

    old_bindings = node.meta.get("unbacked_bindings", {})



                                             

    new_bindings = {k: path[1:] if path else path for k, path in old_bindings.items()}



    node.meta["unbacked_bindings"] = new_bindings



    try:

        yield

    finally:

        node.meta["unbacked_bindings"] = old_bindings





                                                                                     

                                                                                          

                                                                                                    

                                     

def _get_placeholder_expr(sym_node: SymNode) -> sympy.Expr:

    shape_env = sym_node.shape_env

    result = sym_node._expr

    if result in shape_env.unbacked_renamings:

        return shape_env.unbacked_renamings[result]

    return result

