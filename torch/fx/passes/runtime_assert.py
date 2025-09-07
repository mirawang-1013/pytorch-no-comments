                          

import functools

import logging

import operator

import sys

from typing import Any, Optional, TYPE_CHECKING





                                                                              

if TYPE_CHECKING:

    import sympy



    from torch.fx.experimental.symbolic_shapes import ShapeEnv

else:

    ShapeEnv = Any



import torch

import torch.utils._pytree as pytree

from torch import fx

from torch._subclasses.meta_utils import is_sparse_any

from torch.fx._compatibility import compatibility

from torch.fx._utils import lazy_format_graph_code

from torch.fx.experimental.proxy_tensor import py_sym_types

from torch.fx.experimental.sym_node import SymNode

from torch.fx.graph_module import GraphModule





__all__ = ["insert_deferred_runtime_asserts"]



log = logging.getLogger(__name__)

graph_code_log = torch._logging.getArtifactLogger(__name__, "graph_code_verbose")





def _get_example_value(node: fx.Node) -> Optional[str]:

    

    if "example_value" in node.meta:

        return node.meta["example_value"]

    elif "val" in node.meta:

        return node.meta["val"]

    else:

        return None





def _get_sym_val(node: fx.Node) -> Optional["sympy.Expr"]:

    val = _get_example_value(node)

    if isinstance(val, py_sym_types):

        return val.node.expr

    return None





@compatibility(is_backward_compatible=True)

def insert_deferred_runtime_asserts(

    gm: GraphModule,

    shape_env: ShapeEnv,

    name: str,

    export: bool = False,

) -> None:

    



                          

    import sympy



    from torch._export.passes._node_metadata_hook import _set_node_metadata_hook

    from torch.fx.experimental.symbolic_shapes import (

        _get_placeholder_expr,

        _has_uninterpretable_sympy_function,

        CallMethodKey,

        cast_symbool_to_symint_guardless,

        ConvertIntKey,

        DivideByKey,

        free_symbols,

        InnerTensorKey,

        resolve_unbacked_bindings,

    )

    from torch.utils._sympy.numbers import int_oo

    from torch.utils._sympy.reference import (

        OptimizedPythonReferenceAnalysis,

        PythonReferenceAnalysis,

    )

    from torch.utils._sympy.value_ranges import ValueRanges



                                                                          

    ras_by_symbol = shape_env.deferred_runtime_asserts.copy()

    graph = gm.graph

    tracer = fx.proxy.GraphAppendingTracer(graph)

    graph_code_log.debug(

        "%s",

        lazy_format_graph_code(

            f"pre insert_deferred_runtime_asserts {name}", gm, colored=True

        ),

    )



                                     

    expr_to_proxy: dict[sympy.Expr, fx.Proxy] = {}

    placeholders = set()

    first_non_placeholder = None

    for node in graph.nodes:

        if node.op != "placeholder":

            first_non_placeholder = node

            break

        else:

            placeholders.add(node)



    def _is_intermediate_tensor_sym_call(node: fx.Node) -> bool:

        

        return (

            (val := _get_sym_val(node)) is not None

            and not isinstance(val, sympy.Number)

                                                                                                          

            and not _has_uninterpretable_sympy_function(val)

            and any(

                isinstance(arg, fx.Node)

                and isinstance(_get_example_value(arg), (torch.Tensor, torch.Size))

                and arg.op != "placeholder"

                for arg in node.args

            )

        )



                                                      

    val_key = "val"

    for node in graph.nodes:

        if "example_value" in node.meta:

            val_key = "example_value"

            break

        elif "val" in node.meta:

            break



    def _node_metadata_hook(

        node: torch.fx.Node,

        stack_trace: Optional[str] = None,

        nn_module_stack: Optional[dict[str, Any]] = None,

    ) -> None:

        fake_args = pytree.tree_map(

            lambda arg: (

                _get_example_value(arg) if isinstance(arg, torch.fx.Node) else arg

            ),

            node.args,

        )

        try:

            target = node.target

            if node.op == "call_method":

                assert isinstance(node.target, str)

                target = getattr(fake_args[0], node.target)

                fake_args = fake_args[1:]

            node.meta[val_key] = target(*fake_args)                          

        except NotImplementedError:

                                                                                                       

                                                                        

                                                                                                               

            pass

        if stack_trace is not None:

            node.meta["stack_trace"] = stack_trace

        if nn_module_stack is not None:

            node.meta["nn_module_stack"] = nn_module_stack



                                      

    added_asserts: set[sympy.Expr] = set()

    constrained_unbacked_symbols: set[sympy.Symbol] = set()



    Analysis = PythonReferenceAnalysis if export else OptimizedPythonReferenceAnalysis



    def _sympy_interp(expr_to_proxy, expr):

                                          

        from sympy import Integer, Number, Symbol

        from sympy.logic.boolalg import BooleanAtom



        from torch.utils._sympy.interp import _run_sympy_handler, sympy_interp



                   

        if expr in expr_to_proxy:

            return expr_to_proxy[expr]

                                 

        if isinstance(expr, (Integer, Number, Symbol, BooleanAtom)):

            return sympy_interp(Analysis, expr_to_proxy, expr)



                                                  

        expr_to_proxy[expr] = _run_sympy_handler(

            Analysis,

            [_sympy_interp(expr_to_proxy, arg) for arg in expr.args],

            expr,

        )

        return expr_to_proxy[expr]



    def _is_bound_expr_for_symbol(expr: "sympy.Expr") -> bool:

                                                                                               

                                                                                                             

                                                                                                           

        if len(expr.args) != 2 or expr.func not in (sympy.LessThan, sympy.GreaterThan):

            return False

        lhs, rhs = expr.args

        return (isinstance(lhs, sympy.Symbol) and isinstance(rhs, sympy.Number)) or (

            isinstance(rhs, sympy.Symbol) and isinstance(lhs, sympy.Number)

        )



    def add_runtime_asserts(ras):

        for ra in ras:

            if (

                           

                ra.expr in added_asserts

                                                                                

                                                                                       

                or (

                    len(ra.expr.free_symbols) == 1

                    and next(iter(ra.expr.free_symbols)) in constrained_unbacked_symbols

                    and _is_bound_expr_for_symbol(ra.expr)

                )

                                                                                

                or _has_uninterpretable_sympy_function(ra.expr)

            ):

                continue



            log.debug("inserting runtime assert %s", ra.expr)

                                                                      

            fvs = free_symbols(ra.expr)

            missing = fvs - expr_to_proxy.keys()

            if missing:

                i1 = min(missing, key=str)

                                                                                                                  

                                                             

                ras_by_symbol.setdefault(i1, []).append(ra)

            else:

                                                                    

                       

                with _set_node_metadata_hook(gm, _node_metadata_hook):

                    res = _sympy_interp(expr_to_proxy, ra.expr).node



                    graph.call_function(

                        torch.ops.aten._assert_scalar.default,

                                                                

                                           

                        (

                            res,

                            f"Runtime assertion failed for expression {ra.expr} on node '{res}'",

                        ),

                    )

                added_asserts.add(ra.expr)



    nodes = list(graph.nodes)

    for i, node in enumerate(nodes[:-1]):

                                                                      

                                                                      

                          

        with graph.inserting_before(

            nodes[i + 1] if node not in placeholders else first_non_placeholder

        ):

                                                                        

                                                                        

                                                                           

                       

            if (

                node in placeholders

                and (example_value := _get_example_value(node)) is not None

            ):



                def match_symbol(symint, cb):

                    if (

                        isinstance(symint, torch.SymInt)

                        and isinstance(symint.node, SymNode)

                        and isinstance(

                            s := _get_placeholder_expr(symint.node), sympy.Symbol

                        )

                        and s not in expr_to_proxy

                    ):

                        with _set_node_metadata_hook(gm, _node_metadata_hook):

                            expr_to_proxy[s] = fx.Proxy(cb(), tracer=tracer)

                        log.debug("expr_to_proxy[%s] = %s", s, expr_to_proxy[s])



                match_symbol(example_value, lambda: node)

                if isinstance(t := example_value, torch.Tensor):

                    for i, s in enumerate(t.size()):

                        match_symbol(

                            s,

                            lambda: graph.call_function(

                                torch.ops.aten.sym_size.int, (node, i)

                            ),

                        )

                    if not is_sparse_any(t):

                        for i, s in enumerate(t.stride()):

                            match_symbol(

                                s,

                                lambda: graph.call_function(

                                    torch.ops.aten.sym_stride.int, (node, i)

                                ),

                            )

                        match_symbol(

                            t.storage_offset(),

                            lambda: graph.call_function(

                                torch.ops.aten.sym_storage_offset.default, (node,)

                            ),

                        )



                                                                          

                                                                             

                                                                   

                                                                                            

            if node == first_non_placeholder:

                add_runtime_asserts(ras_by_symbol.pop(None, []))                               



                                                                                      

            if node.target in (

                torch._check,

                torch.ops.aten._assert_scalar.default,

            ):

                cond = node.args[0] if node.args else node.kwargs.get("cond")

                if (

                    cond == True              

                    or (assert_expr := _get_sym_val(cond)) in expr_to_proxy

                    and assert_expr in added_asserts

                ):

                    arg = cond

                    gm.graph.erase_node(node)

                    if isinstance(arg, fx.Node) and not arg.users:

                        gm.graph.erase_node(arg)

                else:

                    added_asserts.add(assert_expr)                          



                                                                                                   

                                                              

            if (

                node.op != "placeholder"

                and (sym_expr := _get_sym_val(node)) is not None

            ):

                                                                                                   

                def has_new_untracked_symbols():

                    for symbol in sym_expr.free_symbols:

                        if symbol not in expr_to_proxy:

                            return True

                    return False



                                                                                                        

                                                                                                                    

                                                                                                 

                resolved_unbacked_bindings = resolve_unbacked_bindings(

                    shape_env, node.meta.get("unbacked_bindings", {})

                )



                assert resolved_unbacked_bindings is not None



                def has_new_unbacked_bindings():

                    for key in resolved_unbacked_bindings.keys():

                        if key not in expr_to_proxy:

                            return True

                    return False



                                                                 

                if (

                    sym_expr in expr_to_proxy

                    or (                              

                        _is_intermediate_tensor_sym_call(node)

                                                                                                  

                        and not has_new_untracked_symbols()

                    )

                ) and not has_new_unbacked_bindings():

                    if _is_intermediate_tensor_sym_call(

                        node

                    ):                           

                        with _set_node_metadata_hook(

                            gm,

                            functools.partial(

                                _node_metadata_hook,

                                stack_trace=node.meta.get("stack_trace"),

                                nn_module_stack=node.meta.get("nn_module_stack"),

                            ),

                        ):

                            expr_to_proxy[sym_expr] = _sympy_interp(

                                expr_to_proxy, sym_expr

                            )                          

                                                               

                    hash_node = expr_to_proxy[sym_expr].node                          

                    node.replace_all_uses_with(hash_node)

                    gm.graph.erase_node(node)

                    log.debug(

                        "CSE node %s -> %s for expr %s", node, hash_node, sym_expr

                    )



                                                               

                elif sym_expr not in expr_to_proxy and not isinstance(

                    sym_expr, (sympy.Number, sympy.logic.boolalg.BooleanAtom)

                ):                              

                    expr_to_proxy[sym_expr] = fx.Proxy(node, tracer=tracer)                          



                                                                                                                       

                                                 

            if node.target in (

                torch.ops.aten.sym_constrain_range.default,

                torch.ops.aten.sym_constrain_range_for_size.default,

            ):

                gm.graph.erase_node(node)



            defs = []



                                                                                                                   

                                                                                                                 

                                                                                                                     

                                                                                                          

                                                                                                                 

            if unbacked_bindings := resolve_unbacked_bindings(

                shape_env, node.meta.get("unbacked_bindings")

            ):

                for s, keypath in unbacked_bindings.items():

                    defs.append(s)



                                                                             

                                                                     

                    def go(node, keypath):

                        if keypath == ():

                            return node

                        if (

                            len(keypath) >= 2

                            and isinstance(keypath[0], CallMethodKey)

                            and isinstance(keypath[1], pytree.SequenceKey)

                        ):

                            if keypath[0].name == "size":

                                return go(

                                    graph.call_function(

                                        torch.ops.aten.sym_size.int,

                                        (node, keypath[1].idx),

                                    ),

                                    keypath[2:],

                                )

                            if keypath[0].name == "stride":

                                return go(

                                    graph.call_function(

                                        torch.ops.aten.sym_stride.int,

                                        (node, keypath[1].idx),

                                    ),

                                    keypath[2:],

                                )



                            return go(

                                graph.call_method(

                                    keypath[0].name, (node, keypath[1].idx)

                                ),

                                keypath[2:],

                            )

                        elif isinstance(keypath[0], CallMethodKey):

                            if keypath[0].name == "storage_offset":

                                return go(

                                    graph.call_function(

                                        torch.ops.aten.sym_storage_offset.default,

                                        (node,),

                                    ),

                                    keypath[1:],

                                )



                            return go(

                                graph.call_method(keypath[0].name, (node,)), keypath[1:]

                            )

                        elif isinstance(keypath[0], pytree.SequenceKey):

                            return go(

                                graph.call_function(

                                    operator.getitem, (node, keypath[0].idx)

                                ),

                                keypath[1:],

                            )

                        elif isinstance(keypath[0], ConvertIntKey):

                            return go(

                                graph.call_function(

                                    cast_symbool_to_symint_guardless, (node,)

                                ),

                                keypath[1:],

                            )

                        elif isinstance(keypath[0], DivideByKey):

                                                               

                            return go(

                                graph.call_function(

                                    operator.floordiv, (node, keypath[0].divisor)

                                ),

                                keypath[1:],

                            )

                        elif isinstance(keypath[0], InnerTensorKey):

                            return go(

                                graph.call_function(

                                    getattr, (node, keypath[0].inner_name)

                                ),

                                keypath[1:],

                            )

                        else:

                            raise AssertionError(f"unrecognized keypath {keypath}")



                    if s not in expr_to_proxy:

                        with _set_node_metadata_hook(gm, _node_metadata_hook):

                            expr_to_proxy[s] = fx.Proxy(

                                go(node, keypath), tracer=tracer

                            )

                        log.debug("expr_to_proxy[%s] = %s", s, expr_to_proxy[s])



            for i0 in defs:

                ras = ras_by_symbol.pop(i0, [])

                                                                  

                                                                         

                                                                       

                                                                          

                                                                        

                                                                      

                                                                          

                                                                          

                              

                 

                                                                        

                                                                      

                                                                         

                                                              

                                                                       

                                                        

                                                                

                                    

                 

                                                   

                                                                                           

                                                                                     

                                                                          

                 

                                                         

                                                                       

                                                                        

                                                                        

                                                                  

                 

                                                                        

                                                                      

                                         

                 

                                                                            

                                                                         

                                                                         

                                                                     

                                                           

                if i0 in constrained_unbacked_symbols:

                    continue                              



                if i0 in shape_env.size_like:

                    if export:

                        graph.call_function(

                            torch.ops.aten.sym_constrain_range_for_size.default,

                            (expr_to_proxy[i0].node,),

                        )

                    else:

                        graph.call_function(

                            torch._check_is_size, (expr_to_proxy[i0].node,)

                        )



                vr = shape_env.var_to_range[i0]

                if vr.is_int and vr.upper == sys.maxsize - 1:

                                                                                 

                                                       

                    vr = ValueRanges(vr.lower, int_oo)

                if not shape_env._default_unspecified_value_range().issubset(vr):

                                                                        

                                                                 

                                                                      

                                                               

                    def convert(s):

                        if s in (int_oo, -int_oo):

                            return None

                        try:

                            return int(s)

                        except TypeError:

                            return None



                    if (

                        expr_to_proxy[i0].node.target

                        != cast_symbool_to_symint_guardless

                    ):

                                                                                                     

                                                                                       



                        with _set_node_metadata_hook(

                            gm,

                            functools.partial(

                                _node_metadata_hook,

                                stack_trace=node.meta.get("stack_trace"),

                                nn_module_stack=node.meta.get("nn_module_stack"),

                            ),

                        ):

                            if (min_val := convert(vr.lower)) is not None:

                                ge = _sympy_interp(expr_to_proxy, i0 >= min_val).node

                                graph.call_function(

                                    torch.ops.aten._assert_scalar.default,

                                    (

                                        ge,

                                        f"Runtime assertion failed for expression {i0 >= min_val} on node '{ge}'",

                                    ),

                                )

                                added_asserts.add(i0 >= min_val)

                            if (max_val := convert(vr.upper)) is not None:

                                le = _sympy_interp(expr_to_proxy, i0 <= max_val).node

                                graph.call_function(

                                    torch.ops.aten._assert_scalar.default,

                                    (

                                        le,

                                        f"Runtime assertion failed for expression {i0 <= max_val} on node '{le}'",

                                    ),

                                )

                                added_asserts.add(i0 <= max_val)



                constrained_unbacked_symbols.add(i0)

                add_runtime_asserts(ras)



                                   

    for expr, proxy in expr_to_proxy.items():

        if (

            isinstance(expr, sympy.Symbol)

            and proxy.node.op != "placeholder"                            

            and not proxy.node.users

        ):

            log.debug("deleting unused reified symbol for %s", expr)

            gm.graph.erase_node(proxy.node)

