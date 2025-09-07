from __future__ import annotations



import logging

import os

from typing import Any, Union



from sympy import Integer, Number, Symbol

from sympy.logic.boolalg import BooleanAtom



import torch

import torch.fx as fx

from torch._dynamo.exc import TensorifyScalarRestartAnalysis

from torch._dynamo.symbolic_convert import TensorifyState

from torch._dynamo.utils import get_metrics_context

from torch._prims_common import get_computation_dtype

from torch._subclasses import fake_tensor                

from torch._subclasses.fake_tensor import FakeTensor

from torch._utils_internal import justknobs_check

from torch.fx._utils import lazy_format_graph_code

from torch.fx.experimental.symbolic_shapes import (                

    guard_scalar,

    has_free_symbols,

    ShapeEnv,

)

from torch.fx.graph_module import GraphModule                



                

from torch.fx.passes.runtime_assert import _get_sym_val

from torch.fx.proxy import MetaProxy

from torch.utils._sympy.interp import _run_sympy_handler, sympy_interp

from torch.utils._sympy.reference import TensorReferenceAnalysis

from torch.utils._sympy.symbol import symbol_is_type, SymT





__all__: list[str] = []



log = logging.getLogger(__name__)

graph_code_log = torch._logging.getArtifactLogger(__name__, "graph_code_verbose")



                                                                           

                                                                          

                                                                             

                                                                        

                                                                         

                                                                            

                                     

 

                                                                             

                                                                             

                           

 

                                                                                    

                                                                                

                                                                                 

                                                       

 

                                                                                        

                                                                               

                                                                               

                                                                                

 

                                                                             

                                                                            

                                                                           

                                                                            

                                                                         

                                                                            

                                                                           

                                                                              

                                                                           

 

                   

 

                                                                      

                                                                                   

 

                                                                            





SUPPORTED_OPS = {

    torch.ops.aten.mul.Tensor: torch.ops.aten.mul.Tensor,

    torch.ops.aten.add.Tensor: torch.ops.aten.add.Tensor,

    torch.ops.aten.sub.Tensor: torch.ops.aten.sub.Tensor,

    torch.ops.aten.div.Tensor: torch.ops.aten.div.Tensor,

    torch.ops.aten.gt.Scalar: torch.ops.aten.gt.Tensor,

    torch.ops.aten.lt.Scalar: torch.ops.aten.lt.Tensor,

    torch.ops.aten.ge.Scalar: torch.ops.aten.ge.Tensor,

    torch.ops.aten.le.Scalar: torch.ops.aten.le.Tensor,

    torch.ops.aten.eq.Scalar: torch.ops.aten.eq.Tensor,

    torch.ops.aten.ne.Scalar: torch.ops.aten.ne.Tensor,

}





@torch.fx._compatibility.compatibility(is_backward_compatible=False)

def tensorify_python_scalars(

    gm: GraphModule, shape_env: ShapeEnv, fake_mode: fake_tensor.FakeTensorMode

) -> None:

    

    import sympy



    knob = True

    if (env := os.getenv("TENSORIFY_PYTHON_SCALARS")) is not None:

        if env in ("0", "FALSE"):

            knob = False

    else:

        knob = justknobs_check("pytorch/compiler:tensorify_python_scalars")

    if not knob:

        return None



    graph = gm.graph

    tracer = fx.proxy.GraphAppendingTracer(graph)

    expr_to_sym_proxy: dict[sympy.Expr, MetaProxy] = {}

    expr_to_tensor_proxy: dict[sympy.Expr, MetaProxy] = {}

    tensorified_symbols: set[sympy.Symbol] = set()

    should_restart = False



    first_non_placeholder = None

    placeholders = set()

    for node in graph.nodes:

        if node.op != "placeholder":

            first_non_placeholder = node

            break

        else:

            placeholders.add(node)



    Analysis = TensorReferenceAnalysis



    def _sympy_interp(expr: sympy.Expr) -> MetaProxy:

                                                                    

                                        



                   

        if isinstance(expr, Symbol) and expr not in expr_to_tensor_proxy:

                                                                            

                                             

            expr_to_tensor_proxy[expr] = torch.ops.aten.scalar_tensor.default(

                expr_to_sym_proxy[expr]

            )



                                  

        if isinstance(expr, (Integer, Number, BooleanAtom)):

            dtype = None

            c: Union[bool, int, float]

            if isinstance(expr, BooleanAtom):

                dtype = torch.bool

                c = bool(expr)

            elif isinstance(expr, sympy.Integer):

                dtype = torch.int64

                c = int(expr)

            elif isinstance(expr, sympy.Number):

                dtype = torch.float64

                c = float(expr)



            node = graph.call_function(

                torch.ops.aten.scalar_tensor.default, (c,), {"dtype": dtype}

            )

            with fake_mode:

                node.meta["val"] = torch.ops.aten.scalar_tensor.default(c, dtype=dtype)

            expr_to_tensor_proxy[expr] = MetaProxy(

                node,

                tracer=tracer,

                fake_mode=fake_mode,

            )



        if expr in expr_to_tensor_proxy:

            return expr_to_tensor_proxy[expr]



                     

        if isinstance(expr, Symbol):

            return sympy_interp(Analysis, expr_to_tensor_proxy, expr)                          



                                                  

        expr_to_tensor_proxy[expr] = _run_sympy_handler(

            Analysis,

            [_sympy_interp(arg) for arg in expr.args],                          

            expr,

        )



        return expr_to_tensor_proxy[expr]



    failed_tensorify_ops: set[str] = set()

    nodes = list(graph.nodes)

    for i, node in enumerate(nodes[:-1]):

        with graph.inserting_before(

            nodes[i + 1] if node not in placeholders else first_non_placeholder

        ):

                                                          

            if (

                node is not None

                and node.op == "call_function"

                and node.target is torch.ops.aten._local_scalar_dense.default

            ):

                dtype = node.args[0].meta["val"].dtype

                if not dtype.is_floating_point:

                    continue



                assert isinstance(node.args[0], fx.Node), node.args[0]



                s = node.meta["val"].node.expr

                expr_to_tensor_proxy[s] = MetaProxy(

                    node.args[0], tracer=tracer, fake_mode=fake_mode

                )

                                                                                     

                expr_to_tensor_proxy[s] = torch.ops.prims.convert_element_type.default(

                    expr_to_tensor_proxy[s], torch.float64

                )

                expr_to_sym_proxy[s] = MetaProxy(

                    node, tracer=tracer, fake_mode=fake_mode

                )

            elif (sym_expr := _get_sym_val(node)) is not None:

                if sym_expr not in expr_to_sym_proxy and not isinstance(

                    sym_expr, (sympy.Number, sympy.logic.boolalg.BooleanAtom)

                ):

                    expr_to_sym_proxy[sym_expr] = MetaProxy(

                        node, tracer=tracer, fake_mode=fake_mode

                    )



                                                                      

                                                 

                                                                                                                                                                                                         

            val = node.meta.get("val")

            if isinstance(val, FakeTensor):

                for dim in val.shape:

                    if isinstance(dim, torch.SymInt):

                        for s in dim.node.expr.free_symbols:

                            name = str(s)

                            if symbol_is_type(

                                s, SymT.FLOAT

                            ) and not TensorifyState.should_specialize(name):

                                                                                 

                                                                                 

                                                                                 

                                                                                       

                                                

                                TensorifyState.specialize(name)

                                should_restart = True



                                           

            if node.op == "call_function" and (

                replacement_op := SUPPORTED_OPS.get(node.target)

            ):

                args: list[Any] = []

                transform = False

                compute_dtype = get_computation_dtype(node.meta["val"].dtype)



                for a in node.args:

                    if (

                        isinstance(a, fx.Node)

                        and "val" in a.meta

                        and isinstance(zf := a.meta["val"], torch.SymFloat)

                    ):

                        transform = True

                        try:

                            proxy = _sympy_interp(zf.node.expr)

                        except NotImplementedError:

                            transform = False

                            break



                                                                                                 

                        tensorified_symbols.add(a.meta["val"].node._expr)



                                                                                                  

                                                                                          

                                                  

                        if (

                            compute_dtype != torch.bool

                            and proxy.node.meta["val"].dtype != compute_dtype

                        ):

                            proxy = torch.ops.prims.convert_element_type.default(

                                proxy, compute_dtype

                            )



                        args.append(proxy)

                    elif isinstance(a, fx.Node):

                        args.append(MetaProxy(a, tracer=tracer, fake_mode=fake_mode))

                    else:

                        args.append(a)



                if transform:

                    replacement_proxy = replacement_op(*args)



                    if compute_dtype != node.meta["val"].dtype:

                        replacement_proxy = (

                            torch.ops.prims.convert_element_type.default(

                                replacement_proxy,

                                node.meta["val"].dtype,

                            )

                        )



                    node.replace_all_uses_with(replacement_proxy.node)

                    graph.erase_node(node)



                    metrics_context = get_metrics_context()

                    if metrics_context.in_progress():

                        metrics_context.set(

                            "tensorify_float_success", True, overwrite=True

                        )

            else:

                for a in node.args:

                    if (

                        isinstance(a, fx.Node)

                        and "val" in a.meta

                        and isinstance(zf := a.meta["val"], torch.SymFloat)

                    ):

                        failed_tensorify_ops.update(str(node.target))

                        log.info("Failed to tensorify %s", str(node.target))



                                                                          

                        

    for node in reversed(graph.nodes):

        if node.op == "output" or node.op == "placeholder":

            continue



        with graph.inserting_before(node):

            if len(node.users) == 0 and not node.is_impure():

                graph.erase_node(node)

                continue



            if isinstance(

                (val := node.meta.get("val")),

                (torch.SymFloat, torch.SymInt, torch.SymBool),

            ):

                if has_free_symbols(val.node.expr) and all(

                    symbol_is_type(s, SymT.FLOAT) for s in val.node.expr.free_symbols

                ):

                                                                                                

                                                      

                     

                                   

                                   

                                   

                     

                                                                           



                    node.replace_all_uses_with(guard_scalar(val))

                    graph.erase_node(node)



                                                                        

                                                                  

                                                                    

                                                                       

                                                                         

                                                           

    for k, v in shape_env.var_to_val.items():

        if symbol_is_type(k, SymT.FLOAT) and isinstance(v, sympy.core.numbers.Float):

            name = str(k)

            if (

                not TensorifyState.should_specialize(name)

                and k not in tensorified_symbols

            ):

                TensorifyState.specialize(name)

                should_restart = True



    if should_restart:

                                                                                          

                                                                                          

                                                                         

        metrics_context = get_metrics_context()

        if metrics_context.in_progress():

            metrics_context.set(

                "tensorify_float_failure", failed_tensorify_ops, overwrite=True

            )

            metrics_context.set("tensorify_float_success", True, overwrite=True)

        raise TensorifyScalarRestartAnalysis



    graph_code_log.debug(

        "%s", lazy_format_graph_code("tensorify_python_scalars", gm, colored=True)

    )

