                          



import abc



import torch

import torch.utils._pytree as pytree

from torch._C import DispatchKey

from torch._dispatch.python import suspend_functionalization

from torch._higher_order_ops.auto_functionalize import FunctionalCallableWithEpilogue

from torch._higher_order_ops.utils import (

    check_input_alias_and_mutation_return_outputs,

    HopInstance,

    materialize_as_graph,

    reenter_make_fx,

)

from torch._ops import HigherOrderOperator

from torch._subclasses import FakeTensorMode

from torch._subclasses.functional_tensor import disable_functional_mode

from torch.fx.experimental.proxy_tensor import (

    disable_proxy_modes_tracing,

    ProxyTorchDispatchMode,

    track_tensor_tree,

)





class BaseHOP(HigherOrderOperator, abc.ABC):

    



    def __init__(self, hop_name) -> None:

        super().__init__(hop_name)



                                  

                                                                               

        self.py_autograd_impl(self._call_Autograd)

        self.py_functionalize_impl(self._call_Functionalize)

        self.py_impl(ProxyTorchDispatchMode)(self._call_ProxyTorchDispatchMode)

        self.py_impl(FakeTensorMode)(self._call_FakeTensorMode)

        self.py_impl(DispatchKey.CompositeExplicitAutograd)(

            self._call_CompositeExplicitAutograd

        )



    def __call__(self, subgraph, *operands, **kwargs):

        if not isinstance(

            subgraph,

            (

                torch.fx.GraphModule,

                FunctionWithNoFreeVars,

                FunctionalCallableWithEpilogue,

            ),

        ):

            raise RuntimeError(

                f"{self._name}: when calling this API without torch.compile, "

                f"we require that the subgraph be a torch.fx.GraphModule (or "

                f"a function we know doesn't have free variables)."

            )

        return super().__call__(subgraph, *operands, **kwargs)



    def _call_Autograd(self, subgraph, *operands, **kwargs):

        if isinstance(subgraph, torch.fx.GraphModule):

            pass



                                                                                

                                                                          

        return BaseHOPFunction.apply(self, subgraph, kwargs, *operands)



    def _call_CompositeExplicitAutograd(self, subgraph, *operands, **kwargs):

        from torch.utils._python_dispatch import _get_current_dispatch_mode



        mode = _get_current_dispatch_mode()

        assert mode is None, "Mode should never be enabled for CPU/CUDA key"

        return subgraph(*operands)



    def _call_ProxyTorchDispatchMode(self, proxy_mode, subgraph, *operands, **kwargs):

        traced_graph = reenter_make_fx(subgraph)(*operands)

        assert isinstance(proxy_mode.tracer, torch.fx.Tracer)

        qualname = proxy_mode.tracer.get_fresh_qualname("subgraph")

        proxy_mode.tracer.root.register_module(qualname, traced_graph)



        node_args = (traced_graph, *operands)

        proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, node_args)                              

        proxy_kwargs = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, kwargs)                              

        out_proxy = proxy_mode.tracer.create_proxy(

            "call_function", self, proxy_args, proxy_kwargs

        )



        out = self(subgraph, *operands, **kwargs)

        return track_tensor_tree(

            out,

            out_proxy,

            constant=None,

            tracer=proxy_mode.tracer,                          

        )



    def _call_FakeTensorMode(self, mode, subgraph, *operands, **kwargs):

                                                                                  

        with mode:

            return subgraph(*operands)



                                           

                                                                                                       

                                                                                                      

                                                                                            

                                                                                                             

                                    

     

                                                                                                              

                  

                                                                                                      

                                       

                                                                                                               

                                                                                                   

                                                                                                          

                                              

                                                                                                                 

                                                                              

                                                                                                               

    def _call_Functionalize(self, ctx, subgraph, *operands, **kwargs):

        from torch._higher_order_ops.auto_functionalize import (

            can_auto_functionalize,

            do_auto_functionalize_v2,

        )



                                                                         

                                        

        if self is not torch.ops.higher_order.invoke_quant_packed:

            hop_instance = HopInstance.create(self, subgraph, *operands, **kwargs)

            if can_auto_functionalize(hop_instance):

                return do_auto_functionalize_v2(

                    ctx.mode, hop_instance, (subgraph, *operands), kwargs

                )



        unwrapped_operands = ctx.unwrap_tensors(operands)

        with ctx.redispatch_to_next():

                                                                                    

                                                                              

            functionalized_subgraph = FunctionWithNoFreeVars(

                ctx.functionalize(subgraph)

            )

            out = self(functionalized_subgraph, *unwrapped_operands, **kwargs)

        return ctx.wrap_tensors(out)



    def gen_schema(self, subgraph, *operands, **kwargs):

        from .schema import HopSchemaGenerator



        if not isinstance(subgraph, torch.fx.GraphModule):

            subgraph = materialize_as_graph(subgraph, operands)



        fake_args = [

            ph.meta["example_value"] if "example_value" in ph.meta else ph.meta["val"]

            for ph in subgraph.graph.find_nodes(op="placeholder")

        ]

        (

            inp_inp_alias,

            inp_out_alias,

            out_out_alias,

            mutated_inp_idx,

            output,

        ) = check_input_alias_and_mutation_return_outputs(subgraph, fake_args)



        if not (

            len(inp_inp_alias) == 0

            and len(inp_out_alias) == 0

            and len(out_out_alias) == 0

        ):

                                            

                                                                                            

            import warnings



            warnings.warn(

                "Aliasing is not supported for HOP subgraph.\n"

                f"{subgraph.print_readable(print_output=False)}\n"

                f"Alias info: inp-inp alias: {inp_inp_alias}, inp-out alias: {inp_out_alias}, out-out alias{out_out_alias}"

                f"This may lead to silent incorrectness."

            )



        schema_gen = HopSchemaGenerator(self)

        schema_gen.add_arg("subgraph", subgraph)

        for idx, arg in enumerate(operands):

            schema_gen.add_arg(f"arg{idx}", arg, is_mutated=idx in mutated_inp_idx)



        for name, arg in kwargs.items():

            schema_gen.add_arg(name, arg, default_value=arg, kw_only=True)



        for out in output:

            schema_gen.add_output(out)



        return schema_gen.gen_schema()





class BaseHOPFunction(torch.autograd.Function):

    @staticmethod

    def forward(ctx, hop, subgraph, kwargs, *operands):

        ctx.hop = hop

        ctx.operands = operands

        ctx.subgraph = subgraph

        ctx.kwargs = kwargs



        with torch._C._AutoDispatchBelowAutograd():

            return hop(subgraph, *operands, **kwargs)



    @staticmethod

    def backward(ctx, *grad_outputs):

        subgraph = ctx.subgraph

        operands = ctx.operands

        kwargs = ctx.kwargs



                                                                          

        with (

            suspend_functionalization(),

            disable_functional_mode(),

            torch.enable_grad(),

        ):

            with disable_proxy_modes_tracing():

                from .invoke_subgraph import create_fw_bw_graph

                from .utils import _from_fun



                fw_inputs = pytree.tree_map(_from_fun, operands)

                (

                    _,

                    joint_graph,

                    _,

                ) = create_fw_bw_graph(subgraph, fw_inputs, grad_outputs)



                                                               

                                       

        def bwd_fn(*args):

            operands = args[: -len(grad_outputs)]

            grad_outs = args[-len(grad_outputs) :]

            result = joint_graph(*operands, *grad_outs)

            grad_inputs = result[: -len(grad_outputs)]

            return grad_inputs



        return (

            None,

            None,

            None,

            *ctx.hop(

                FunctionWithNoFreeVars(bwd_fn), *operands, *grad_outputs, **kwargs

            ),

        )





class FunctionWithNoFreeVars:

    def __init__(self, fn):

        self.fn = fn



    def __call__(self, *args, **kwargs):

        return self.fn(*args, **kwargs)

