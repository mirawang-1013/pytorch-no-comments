                          



import contextlib

from contextlib import nullcontext

from dataclasses import dataclass, field

from typing import Any, Callable, Optional, Union



import torch

import torch.utils._pytree as pytree

from torch._C import DispatchKey

from torch._dispatch.python import suspend_functionalization

from torch._higher_order_ops.utils import (

    _from_fun,

    _maybe_reenter_make_fx,

    _set_compilation_env,

    clone_outputs_aliasing_inputs,

    FunctionalizeCtxWrapper,

    get_dummy_aot_autograd_config,

    HopInstance,

    prepare_fw_with_masks,

    reenter_make_fx,

    register_fake,

    save_tensors_and_symints_for_backward,

    saved_tensors_and_symints,

)

from torch._ops import HigherOrderOperator

from torch._subclasses.functional_tensor import disable_functional_mode

from torch.fx.experimental.proxy_tensor import (

    _temp_remove_metadata_torch_function_mode,

    _temp_remove_pre_dispatch_torch_function_mode,

    disable_proxy_modes_tracing,

    ProxyTorchDispatchMode,

    track_tensor_tree,

)

from torch.fx.graph_module import GraphModule

from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts





invoke_subgraph_counter = 0





                                                                               

                                                                   

                           

@dataclass

class OutputMetadata:

    num_fw_outs: Optional[int] = None

    indexes_with_none: set[int] = field(default_factory=set)

    indexes_with_no_grad: set[int] = field(default_factory=set)





class InvokeSubgraphHOP(HigherOrderOperator):

    def __init__(self) -> None:

                                                                              

                                                   

        super().__init__("invoke_subgraph", cacheable=True)

                                                                            

                                                                           

                           

        self.subgraph_indexes = [

            0,

        ]



                                                                      

                                                               

    def __call__(

        self,

        subgraph: Union[GraphModule, FunctionalizeCtxWrapper],

        identifier: Optional[str],

        *operands,

    ):

        assert identifier is None or isinstance(identifier, str), (

            "identifier must be a None or a string"

        )



        assert all(

            isinstance(o, (torch.Tensor, int, torch.SymInt, torch.Generator))

            for o in operands

        ), (

            f"invoke_subgraph operands must be a list of tensors/ints/SymInts/Generator {operands}"

        )



        return super().__call__(subgraph, identifier, *operands)



    def gen_schema(self, subgraph, identifier, *operands):

        from torch._higher_order_ops.schema import HopSchemaGenerator

        from torch._higher_order_ops.utils import (

            check_input_alias_and_mutation_return_outputs,

            materialize_as_graph,

        )



        gm: torch.fx.GraphModule = (

            subgraph

            if isinstance(subgraph, torch.fx.GraphModule)

            else materialize_as_graph(subgraph, operands)

        )



        schema_gen = HopSchemaGenerator(self)

        schema_gen.add_arg("subgraph", gm)

        schema_gen.add_arg("identifier", identifier)

        (

            _,

            _,

            _,

            mutated_inputs,

            outputs,

        ) = check_input_alias_and_mutation_return_outputs(gm, operands)

        for idx, arg in enumerate(operands):

            schema_gen.add_arg(f"arg{idx}", arg, is_mutated=idx in mutated_inputs)

        for out in outputs:

            schema_gen.add_output(out)



        return schema_gen.gen_schema()





invoke_subgraph = InvokeSubgraphHOP()





def invoke_subgraph_placeholder(func, *args, **kwargs):

    if torch.compiler.is_dynamo_compiling():

                                                                               

        raise RuntimeError("invoke_subgraph should not be called directly in Dynamo")



    if torch.compiler.is_compiling():

                                                                           

        from torch._dynamo.backends.debugging import (

            make_eager_backend_with_torch_function_mode,

        )



        def _invoke_subgraph_placeholder_wrapper(func, args):

            return invoke_subgraph_placeholder(func, *args)



        with (

            _set_compilation_env(),

            torch._dynamo.utils.disable_cache_limit(),

            _temp_remove_pre_dispatch_torch_function_mode(),

        ):

            with _temp_remove_metadata_torch_function_mode() as metadata_mode:

                if metadata_mode:

                    backend: Union[str, Callable[..., Any]] = (

                        make_eager_backend_with_torch_function_mode(metadata_mode)

                    )

                else:

                    backend = "eager"



                return torch.compile(

                    _invoke_subgraph_placeholder_wrapper,

                    backend=backend,

                    fullgraph=True,

                )(func, args)



    return func(*args, **kwargs)





def mark_compile_region(fn=None):

    



    def wrap(func):

        def inner(*args, **kwargs):

                                                                        

            inner_func = func

            while hasattr(inner_func, "__marked_compile_region_fn__"):

                inner_func = inner_func.__marked_compile_region_fn__

            return invoke_subgraph_placeholder(inner_func, *args, **kwargs)



        inner.__marked_compile_region_fn__ = func                              



        return inner



    if fn:

        return wrap(fn)

    else:

        return wrap





def get_invoke_subgraph_cache():

    cache = None

    if tracing_ctx := torch._guards.TracingContext.try_get():

        cache = tracing_ctx.hop_dispatch_set_cache.get_cache(invoke_subgraph)

    return cache





                                                                                     

def trace_joint_graph(fn, fw_inputs, fw_outputs):

    

    from torch._functorch.aot_autograd import create_joint



    dummy_aot_config = get_dummy_aot_autograd_config()



                                                                                

                                        

                                               

                                             

                                                                               

                                                                          

             

    def joint_fn(*primals_and_tangents):

        primals = primals_and_tangents[: len(fw_inputs)]

        tangents = primals_and_tangents[len(fw_inputs) :]



        fw_outs, grads = create_joint(

            prepare_fw_with_masks(fn), aot_config=dummy_aot_config

        )(primals, tangents)



        maybe_clone = clone_outputs_aliasing_inputs(primals_and_tangents)



                                                                        

                                                

        return pytree.tree_map(maybe_clone, tuple(grads + list(fw_outs)))



    primals = list(fw_inputs)

                                                                               

                                                                   

    tangents = [_from_fun(out) for out in fw_outputs]



    joint_operands = primals + tangents



    return _maybe_reenter_make_fx(joint_fn)(*joint_operands)





                                                                                     

def create_fw_bw_graph(subgraph, operands, grad_outputs=None):

    with suspend_functionalization(), disable_functional_mode():

        with disable_proxy_modes_tracing():

                                                                        

            fw_inputs = pytree.tree_map(_from_fun, operands)



            from torch._guards import detect_fake_mode



            fake_mode = detect_fake_mode(fw_inputs)

            context = (

                nullcontext()

                if fake_mode is None or fake_mode.shape_env is None

                else fake_mode.shape_env.ignore_fresh_unbacked_symbols()

            )



            with context:

                fw_outs = pytree.tree_map(_from_fun, subgraph(*fw_inputs))



            num_fw_outs = len(fw_outs)



                                                                              

                                                                               

                                                                            

                                                                             

                                                     

            output_metadata = OutputMetadata()



            output_metadata.num_fw_outs = num_fw_outs

            for idx, fw_out in enumerate(fw_outs):

                if fw_out is None:

                    output_metadata.indexes_with_none.add(idx)

                elif not fw_out.requires_grad:

                    output_metadata.indexes_with_no_grad.add(idx)



            if grad_outputs is None:

                                                                                

                                          

                                                                             

                                                                                   

                                                                                   

                                 

                grad_outputs = fw_outs

                grad_outputs = [grad for grad in grad_outputs if grad is not None]

                grad_outputs = [grad for grad in grad_outputs if grad.requires_grad]



                                                                              

                                                                            

                                                                           

                          

                grad_outputs = [grad.contiguous() for grad in grad_outputs]



            if any(

                not isinstance(out, torch.Tensor)

                for out in grad_outputs

                if out is not None

            ):

                raise RuntimeError(

                    "Expect outputs of invoke_subgraph to only contains tensors or None. "

                    f"Got types {[type(out) for out in grad_outputs]}."

                )



                                        

            fw_graph = _maybe_reenter_make_fx(subgraph)(*fw_inputs)



                                                                  

            bw_graph = trace_joint_graph(

                subgraph,

                fw_inputs,

                grad_outputs,

            )

            return fw_graph, bw_graph, output_metadata





def get_output_metadata(subgraph, *operands):

    with suspend_functionalization(), disable_functional_mode():

        with disable_proxy_modes_tracing():

                                                                        

            fw_inputs = pytree.tree_map(_from_fun, operands)



            from torch._guards import detect_fake_mode



            fake_mode = detect_fake_mode(fw_inputs)

            context = (

                nullcontext()

                if fake_mode is None or fake_mode.shape_env is None

                else fake_mode.shape_env.ignore_fresh_unbacked_symbols()

            )



            with context:

                fw_outs = pytree.tree_map(_from_fun, subgraph(*fw_inputs))



            num_fw_outs = len(fw_outs)



                                                                              

                                                                               

                                                                            

                                                                             

                                                     

            output_metadata = OutputMetadata()



            output_metadata.num_fw_outs = num_fw_outs

            for idx, fw_out in enumerate(fw_outs):

                if fw_out is None:

                    output_metadata.indexes_with_none.add(idx)

                elif not fw_out.requires_grad:

                    output_metadata.indexes_with_no_grad.add(idx)

            return output_metadata





def trace_joint_graph_as_bwd(

    subgraph, num_primals, joint_operands, include_key_set, exclude_key_set

):

    

    from torch._functorch.aot_autograd import create_joint



    dummy_aot_config = get_dummy_aot_autograd_config()



    if isinstance(subgraph, torch.fx.GraphModule):



        def graph_with_interpreter(*args):

                                                                                      

            with torch.fx.traceback.preserve_node_meta():

                return torch.fx.Interpreter(subgraph).run(*args)



        fn = graph_with_interpreter

    else:

        fn = subgraph



                                                                                

                                        

                                               

                                             

                                                                               

                                                                          

             

    def joint_fn(*primals_and_tangents):

        primals = primals_and_tangents[:num_primals]

        tangents = primals_and_tangents[num_primals:]



        fw_outs, grads = create_joint(

            prepare_fw_with_masks(fn), aot_config=dummy_aot_config

        )(primals, tangents)



        maybe_clone = clone_outputs_aliasing_inputs(primals_and_tangents)



                                                                        

                                                

        return pytree.tree_map(maybe_clone, tuple(grads + list(fw_outs)))



    with suspend_functionalization(), disable_functional_mode():

        with disable_proxy_modes_tracing():

            joint_operands = [_from_fun(arg) for arg in joint_operands]

            with contextlib.ExitStack() as stack:

                stack.enter_context(

                    torch._C._ForceDispatchKeyGuard(include_key_set, exclude_key_set),

                )

                with torch.enable_grad():

                    return _maybe_reenter_make_fx(joint_fn)(*joint_operands)





class InvokeSubgraphAutogradOp(torch.autograd.Function):

    



    @staticmethod

    def forward(

        ctx,

        subgraph,

        identifier,

        output_metadata,

        *operands,

    ):

                                                                              

                                                                            

                                                                           

        ctx._subgraph = subgraph

        ctx._identifier = identifier

        ctx._output_metadata = output_metadata

                                                                        

                                   

        ctx._fw_include_key_set = torch._C._dispatch_tls_local_include_set()

        ctx._fw_exclude_key_set = torch._C._dispatch_tls_local_exclude_set()



        save_tensors_and_symints_for_backward(ctx, operands)



        with torch._C._AutoDispatchBelowAutograd():

            out = invoke_subgraph(

                subgraph,

                f"fw_{identifier}",

                *operands,

            )



                                                 

        for idx, o in enumerate(out):

            if o is None:

                assert idx in output_metadata.indexes_with_none



        return out



    @staticmethod

    def backward(

        ctx,

        *grad_outs,

    ):

        from torch._dynamo.utils import dynamo_timed



        subgraph = ctx._subgraph

        identifier = ctx._identifier

        output_metadata = ctx._output_metadata

        primals = saved_tensors_and_symints(ctx)



                                                                         

                                                                   

        filtered_grad_outs = []

        for idx, o in enumerate(grad_outs):

            if o is None:

                assert idx in output_metadata.indexes_with_none

            elif idx in output_metadata.indexes_with_no_grad:

                                                                              

                                                                               

                pass

            else:

                filtered_grad_outs.append(o)

        filtered_grad_outs = tuple(filtered_grad_outs)



                                                                        

                                                                         

                                                                            

                                                    

        from torch._guards import detect_fake_mode

        from torch._subclasses._fake_tensor_utils import _CacheKeyState

        from torch._subclasses.fake_tensor import extract_tensor_metadata



        fake_mode = detect_fake_mode(primals + filtered_grad_outs)

        assert fake_mode is not None, "fake_mode should be enabled for HOPs"

        state = _CacheKeyState(fake_mode.shape_env)



        tangent_metadata: list[object] = []

        for tangent in filtered_grad_outs:

            metadata = extract_tensor_metadata(tangent)

            metadata._flatten_into(tangent_metadata, fake_mode, state)

        tangent_metadata = tuple(tangent_metadata)



                                                                              

                                                                                

                               

        primals_and_tangents = primals + filtered_grad_outs



                                                           

        bw_graph = None

        suffix = None

        invoke_subgraph_cache = get_invoke_subgraph_cache()

        cache_hit = False

        if invoke_subgraph_cache:

            bw_graph, suffix = invoke_subgraph_cache.get_lazy_bwd_entry(

                identifier, tangent_metadata

            )

            cache_hit = bw_graph is not None



        if bw_graph is None:

            assert suffix is None

            with dynamo_timed(

                "invoke_subgraph_trace_joint_graph", log_pt2_compile_event=True

            ):

                bw_graph = trace_joint_graph_as_bwd(

                    subgraph,

                    len(primals),

                    primals_and_tangents,

                    ctx._fw_include_key_set,

                    ctx._fw_exclude_key_set,

                )



        if invoke_subgraph_cache and not cache_hit:

            suffix = invoke_subgraph_cache.add_lazy_bwd_entry(

                identifier, tangent_metadata, bw_graph

            )



        grads = invoke_subgraph(

            bw_graph, f"bw_{identifier}_{suffix}", *primals_and_tangents

        )[: -output_metadata.num_fw_outs]

        return None, None, None, *grads





@invoke_subgraph.py_autograd_impl

def _(subgraph, identifier, *operands):

                                                   

    invoke_subgraph_cache = get_invoke_subgraph_cache()

    if invoke_subgraph_cache:

        if saved_autograd_fn := invoke_subgraph_cache.get_autograd_key_entry(

            identifier

        ):

            return saved_autograd_fn(*operands)



    output_metadata = get_output_metadata(subgraph, *operands)



    def autograd_fn_callable(*args):

        return InvokeSubgraphAutogradOp.apply(

            subgraph, identifier, output_metadata, *args

        )



                                                              

    if invoke_subgraph_cache:

        invoke_subgraph_cache.add_autograd_key_entry(identifier, autograd_fn_callable)



    return autograd_fn_callable(*operands)





@invoke_subgraph.py_impl(DispatchKey.CompositeExplicitAutograd)

def _(subgraph, identifier, *operands):

    from torch.utils._python_dispatch import _get_current_dispatch_mode



    mode = _get_current_dispatch_mode()

    assert mode is None, "Mode should never be enabled for CPU/CUDA key"

    return subgraph(*operands)





@invoke_subgraph.py_functionalize_impl

def _(ctx, subgraph, identifier, *operands):

    from torch._higher_order_ops.auto_functionalize import (

        can_auto_functionalize,

        do_auto_functionalize_v2,

    )



    unwrapped_operands = ctx.unwrap_tensors(operands)

    hop_instance = HopInstance.create(invoke_subgraph, subgraph, identifier, *operands)

    if can_auto_functionalize(hop_instance):

                                                              

                                                                                      

                                                                           

         

                                                                                       

                                                                                    

                                                                                    

                                     

        assert isinstance(identifier, str), identifier

        return do_auto_functionalize_v2(

            ctx.mode,

            hop_instance,

            (subgraph, "auto_functionalized_" + identifier, *operands),

            {},

        )



    with ctx.redispatch_to_next():

                                                                             

                                                                              

                                                                        

        functionalized_subgraph = FunctionalizeCtxWrapper(ctx, subgraph)

        out = invoke_subgraph(functionalized_subgraph, identifier, *unwrapped_operands)

    return ctx.wrap_tensors(out)





                                                                                  

@register_fake(invoke_subgraph)

def _(subgraph, identifier, *operands):

    from torch._dynamo.utils import dynamo_timed



    with dynamo_timed("invoke_subgraph_fake_tensor", log_pt2_compile_event=True):

        return subgraph(*operands)





@invoke_subgraph.py_impl(ProxyTorchDispatchMode)

def _(proxy_mode: ProxyTorchDispatchMode, subgraph, identifier, *operands):

                                                   

    graph = None

    invoke_subgraph_cache = get_invoke_subgraph_cache()

    if invoke_subgraph_cache:

        graph = invoke_subgraph_cache.get_proxy_dispatch_entry(identifier)



    if graph is None:

        from torch._dynamo.utils import dynamo_timed



        with dynamo_timed("invoke_subgraph_proxy_tensor", log_pt2_compile_event=True):

            graph = reenter_make_fx(subgraph)(*operands)



        from torch._guards import detect_fake_mode



        fake_mode = detect_fake_mode(operands)

        assert fake_mode is not None and fake_mode.shape_env is not None

        insert_deferred_runtime_asserts(

            graph,

            fake_mode.shape_env,

            "invoke_subgraph_proxy_torch_dispatch_mode",

            export=True,

        )

        graph.recompile()



        assert isinstance(proxy_mode.tracer, torch.fx.Tracer)

        if invoke_subgraph_cache:

            invoke_subgraph_cache.add_proxy_dispatch_entry(identifier, graph)



    node_args = (graph, identifier, *operands)



    def _unwrap_proxy(arg):

        if isinstance(arg, torch.fx.GraphModule):

                                                                     

                                                                                                        

                                                                                                           

             

                                                                                                    

                                                                                                       

                                                                                                                           

                                                                                                                       

                                                                                                                       

                                                                                           

                                                                                                            

             

                                                                                                                     

                                                                         

            registered_before = False

            for (

                _,

                submod,

            ) in proxy_mode.tracer.root.named_modules():                            

                if arg is submod:

                    registered_before = True



            if not registered_before:

                qualname = proxy_mode.tracer.get_fresh_qualname("repeated_subgraph")                            

                proxy_mode.tracer.root.register_module(qualname, arg)                            

        return proxy_mode.tracer.unwrap_proxy(arg)                            



    proxy_args = pytree.tree_map(_unwrap_proxy, node_args)                            

    out_proxy = proxy_mode.tracer.create_proxy(

        "call_function", invoke_subgraph, proxy_args, {}

    )



    example_out = invoke_subgraph(graph, identifier, *operands)

    return track_tensor_tree(

        example_out, out_proxy, constant=None, tracer=proxy_mode.tracer

    )

