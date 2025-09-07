                          

import contextlib

from typing import Any, Callable, Union



import torch

import torch.utils._pytree as pytree

from torch._C import DispatchKey

from torch._higher_order_ops.utils import (

    _maybe_run_with_interpreter,

    _set_compilation_env,

    autograd_not_implemented,

    check_input_alias_and_mutation_return_outputs,

    check_meta_consistency,

    reenter_make_fx,

    validate_subgraph_args_types,

)

from torch._ops import HigherOrderOperator

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.fx.experimental.proxy_tensor import (

    _temp_remove_metadata_torch_function_mode,

    disable_proxy_modes_tracing,

    ProxyTorchDispatchMode,

    track_tensor_tree,

)





class WhileLoopOp(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("while_loop")



    def __call__(

        self,

        cond_fn: Callable,

        body_fn: Callable,

        carried_inputs: tuple[Union[torch.Tensor, int, float, bool]],

        additional_inputs: tuple[Union[torch.Tensor, torch.SymInt, int], ...],

        /,

    ):

        if not isinstance(carried_inputs, (tuple, list)):

            raise RuntimeError(

                f"carried_inputs must be a tuple or list, got {type(carried_inputs)}"

            )

        if not isinstance(additional_inputs, (tuple, list)):

            raise RuntimeError(

                f"additional_inputs must be a tuple or list, got {type(additional_inputs)}"

            )



        validate_subgraph_args_types(carried_inputs)

        validate_subgraph_args_types(additional_inputs)

        return super().__call__(cond_fn, body_fn, carried_inputs, additional_inputs)



    def gen_schema(self, cond_fn, body_fn, carried_inputs, additional_inputs):

        from torch._higher_order_ops.schema import HopSchemaGenerator

        from torch._higher_order_ops.utils import materialize_as_graph



        all_inputs = carried_inputs + additional_inputs



        cond_gm: torch.fx.GraphModule = (

            cond_fn

            if isinstance(cond_fn, torch.fx.GraphModule)

            else materialize_as_graph(cond_fn, all_inputs)

        )

        body_gm: torch.fx.GraphModule = (

            body_fn

            if isinstance(body_fn, torch.fx.GraphModule)

            else materialize_as_graph(body_fn, all_inputs)

        )



        def _find_example_value(n, real_inp):

            if "val" in n.meta:

                return n.meta["val"]

            elif "example_value" in n.meta:

                return n.meta["example_value"]

            else:

                assert not isinstance(real_inp, torch.Tensor)

                return real_inp



        example_inputs = [

            _find_example_value(n, real_inp)

            for n, real_inp in zip(

                body_gm.graph.find_nodes(op="placeholder"),

                carried_inputs + additional_inputs,

            )

        ]



        (

            _,

            _,

            _,

            body_mutated_inputs,

            body_outputs,

        ) = check_input_alias_and_mutation_return_outputs(body_gm, example_inputs)



        (

            _,

            _,

            _,

            cond_mutated_inputs,

            _,

        ) = check_input_alias_and_mutation_return_outputs(cond_gm, example_inputs)



        mutated_inputs = set(body_mutated_inputs) | set(cond_mutated_inputs)



        schema_gen = HopSchemaGenerator(self)

        schema_gen.add_arg("cond_fn", cond_gm)

        schema_gen.add_arg("body_fn", body_gm)



        for idx, arg in enumerate(carried_inputs):

            schema_gen.add_arg(

                f"carried_input{idx}", arg, is_mutated=idx in mutated_inputs

            )



        for idx, arg in enumerate(additional_inputs):

            additional_idx = len(carried_inputs) + idx

            schema_gen.add_arg(

                f"additional_input{idx}",

                arg,

                is_mutated=additional_idx in mutated_inputs,

            )



        for out in body_outputs:

            schema_gen.add_output(out)



        schema_gen.add_schema_tree_spec(

            cond_fn, body_fn, carried_inputs, additional_inputs

        )

        return schema_gen.gen_schema()





while_loop_op = WhileLoopOp()





def while_loop(cond_fn, body_fn, carried_inputs):

    

    from torch._dynamo.backends.debugging import (

        make_eager_backend_with_torch_function_mode,

    )



                                                                                                      

                                                                                                             

    additional_inputs: tuple = ()



                                                                         

                                                                            

                                                                         

                                                                   

                                                                           

    flat_inputs, in_spec = pytree.tree_flatten((carried_inputs, additional_inputs))



    def flat_cond_fn(*flat_args):

        carried, additional = pytree.tree_unflatten(flat_args, in_spec)

        return cond_fn(*carried, *additional)



    def flat_body_fn(*flat_args):

        carried, additional = pytree.tree_unflatten(flat_args, in_spec)

        return body_fn(*carried, *additional)



    if torch.compiler.is_dynamo_compiling():

        return while_loop_op(flat_cond_fn, flat_body_fn, tuple(flat_inputs), tuple())



    def _validate_input(cond_fn, body_fn, carried_inputs):

        from torch._higher_order_ops.utils import validate_subgraph_args_types



        if not callable(cond_fn) or not callable(body_fn):

            raise RuntimeError("Expect cond_fn and body_fn to be callable.")



        validate_subgraph_args_types(flat_inputs)



        if not pytree.tree_all(

            lambda t: isinstance(t, (torch.Tensor, torch.SymInt, int)), carried_inputs

        ):

            raise RuntimeError(

                "Expect carried_inputs to be a tuple of possibly nested dict/list/tuple that only"

                f"consists of tensor or int leaves, but got {carried_inputs}."

            )



    _validate_input(cond_fn, body_fn, carried_inputs)



                                                               

                                                                               

    def _while_loop_op_wrapper(*args, **kwargs):

        return while_loop_op(*args, **kwargs)



    with _set_compilation_env(), torch._dynamo.utils.disable_cache_limit():

        with _temp_remove_metadata_torch_function_mode() as metadata_mode:

            with _temp_remove_metadata_torch_function_mode() as metadata_mode:

                if metadata_mode:

                    backend: Union[str, Callable[..., Any]] = (

                        make_eager_backend_with_torch_function_mode(metadata_mode)

                    )

                else:

                    backend = "eager"

                return torch.compile(

                    _while_loop_op_wrapper, backend=backend, fullgraph=True

                )(flat_cond_fn, flat_body_fn, tuple(flat_inputs), tuple())





@while_loop_op.py_impl(DispatchKey.CompositeExplicitAutograd)

def while_loop_dense(cond_fn, body_fn, carried_inputs, additional_inputs):

    carried_vals = carried_inputs



    def _validate_cond_output(pred):

        if (

            isinstance(pred, torch.Tensor)

            and pred.size() == torch.Size([])

            and pred.dtype == torch.bool

        ) or isinstance(pred, bool):

            return

        else:

            raise RuntimeError(

                f"cond_fn must return a boolean scalar tensor or a boolean but got {pred}"

            )



    if not isinstance(carried_inputs, (tuple, list)):

        raise RuntimeError(

            f"carried_inputs must be a tuple or list but got {type(carried_inputs)}"

        )



                                     

    should_loop = cond_fn(*carried_vals, *additional_inputs)

    _validate_cond_output(should_loop)



    if not should_loop:

        return tuple(

            val.clone() if isinstance(val, torch.Tensor) else val

            for val in carried_vals + additional_inputs

        )



    while should_loop:

        out = body_fn(*carried_vals, *additional_inputs)

        assert isinstance(out, tuple), (

            f"body_fn should return a tuple but got {type(out)}"

        )

        assert len(out) == len(carried_inputs), (

            "body_fn should return the same number of elements as carried_inputs"

        )

        carried_vals = out



        should_loop = cond_fn(*carried_vals, *additional_inputs)



    return carried_vals





while_loop_op.py_autograd_impl(

    autograd_not_implemented(while_loop_op, deferred_error=True)

)





def _find_or_create_fake_mode() -> FakeTensorMode:

    from torch.fx.experimental.symbolic_shapes import ShapeEnv



    fake_mode = torch._guards.detect_fake_mode()

    if fake_mode is None:

        fake_mode = FakeTensorMode(shape_env=ShapeEnv())



    return fake_mode





def _create_unbacked_symint(

    fake_mode: FakeTensorMode, ignore_fresh_unbacked_symbols: bool

) -> torch.SymInt:

    assert fake_mode is not None and fake_mode.shape_env is not None, (

        "Must provide a fake_mode with shape_env."

    )

    ctx = (

        contextlib.nullcontext()

        if not ignore_fresh_unbacked_symbols

        else fake_mode.shape_env.ignore_fresh_unbacked_symbols()

    )

    with ctx:

        return fake_mode.shape_env.create_unbacked_symint()





@while_loop_op.py_impl(ProxyTorchDispatchMode)

def while_loop_tracing(mode, cond_fn, body_fn, carried_inputs, additional_inputs):

    def _trace_while_loop(

        proxy_mode, while_loop_op, cond_fn, body_fn, carried_inputs, additional_inputs

    ):

                                                             

                                                                                              

                                                                                    

                                                                    

                                        

                                                                                 

                                                       

                                                                                                             

                                                                                                

                                                                                                               

                                                                                                    

                                                                                                                 

         

                                                                                                       

                                                                                                           

                                 



                                                                                                   

                                   



                                       

                                       

                 

                                                                

         

                                                                                                 

                                                                                                   

                                                     

         

                                                                          

                                                             

                                                                               

                                                                                                          

                                                                                                          

                                                                                                        

                                                                                                        

                                                                                                        

        fake_mode: FakeTensorMode = _find_or_create_fake_mode()



        def _unspecialize_carried_inputs(x):

            if isinstance(x, (int, torch.SymInt)):

                return _create_unbacked_symint(

                    fake_mode, ignore_fresh_unbacked_symbols=True

                )

                                                        

                                                                                                    

                                                                                                                                

                                                                                                              

                                                                               

                                                                                                     

                                                                                        

                                                                                     

                                                                                                              

                                                                               

            elif isinstance(x, torch.Tensor):

                x = x.clone()

                if hasattr(x, "constant") and x.constant is not None:

                    x.constant = None

            return x



        with disable_proxy_modes_tracing():

            unspecialized_carried_inputs = pytree.tree_map_only(

                (int, torch.SymInt, torch.Tensor),

                                                                                                   

                lambda x: _unspecialize_carried_inputs(x),

                carried_inputs,

            )



            def produce_graph(fn):

                cloned_carried_inputs = pytree.tree_map_only(

                    torch.Tensor, lambda x: x.clone(), unspecialized_carried_inputs

                )

                return reenter_make_fx(fn)(*cloned_carried_inputs, *additional_inputs)



            cond_graph = produce_graph(cond_fn)

            body_graph = produce_graph(body_fn)



        next_name = None

        i = 0

        while not next_name:

            candidate = f"while_loop_cond_graph_{i}"

            if hasattr(proxy_mode.tracer.root, candidate):

                i += 1

            else:

                next_name = candidate

        cond_graph_name = next_name

        body_graph_name = f"while_loop_body_graph_{i}"

        assert not hasattr(proxy_mode.tracer.root, body_graph_name)



        proxy_mode.tracer.root.register_module(cond_graph_name, cond_graph)

        proxy_mode.tracer.root.register_module(body_graph_name, body_graph)



        args = (cond_graph, body_graph, carried_inputs, additional_inputs)



        proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, args)



        out_proxy = proxy_mode.tracer.create_proxy(

            "call_function", while_loop_op, proxy_args, {}, name="while_loop"

        )



        out = while_loop_op(

            cond_graph, body_graph, unspecialized_carried_inputs, additional_inputs

        )

        return track_tensor_tree(

            out, out_proxy, constant=None, tracer=proxy_mode.tracer

        )



    return _trace_while_loop(

        mode, while_loop_op, cond_fn, body_fn, carried_inputs, additional_inputs

    )





@while_loop_op.py_impl(FakeTensorMode)

def while_loop_fake_tensor_mode(

    mode, cond_fn, body_fn, carried_inputs, additional_inputs

):

    with mode:

                                                                   

                                                                                     

         

                                                                         

                                                        

                                                                                

         

                 

                                                               

                               

                              

                                   

                                                                              

                                                                                 

                       

         

                 

                                                                        

                               

                              

                             

                                                                                             

                                                                                                

                                                

         

                 

                                                                  

                            

                            

                                        

                                                                               

        with mode.shape_env.ignore_fresh_unbacked_symbols():

                                                                                               

                                                                     

            body_outs = body_fn(*carried_inputs, *additional_inputs)

            check_meta_consistency(

                carried_inputs,

                body_outs,

                "carried_inputs",

                "body_output",

                include_contiguity=False,

            )

                                                                 

        return pytree.tree_map_only(

            (int, torch.SymInt),

                                                                               

                                                  

            lambda _: _create_unbacked_symint(

                mode, ignore_fresh_unbacked_symbols=False

            ),

            body_outs,

        )





@while_loop_op.py_functionalize_impl

def while_loop_func(ctx, cond_fn, body_fn, carried_inputs, additional_inputs):

    from torch._higher_order_ops.utils import _check_alias_and_mutation



    unwrapped_carried_inputs = ctx.unwrap_tensors(carried_inputs)

    unwrapped_additional_inputs = ctx.unwrap_tensors(additional_inputs)

    unwrapped_inputs = unwrapped_carried_inputs + unwrapped_additional_inputs

    with ctx.redispatch_to_next():

        functional_cond_fn = ctx.functionalize(_maybe_run_with_interpreter(cond_fn))

        functional_body_fn = ctx.functionalize(_maybe_run_with_interpreter(body_fn))

        pre_dispatch = hasattr(ctx, "mode") and ctx.mode.pre_dispatch

        for fn, fn_name in [

            (cond_fn, "cond_fn"),

            (body_fn, "body_fn"),

        ]:

            _check_alias_and_mutation(fn, unwrapped_inputs, fn_name, pre_dispatch)

        ret = while_loop_op(

            functional_cond_fn,

            functional_body_fn,

            unwrapped_carried_inputs,

            unwrapped_additional_inputs,

        )

        return ctx.wrap_tensors(ret)

