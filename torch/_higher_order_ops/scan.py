                          

import functools

import itertools

from typing import Any, Callable, Optional



import torch

import torch._prims_common as utils

import torch.utils._pytree as pytree

from torch._C import DispatchKey

from torch._higher_order_ops.utils import (

    _maybe_compile_and_run_fn,

    check_input_alias_and_mutation_return_outputs,

    check_meta_consistency,

    create_bw_fn,

    first_slice_copy,

    materialize_as_graph,

    reenter_make_fx,

    save_tensors_and_symints_for_backward,

    saved_tensors_and_symints,

    split_into_chunks,

    unique_graph_id,

    validate_subgraph_args_types,

)

from torch._ops import HigherOrderOperator

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.fx.experimental.proxy_tensor import (

    disable_proxy_modes_tracing,

    ProxyTorchDispatchMode,

    track_tensor_tree,

)

from torch.utils._python_dispatch import _get_current_dispatch_mode





aten = torch._ops.ops.aten





def wrap_combine_fn_flat(

    *args, combine_fn, spec_init, spec_xs, num_init_leaves, num_inp_leaves

):

    assert len(args) == (num_init_leaves + num_inp_leaves), (

        f"Combin_fn received wrong number of arguments, expected {num_init_leaves + num_inp_leaves}, but got {len(args)}"

    )

    carry = pytree.tree_unflatten(args[:num_init_leaves], spec_init)

    xs = pytree.tree_unflatten(args[num_init_leaves:], spec_xs)

    return combine_fn(carry, xs)





def _extract_carry_and_out(flat_out: list[Any], num_carry: int):

    return split_into_chunks(flat_out, [num_carry, len(flat_out) - num_carry])





                                                                          

                                                                            

                                     

def stack_y(y: torch.Tensor, scan_length: int) -> torch.Tensor:

    return (

        y.unsqueeze(0)

        .repeat(*([scan_length] + [1] * y.ndim))

        .clone(memory_format=torch.contiguous_format)

    )





                                                                                 

                               

def get_tensor_mask(tensor_list: list[Any]) -> list[bool]:

                                                              

    return [True if isinstance(v, torch.Tensor) else False for v in tensor_list]





def mask_list(

    mask: list[bool], inp: list[Any], other: Optional[list[Any]] = None

) -> list[Any]:

                                      

                                                                                               

                                                                                           

                                                    

    assert len(mask) == len(inp), (

        "The length of the mask needs to be identical to the length of the input"

    )

    if other is not None:

        assert len(inp) == len(other), (

            "If an input and an other list is provided, they need to have the same length"

        )

        return [i if m else o for m, i, o in zip(mask, inp, other)]

    else:

        return [i for m, i in zip(mask, inp) if m]





def first_slice_copy_with_grad(li: list[Any]) -> list[Any]:

                                                                     

                                             

                                               

                                                                        

                                                                      

    slc = [first_slice_copy(x).requires_grad_(x.requires_grad) for x in li]

    return slc





def call_operator(operator, *args):

    return pytree.tree_leaves(operator(*args))





def scan(

    combine_fn: Callable[

        [pytree.PyTree, pytree.PyTree], tuple[pytree.PyTree, pytree.PyTree]

    ],

    init: pytree.PyTree,

    xs: pytree.PyTree,

    *,

    dim: int = 0,

    reverse: bool = False,

) -> tuple[pytree.PyTree, pytree.PyTree]:

    

                                                                          

                                                                  

                                                                         

    leaves_init, spec_init = pytree.tree_flatten(init)

    leaves_xs_orig, spec_xs = pytree.tree_flatten(xs)



                                   

    if len(leaves_xs_orig) == 0:

        return init, []



    def _validate_input(cfn, lxs, linit, d, r):

                               

        if not callable(cfn):

            raise RuntimeError("Combine_fn must be a callable, but got {cfn}")

        if not isinstance(d, int):

            raise RuntimeError("Dim must be an int, but got " + str(type(d)))

        if not isinstance(r, bool):

            raise RuntimeError("Reverse must be a bool, but got " + str(type(r)))



                         

        if len(linit) == 0:

            raise RuntimeError("scan() operator requires init leaves.")

        for x in linit:

            if not isinstance(x, torch.Tensor):

                raise RuntimeError(f"All init leaves must be a Tensor but got {x}")



                       

        for x in lxs:

            if not isinstance(x, torch.Tensor):

                raise RuntimeError(f"All xs leaves must be a Tensor but got {x}")

        if any(x.ndim <= d for x in lxs):

            raise RuntimeError(

                "All xs leaves must at least have 'dim' number of dimensions and scan dimension > 0"

            )

        if any(x.shape[d] == 0 for x in lxs):

            raise RuntimeError(

                "All xs leaves must at least have 'dim' number of dimensions and scan dimension > 0"

            )



    ndim = leaves_xs_orig[0].ndim

    dim = utils.canonicalize_dim(ndim, dim)



    _validate_input(combine_fn, leaves_xs_orig, leaves_init, dim, reverse)



                                                         

    leaves_xs = []

    for elem in leaves_xs_orig:

        leaves_xs.append(torch.movedim(elem, dim, 0))



    if reverse:

        leaves_xs = [torch.flip(elem, [0]) for elem in leaves_xs]



                                      

                                                                                          



    combine_fn = functools.partial(

        wrap_combine_fn_flat,

        combine_fn=combine_fn,

        spec_init=spec_init,

        spec_xs=spec_xs,

        num_init_leaves=len(leaves_init),

        num_inp_leaves=len(leaves_xs),

    )



    def run_flattened_scan(combine_fn, leaves_init, leaves_xs):

        return scan_op(combine_fn, leaves_init, leaves_xs, additional_inputs=())



    carry, out = _maybe_compile_and_run_fn(

        run_flattened_scan,

        combine_fn,

        leaves_init,

        leaves_xs,

    )



    if reverse:

        out = pytree.tree_map(lambda elem: elem.flip([0]), out)



    return carry, out





class ScanOp(HigherOrderOperator):

    def __init__(self):

        super().__init__("scan")



    def __call__(self, combine_fn, init, xs, additional_inputs):

                                                                              

                                                                                                  

                                                                             

                                              

        assert isinstance(additional_inputs, (tuple, list)), (

            "additional_inputs must be a tuple."

        )

        additional_inputs = (

            tuple(additional_inputs)

            if isinstance(additional_inputs, list)

            else additional_inputs

        )

        validate_subgraph_args_types(additional_inputs)

        return super().__call__(combine_fn, init, xs, additional_inputs)



    def gen_schema(self, combine_fn, init, xs, additional_inputs):

        from torch._higher_order_ops.schema import HopSchemaGenerator

        from torch._higher_order_ops.utils import materialize_as_graph



        all_inputs = tuple(

            list(init) + [first_slice_copy(x) for x in xs] + list(additional_inputs)

        )



        combine_gm: torch.fx.GraphModule = (

            combine_fn

            if isinstance(combine_fn, torch.fx.GraphModule)

            else materialize_as_graph(combine_fn, all_inputs)

        )



        example_inputs = [

            n.meta["val"] if "val" in n.meta else n.meta["example_value"]

            for n in combine_gm.graph.find_nodes(op="placeholder")

        ]



        (

            _,

            _,

            _,

            mutated_inputs,

            outputs,

        ) = check_input_alias_and_mutation_return_outputs(combine_gm, example_inputs)

        if len(mutated_inputs) > 0:

            raise RuntimeError(

                "For scan, combine_fn cannot have in-place mutations but found "

                f"{mutated_inputs}-th inputs are mutated."

            )



        schema_gen = HopSchemaGenerator(self)

        schema_gen.add_arg("combine_fn", combine_gm)



        for idx, arg in enumerate(init):

            schema_gen.add_arg(f"init{idx}", arg)



        for idx, arg in enumerate(xs):

            schema_gen.add_arg(f"xs{idx}", arg)



        for idx, arg in enumerate(additional_inputs):

            schema_gen.add_arg(f"additional_input{idx}", arg)



        for out in outputs:

            schema_gen.add_output(out)



        schema_gen.add_schema_tree_spec(combine_fn, init, xs, additional_inputs)

        return schema_gen.gen_schema()





scan_op = ScanOp()





def generic_scan(operator, init, xs, dim=0, additional_inputs=()):

    def _scan(init, xs):

        

        carry = init

        if len(xs) == 0:

            return carry, []



        num_elems = xs[0].shape[dim]

        ind = 0



                                                     

        num_init_leaves = len(init)

        dummy_carry, dummy_out = _extract_carry_and_out(

            call_operator(

                operator,

                *carry,

                *[first_slice_copy(elem, dim) for elem in xs],

                *additional_inputs,

            ),

            num_init_leaves,

        )



        out_tensor_mask = get_tensor_mask(dummy_out)

        dummy_out_masked = mask_list(out_tensor_mask, dummy_out)



                     

                               

                                           

                                     

                        

        outs = [

            torch.zeros(

                [num_elems] + list(e.size()),

                dtype=e.dtype,

                device=e.device,

            )

            for i, e in enumerate(dummy_out_masked)

        ]

        idxs = [

            torch.ones_like(e, dtype=torch.int64).unsqueeze(0)

            for i, e in enumerate(dummy_out_masked)

        ]



        def store_out_in_outs(out, ind):

                                                           

            for o, x, idx in zip(outs, out, idxs):

                                          

                                             

                                                             

                                                        

                o.scatter_(0, ind * idx, x.unsqueeze(0))



        for i in range(num_elems):

            ind = i

            carry, out = _extract_carry_and_out(

                call_operator(

                    operator,

                    *carry,

                    *[elem.select(dim, ind) for elem in xs],

                    *additional_inputs,

                ),

                num_init_leaves,

            )



                                                 

            store_out_in_outs(mask_list(out_tensor_mask, out), ind)



                                                                          

        outs_expanded = [outs.pop(0) if out_m else None for out_m in out_tensor_mask]



        return [*carry, *outs_expanded]



    scans = _scan(init, xs)

    return scans





def trace_scan(

    proxy_mode,

    func_overload,

    combine_fn: Callable,

    init: list[torch.Tensor],

    xs: list[torch.Tensor],

    additional_inputs: tuple[torch.Tensor],

):

    from torch._dynamo.utils import clone_input



    with disable_proxy_modes_tracing():

        sample_inits = [clone_input(x_init) for x_init in init]

        sample_inputs = [first_slice_copy(x) for x in xs]

        sample_additional_inputs = [

            clone_input(x) if isinstance(x, torch.Tensor) else x

            for x in additional_inputs

        ]

        combine_graph = reenter_make_fx(combine_fn)(

            *sample_inits, *sample_inputs, *sample_additional_inputs

        )



    outputs = None

    for node in combine_graph.graph.nodes:

        if node.op == "output":

            assert outputs is None

            assert len(node.args) == 1

            outputs = node.args[0]



    assert outputs is not None



    carry, output = _extract_carry_and_out(outputs, len(init))

    init_fake_tensors: list[torch.Tensor | torch.SymInt | int] = [

        i.clone() for i in init

    ]

    carry_fake_tensors: list[torch.Tensor | torch.SymInt | int] = [

        c.meta["val"] for c in carry

    ]

    check_meta_consistency(

        init_fake_tensors, carry_fake_tensors, "init", "carry", include_contiguity=False

    )



    _, combine_graph_name = unique_graph_id(proxy_mode, prefix="scan_combine_graph")



    proxy_mode.tracer.root.register_module(combine_graph_name, combine_graph)



    args = (combine_graph, init, xs, additional_inputs)

    proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, args)

    out_proxy = proxy_mode.tracer.create_proxy(

        "call_function", func_overload, proxy_args, {}, name="scan"

    )



    with disable_proxy_modes_tracing():

        scan_length = xs[0].shape[0]

        fake_carry, fake_outputs = _extract_carry_and_out(

            [o.meta["val"] for o in outputs], len(init)

        )

        out = (

            *fake_carry,

            *(stack_y(t, scan_length) for t in fake_outputs),

        )



    return track_tensor_tree(out, out_proxy, constant=None, tracer=proxy_mode.tracer)





@scan_op.py_impl(DispatchKey.CompositeExplicitAutograd)

def scan_op_dense(combine_fn, init, xs, additional_inputs):

    mode = _get_current_dispatch_mode()

    assert mode is None, "Mode should never be enabled for CPU/CUDA key"

    return generic_scan(combine_fn, init, xs, additional_inputs=additional_inputs)





class ScanAutogradOp(torch.autograd.Function):

    



    @staticmethod

    def forward(

        ctx,

        combine_fn,

        num_leaves_init,

        num_leaves_xs,

        num_additional_inputs,

        *operands,

    ):

        ctx._num_leaves_init = num_leaves_init

        ctx._num_leaves_xs = num_leaves_xs

        ctx._num_additional_inputs = num_additional_inputs

        ctx._combine_fn = combine_fn

        init, xs, additional_inputs = split_into_chunks(

            operands, [num_leaves_init, num_leaves_xs, num_additional_inputs]

        )

        additional_inputs_tensor_mask = get_tensor_mask(additional_inputs)

        ctx._additional_inputs_tensor_mask = additional_inputs_tensor_mask



                                                                        

                                   

        ctx._fw_include_key_set = torch._C._dispatch_tls_local_include_set()

        ctx._fw_exclude_key_set = torch._C._dispatch_tls_local_exclude_set()



                                                                                    

                                                                               

                                                                                   

        def combine_fn_with_carry_checkpoint(*args):

            carry, y = _extract_carry_and_out(combine_fn(*args), num_leaves_init)

            return [

                *carry,

                                                                                             

                *[

                    n_c.detach().clone() if isinstance(n_c, torch.Tensor) else n_c

                    for n_c in carry

                ],

                *y,

            ]



        with torch._C._AutoDispatchBelowAutograd():

                                                                                                                    

            c_T, carries_ys = _extract_carry_and_out(

                scan_op(

                    combine_fn_with_carry_checkpoint,

                    init,

                    xs,

                    additional_inputs,

                ),

                num_leaves_init,

            )



                                                                  

                                                 

            carries = list(carries_ys[:num_leaves_init])

            ys = list(carries_ys[num_leaves_init:])

            save_tensors_and_symints_for_backward(ctx, list(operands) + carries + ys)

            ctx._num_leaves_ys = len(ys)



            return (*c_T, *ys)



    @staticmethod

    def backward(ctx, *flat_grads):

        



                                                  

        num_leaves_init = ctx._num_leaves_init

        num_leaves_xs = ctx._num_leaves_xs

        num_leaves_ys = ctx._num_leaves_ys

        num_additional_inputs = ctx._num_additional_inputs

        additional_inputs_tensor_mask = ctx._additional_inputs_tensor_mask



        def prepend_init_to_carries(init, carries):

                                                        

                                                                   

            return [

                torch.cat([torch.unsqueeze(i, 0), c[:-1]], dim=0)

                for i, c in zip(init, carries)

            ]



        def initialize_g_additional_inputs(

            additional_inputs,

        ):

                                                                           

            g_additional_inputs = [

                torch.zeros_like(ai) if ai_tm else None

                for ai_tm, ai in zip(additional_inputs_tensor_mask, additional_inputs)

            ]

            return g_additional_inputs



                                                                              

        flat_args = saved_tensors_and_symints(ctx)

        fw_init, fw_xs, additional_inputs, fw_carries, fw_ys = split_into_chunks(

            flat_args,

            [

                num_leaves_init,

                num_leaves_xs,

                num_additional_inputs,

                num_leaves_init,

                num_leaves_ys,

            ],

        )



                                        

        fw_operands = (

            *fw_init,

            *[first_slice_copy(xs) for xs in fw_xs],

            *additional_inputs,

        )

        ctx._combine_fn_bw = create_bw_fn(ctx._combine_fn, fw_operands)



                                                                                         

        def combine_fn_bw_grad_accumulation(*args):

                                                                           

                                                                                

                                                                                          

            (

                carried_g_additional_input,

                combine_fn_bw_tangents,

                combine_fn_bw_primals,

            ) = split_into_chunks(

                args,

                [

                    num_additional_inputs,

                    num_leaves_init + num_leaves_ys,

                    num_leaves_init + num_leaves_xs + num_additional_inputs,

                ],

            )

            combine_fn_bw_args = (*combine_fn_bw_primals, *combine_fn_bw_tangents)



            g_c_t, g_xs_t, g_additional_inputs_t = split_into_chunks(

                ctx._combine_fn_bw(*combine_fn_bw_args),

                [num_leaves_init, num_leaves_xs, num_additional_inputs],

            )



            new_g_additional_inputs = [

                                                                                                                       

                carr_g + curr_g if add_inp_tm else carr_g

                for add_inp_tm, carr_g, curr_g in zip(

                    additional_inputs_tensor_mask,

                    carried_g_additional_input,

                    g_additional_inputs_t,

                )

            ]



                                                                                                                      

                                                                                   

            return [*new_g_additional_inputs, *g_c_t, *g_xs_t]



                                                             

        def construct_args_single_step_bw():

                                                                                            

                                                                                              

                                                                                             

                                 



                                                                                       

                                                                                               

                                                                                            

                                                                              

            masked_additional_inputs = [

                a.clone() if add_inp_tm else None

                for add_inp_tm, a in zip(

                    additional_inputs_tensor_mask, additional_inputs

                )

            ]



                                                                          

                                                               

                                                          

            sliced_carries = [first_slice_copy(c) for c in fw_carries]



                                                                    

                                                               

                                                     

            sliced_ys = [first_slice_copy(o) for o in fw_ys]



                                                                                      

                                                                      

                           



                                                                   

                                                               

                                                     

                                                                            

                                                                                 

            fw_xs_slice = first_slice_copy_with_grad(fw_xs)



                                                                                 

                                     



            return (

                *masked_additional_inputs,

                *sliced_carries,

                *sliced_ys,

                *fw_init,

                *fw_xs_slice,

                *additional_inputs,

            )



        args_single_step_bw = construct_args_single_step_bw()



                                                                                

                                                                                  

        combine_fn_bw_grad_accumulation_gm = materialize_as_graph(

            combine_fn_bw_grad_accumulation,

            args_single_step_bw,

            ctx._fw_include_key_set,

            ctx._fw_exclude_key_set,

            force_enable_grad=True,

        )



                                                   

        g_c_T, g_ys = split_into_chunks(flat_grads, [num_leaves_init, num_leaves_ys])



                                                               

                                                                                                      

                                                                                    

        initial_g_additional_inputs = initialize_g_additional_inputs(additional_inputs)



                                           

                                                                                            

                                                     

        bw_carries = prepend_init_to_carries(fw_init, fw_carries)



                                               

        bwd_xs = [*g_ys, *bw_carries, *fw_xs]



                                                                                                                        

        bwd_xs = [torch.flip(elem, [0]) for elem in bwd_xs]



                              

        bwd_init = [*initial_g_additional_inputs, *g_c_T]



                                        

                                                    

                                                                                    

                                                                                                                   

        gradients = scan_op(

            combine_fn_bw_grad_accumulation_gm,

            bwd_init,

            bwd_xs,

            additional_inputs,

        )



                                       

        g_additional_inputs, g_init, g_xs = split_into_chunks(

            gradients, [num_additional_inputs, num_leaves_init, num_leaves_xs]

        )



                                                                                                                   

        g_xs = [torch.flip(elem, [0]) for elem in g_xs]



        return *[None] * 4, *g_init, *g_xs, *g_additional_inputs





@scan_op.py_autograd_impl

def scan_autograd(combine_fn, init, xs, additional_inputs):

    num_leaves_init = len(init)

    num_leaves_xs = len(xs)

    num_additional_inputs = len(additional_inputs)



    flat_out = ScanAutogradOp.apply(

        combine_fn,

        num_leaves_init,

        num_leaves_xs,

        num_additional_inputs,

        *(tuple(init) + tuple(xs) + additional_inputs),

    )

    return *flat_out[:num_leaves_init], *flat_out[num_leaves_init:]





@scan_op.py_impl(ProxyTorchDispatchMode)

def scan_proxy_mode(mode, combine_fn, init, xs, additional_inputs):

    return trace_scan(mode, scan_op, combine_fn, init, xs, additional_inputs)





@scan_op.py_impl(FakeTensorMode)

def scan_fake_tensor_mode(mode, combine_fn, init, xs, additional_inputs):

    with mode:

        scan_length = xs[0].shape[0]

        carry, outputs = _extract_carry_and_out(

            combine_fn(

                *init,

                *[first_slice_copy(inp) for inp in xs],

                *additional_inputs,

            ),

            len(init),

        )

        out = (

            *carry,

            *(stack_y(t, scan_length) for t in outputs),

        )

        return out





@scan_op.py_functionalize_impl

def scan_functionalize(ctx, combine_fn, init, xs, additional_inputs):

    from torch._higher_order_ops.utils import (

        _check_alias_and_mutation,

        _maybe_run_with_interpreter,

    )



    unwrapped_xs = ctx.unwrap_tensors(xs)

    unwrapped_init = ctx.unwrap_tensors(init)

    unwrapped_additional_inputs = ctx.unwrap_tensors(additional_inputs)



    with ctx.redispatch_to_next():

        functional_combine_fn = ctx.functionalize(

            _maybe_run_with_interpreter(combine_fn)

        )

        sample_unwrapped_xs_sliced = [first_slice_copy(inp) for inp in unwrapped_xs]

        sample_inputs = list(

            itertools.chain(

                unwrapped_init,

                sample_unwrapped_xs_sliced,

                unwrapped_additional_inputs,

            )

        )

        pre_dispatch = hasattr(ctx, "mode") and ctx.mode.pre_dispatch

        _check_alias_and_mutation(combine_fn, sample_inputs, "scan", pre_dispatch)

        ret = scan_op(

            functional_combine_fn,

            unwrapped_init,

            unwrapped_xs,

            unwrapped_additional_inputs,

        )

    return ctx.wrap_tensors(ret)





                                                       

def _fake_scan(combine_fn, init, xs=None, dim=0, reverse=False):

    carry_leaves, carry_spec = pytree.tree_flatten(init)

    inp_leaves, inp_spec = pytree.tree_flatten(xs)

    if xs is None or len(inp_leaves) == 0:

        return init, []

    result_flat = []

    carry = carry_leaves

    op = reversed if reverse else lambda x: x



    dummy_carry, dummy_out = combine_fn(

        pytree.tree_unflatten(carry, carry_spec),

        pytree.tree_unflatten(

            [first_slice_copy(elem, dim) for elem in inp_leaves],

            inp_spec,

        ),

    )

    dummy_out_leaves, dummy_out_spec = pytree.tree_flatten(dummy_out)

    num_leaves = len(dummy_out_leaves)



    for ind in op(range(inp_leaves[0].size(dim))):

        xs = [elem.select(dim, ind) for elem in inp_leaves]



        carry, y = combine_fn(

            pytree.tree_unflatten(carry, carry_spec),

            pytree.tree_unflatten(xs, inp_spec),

        )

        carry, _ = pytree.tree_flatten(carry)

        y, _ = pytree.tree_flatten(y)

        result_flat.append(y)



    results = [

        torch.stack([e[leave_ind] for e in op(result_flat)])

        for leave_ind in range(num_leaves)

    ]

    return (

        pytree.tree_unflatten(carry, carry_spec),

        pytree.tree_unflatten(results, dummy_out_spec),

    )

