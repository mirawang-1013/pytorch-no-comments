                          

import functools

import itertools

from typing import Any, Callable



import torch

import torch._prims_common as utils

import torch._subclasses.functional_tensor

import torch.utils._pytree as pytree

from torch._C import DispatchKey

from torch._higher_order_ops.utils import (

    _maybe_compile_and_run_fn,

    _maybe_run_with_interpreter,

    autograd_not_implemented,

    check_input_alias_and_mutation_return_outputs,

    check_meta_consistency,

    first_slice_copy,

    reenter_make_fx,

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





aten = torch._ops.ops.aten





def wrap_combine_fn_flat(*args, combine_fn, spec, num_leaves):

    assert len(args) == 2 * num_leaves, (

        f"Combin_fn received wrong number of arguments, expected {2 * num_leaves}, but got {len(args)}"

    )

    lhs = pytree.tree_unflatten(args[:num_leaves], spec)

    rhs = pytree.tree_unflatten(args[num_leaves:], spec)

    return combine_fn(lhs, rhs)





def _interleave(a, b, dim=0):

                                                                                         

    if b_trunc := (a.shape[dim] == b.shape[dim] + 1):

        pad = (

            [0] * ((b.ndim - dim - 1) * 2 + 1)

            + [1]

            + [0] * (b.ndim * 2 - ((b.ndim - dim - 1) * 2 + 2))

        )

        b = torch.nn.functional.pad(b, pad)



    stacked = torch.stack([a, b], dim=dim + 1)

    interleaved = torch.flatten(stacked, start_dim=dim, end_dim=dim + 1)

    if b_trunc:

                                                                                       

        interleaved = aten.slice(interleaved, dim, 0, b.shape[dim] + a.shape[dim] - 1)

    return interleaved





def safe_map(f, *args):

    args = list(map(list, args))

    n = len(args[0])

    for arg in args[1:]:

        if len(arg) != n:

            raise ValueError("length mismatch: {list(map(len, args))}")



    def nf(a):

        return f(*a)



    return list(map(nf, zip(*args)))





class AssociativeScanOp(HigherOrderOperator):

    def __init__(self):

        super().__init__("associative_scan")



    def __call__(self, combine_fn, xs, additional_inputs):

                                                                              

                                                                                                  

                                                                             

                                              

        assert isinstance(additional_inputs, (tuple, list)), (

            "additional_inputs must be a tuple."

        )

        additional_inputs = (

            tuple(additional_inputs)

            if isinstance(additional_inputs, list)

            else additional_inputs

        )

        validate_subgraph_args_types(additional_inputs)

        return super().__call__(combine_fn, xs, additional_inputs)



    def gen_schema(self, combine_fn, xs, additional_inputs):

        from torch._higher_order_ops.schema import HopSchemaGenerator

        from torch._higher_order_ops.utils import materialize_as_graph



                                                                                 

                                                                         

        xs_slice1 = [first_slice_copy(x) for x in xs]

        xs_slice2 = [first_slice_copy(x) for x in xs]

        all_inputs = tuple(xs_slice1 + xs_slice2 + list(additional_inputs))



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

                "For associative_scan, combine_fn cannot have in-place mutations but found "

                f"{mutated_inputs}-th inputs are mutated."

            )



        schema_gen = HopSchemaGenerator(self)

        schema_gen.add_arg("combine_fn", combine_gm)



        for idx, x in enumerate(xs):

            schema_gen.add_arg(f"xs{idx}", x)



        for idx, arg in enumerate(additional_inputs):

            schema_gen.add_arg(

                f"additional_input{idx}",

                arg,

            )



        for out in outputs:

            schema_gen.add_output(out)



        schema_gen.add_schema_tree_spec(combine_fn, xs, additional_inputs)

        return schema_gen.gen_schema()





associative_scan_op = AssociativeScanOp()





def associative_scan(

    combine_fn: Callable[[pytree.PyTree, pytree.PyTree], pytree.PyTree],

    xs: pytree.PyTree,

    dim: int,

    reverse: bool = False,

    combine_mode: str = "pointwise",

) -> torch.Tensor:

    

                                                                 

                                                                  

                                                                         

    leaves_xs_orig, spec_xs = pytree.tree_flatten(xs)



    def _validate_input(cfn, lxs, d, r, cm):

                               

        if not callable(cfn):

            raise ValueError("Combine_fn must be a callable, but got {cfn}")

        if not isinstance(d, int):

            raise ValueError("Dim must be an int, but got " + str(type(d)))

        if not isinstance(r, bool):

            raise RuntimeError("Reverse must be a bool, but got " + str(type(r)))

        if cm not in ["pointwise", "generic"]:

            raise ValueError(

                "Combine_mode must either 'pointwise' or 'generic', but got {cm}"

            )

        if cm == "pointwise" and not all(l.device.type == "cuda" for l in lxs):

            raise ValueError(

                "For combine_mode='pointwise', all input tensors need to be on CUDA"

            )



                       

        if len(lxs) == 0:

            raise ValueError("Expected at least 1 xs leaf")

        if any(not isinstance(x, torch.Tensor) for x in lxs):

            raise ValueError("xs leaves must be a Tensor")

        if any(x.is_sparse for x in lxs):

            raise ValueError(

                "xs leaves must dense Tensors, consider using `to_dense()`"

            )

        if any(x.ndim <= d for x in lxs):

            raise ValueError(

                "All xs leaves must at least have 'dim' number of dimensions and scan dimension > 0"

            )

        if any(x.shape[d] == 0 for x in lxs):

            raise ValueError(

                "All xs leaves must at least have 'dim' number of dimensions and scan dimension > 0"

            )



    ndim = leaves_xs_orig[0].ndim

    dim = utils.canonicalize_dim(ndim, dim)



    _validate_input(combine_fn, leaves_xs_orig, dim, reverse, combine_mode)



                                                         

    leaves_xs = [torch.movedim(elem, dim, 0) for elem in leaves_xs_orig]



    if reverse:

        leaves_xs = [torch.flip(elem, [0]) for elem in leaves_xs]



                            

                                                                                          



    if combine_mode == "generic":

                                                                                                                  

                                

                                                    

                          

                                                     

                                                       

                                

                  

                                                                            

                                               

                                                  

                                               

                                                  

                                                                                                      

        combine_fn = functools.partial(

            wrap_combine_fn_flat,

            combine_fn=torch.vmap(

                combine_fn,

                in_dims=(

                    pytree.tree_unflatten([0] * len(leaves_xs), spec_xs),

                    pytree.tree_unflatten([0] * len(leaves_xs), spec_xs),

                ),

                out_dims=0,

            ),

            spec=spec_xs,

            num_leaves=len(leaves_xs),

        )

        out = generic_associative_scan(combine_fn, leaves_xs, additional_inputs=())

        out = pytree.tree_unflatten(out, spec_xs)

    else:

        combine_fn = functools.partial(

            wrap_combine_fn_flat,

            combine_fn=combine_fn,

            spec=spec_xs,

            num_leaves=len(leaves_xs),

        )



        def run_flattened_associative_scan(combine_fn, leaves_xs):

            return associative_scan_op(combine_fn, leaves_xs, additional_inputs=())



        out = _maybe_compile_and_run_fn(

            run_flattened_associative_scan,

            combine_fn,

            leaves_xs,

        )



    if reverse:

        out = pytree.tree_map(lambda elem: elem.flip([0]), out)



    out = pytree.tree_map(lambda elem: torch.movedim(elem, 0, dim), out)



    return out





def generic_associative_scan(operator, leaves, dim=0, additional_inputs=()):

    



    def call_operator(*args):

        return pytree.tree_leaves(operator(*args))



    def _scan(elems):

        

        num_elems = elems[0].shape[dim]



        if num_elems < 2:

            return elems



        reduced_elems = call_operator(

            *[aten.slice(elem, dim, 0, -1, 2) for elem in elems],

            *[aten.slice(elem, dim, 1, None, 2) for elem in elems],

            *additional_inputs,

        )



                                                                 

        odd_elems = _scan(reduced_elems)



        if num_elems % 2 == 0:

            even_elems = call_operator(

                *[aten.slice(e, dim, 0, -1) for e in odd_elems],

                *[aten.slice(e, dim, 2, None, 2) for e in elems],

                *additional_inputs,

            )

        else:

            even_elems = call_operator(

                *odd_elems,

                *[aten.slice(e, dim, 2, None, 2) for e in elems],

                *additional_inputs,

            )



                                                                      

                                  

        even_elems = [

            torch.cat([aten.slice(elem, dim, 0, 1), result], dim=dim)

            if result.shape.numel() > 0 and elem.shape[dim] > 0

            else result

            if result.shape.numel() > 0

            else aten.slice(

                elem, dim, 0, 1

            )                                                          

            for (elem, result) in zip(elems, even_elems)

        ]



        return list(

            safe_map(functools.partial(_interleave, dim=dim), even_elems, odd_elems)

        )



    scans = _scan(leaves)



    return scans





def trace_associative_scan(

    proxy_mode,

    func_overload,

    combine_fn: Callable,

    xs: list[torch.Tensor],

    additional_inputs: tuple[torch.Tensor],

):

    from torch._dynamo.utils import clone_input



    with disable_proxy_modes_tracing():

        sample_xs = [first_slice_copy(x) for x in itertools.chain(xs, xs)]

        sample_additional_inputs = [

            clone_input(x) if isinstance(x, torch.Tensor) else x

            for x in additional_inputs

        ]

        combine_graph = reenter_make_fx(combine_fn)(

            *sample_xs, *sample_additional_inputs

        )



    outputs = None

    for node in combine_graph.graph.nodes:

        if node.op == "output":

            assert outputs is None

            assert len(node.args) == 1

            outputs = node.args[0]



    assert outputs is not None

    outputs = pytree.tree_leaves(outputs)

    assert len(outputs) == len(xs), (

        f"expected combine_fn to return {len(xs)} results but got {len(outputs)}"

    )



    xs_fake_tensors: list[torch.Tensor | torch.SymInt | int] = [

        first_slice_copy(x) for x in xs

    ]

    output_fake_tensors: list[torch.Tensor | torch.SymInt | int] = [

        c.meta["val"] for c in outputs

    ]

    check_meta_consistency(

        xs_fake_tensors, output_fake_tensors, "init", "carry", include_contiguity=False

    )



    _, combine_graph_name = unique_graph_id(

        proxy_mode, prefix="associative_scan_combine_graph"

    )



    proxy_mode.tracer.root.register_module(combine_graph_name, combine_graph)



    args = (combine_graph, xs, additional_inputs)

    proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, args)

    out_proxy = proxy_mode.tracer.create_proxy(

        "call_function", func_overload, proxy_args, {}, name="associative_scan"

    )



    with disable_proxy_modes_tracing():

        out = tuple(aten.clone(x) for x in xs)



    return track_tensor_tree(out, out_proxy, constant=None, tracer=proxy_mode.tracer)





@associative_scan_op.py_impl(DispatchKey.CompositeExplicitAutograd)

def associative_scan_op_dense(combine_fn, xs, additional_inputs):

    return generic_associative_scan(combine_fn, xs, additional_inputs=additional_inputs)





associative_scan_op.py_autograd_impl(

    autograd_not_implemented(associative_scan_op, deferred_error=True)

)





@associative_scan_op.py_impl(ProxyTorchDispatchMode)

def associative_scan_proxy_mode(mode, combine_fn, xs, additional_inputs):

    return trace_associative_scan(

        mode, associative_scan_op, combine_fn, xs, additional_inputs

    )





@associative_scan_op.py_impl(FakeTensorMode)

def assoiciative_scan_fake_tensor_mode(mode, combine_fn, xs, additional_inputs):

    with mode:

        return tuple(x.clone() for x in xs)





@associative_scan_op.py_functionalize_impl

def associative_scan_functionalize(ctx, combine_fn, xs, additional_inputs):

    from torch._higher_order_ops.utils import _check_alias_and_mutation



    unwrapped_xs = ctx.unwrap_tensors(xs)

    unwrapped_additional_inputs = ctx.unwrap_tensors(additional_inputs)

    with ctx.redispatch_to_next():

        functional_combine_fn = ctx.functionalize(

            _maybe_run_with_interpreter(combine_fn)

        )

        pre_dispatch = hasattr(ctx, "mode") and ctx.mode.pre_dispatch

        sample_unwrapped_xs_sliced = [

            first_slice_copy(inp) for inp in itertools.chain(unwrapped_xs, unwrapped_xs)

        ]

        sample_inputs = list(

            itertools.chain(

                sample_unwrapped_xs_sliced,

                unwrapped_additional_inputs,

            )

        )

        _check_alias_and_mutation(

            combine_fn, sample_inputs, "associative_scan", pre_dispatch

        )

        ret = associative_scan_op(

            functional_combine_fn,

            unwrapped_xs,

            unwrapped_additional_inputs,

        )

    return ctx.wrap_tensors(ret)





def _fake_associative_scan(combine_fn, xs, dim, reverse=False):

    inp_leaves, spec = pytree.tree_flatten(xs)

    result_flat: list[Any] = []

    num_leaves = len(inp_leaves)

    op = reversed if reverse else lambda x: x



    for ind in op(range(inp_leaves[0].size(dim))):

        r = [

            inp_leaves[leave_ind][(slice(None),) * dim + (ind,)]

            for leave_ind in range(num_leaves)

        ]

        if (ind > 0 and not reverse) or (

            ind < (inp_leaves[0].size(dim) - 1) and reverse

        ):

            r = combine_fn(

                pytree.tree_unflatten(result_flat[-1], spec),

                pytree.tree_unflatten(r, spec),

            )

        r_flat, _ = pytree.tree_flatten(r)

        result_flat.append(r_flat)



    results = [

        torch.stack([e[leave_ind] for e in op(result_flat)], dim)

        for leave_ind in range(num_leaves)

    ]

    return pytree.tree_unflatten(results, spec)

