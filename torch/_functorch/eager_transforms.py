                     



                                                  

                      

 

                                                                       

                                                         



import contextlib

from functools import partial, wraps

from typing import Any, Callable, Optional, Union



import torch

import torch.autograd.forward_ad as fwAD

from torch._C._functorch import (

    _assert_wrapped_functional,

    _func_decrement_nesting,

    _func_increment_nesting,

    _grad_decrement_nesting,

    _grad_increment_nesting,

    _jvp_decrement_nesting,

    _jvp_increment_nesting,

    _propagate_functional_input_mutation,

    _unwrap_for_grad,

    _unwrap_functional_tensor,

    _wrap_for_grad,

    _wrap_functional_tensor,

    get_inplace_requires_grad_allowed,

    get_unwrapped,

    is_functorch_wrapped_tensor,

    set_inplace_requires_grad_allowed,

)

from torch._functorch.utils import argnums_t, exposed_in

from torch._subclasses.functional_tensor import FunctionalTensor

from torch.fx.experimental import const_fold

from torch.fx.experimental.proxy_tensor import make_fx

from torch.utils import _pytree as pytree

from torch.utils._pytree import (

    tree_flatten,

    tree_map,

    tree_map_,

    tree_map_only,

    tree_unflatten,

    treespec_pprint,

)



from .apis import vmap

from .vmap import doesnt_support_saved_tensors_hooks, get_chunk_sizes





def lazy_dynamo_disallow(func):

    import torch._dynamo



    return torch._dynamo.disallow_in_graph(func)





@contextlib.contextmanager

def enable_inplace_requires_grad(enabled):

    prev_state = get_inplace_requires_grad_allowed()

    set_inplace_requires_grad_allowed(enabled)

    try:

        yield

    finally:

        set_inplace_requires_grad_allowed(prev_state)





def _set_tensor_requires_grad(x):

                                             

                                                    

    return x.requires_grad_()





def _create_differentiable(inps, level=None):

    def create_differentiable(x):

        if isinstance(x, torch.Tensor):

            with enable_inplace_requires_grad(True):

                return _set_tensor_requires_grad(x)

        raise ValueError(f"Thing passed to transform API must be Tensor, got {type(x)}")



    return tree_map(create_differentiable, inps)





def _undo_create_differentiable(inps, level=None):

    def unwrap_tensors(x):

        if isinstance(x, torch.Tensor):

            return _unwrap_for_grad(x, level)

                                                         

        if isinstance(x, tuple):

            return tree_map(unwrap_tensors, tuple(x))



        raise RuntimeError(f"Expected tensors, got unsupported type {type(x)}")



    return tree_map(unwrap_tensors, inps)





def _is_differentiable(maybe_tensor):

    if not isinstance(maybe_tensor, torch.Tensor):

        return False

    return maybe_tensor.requires_grad





def _any_differentiable(tensor_or_tuple_of_tensors):

    flat_args, _ = tree_unflatten(tensor_or_tuple_of_tensors)

    return any(tuple(map(_is_differentiable, flat_args)))





def _wrap_tensor_for_grad(maybe_tensor, level):

    if not isinstance(maybe_tensor, torch.Tensor):

        return maybe_tensor

    return _wrap_for_grad(maybe_tensor, level)





def _wrap_all_tensors(tensor_pytree, level):

    return tree_map(partial(_wrap_tensor_for_grad, level=level), tensor_pytree)





def _as_tuple(val):

    if isinstance(val, tuple):

        return val

    return (val,)





                                                                           





def _autograd_grad(

    outputs, inputs, grad_outputs=None, retain_graph=False, create_graph=True

):

    if grad_outputs is None:

        diff_outputs = tuple(out for out in outputs if out.requires_grad)

    else:

        result = tuple(

            (out, go) for out, go in zip(outputs, grad_outputs) if out.requires_grad

        )

        if len(result) == 0:

            diff_outputs, grad_outputs = (), ()

        else:

            diff_outputs, grad_outputs = zip(*result)

    if len(diff_outputs) == 0:

        return tuple(torch.zeros_like(inp) for inp in inputs)

    with torch._dynamo.compiled_autograd._disable():

        grad_inputs = torch.autograd.grad(

            diff_outputs,

            inputs,

            grad_outputs,

            retain_graph=retain_graph,

            create_graph=create_graph,

            allow_unused=True,

        )

    grad_inputs = tuple(

        torch.zeros_like(inp) if gi is None else gi

        for gi, inp in zip(grad_inputs, inputs)

    )

    return grad_inputs





                                              

 

           

                         

                

                

 

                                                                            

 

                            

            

                                                              

 

                            

                       

              

                                                                          

                                                                         

                                                                      

 

                                               

                                                                

                                                                       

 

                                                   

                                                        

                                   

 

                                                                              

                

                                                                           

                                                         

                                                                           

                                                                       

                                                                 

                                           

 

                                                                                

                                                             

 

                                                                         

                                                                       

                                                                              





                                                                      

@exposed_in("torch.func")

def vjp(func: Callable, *primals, has_aux: bool = False):

    

    return _vjp_with_argnums(func, *primals, has_aux=has_aux)





@contextlib.contextmanager

def grad_increment_nesting():

    try:

        grad_level = _grad_increment_nesting()

        yield grad_level

    finally:

        _grad_decrement_nesting()





def enter_jvp_nesting():

    global JVP_NESTING

    jvp_level = _jvp_increment_nesting()

    JVP_NESTING += 1

    return jvp_level





def exit_jvp_nesting():

    global JVP_NESTING

    _jvp_decrement_nesting()

    JVP_NESTING -= 1





@contextlib.contextmanager

def jvp_increment_nesting():

    try:

        yield enter_jvp_nesting()

    finally:

        exit_jvp_nesting()





@doesnt_support_saved_tensors_hooks

def _vjp_with_argnums(

    func: Callable, *primals, argnums: Optional[argnums_t] = None, has_aux: bool = False

):

                                                                           

                                                                

                                                                                                                      

                                                                                                      

     

                                                                                        

                                                                                                           

     

                                                                                                         

     

                                                                                                             

                                                    

    with grad_increment_nesting() as level:

                                                          

        with torch.enable_grad():

            primals = _wrap_all_tensors(primals, level)

            if argnums is None:

                diff_primals = _create_differentiable(primals, level)

            else:

                diff_primals = _slice_argnums(primals, argnums, as_tuple=False)

                tree_map_(partial(_create_differentiable, level=level), diff_primals)

            primals_out = func(*primals)



            if has_aux:

                if not (isinstance(primals_out, tuple) and len(primals_out) == 2):

                    raise RuntimeError(

                        "vjp(f, *primals): output of function f should be a tuple: (output, aux) "

                        "if has_aux is True"

                    )

                primals_out, aux = primals_out

                aux = _undo_create_differentiable(aux, level)



            flat_primals_out, primals_out_spec = tree_flatten(primals_out)

            assert_non_empty_tensor_output(flat_primals_out, "vjp(f, *primals)")

            flat_diff_primals, primals_spec = tree_flatten(diff_primals)

            results = _undo_create_differentiable(primals_out, level)



            for primal_out in flat_primals_out:

                assert isinstance(primal_out, torch.Tensor)

                if primal_out.is_floating_point() or primal_out.is_complex():

                    continue

                raise RuntimeError(

                    "vjp(f, ...): All outputs of f must be "

                    "floating-point or complex Tensors, got Tensor "

                    f"with dtype {primal_out.dtype}"

                )



        def wrapper(cotangents, retain_graph=True, create_graph=None):

            if create_graph is None:

                create_graph = torch.is_grad_enabled()

            flat_cotangents, cotangents_spec = tree_flatten(cotangents)

            if primals_out_spec != cotangents_spec:

                raise RuntimeError(

                    f"Expected pytree structure of cotangents to be the same "

                    f"as pytree structure of outputs to the function. "

                    f"cotangents: {treespec_pprint(cotangents_spec)}, "

                    f"primal output: {treespec_pprint(primals_out_spec)}"

                )

            result = _autograd_grad(

                flat_primals_out,

                flat_diff_primals,

                flat_cotangents,

                retain_graph=retain_graph,

                create_graph=create_graph,

            )

            return tree_unflatten(result, primals_spec)



    if has_aux:

        return results, wrapper, aux

    else:

        return results, wrapper





def _safe_zero_index(x):

    assert len(x) == 1

    return x[0]





                                                   

                                             

def error_if_complex(func_name, args, is_input):

    flat_args = pytree.tree_leaves(args)

    for idx, arg in enumerate(flat_args):

        if isinstance(arg, torch.Tensor) and arg.dtype.is_complex:

            input_or_output = "inputs" if is_input else "outputs"

            err_msg = (

                f"{func_name}: Expected all {input_or_output} "

                f"to be real but received complex tensor at flattened input idx: {idx}"

            )

            raise RuntimeError(err_msg)





@exposed_in("torch.func")

def jacrev(

    func: Callable,

    argnums: Union[int, tuple[int]] = 0,

    *,

    has_aux=False,

    chunk_size: Optional[int] = None,

    _preallocate_and_copy=False,

):

    

    if not (chunk_size is None or chunk_size > 0):

        raise ValueError("jacrev: `chunk_size` should be greater than 0.")



    @wraps(func)

    def wrapper_fn(*args):

        error_if_complex("jacrev", args, is_input=True)

        vjp_out = _vjp_with_argnums(func, *args, argnums=argnums, has_aux=has_aux)

        if has_aux:

            output, vjp_fn, aux = vjp_out

        else:

            output, vjp_fn = vjp_out



                                                                               

        flat_output, output_spec = tree_flatten(output)



        error_if_complex("jacrev", flat_output, is_input=False)



                                                             

                                                                        

        flat_output_numels = tuple(out.numel() for out in flat_output)



        primals = _slice_argnums(args, argnums)

        flat_primals, primals_spec = tree_flatten(primals)



        def compute_jacobian_stacked():

                                                         

                                                           

                                            

            chunked_results = []

            for flat_basis_chunk in _chunked_standard_basis_for_(

                flat_output, flat_output_numels, chunk_size=chunk_size

            ):

                if chunk_size == 1:

                                   

                    for t in flat_basis_chunk:

                        assert t.size(0) == 1



                    flat_basis_chunk = tree_map(

                        lambda t: torch.squeeze(t, 0), flat_basis_chunk

                    )



                basis = tree_unflatten(flat_basis_chunk, output_spec)



                if chunk_size == 1:

                                                                         

                                                                            

                    chunked_result = vjp_fn(basis)

                else:                                         

                    chunked_result = vmap(vjp_fn)(basis)



                flat_results = pytree.tree_leaves(chunked_result)



                if chunk_size == 1:

                    flat_results = tree_map(

                        lambda t: torch.unsqueeze(t, 0), flat_results

                    )



                chunked_results.append(flat_results)



            if len(chunked_results) == 1:

                                                         

                return chunked_results[0]



                                 

            flat_results = []

                                                           

                     

            for idx in range(len(flat_primals)):

                r = tuple(r_[idx] for r_ in chunked_results)

                flat_results.append(torch.cat(r, 0))



            return flat_results



        def compute_jacobian_preallocate_and_copy():

                                                         

                                                           

                                            

            out_vec_size = sum(flat_output_numels)



                                                           

            if not (chunk_size is None or chunk_size >= out_vec_size):

                stacked_results = [

                    primal.new_zeros(out_vec_size, *primal.shape)

                    for primal in flat_primals

                ]



            for idx, flat_basis_chunk in enumerate(

                _chunked_standard_basis_for_(

                    flat_output, flat_output_numels, chunk_size=chunk_size

                )

            ):

                if chunk_size == 1:

                                   

                    for t in flat_basis_chunk:

                        assert t.size(0) == 1



                    flat_basis_chunk = [torch.squeeze(t, 0) for t in flat_basis_chunk]



                basis = tree_unflatten(flat_basis_chunk, output_spec)



                if chunk_size == 1:

                                                                         

                                                                            

                    chunked_result = vjp_fn(basis)

                else:                                         

                    chunked_result = vmap(vjp_fn)(basis)



                flat_results = pytree.tree_leaves(chunked_result)



                                                          

                if chunk_size is None or chunk_size >= out_vec_size:

                    if chunk_size == 1:                         

                                                          

                        flat_results = tree_map(

                            lambda t: torch.unsqueeze(t, 0), flat_results

                        )

                    return flat_results



                for r, sr in zip(flat_results, stacked_results):

                    sr[idx * chunk_size : (idx + 1) * chunk_size].copy_(r)



            return stacked_results



        if _preallocate_and_copy:

            flat_jacobians_per_input = compute_jacobian_preallocate_and_copy()

        else:

            flat_jacobians_per_input = compute_jacobian_stacked()



                                                                                  

                                         

        flat_jacobians_per_input = [

            result.split(flat_output_numels, dim=0)

            for result in flat_jacobians_per_input

        ]

        flat_input_flat_output = [

            tuple(

                split.view(out.shape + primal.shape)

                for split, out in zip(splits, flat_output)

            )

            for splits, primal in zip(flat_jacobians_per_input, flat_primals)

        ]



                                                                

                                                              

                                                              

                     

                                                                

                                                                             

                                        

                                                                             

        flat_output_flat_input = tuple(zip(*flat_input_flat_output))



        flat_output_input = tuple(

            tree_unflatten(flat_input, primals_spec)

            for flat_input in flat_output_flat_input

        )



        if isinstance(argnums, int):

            flat_output_input = tuple(

                _safe_zero_index(flat_input) for flat_input in flat_output_input

            )

        output_input = tree_unflatten(flat_output_input, output_spec)

        if has_aux:

            return output_input, aux

        return output_input



    return wrapper_fn





                                                                   

 

                                                                   

                                                                         

                                                                    

 

                                                                       

                                                                 

 

                                               

                                                                     

                                             

                                                                     

            

 

                                                                      

                                                        

                                                      

 

                                                                    

                                                                

                                        

                                                                             

                                            

                            

                            

                            

                              

                      

                      

                      

                         

 

                         

                                                             

                                                                    

                                    

                                            

                                             





def _chunked_standard_basis_for_(tensors, tensor_numels, chunk_size=None):

                    

                                                                                      

                                                                                                  

                                                                              

                            

     

                                                                         

                                                          

                                                          

                                                          

                                                              

     

                                                                                

                                                            

     

                                                                            

                                       

                                                                              

                                                                                

                                     

    assert len(tensors) == len(tensor_numels)

    assert len(tensors) > 0

    assert chunk_size is None or chunk_size > 0

    total_numel = sum(tensor_numels)

    if chunk_size and chunk_size < total_numel:

        chunk_numels = get_chunk_sizes(total_numel, chunk_size)

    else:                                                   

        chunk_size = total_numel

        chunk_numels = [total_numel]



    diag_start_indices = (

        0,

        *torch.tensor(tensor_numels).cumsum(dim=0)[:-1].neg().unbind(),

    )



    for chunk_idx, total_numel in enumerate(chunk_numels):

        chunks = tuple(

            tensor.new_zeros(total_numel, tensor_numel)

            for tensor, tensor_numel in zip(tensors, tensor_numels)

        )



        for chunk, diag_start_idx in zip(chunks, diag_start_indices):

            chunk.diagonal(diag_start_idx + chunk_idx * chunk_size).fill_(1)

        chunks = tuple(

            chunk.view(total_numel, *tensor.shape)

            for chunk, tensor in zip(chunks, tensors)

        )

        yield chunks





def _construct_standard_basis_for(tensors, tensor_numels):

    for basis in _chunked_standard_basis_for_(tensors, tensor_numels, chunk_size=None):

        return basis





def _validate_and_wrap_argnum(argnum, num_args):

    if not isinstance(argnum, int):

        raise RuntimeError(f"argnum must be int, got: {type(argnum)}")

    if argnum >= 0 and argnum < num_args:

        return argnum

    if argnum < 0 and argnum >= -num_args:

        return argnum + num_args

    raise RuntimeError(f"Got argnum={argnum}, but only {num_args} positional inputs")





def _check_unique_non_empty(argnums):

    if isinstance(argnums, tuple):

        if len(argnums) == 0:

            raise RuntimeError("argnums must be non-empty")

        if len(set(argnums)) != len(argnums):

            raise RuntimeError(f"argnums elements must be unique, got {argnums}")





def _replace_args(old_args, new_args, argnums):

    if isinstance(argnums, int):

        if len(new_args) != 1:

            raise RuntimeError(

                f"new_args should be of size 1, was of size {len(new_args)}"

            )

        return tuple(

            new_args[0] if i == argnums else old_args[i] for i in range(len(old_args))

        )

    if isinstance(argnums, tuple):

        if len(new_args) != len(argnums):

            raise RuntimeError(

                "new_args should have the same size as argnums. "

                f"Argnums size {len(argnums)}, new_args size {len(new_args)}"

            )



        def get_right_elem(i):

            return new_args[argnums.index(i)] if i in argnums else old_args[i]



        return tuple(get_right_elem(i) for i in range(len(old_args)))

    raise RuntimeError(f"argnums must be int or Tuple[int, ...], got: {type(argnums)}")





def _validate_and_wrap_argnums(argnums, num_args):

    if isinstance(argnums, int):

        return _validate_and_wrap_argnum(argnums, num_args)

    if isinstance(argnums, tuple):

        return tuple(_validate_and_wrap_argnum(argnum, num_args) for argnum in argnums)

    raise AssertionError("Should never get here")





def _slice_argnums(args, argnums, as_tuple=True):

    if not isinstance(argnums, int) and not isinstance(argnums, tuple):

        raise RuntimeError(

            f"argnums must be int or Tuple[int, ...], got: {type(argnums)}"

        )

    argnums = _validate_and_wrap_argnums(argnums, len(args))

    _check_unique_non_empty(argnums)

    if isinstance(argnums, int):

        if as_tuple:

            return (args[argnums],)

        else:

            return args[argnums]

    return tuple(args[i] for i in argnums)





JVP_NESTING = 0





def assert_flat_tuple_of_tensors(elts: Any, api: str, argname: str) -> None:

    if not isinstance(elts, tuple):

        raise RuntimeError(

            f"{api}: Expected {argname} to be a tuple of Tensors, got {type(elts)}"

        )

    for elt in elts:

        if isinstance(elt, torch.Tensor):

            continue

        raise RuntimeError(

            f"{api}: Expected {argname} to be a tuple of Tensors, got "

            f"a tuple with an element of type {type(elt)}"

        )

    if len(elts) == 0:

        raise RuntimeError(

            f"{api}: Expected {argname} to be a non-empty tuple of Tensors."

        )





def assert_non_empty_tensor_output(output: list[Any], api: str) -> None:

    if (len(output) == 1 and output[0] is None) or len(output) < 1:

        raise RuntimeError(

            f"{api}: Expected f to be a function that has non-empty output (got output = {output})"

        )

    for o in output:

        if not isinstance(o, torch.Tensor):

            raise RuntimeError(

                f"{api}: expected f(*primals) to return only tensors"

                f", got unsupported type {type(o)}"

            )





def assert_output_is_tensor_or_tensors(output: Any, api: str) -> None:

    if isinstance(output, torch.Tensor):

        return

    if not isinstance(output, tuple):

        raise RuntimeError(

            f"{api}: Expected output of f to be a Tensor or Tensors, got {type(output)}"

        )

    if len(output) == 0:

        raise RuntimeError(

            f"{api}: Expected output of f to be a non-empty tuple of Tensors."

        )

    for out in output:

        if isinstance(out, torch.Tensor):

            continue

        raise RuntimeError(

            f"{api}: Expected output of f to be a Tensor or Tensors, got "

            f"{type(out)} as an output"

        )





def assert_non_empty_list_of_tensors(

    output: list[torch.Tensor], api: str, argname: str

) -> None:

    if len(output) == 0:

        raise RuntimeError(f"{api}: Expected {argname} to contain at least one Tensor.")

    for out in output:

        if isinstance(out, torch.Tensor):

            continue

        raise RuntimeError(

            f"{api}: Expected {argname} to only contain Tensors, got {type(out)}"

        )





jvp_str = "jvp(f, primals, tangents)"





def safe_unpack_dual(dual, strict):

    if not isinstance(dual, torch.Tensor):

        raise RuntimeError(

            f"{jvp_str}: expected f(*args) to return only tensors"

            f", got unsupported type {type(dual)}"

        )



    primal, tangent = fwAD.unpack_dual(dual)

    if tangent is None:

        if strict:

            raise RuntimeError(

                "jvp(f, primals, tangents, strict=True): "

                "The output of f is independent of "

                "the inputs. This is not allowed with strict=True."

            )

        tangent = torch.zeros_like(primal)

    return primal, tangent





@exposed_in("torch.func")

def jvp(

    func: Callable,

    primals: Any,

    tangents: Any,

    *,

    strict: bool = False,

    has_aux: bool = False,

):

    



    return _jvp_with_argnums(

        func, primals, tangents, argnums=None, strict=strict, has_aux=has_aux

    )





def _jvp_with_argnums(

    func: Callable,

    primals: Any,

    tangents: Any,

    argnums: Optional[argnums_t],

    *,

    strict: bool = False,

    has_aux: bool,

):

                                                                           

                                                                 

                                                                                                                      

                                                                                                      

                                                                                                                   

                      

     

                                                                                        

                                                                                                           

     

                                                                                                         

     

                                                                                                                     

                                  

    if not isinstance(primals, tuple):

        raise RuntimeError(

            f"{jvp_str}: Expected primals to be a tuple. "

            f"E.g. it should be valid to call f(*primals)."

        )

    diff_args = primals if argnums is None else _slice_argnums(primals, argnums)

    flat_primals, primals_spec = tree_flatten(diff_args)

    flat_tangents, tangents_spec = tree_flatten(tangents)

    if primals_spec != tangents_spec:

        raise RuntimeError(

            f"{jvp_str}: Expected primals and tangents to have the same python "

            f"structure. For example, if primals is a tuple of 3 tensors, "

            f"tangents also must be. Got primals with structure {primals_spec} "

            f"and tangents with structure {tangents_spec}"

        )

    assert_non_empty_list_of_tensors(flat_primals, jvp_str, "primals")

    assert_non_empty_list_of_tensors(flat_tangents, jvp_str, "tangents")



    global JVP_NESTING



    with jvp_increment_nesting() as level:

        with fwAD._set_fwd_grad_enabled(True):

            ctx = fwAD.dual_level if JVP_NESTING == 1 else contextlib.nullcontext

            with ctx():

                flat_duals = tuple(

                    fwAD.make_dual(p, t) for p, t in zip(flat_primals, flat_tangents)

                )

                duals = tree_unflatten(flat_duals, primals_spec)

                if argnums is not None:

                    primals = _wrap_all_tensors(primals, level)

                    duals = _replace_args(primals, duals, argnums)

                result_duals = func(*duals)

                if has_aux:

                    if not (isinstance(result_duals, tuple) and len(result_duals) == 2):

                        raise RuntimeError(

                            f"{jvp_str}: output of function f should be a tuple: (output, aux) "

                            "if has_aux is True"

                        )

                    result_duals, aux = result_duals

                    aux = _undo_create_differentiable(aux, level)



                result_duals, spec = tree_flatten(result_duals)

                assert_non_empty_tensor_output(result_duals, jvp_str)



                primals_out, tangents_out = zip(

                    *[safe_unpack_dual(dual, strict) for dual in result_duals]

                )

                primals_out = tree_map(

                    partial(_undo_create_differentiable, level=level), primals_out

                )

                tangents_out = tree_map(

                    partial(_undo_create_differentiable, level=level), tangents_out

                )



                primals_out_unflatten = tree_unflatten(primals_out, spec)

                tangents_out_unflatten = tree_unflatten(tangents_out, spec)

                if has_aux:

                    return primals_out_unflatten, tangents_out_unflatten, aux



                return primals_out_unflatten, tangents_out_unflatten





def safe_unflatten(tensor, dim, shape):

    if len(shape) == 0:

        assert tensor.shape[dim] == 1

        return tensor.squeeze(dim)

    return tensor.unflatten(dim, shape)





@exposed_in("torch.func")

def jacfwd(

    func: Callable,

    argnums: argnums_t = 0,

    has_aux: bool = False,

    *,

    randomness: str = "error",

):

    



    @wraps(func)

    def wrapper_fn(*args):

        error_if_complex("jacfwd", args, is_input=True)

        primals = args if argnums is None else _slice_argnums(args, argnums)

        flat_primals, primals_spec = tree_flatten(primals)

        flat_primals_numels = tuple(p.numel() for p in flat_primals)

        flat_basis = _construct_standard_basis_for(flat_primals, flat_primals_numels)

        basis = tree_unflatten(flat_basis, primals_spec)



        def push_jvp(basis):

            output = _jvp_with_argnums(

                func, args, basis, argnums=argnums, has_aux=has_aux

            )

                                                      

            error_if_complex("jacfwd", output[0], is_input=False)

            if has_aux:

                _, jvp_out, aux = output

                return jvp_out, aux

            _, jvp_out = output

            return jvp_out



        results = vmap(push_jvp, randomness=randomness)(basis)

        if has_aux:

            results, aux = results

                                                                  

                                                                          

            flat_aux, aux_spec = tree_flatten(aux)

            flat_aux = [value[0] for value in flat_aux]

            aux = tree_unflatten(flat_aux, aux_spec)



        jac_outs, spec = tree_flatten(results)

                                                                   

                                              

                                                                    



        jac_outs_ins = tuple(

            tuple(

                safe_unflatten(jac_out_in, -1, primal.shape)

                for primal, jac_out_in in zip(

                    flat_primals,

                    jac_out.movedim(0, -1).split(flat_primals_numels, dim=-1),

                )

            )

            for jac_out in jac_outs

        )

        jac_outs_ins = tuple(

            tree_unflatten(jac_ins, primals_spec) for jac_ins in jac_outs_ins

        )



        if isinstance(argnums, int):

            jac_outs_ins = tuple(jac_ins[0] for jac_ins in jac_outs_ins)

        if has_aux:

            return tree_unflatten(jac_outs_ins, spec), aux

        return tree_unflatten(jac_outs_ins, spec)



    return wrapper_fn





@exposed_in("torch.func")

def hessian(func, argnums=0):

    

    return jacfwd(jacrev(func, argnums), argnums)





@doesnt_support_saved_tensors_hooks

def grad_and_value_impl(func, argnums, has_aux, args, kwargs) -> Callable:

    with grad_increment_nesting() as level:

        output, aux, grad_input = None, None, None

                                                          

        with torch.enable_grad():

            args = _wrap_all_tensors(args, level)

            kwargs = _wrap_all_tensors(kwargs, level)

            diff_args = _slice_argnums(args, argnums, as_tuple=False)

            tree_map_(partial(_create_differentiable, level=level), diff_args)



            output = func(*args, **kwargs)

            if has_aux:

                if not (isinstance(output, tuple) and len(output) == 2):

                    raise RuntimeError(

                        "grad_and_value(f)(*args): output of function f should be a tuple: (output, aux) "

                        "if has_aux is True"

                    )

                output, aux = output



            if not isinstance(output, torch.Tensor):

                raise RuntimeError(

                    "grad_and_value(f)(*args): Expected f(*args) "

                    f"to return a Tensor, got {type(output)}"

                )

            if output.dim() != 0:

                raise RuntimeError(

                    "grad_and_value(f)(*args): Expected f(*args) "

                    "to return a scalar Tensor, got tensor with "

                    f"{output.dim()} dims. Maybe you wanted to "

                    "use the vjp or jacrev APIs instead?"

                )



            flat_diff_args, spec = tree_flatten(diff_args)



                                                                                   

            flat_outputs = _as_tuple(output)

            flat_grad_input = _autograd_grad(

                flat_outputs, flat_diff_args, create_graph=True

            )

            grad_input = tree_unflatten(flat_grad_input, spec)



            grad_input = _undo_create_differentiable(grad_input, level)

            output = _undo_create_differentiable(output, level)

            if has_aux:

                aux = _undo_create_differentiable(aux, level)



        if has_aux:

            return grad_input, (output, aux)

        return grad_input, output





def grad_impl(func: Callable, argnums: argnums_t, has_aux: bool, args, kwargs):

    results = grad_and_value_impl(func, argnums, has_aux, args, kwargs)

    if has_aux:

        grad, (_, aux) = results

        return grad, aux

    grad, _ = results

    return grad





def _maybe_wrap_functional_tensor(

    maybe_tensor, level, *, _python_functionalize: bool = False

):

    if not isinstance(maybe_tensor, torch.Tensor):

        return maybe_tensor

    wrapped = _wrap_functional_tensor(maybe_tensor, level)

    _assert_wrapped_functional(maybe_tensor, wrapped)

    if _python_functionalize:

        out = FunctionalTensor(wrapped)

        torch._mirror_autograd_meta_to(maybe_tensor, out)

        return out

    return wrapped





def _wrap_all_tensors_to_functional(

    tensor_pytree, level, *, _python_functionalize: bool = False

):

    return tree_map(

        partial(

            lambda x: _maybe_wrap_functional_tensor(

                x, level, _python_functionalize=_python_functionalize

            )

        ),

        tensor_pytree,

    )





def _maybe_unwrap_functional_tensor(maybe_tensor, *, reapply_views: bool):

    if not isinstance(maybe_tensor, torch.Tensor):

        return maybe_tensor

    if isinstance(maybe_tensor, FunctionalTensor):

        maybe_tensor = maybe_tensor.elem



    if not torch._is_functional_tensor(maybe_tensor):

                                                          

                                                                         

                                           

        return maybe_tensor

                                                   

    torch._sync(maybe_tensor)

    return _unwrap_functional_tensor(maybe_tensor, reapply_views)





def _unwrap_all_tensors_from_functional(tensor_pytree, *, reapply_views: bool):

    return tree_map(

        lambda t: _maybe_unwrap_functional_tensor(t, reapply_views=reapply_views),

        tensor_pytree,

    )





@exposed_in("torch.func")

def functionalize(func: Callable, *, remove: str = "mutations") -> Callable:

    

    if remove == "mutations":

        reapply_views = True

    elif remove == "mutations_and_views":

        reapply_views = False

    else:

        raise RuntimeError(

            f"functionalize(f, remove='mutations'): received invalid argument for remove={remove}."

            " Valid options are:\n"

            "     remove='mutations': all inplace and out= operators will be removed from the program, and replaced"

            " with their out-of-place equivalents.\n"

            "     remove='mutations_and_views': In addition to the above, all aliasing operators {view} will be"

            " replaced with their non-aliasing counterparts, {view}_copy.\n"

        )



    @wraps(func)

    def wrapped(*args, **kwargs):

        try:

            func_level = _func_increment_nesting(reapply_views)

            func_args = _wrap_all_tensors_to_functional(args, func_level)

            func_kwargs = _wrap_all_tensors_to_functional(kwargs, func_level)



            flattened_unwrapped_args = pytree.arg_tree_leaves(*args)

            flattened_wrapped_args = pytree.arg_tree_leaves(*func_args)

            flattened_unwrapped_kwargs = pytree.arg_tree_leaves(**kwargs)

            flattened_wrapped_kwargs = pytree.arg_tree_leaves(**func_kwargs)



            func_outputs = func(*func_args, **func_kwargs)

            outputs = _unwrap_all_tensors_from_functional(

                func_outputs, reapply_views=reapply_views

            )



            for a in flattened_wrapped_args + flattened_wrapped_kwargs:

                if isinstance(a, torch.Tensor):

                                                                                                         

                    torch._sync(a)



                                                                                                          

            for unwrapped, wrapped in zip(

                flattened_unwrapped_args, flattened_wrapped_args

            ):

                if isinstance(unwrapped, torch.Tensor) and isinstance(

                    wrapped, torch.Tensor

                ):

                    _propagate_functional_input_mutation(unwrapped, wrapped)

            for unwrapped, wrapped in zip(

                flattened_unwrapped_kwargs, flattened_wrapped_kwargs

            ):

                if isinstance(unwrapped, torch.Tensor) and isinstance(

                    wrapped, torch.Tensor

                ):

                    _propagate_functional_input_mutation(unwrapped, wrapped)



            return outputs

        finally:

            _func_decrement_nesting()



    return wrapped





@exposed_in("torch.func")

def linearize(func: Callable, *primals) -> tuple[Any, Callable]:

    

                                   

                                                   

                        

                                                     

                                                   



    output = func(*primals)

    _, output_spec = tree_flatten(output)



    flat_primals, primals_argspec = tree_flatten(primals)



                          

    flat_tangents = tuple(p.new_empty(()).expand_as(p) for p in flat_primals)



                       

    def trace_fn(flat_tangents):

        with fwAD.dual_level():

            flat_duals = tuple(

                fwAD.make_dual(p, t) for p, t in zip(flat_primals, flat_tangents)

            )

            duals = tree_unflatten(flat_duals, primals_argspec)

            output = func(*duals)

            tangents = tree_map_only(

                torch.Tensor, lambda dual: safe_unpack_dual(dual, False)[1], output

            )



        return tangents



    jvp_graph = lazy_dynamo_disallow(make_fx)(trace_fn)(flat_tangents)

    const_folded_jvp_graph = lazy_dynamo_disallow(const_fold.split_const_subgraphs)(

        jvp_graph

    )



                                                    

    flat_primals_shape = tuple(p.shape for p in flat_primals)

    flat_primals_device = tuple(p.device for p in flat_primals)

    flat_primals_dtype = tuple(p.dtype for p in flat_primals)



    def forward_ad_checks(flat_tangents):

        for idx, t in enumerate(flat_tangents):

            if t.shape != flat_primals_shape[idx]:

                msg = (

                    f"tangent:{idx} with shape {t.shape} in flattened "

                    f"pytree doesn't match the shape {flat_primals_shape[idx]} "

                    "of the corresponding primal."

                )

                raise RuntimeError(msg)



            if t.device != flat_primals_device[idx]:

                msg = (

                    f"tangent:{idx} with device {t.device} in flattened "

                    f"pytree doesn't match the device {flat_primals_device[idx]} "

                    "of the corresponding primal."

                )

                raise RuntimeError(msg)



            if t.dtype != flat_primals_dtype[idx]:

                msg = (

                    f"tangent:{idx} with dtype {t.dtype} in flattened "

                    f"pytree doesn't match the dtype {flat_primals_dtype[idx]} "

                    "of the corresponding primal."

                )

                raise RuntimeError(msg)



                                 

                                                          

                                                                    

    def jvp_fn(*tangents):

        flat_tangents, tangent_argspec = tree_flatten(tangents)

        if tangent_argspec != primals_argspec:

            raise RuntimeError(

                f"Expected the tangents {tangent_argspec} to have "

                f"the same argspec as the primals {primals_argspec}"

            )



        forward_ad_checks(flat_tangents)



        flat_output = const_folded_jvp_graph(*flat_tangents)

                                                    

                              

        return tree_unflatten(flat_output, output_spec)



    return output, jvp_fn





@exposed_in("torch.func")

def debug_unwrap(tensor: torch.Tensor, *, recurse=True) -> torch.Tensor:

    

    if not is_functorch_wrapped_tensor(tensor):

        return tensor

    result = get_unwrapped(tensor)

    if recurse:

        return debug_unwrap(result)

    return result

