                          

                                                                                          

                                           

                                                                                                            

                                                                                                    

                  

import functools



from torch._functorch.utils import argnums_t, exposed_in

from torch._functorch.vmap import (

    _check_out_dims_is_int_or_int_pytree,

    _check_randomness_arg,

    _chunked_vmap,

    _process_batched_inputs,

    Callable,

    in_dims_t,

    out_dims_t,

    vmap_impl,

)





                                                                             

                                                                               

                                                                               

 

                                                                               

                          





@exposed_in("torch.func")

def vmap(

    func: Callable,

    in_dims: in_dims_t = 0,

    out_dims: out_dims_t = 0,

    randomness: str = "error",

    *,

    chunk_size=None,

) -> Callable:

    

    from torch.compiler import is_compiling



    _check_randomness_arg(randomness)

    if not (chunk_size is None or chunk_size > 0):

        raise ValueError(

            f"vmap: chunk_size should be None or greater than 0. (got {chunk_size})"

        )



    def wrapped(*args, **kwargs):

        return vmap_impl(

            func, in_dims, out_dims, randomness, chunk_size, *args, **kwargs

        )



    if not is_compiling():

        wrapped = functools.wraps(func)(wrapped)



    return wrapped





def chunk_vmap(

    func: Callable,

    in_dims: in_dims_t = 0,

    out_dims: out_dims_t = 0,

    randomness: str = "error",

    chunks=2,

) -> Callable:

    

    _check_randomness_arg(randomness)



    if chunks == 1:

        return vmap(func, in_dims=in_dims, out_dims=out_dims, randomness=randomness)



    def _get_chunk_flat_args(flat_args_, flat_in_dims_, chunks_):

        flat_args_chunks = tuple(

            t.chunk(chunks_, dim=in_dim)

            if in_dim is not None

            else [

                t,

            ]

            * chunks_

            for t, in_dim in zip(flat_args_, flat_in_dims_)

        )

                                                   

                                                    

        chunks_flat_args = zip(*flat_args_chunks)

        return chunks_flat_args



    @functools.wraps(func)

    def wrapped_with_chunks(*args, **kwargs):

        _check_out_dims_is_int_or_int_pytree(out_dims, func)

        _, flat_in_dims, flat_args, args_spec = _process_batched_inputs(

            in_dims, args, func

        )

                              

        chunks_flat_args = _get_chunk_flat_args(flat_args, flat_in_dims, chunks)



                              

        return _chunked_vmap(

            func,

            flat_in_dims,

            chunks_flat_args,

            args_spec,

            out_dims,

            randomness,

            **kwargs,

        )



    return wrapped_with_chunks





@exposed_in("torch.func")

def grad(func: Callable, argnums: argnums_t = 0, has_aux: bool = False) -> Callable:

    

                                   

    import torch._functorch.eager_transforms as eager_transforms

    from torch.compiler import is_compiling



    def wrapper(*args, **kwargs):

        return eager_transforms.grad_impl(func, argnums, has_aux, args, kwargs)



    if not is_compiling():

        wrapper = functools.wraps(func)(wrapper)



    return wrapper





@exposed_in("torch.func")

def grad_and_value(

    func: Callable, argnums: argnums_t = 0, has_aux: bool = False

) -> Callable:

    

    from torch._functorch import eager_transforms

    from torch.compiler import is_compiling



    def wrapper(*args, **kwargs):

        return eager_transforms.grad_and_value_impl(

            func, argnums, has_aux, args, kwargs

        )



    if not is_compiling():

        wrapper = functools.wraps(func)(wrapper)



    return wrapper

