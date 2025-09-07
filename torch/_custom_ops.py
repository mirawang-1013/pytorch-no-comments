                          

import inspect



from torch._custom_op.impl import (

    _custom_op_with_schema,

    _find_custom_op,

    infer_schema,

    parse_qualname,

    validate_namespace,

)

from torch.library import get_ctx





__all__ = [

    "custom_op",

    "impl",

    "impl_abstract",

    "get_ctx",

    "impl_save_for_backward",

    "impl_backward",

]





def custom_op(qualname, func_or_schema=None):

    

    ns, name = parse_qualname(qualname)

    validate_namespace(ns)



    def inner(func):

        if not inspect.isfunction(func):

            raise ValueError(

                f"custom_op(...)(func): Expected `func` to be a Python "

                f"function, got: {type(func)}"

            )



        if func.__name__ != name:

            raise ValueError(

                f"custom_op(qualname='{qualname}', ...)(func): expected `func` "

                f"to have name '{name}' but got '{func.__name__}'. "

                f"Please either change the name of `func` or the qualname that "

                f"is passed to `custom_op`"

            )



        schema = infer_schema(func, mutates_args=())

        _custom_op_with_schema(qualname, schema)

        return func



    if func_or_schema is None:

        return inner

    if isinstance(func_or_schema, str):

        _custom_op_with_schema(qualname, func_or_schema)

    else:

        return inner(func_or_schema)





def impl(qualname, *, device_types=("cpu", "cuda"), func=None):

    



    def inner(func):

        custom_op = _find_custom_op(qualname, also_check_torch_library=True)

        custom_op.impl(device_types, _stacklevel=3)(func)

        return func



    if func is None:

        return inner

    return inner(func)





def impl_abstract(qualname, *, func=None):

    

    import torch.library



    return torch.library.register_fake(qualname, func, _stacklevel=2)





def impl_save_for_backward(qualname, *, func=None):

    



    def inner(func):

        custom_op = _find_custom_op(qualname, also_check_torch_library=True)

        custom_op.impl_save_for_backward(_stacklevel=3)(func)

        return func



    if func is None:

        return inner

    return inner(func)





def impl_backward(qualname, output_differentiability=None, *, func=None):

    



    def inner(func):

        custom_op = _find_custom_op(qualname, also_check_torch_library=True)

        custom_op.impl_backward(output_differentiability, _stacklevel=3)(func)

        return func



    if func is None:

        return inner

    return inner(func)





def _destroy(qualname):

    

    custom_op = _find_custom_op(qualname)

    custom_op._destroy()

