                          

from typing import Any, Optional



import sympy



import torch



from .. import config

from ..runtime.hints import AttrsDescriptorWrapper

from ..utils import _type_of, expr_fits_within_32bit, triton_version_uses_attrs_dict

from ..virtualized import V

from .common import (

    ArgName,

    ConstexprArg,

    KernelArgType,

    SizeArg,

    TensorArg,

    TMADescriptorArg,

    WorkspaceArg,

)





def should_unwrap_unspec_arg(name: str):

    if V.graph.is_unspec_arg(name):

                                          

        if V.graph.get_current_device_or_throw().type != "cpu":

            return True

                                                                  

        if name not in V.graph.mutated_buffers:

            return True

    return False





def signature_of(arg: KernelArgType, *, size_dtype: Optional[str]) -> str:

    if isinstance(arg, TensorArg):

                                                                                    

                                                                      

        if arg.dtype == torch.float8_e4m3fn:

            typ = "*fp8e4nv"

        elif arg.dtype == torch.float8_e5m2:

            typ = "*fp8e5"

        elif arg.dtype == torch.float8_e4m3fnuz:

            typ = "*fp8e4b8"

        elif arg.dtype == torch.float8_e5m2fnuz:

            typ = "*fp8e5b16"

        else:

            typ = _type_of(arg.dtype)

        if should_unwrap_unspec_arg(arg.buffer):

                                               

            new_typ = typ.lstrip("*")

            if new_typ in ["fp16", "bf16"]:

                return "fp32"

            else:

                return new_typ

        else:

            return typ

    if isinstance(arg, SizeArg):

        if arg.expr is None:

            if triton_version_uses_attrs_dict():

                                                                                 

                                                         

                return "constexpr"

            else:

                                                

                                            

                                                                

                return "*i8"

        elif _arg_equals_1(arg) and triton_version_uses_attrs_dict():

                                                                                                  

                                                                  

            return "constexpr"

        elif isinstance(arg.expr, (float, sympy.Float)):

            return "fp32"

        elif isinstance(arg.expr, bool):

            return "i1"



                              

        if size_dtype == "tl.int32":

            return "i32"

        elif size_dtype == "tl.int64":

            return "i64"

        elif size_dtype is None:

                                                                                             

            int_max = torch.iinfo(torch.int32).max

            if expr_fits_within_32bit(arg.expr):

                V.graph.sizevars.check_leq(arg.expr, int_max)

                return "i32"

            else:

                return "i64"

        else:

            raise NotImplementedError(f"unhandled size_dtype {size_dtype}")

    if isinstance(arg, WorkspaceArg):

        return _type_of(arg.dtype)

    if isinstance(arg, TMADescriptorArg):

        if arg.api_type == "experimental":

            return "nvTmaDesc"

        else:

                                                                                                                                        

            assert arg.api_type == "stable"

            assert arg.block_shape is not None

            assert arg.dtype is not None

            inner = _type_of(arg.dtype)[1:]                                

            return f"tensordesc<{inner}{list(arg.block_shape)}>"

    if isinstance(arg, ConstexprArg):

        return "constexpr"

    raise NotImplementedError(f"unhandled {type(arg)}: {arg}")





def non_constexpr_signature(signature):

    new_signature = []

    for arg in signature:

        if not isinstance(arg, ConstexprArg):

            new_signature.append(arg)



    return new_signature





def signature_to_meta(

    signature: list[KernelArgType],

    *,

    size_dtype: Optional[str],

    argdefs: list[ArgName],

    indices: Optional[list[int]] = None,

    is_template: bool = False,

) -> dict[str, str]:

    if indices is None:

        indices = list(range(len(signature)))



    def _decide_tl_dtype(arg):

                                                                      

                                                                     

                                                                    

         

                                                                       

                                          

                                                                              

         

                                                                             

                                                                          

                                           

        if (

            not config.triton.use_block_ptr

            and not is_template

            and isinstance(arg, SizeArg)

            and arg.name.startswith("ks")

        ):

            return "tl.int64"

        return size_dtype



    return {

        argdefs[i].name: signature_of(arg, size_dtype=_decide_tl_dtype(arg))

        for i, arg in zip(indices, signature)

    }





def is_unaligned_buffer(arg: TensorArg):

    buf_name = arg.buffer

    if buf_name in V.graph.unaligned_buffers:

        return True



    if buf_name in V.graph.graph_inputs:

                                                          

                                                                             

                                                 

        return False



    if buf_name in V.graph.constants:

                                                 

        return False



    if V.graph.scheduler:

        layout = V.graph.scheduler.get_buffer_layout(buf_name)

    else:

        buffer = V.graph.try_get_buffer(buf_name)

                    

        if not buffer:

            assert buf_name == V.kernel.output_node.name

            layout = V.kernel.output_node.layout

        else:

            layout = buffer.get_layout()



    if isinstance(layout, torch._inductor.ir.NonOwningLayout):

        return not layout.maybe_guard_aligned()

    else:

        return False





def _arg_equals_1(arg: KernelArgType) -> bool:

    return (

        isinstance(arg, SizeArg)

        and isinstance(arg.expr, (int, sympy.Integer))

        and V.graph.sizevars.statically_known_equals(arg.expr, 1)                          

    )





def equal_1_arg_indices(

    args: list[KernelArgType],

    *,

    indices: Optional[list[int]] = None,

) -> tuple[int, ...]:

    if indices is None:

        indices = list(range(len(args)))



    equal_to_1 = tuple(i for i, arg in zip(indices, args) if _arg_equals_1(arg))



    return equal_to_1





def config_of(

    args: list[KernelArgType],

    *,

    indices: Optional[list[int]] = None,

) -> Any:

    if indices is None:

        indices = list(range(len(args)))



    def is_aligned(x: KernelArgType, alignment: int, include_tensor: bool) -> bool:

        

        if isinstance(x, TensorArg):

            if include_tensor:

                offset_aligned = V.graph.sizevars.statically_known_multiple_of(

                    x.offset * x.dtype.itemsize,

                    alignment,                          

                )

                return offset_aligned and not is_unaligned_buffer(x)

            else:

                return False

        if isinstance(x, SizeArg):

                                                                                                         

                                       

            if x.name.startswith("load_seed_offset"):

                return False

            if x.expr is None:

                return False

            if isinstance(x.expr, float):

                return False

            return V.graph.sizevars.statically_known_multiple_of(x.expr, alignment)                          

        if isinstance(x, WorkspaceArg):

                                                                          

            return True

        if isinstance(x, (TMADescriptorArg, ConstexprArg)):

            return False

        raise NotImplementedError(f"unhandled {type(x)}: {x}")



    if config.triton.divisible_by_16:

        divisible_by_16 = tuple(

            i

            for i, arg in zip(indices, args)

            if is_aligned(arg, alignment=16, include_tensor=True)

        )

    else:

        divisible_by_16 = ()



    equal_to_1 = equal_1_arg_indices(args, indices=indices)



    return AttrsDescriptorWrapper(divisible_by_16, equal_to_1)

