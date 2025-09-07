import ast

import contextlib

import inspect

import threading

from collections.abc import Generator, Iterable

from typing import Any, Callable, Optional, Union



from torch.utils._exposed_in import exposed_in



from .custom_ops import custom_op, CustomOpDef

from .infer_schema import infer_schema





triton_ops_to_kernels: dict[str, list[object]] = {}





def get_triton_kernels_for_op(name: str) -> list[object]:

    return triton_ops_to_kernels.get(name, [])





def get_inner_triton_kernels(fn: Callable[..., Any]) -> list[object]:

    



    def find_triton_kernels(fn: Callable[..., Any]) -> list[object]:

        try:

            source = inspect.getsource(fn)

        except (OSError, TypeError):

            return []                             



        from torch._inductor.utils import IndentedBuffer



        buffer = IndentedBuffer()

        buffer.splice(source, strip=True)

        tree = ast.parse(buffer.getrawvalue())



                                                              

        class Visitor(ast.NodeVisitor):

            def __init__(self) -> None:

                self.triton_kernels: list[Any] = []



            def visit_Call(self, node: ast.Call) -> None:

                triton_func_names = ("capture_triton", "wrap_triton")

                if isinstance(node.func, ast.Attribute):

                    attr = node.func

                    if (

                        isinstance(attr.value, ast.Attribute)

                        and isinstance(attr.value.value, ast.Name)

                        and attr.value.value.id == "torch"

                        and attr.value.attr == "_library"

                        and attr.attr in triton_func_names

                    ):

                        if node.args and isinstance(node.args[0], ast.Name):

                            self.triton_kernels.append(node.args[0].id)



                                                               

                                   

                elif isinstance(node.func, ast.Name):

                    if node.func.id in triton_func_names:

                        if node.args and isinstance(node.args[0], ast.Name):

                            self.triton_kernels.append(node.args[0].id)



                self.generic_visit(node)



        collector = Visitor()

        collector.visit(tree)

        closure_vars = inspect.getclosurevars(fn)

        resolved = []

                                            

        for name in collector.triton_kernels:

            if name in closure_vars.nonlocals:

                resolved.append(closure_vars.nonlocals[name])

            elif name in closure_vars.globals:

                resolved.append(closure_vars.globals[name])

            elif name in closure_vars.builtins:

                resolved.append(closure_vars.builtins[name])

        return resolved



    return find_triton_kernels(fn)





@exposed_in("torch.library")

def triton_op(

    name: str,

    fn: Optional[Callable] = None,

    /,

    *,

    mutates_args: Union[str, Iterable[str]],

    schema: Optional[str] = None,

) -> Callable:

    



    def dec(fn: Callable[..., object]) -> CustomOpDef:

        def backend_fn(*args, **kwargs):                                

                                                                                    

                                                

            with set_wrap_triton_enabled(False):

                return fn(*args, **kwargs)



        result = custom_op(

            name,

            backend_fn,

            mutates_args=mutates_args,

            schema=infer_schema(fn, mutates_args=mutates_args),

        )

        from .._subclasses.functional_tensor import FunctionalTensorMode



                                                                                

                                                             

        result.register_fake(fn)



                                                                        

                                                                 

                                                                              

                                                                                  

                                                            

        def functional_decomp(                                

            mode, op, types, args, kwargs

        ):

                                            

                                                                                             

                                                                                               

                                                                                     

                                                                                       

                                                                                                            

                                                                       

                                                                                                                         

                                                                                                                

                                                                                 

                                                                                                    

             

                                                                                                                        

                                                                                                                    

                                                                                                            

                                                                                        

            from torch.export._trace import custom_triton_ops_decomposition_disabled



            if custom_triton_ops_decomposition_disabled():

                return mode.__torch_dispatch__(op, types, args, kwargs)

            else:

                                                                        

                                                                     

                import torch._subclasses



                unrecognized_types = [

                    t

                    for t in types

                    if not issubclass(t, torch._subclasses.FakeTensor)

                    and t

                    not in [

                        torch.Tensor,

                        torch._subclasses.functional_tensor.FunctionalTensor,

                    ]

                ]



                if unrecognized_types:

                    return NotImplemented

                with mode:

                    return fn(*args, **kwargs)



        triton_kernels = get_inner_triton_kernels(fn)

        triton_ops_to_kernels[name] = triton_kernels

        result.register_torch_dispatch(FunctionalTensorMode, functional_decomp)

        return result



    if fn is None:

        return dec

    else:

        return dec(fn)





wrap_triton_enabled = threading.local()

wrap_triton_enabled_default = True





@contextlib.contextmanager

def set_wrap_triton_enabled(enabled: bool) -> Generator[None, None, None]:

    

    try:

        prev = is_wrap_triton_enabled()

        wrap_triton_enabled.value = enabled

        yield

    finally:

        wrap_triton_enabled.value = prev





def is_wrap_triton_enabled() -> bool:

    return getattr(wrap_triton_enabled, "value", wrap_triton_enabled_default)





def capture_triton(triton_kernel: Callable, /) -> Any:

    

    return wrap_triton(triton_kernel)





@exposed_in("torch.library")

def wrap_triton(triton_kernel: Callable, /) -> Any:

    

    from triton.runtime.autotuner import Autotuner

    from triton.runtime.jit import JITFunction



    from torch._higher_order_ops.triton_kernel_wrap import TraceableTritonKernelWrapper



    if not isinstance(triton_kernel, (JITFunction, Autotuner)):

        raise RuntimeError(

            "wrap_triton only works on functions annotated with triton.jit or triton.autotune"

        )

    if not is_wrap_triton_enabled():

        return triton_kernel

    return TraceableTritonKernelWrapper(triton_kernel, None, None)

