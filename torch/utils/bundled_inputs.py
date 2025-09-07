                      

                          

from typing import Any, TypeVar, Optional, NamedTuple, Union, Callable

from collections.abc import Sequence

import textwrap

import torch

from torch._C import TupleType, ListType

from torch.jit._recursive import wrap_cpp_module





T = TypeVar("T")



MAX_RAW_TENSOR_SIZE = 16



class InflatableArg(NamedTuple):

    



    value: Any

    fmt: str = "{}"

    fmt_fn: str = ""





def bundle_inputs(

        model: torch.jit.ScriptModule,

        inputs: Union[Optional[Sequence[tuple[Any, ...]]], dict[Callable, Optional[Sequence[tuple[Any, ...]]]]],

        info: Optional[Union[list[str], dict[Callable, list[str]]]] = None,

        *,

        _receive_inflate_expr: Optional[list[str]] = None,

) -> torch.jit.ScriptModule:

    

    if not isinstance(model, torch.jit.ScriptModule):

        raise Exception("Only ScriptModule is supported.")                



    ignored_methods, ignored_attrs = _get_bundled_inputs_attributes_and_methods(model)

    clone = torch._C._hack_do_not_use_clone_module_with_class(                              

        model._c,

        ignored_methods,

        ignored_attrs,

    )



                                                                                                      

                                                                                      

    cloned_module = wrap_cpp_module(clone)

    if isinstance(inputs, dict):

        assert isinstance(info, dict) or info is None

        augment_many_model_functions_with_bundled_inputs(cloned_module, inputs, _receive_inflate_expr, info)

    else:

        assert isinstance(info, list) or info is None

        augment_model_with_bundled_inputs(cloned_module, inputs, _receive_inflate_expr, info)

    return cloned_module



def augment_model_with_bundled_inputs(

        model: torch.jit.ScriptModule,

        inputs: Optional[Sequence[tuple[Any, ...]]] = None,

        _receive_inflate_expr: Optional[list[str]] = None,                  

        info: Optional[list[str]] = None,                                                                 

        skip_size_check=False,

) -> None:

    

    if not isinstance(model, torch.jit.ScriptModule):

        raise Exception("Only ScriptModule is supported.")                



    forward: Callable = model.forward



                                                                  

    if not hasattr(forward, "__name__"):

        forward.__name__ = 'forward'

    augment_many_model_functions_with_bundled_inputs(

        model,

        inputs={forward : inputs},

        _receive_inflate_expr=_receive_inflate_expr,

        info={forward : info} if info else None,

        skip_size_check=skip_size_check,

    )





def augment_many_model_functions_with_bundled_inputs(

        model: torch.jit.ScriptModule,

        inputs: dict[Callable, Optional[Sequence[tuple[Any, ...]]]],

        _receive_inflate_expr: Optional[list[str]] = None,                  

        info: Optional[dict[Callable, list[str]]] = None,                                                                      

        skip_size_check=False,

) -> None:

    

    if not isinstance(model, torch.jit.ScriptModule):

        raise Exception("Only ScriptModule is supported.")                



    if not inputs:

        raise Exception("Please provide inputs for at least 1 function")                



    if hasattr(model, "get_all_bundled_inputs") or hasattr(model, "get_bundled_inputs_functions_and_info"):

        raise Exception(                

            "Models can only be augmented with bundled inputs once. "

            "This Model seems to have already been augmented with "

            "bundled inputs. Please start afresh with one that "

            "doesn't have bundled inputs.",

        )



    get_bundled_inputs_functions_and_info_template = ""



    for function, input_list in inputs.items():

        if hasattr(function, "__name__"):

            function_name = function.__name__

        else:

            if hasattr(function, "name"):

                function_name = function.name                              

            else:

                raise Exception(                

                    'At least one of your functions has no attribute name please ensure all have one. m.foo.name = "foo"')





        if input_list is not None and not isinstance(input_list, Sequence):

            raise TypeError(f"Error inputs for function {function_name} is not a Sequence")



        function_arg_types = [arg.type for arg in function.schema.arguments[1:]]                              

        deflated_inputs_type: ListType = ListType(TupleType(function_arg_types))

        model._c._register_attribute(f"_bundled_inputs_deflated_{function_name}", deflated_inputs_type, [])



        if hasattr(model, "_generate_bundled_inputs_for_" + function_name):

            if input_list is not None:

                raise Exception(                

                    f"inputs[{function_name}] is not None, but _generate_bundled_inputs_for_{function_name} is already defined"

                )

                                                                                        

        elif input_list is None or len(input_list) == 0:

            raise Exception(                

                f"inputs for {function_name} must be specified if "

                f"_generate_bundled_inputs_for_{function_name} is not already defined"

            )

        else:

                                                             

                                                                          

                                                                             

            deflated_inputs = []

            parts = []

            for inp_idx, args in enumerate(input_list):

                if not isinstance(args, tuple) and not isinstance(args, list):                          

                    raise TypeError(

                        f"Error bundled input for function {function_name} idx: {inp_idx} is not a Tuple or a List"

                    )

                deflated_args = []

                parts.append("(")

                for arg_idx, arg in enumerate(args):

                    inflate_helper_fn_name = _get_inflate_helper_fn_name(arg_idx, inp_idx, function_name)

                    deflated, inflater, helper_definition = _inflate_expr(

                        arg,

                        f"deflated[{inp_idx}][{arg_idx}]",

                        inflate_helper_fn_name,

                        skip_size_check=skip_size_check,

                    )

                    deflated_args.append(deflated)

                    parts.append(f"    {inflater},")

                    if helper_definition:

                        model.define(textwrap.dedent(helper_definition))

                deflated_inputs.append(tuple(deflated_args))

                parts.append("),")

            parts.append("")

            expr = "\n".join(parts)



                                                          

            if _receive_inflate_expr is not None:

                _receive_inflate_expr.append(expr)

            setattr(model, f"_bundled_inputs_deflated_{function_name}", deflated_inputs)

            definition = textwrap.dedent("""
                def _generate_bundled_inputs_for_{name}(self):
                    deflated = self._bundled_inputs_deflated_{name}
                    return [
                {expr}
                    ]
                """).format(expr=expr, name=function_name)

            model.define(definition)



                                                                                             

        model.define(textwrap.dedent("""
            def get_all_bundled_inputs_for_{name}(self):
                all_inputs = self._generate_bundled_inputs_for_{name}()
                assert all_inputs is not None
                return all_inputs
            """).format(name=function_name))



                                              

        inputs_info = repr(info[function]) if info and function in info else '[]'

        get_bundled_inputs_functions_and_info_template += f"""
            temp_dict : Dict[str,List[str]] = { } 
            info: List[str] = {inputs_info}

            temp_dict['info'] = info
            temp_dict['get_inputs_function_name'] = ['get_all_bundled_inputs_for_{function_name}']
            all_inputs['{function_name}'] = temp_dict
            """



                                                                                                         

        if function_name == 'forward':

            model.define(textwrap.dedent("""
                def get_all_bundled_inputs(self):
                    return self.get_all_bundled_inputs_for_forward()
                """))

            model.define(textwrap.dedent("""
                def get_num_bundled_inputs(self):
                    return len(self.get_all_bundled_inputs_for_forward())
                """))



                                                                          

    model.define(textwrap.dedent(f"""
        def get_bundled_inputs_functions_and_info(self):
            all_inputs : Dict[str, Dict[str,List[str]]] = { } 
            {get_bundled_inputs_functions_and_info_template}
            return all_inputs
        """))



def _inflate_expr(

    arg: T, ref: str, inflate_helper_fn_name: str, skip_size_check: bool = False

) -> tuple[Union[T, torch.Tensor], str, Optional[str]]:

                                                    

                                                     

                                                                  

    if isinstance(arg, InflatableArg):

        if arg.fmt_fn:

            if arg.fmt not in ["{}", ""]:

                raise Exception(                

                    f"Bundled input argument at position '{ref}' has "

                    f"both arg.fmt_fn => \n{arg.fmt_fn} "

                    f"\n and arg.fmt  => {arg.fmt}. "

                    "Please choose `arg.fmt` if the deflater is straightforward or "

                    "`arg.fmt_fn` if you need a function."

                )



            helper_definition = arg.fmt_fn.format(inflate_helper_fn_name)

            expr = f"self.{inflate_helper_fn_name}({ref})"



            return arg.value, expr, helper_definition

        else:

            return arg.value, arg.fmt.format(ref), None



    if isinstance(arg, torch.Tensor):

                                                           

        if arg._typed_storage().size() <= MAX_RAW_TENSOR_SIZE or skip_size_check:

            return arg, ref, None

                                                                       

                                                                  

        if arg.is_contiguous() and arg.numel() <= MAX_RAW_TENSOR_SIZE:

            return arg.clone(), ref, None

                                                                                   

                                             

        for fmt in [torch.contiguous_format, torch.channels_last]:

            if arg.is_contiguous(memory_format=fmt) and (arg == arg.flatten()[0]).all().item():

                return (arg.flatten()[0].clone().expand(*arg.size()),

                        f"{ref}.contiguous(memory_format={fmt})", None)

                                                            

                                                

        raise Exception(                

            f"Bundled input argument at position '{ref}' is "

            f"a tensor with storage size {arg._typed_storage().size()}. "

            f"You probably don't want to bundle this as an input. "

        )

    else:

        return arg, ref, None



def _get_bundled_inputs_attributes_and_methods(script_module: torch.jit.ScriptModule) -> tuple[list[str], list[str]]:

    methods: list[str] = []

    attributes: list[str] = []



                                    

    if hasattr(script_module, 'get_all_bundled_inputs'):

        methods.append('get_all_bundled_inputs')

        methods.append('get_num_bundled_inputs')

        methods.append('run_on_bundled_input')



    if hasattr(script_module, 'get_bundled_inputs_functions_and_info'):

        methods.append('get_bundled_inputs_functions_and_info')

        all_info = script_module.get_bundled_inputs_functions_and_info()

        for function_name in all_info:

            methods.append("get_all_bundled_inputs_for_" + function_name)

            methods.append("_generate_bundled_inputs_for_" + function_name)

            attributes.append("_bundled_inputs_deflated_" + function_name)



            bundled_inputs_fn = getattr(

                script_module,

                f"get_all_bundled_inputs_for_{function_name}"

            )

            num_bundled_inputs: int = len(bundled_inputs_fn())



                                                                                          

            func = getattr(script_module, function_name)

            for arg_idx in range(len(func.schema.arguments) - 1):

                for input_idx in range(num_bundled_inputs):

                    helper_fn_name = _get_inflate_helper_fn_name(

                        arg_idx=arg_idx,

                        input_idx=input_idx,

                        function_name=function_name

                    )

                                                                                               

                    if hasattr(script_module, helper_fn_name):

                        methods.append(helper_fn_name)



    return (methods, attributes)





def _get_inflate_helper_fn_name(

    arg_idx: int,

    input_idx: int,

    function_name: str,

) -> str:

    return f"_inflate_helper_for_{function_name}_input_{input_idx}_arg_{arg_idx}"







def bundle_randn(*size, dtype=None):

    

    stub = torch.zeros(1, dtype=dtype).expand(*size)

    return InflatableArg(value=stub, fmt="torch.randn_like({})")





def bundle_large_tensor(t):

    

    return InflatableArg(value=t, fmt="{}")

