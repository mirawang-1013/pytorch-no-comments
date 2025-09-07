from __future__ import annotations



from torchgen.api import cpp

from torchgen.api.types import Binding, CppSignatureGroup, CType

from torchgen.model import (

    Argument,

    BaseTy,

    BaseType,

    ListType,

    NativeFunction,

    OptionalType,

    Type,

)





                                                                                                                    

                                                                                                                   

                                                                                                                    

                                                                                                                    

                                                                                                             

 

                                             

 

                                     

 

                                                         

                                                                     

                                                                    

                                                                    

                       

                                                                                        

                 

               

                                                                                                

 

                                          

                                                       

                                                            

                                              

             

                                                          

                                                                                                     

                                                                                     

           

                       

              

                                                                                                              

                                                                     

                                        

                                                                   

                                                                   

                                                                                   

 

                                                   

                                                             

                                                                                                                

                                                                          

                                                    

                 

                                                                    

 

                                                                                           

                    

                                                                             

             

           

                                                                  

              

                                                                                                              

                                                          

                                        

                                                                   

                                                                              

                                                                                                                      

                                                                                                                

                                                                            

                    

                                                                  

             

           

 

                       

          

                                    

                          

                          

                    

                                 

          

       

 

                             

          

                       

                                        

       

connector = "\n\t"





                                                    

def name(f: NativeFunction) -> str:

    return f.func.name.unambiguous_name()





                                                           

def convert_arguments(f: NativeFunction) -> tuple[list[Binding], list[str]]:

                                                             

    args = (

        CppSignatureGroup.from_native_function(f, method=False)

        .most_faithful_signature()

        .arguments()

    )

    code_list = [

        f"c10::IValue {args[i].name} = std::move(peek(stack, {i}, {len(args)}));"

        for i in range(len(args))

    ] + [""]

    binding_list = []

    for arg in args:

                                 

        if not isinstance(arg.argument, Argument):

            raise Exception(                

                f"Unexpected argument type, expecting `Argument` but got {arg}"

            )

        argument: Argument = arg.argument

        unboxed_name, _, code, decl = argumenttype_ivalue_convert(

            argument.type,

            argument.name,

            mutable=argument.is_write,

        )

        code_list.extend(decl)

        code_list.extend(code)

        binding_list.append(arg.with_name(unboxed_name))

    return binding_list, code_list





                                                                                                

                                                  

                                                                                                          

def argumenttype_ivalue_convert(

    t: Type, arg_name: str, *, mutable: bool = False

) -> tuple[str, CType, list[str], list[str]]:

                                                              

    ctype = cpp.argumenttype_type(

        t=t, mutable=mutable, binds=arg_name, symint=False

    ).type



    if isinstance(t, BaseType):

        out_name = f"{arg_name}_base"

        code, decl = _gen_code_base_type(

            arg_name=arg_name, out_name=out_name, ctype=ctype

        )

    elif isinstance(t, OptionalType):

        out_name = f"{arg_name}_opt_out"

        code, decl = _gen_code_optional_type(

            arg_name=arg_name,

            out_name=out_name,

            t=t,

            ctype=ctype,

        )

    elif isinstance(t, ListType):

        out_name = f"{arg_name}_list_out"

        code, decl = _gen_code_list_type(

            arg_name=arg_name,

            out_name=out_name,

            t=t,

            ctype=ctype,

        )

    else:

        raise Exception(f"Cannot handle type {t}. arg_name: {arg_name}")                

    return out_name, ctype, code, decl





def _gen_code_base_type(

    arg_name: str, out_name: str, ctype: CType

) -> tuple[list[str], list[str]]:

    return [

        f"{ctype.cpp_type(strip_ref=True)} {out_name} = {arg_name}.to<{ctype.cpp_type(strip_ref=True)}>();"

    ], []





def _gen_code_optional_type(

    arg_name: str, out_name: str, t: OptionalType, ctype: CType

) -> tuple[list[str], list[str]]:

    in_name = f"{arg_name}_opt_in"

    res_name, _, res_code, decl = argumenttype_ivalue_convert(t.elem, in_name)

    return (

        f"""
auto {arg_name}_opt = {arg_name}.toOptional<c10::IValue>();
{ctype.cpp_type(strip_ref=True)} {out_name};
if ({arg_name}_opt.has_value()) { 
    const c10::IValue {in_name} = {arg_name}_opt.value();
    {connector.join(res_code)}
    {out_name} = {ctype.cpp_type(strip_ref=True)}({res_name});
}  else { 
    {out_name} = {ctype.cpp_type(strip_ref=True)}();
} 
        """.split("\n"),

        decl,

    )





def _gen_code_list_type(

    arg_name: str, out_name: str, t: ListType, ctype: CType

) -> tuple[list[str], list[str]]:

    in_name = f"{arg_name}_list_in"

    elem_name = f"{arg_name}_elem"

    code = [f"const c10::List<c10::IValue> {in_name} = {arg_name}.toList();"]

    res_name, res_ctype, res_code, decl = argumenttype_ivalue_convert(t.elem, elem_name)

                                               

    if isinstance(t.elem, BaseType) and t.elem.name == BaseTy.bool and t.size:

        code.extend(

            f"""
{ctype.cpp_type(strip_ref=True)} {out_name} = as_array<{res_ctype.cpp_type(strip_ref=True)}, {t.size}>({in_name});
            """.split("\n")

        )

                                                                                                              

    elif isinstance(t.elem, OptionalType):

        code.extend(

            f"""
{ctype.cpp_type(strip_ref=True)} {out_name};
for (c10::IValue {elem_name}: {in_name}) { 
    {connector.join(res_code)}
    {out_name}.push_back({res_name});
} 
            """.split("\n")

        )

    else:

                                  

        vec_name = arg_name + "_vec"

                                                                                         

        decl.append(f"std::vector<{res_ctype.cpp_type(strip_ref=True)}> {vec_name};")

        code.extend(

            f"""
for (c10::IValue {elem_name}: {in_name}) { 
    {connector.join(res_code)}
    {vec_name}.push_back({res_name});
} 
{ctype.cpp_type(strip_ref=True)} {out_name}({vec_name});
            """.split("\n")

        )

    return code, decl

