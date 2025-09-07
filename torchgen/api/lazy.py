from __future__ import annotations



from typing import Any



from torchgen.api.types import (

    BaseCppType,

    BaseCType,

    boolT,

    CType,

    deviceT,

    doubleT,

    generatorT,

    layoutT,

    ListCType,

    longT,

    memoryFormatT,

    NamedCType,

    OptionalCType,

    scalarT,

    scalarTypeT,

    stringT,

    SymIntT,

    VectorCType,

)

from torchgen.model import (

    Argument,

    BaseTy,

    BaseType,

    FunctionSchema,

    ListType,

    OperatorName,

    OptionalType,

    Return,

    TensorOptionsArguments,

    Type,

)





_valueT: BaseCppType | None = None





                                                                                

                                                                                

                                                                            

                                                      

 

                                                                               

                                                                               

             

def getValueT() -> BaseCppType:

    global _valueT

    if not _valueT:

        raise NotImplementedError(

            "The value type needs to be set with setValueT() in run_gen_lazy_tensor()"

        )



    return _valueT





def setValueT(val: BaseCppType) -> None:

    global _valueT

    _valueT = val





                                                                                                         

                                                             

tensorListValueT = BaseCppType("torch::lazy", "Value")





def process_ir_type(

    typ: Type, properties: LazyIrProperties, *, symint: bool

) -> BaseCType | VectorCType | OptionalCType | ListCType:

    

    if isinstance(typ, BaseType):

        if typ.name == BaseTy.Tensor:

            return BaseCType(getValueT())

        elif typ.name == BaseTy.Scalar:

            if properties.TreatScalarsAsConstants:

                return BaseCType(scalarT)

                                              

                                                                   

            return BaseCType(getValueT())

        elif typ.name == BaseTy.ScalarType:

            return BaseCType(scalarTypeT)

        elif typ.name == BaseTy.int:

            return BaseCType(longT)

        elif typ.name == BaseTy.SymInt:

            if symint:

                return BaseCType(getValueT())

            else:

                return BaseCType(longT)

        elif typ.name == BaseTy.bool:

            return BaseCType(boolT)

        elif typ.name == BaseTy.float:

            return BaseCType(doubleT)

        elif typ.name == BaseTy.str:

            return BaseCType(stringT)

        elif typ.name == BaseTy.Device:

            return BaseCType(deviceT)

        elif typ.name == BaseTy.Generator:

            return BaseCType(generatorT)

        elif typ.name == BaseTy.Layout:

            return BaseCType(layoutT)

        elif typ.name == BaseTy.MemoryFormat:

            return BaseCType(memoryFormatT)

        else:

            raise AssertionError(f"TODO add support for type {repr(typ)}")

    elif isinstance(typ, OptionalType):

        return OptionalCType(process_ir_type(typ.elem, properties, symint=symint))

    elif isinstance(typ, ListType):

        if str(typ.elem) == "Tensor?":

                                                                                      

            return ListCType(OptionalCType(BaseCType(getValueT())))

        elif str(typ.elem) == "Tensor":

                                                                               

            return BaseCType(tensorListValueT)

        elif typ.elem == BaseType(BaseTy.SymInt):

                                                                          

                                                                         

                                                                           

                                                                          

                                                                           

                                                                           

                                                              

            return VectorCType(BaseCType(longT))



        else:

            return VectorCType(process_ir_type(typ.elem, properties, symint=symint))

    else:

        raise AssertionError(f"unrecognized type {repr(typ)}")





                                                                           

                                                                        

 

                                                                         

                                           

def isValueType(typ: CType, properties: LazyIrProperties | None = None) -> bool:

    

    if isinstance(typ, BaseCType):

                                                                                      

                                                                                

        treat_scalars_as_constants = properties and properties.TreatScalarsAsConstants

        return (

            typ.type == getValueT()

            or (typ.type == scalarT and not treat_scalars_as_constants)

            or typ.type == SymIntT

        )

    elif typ == VectorCType(BaseCType(SymIntT)):

                                    

        return False

    elif isinstance(typ, (OptionalCType, ListCType, VectorCType)):

        return isValueType(typ.elem, properties)

    return False





def isSymIntType(typ: Type) -> bool:

    return isinstance(typ, BaseType) and typ.name == BaseTy.SymInt





def isWrappedScalarType(typ: Type) -> bool:

    

    if isinstance(typ, BaseType):

                                                                                      

                                                                                

        return typ.name == BaseTy.Scalar

    elif isinstance(typ, (OptionalType, ListType)):

        return isWrappedScalarType(typ.elem)

    return False





                                          

def isGeneratorType(typ: Type) -> bool:

    if isinstance(typ, BaseType):

        return typ.name == BaseTy.Generator

    elif isinstance(typ, (OptionalType)):

        return isGeneratorType(typ.elem)

    return False





                                                                      

                      

class LazyArgument:

    name: str

    orig_type: Type

    lazy_type_: CType | None

    is_wrapped_scalar: bool

    is_generator: bool

                                                     

    is_symint_or_list: bool



                                                          

    symint: bool



                                                          

    is_lazy_value: bool



    def __init__(

        self, arg: Argument, properties: LazyIrProperties, *, symint: bool

    ) -> None:

        self.name = arg.name

        self.orig_type = arg.type

        self.symint = symint

        self.is_optional = isinstance(arg.type, OptionalType)

        self.is_generator = isGeneratorType(arg.type)

        self.lazy_type_ = process_ir_type(arg.type, properties, symint=symint)

        self.is_wrapped_scalar = isWrappedScalarType(arg.type)

        self.is_symint_or_list = symint and (

            isSymIntType(arg.type)

            or (isinstance(arg.type, OptionalType) and isSymIntType(arg.type.elem))

                                                                             

                                                                                 

        )



        self.is_lazy_value = isValueType(self.lazy_type, properties)



    @property

    def lazy_type(self) -> CType:

        assert self.lazy_type_ is not None, (

            f"Attempted to access lazy_type for invalid argument {self.name}"

        )

        return self.lazy_type_





class LazyIrProperties:

    



    Properties: tuple[tuple[str, ...], ...] = (

        (

            "ShapePrecompute",                                     

            "ShapeCompute",                                             

            "ShapeCache",                                                

        ),

        (

            "Lower",                               

            "LowerDeclOnly",                                           

        ),

        (

            "CanBeReused",                               

            "CanBeReusedDeclOnly",                                           

        ),

        (

            "CreateFn",                                

            "CreateFnDeclOnly",                                            

        ),

        (

            "TreatScalarsAsConstants",                                                              

        ),

    )



    def __init__(self, *default_properties: str) -> None:

        properties: dict[tuple[str, ...], str | None] = dict.fromkeys(

            LazyIrProperties.Properties

        )

        self.__dict__["properties"] = properties

        for p in default_properties:

            setattr(self, p, True)



    def __getattr__(self, key: str) -> Any:

        properties = self.__dict__["properties"]

        for values in LazyIrProperties.Properties:

            if key in values:

                return properties[values] == key



        return self.__getattribute__(key)



    def __setattr__(self, key: str, value: Any) -> Any:

        properties = self.__dict__["properties"]

        for values in LazyIrProperties.Properties:

            if key in values:

                properties[values] = key if value else None

                return value



        raise KeyError(f"Invalid property: {key}")





                                                                                         

                                                                                        

                                                                                           

                                         

 

                                                                               

class LazyIrSchema:

                                                              

    name: OperatorName



    positional_args: tuple[LazyArgument, ...]

    keyword_args: tuple[LazyArgument, ...]



                                                                       

    returns: tuple[Return, ...]



                                                                            

                                                           

    generator_arg: NamedCType | None = None



                              

    func: FunctionSchema



                                                          

    symint: bool



    properties: LazyIrProperties = LazyIrProperties(

                            

        "ShapePrecompute",

        "Lower",

        "CanBeReused",

    )

    opkind: str | None = None



    def __init__(

        self,

        func: FunctionSchema,

        properties: LazyIrProperties | None = None,

        *,

        symint: bool,

    ) -> None:

        if properties:

            self.properties = properties



        self.func = func

        self.symint = symint

        positional_args: list[LazyArgument] = []

        for arg_field in ["pre_self_positional", "self_arg", "post_self_positional"]:

            if arg_field == "self_arg" and func.arguments.self_arg is not None:

                arg = func.arguments.self_arg.argument

                positional_args.append(

                    LazyArgument(arg, self.properties, symint=symint)

                )

            elif getattr(func.arguments, arg_field) is not None:

                positional_args.extend(

                    LazyArgument(arg, self.properties, symint=symint)

                    for arg in getattr(func.arguments, arg_field)

                )

        self.positional_args = tuple(positional_args)



        keyword_args: list[LazyArgument] = []

        for arg_field in [

            "pre_tensor_options_kwarg_only",

            "tensor_options",

            "post_tensor_options_kwarg_only",

            "out",

        ]:

            curr_args = getattr(func.arguments, arg_field)

            if curr_args is not None:

                if isinstance(curr_args, TensorOptionsArguments):

                    curr_args = curr_args.all()

                for arg in curr_args:

                    if isGeneratorType(arg.type):

                        assert self.generator_arg is None, (

                            "We expect there is only one generator arg"

                        )

                        self.generator_arg = NamedCType(

                            arg.name,

                            arg.type,                         

                        )

                keyword_args.extend(

                    LazyArgument(arg, self.properties, symint=symint)

                    for arg in curr_args

                )

        self.keyword_args = tuple(keyword_args)

        self.name = func.name

        self.returns = func.returns



    @property

    def node_name(self) -> str:

        

        op_name = f"{self.name.name}_{self.name.overload_name}".lower()

        return "".join(word.capitalize() or "" for word in op_name.split("_"))



    @property

    def aten_name(self) -> str:

        return str(self.name.name)



    @property

    def base_name(self) -> str:

        return f"{self.name.name.base}"



    def filtered_args(

        self,

        positional: bool = True,

        keyword: bool = True,

        values: bool = True,

        scalars: bool = True,

        generator: bool = True,

    ) -> list[LazyArgument]:

                                                                                                      

                                                                          

                                                                                                     

                                                                                                         

                                                                  

        args: list[LazyArgument] = []

        if positional:

            args.extend(self.positional_args)

        if keyword:

            args.extend(self.keyword_args)



        if values and scalars and generator:

            return args

        elif values and scalars:

            return [a for a in args if not a.is_generator]

        elif values:

            return [a for a in args if a.is_lazy_value]

        elif scalars:

            return [

                a

                for a in args

                if not a.is_lazy_value and (generator or not a.is_generator)

            ]



        return []



    @property

    def positional_values(self) -> list[LazyArgument]:

        return self.filtered_args(

            positional=True, keyword=False, values=True, scalars=False

        )



    @property

    def positional_scalars(self) -> list[LazyArgument]:

        return self.filtered_args(

            positional=True, keyword=False, values=False, scalars=True

        )



    @property

    def keyword_values(self) -> list[LazyArgument]:

        return self.filtered_args(

            positional=False, keyword=True, values=True, scalars=False

        )



    @property

    def keyword_scalars(self) -> list[LazyArgument]:

        return self.filtered_args(

            positional=False, keyword=True, values=False, scalars=True

        )

