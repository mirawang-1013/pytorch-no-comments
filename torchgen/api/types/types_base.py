



from __future__ import annotations



from abc import ABC, abstractmethod

from dataclasses import dataclass

from enum import auto, Enum

from typing import TYPE_CHECKING, Union





if TYPE_CHECKING:

    from torchgen.model import Argument, SelfArgument, TensorOptionsArguments





                                                            

                                                              

                                                              

                                                               





class SpecialArgName(Enum):

    possibly_redundant_memory_format = auto()





ArgName = Union[str, SpecialArgName]





                                                                                            

@dataclass(frozen=True)

class BaseCppType:

    ns: str | None

    name: str



    def __str__(self) -> str:

        if self.ns is None or self.ns == "":

            return self.name

        return f"{self.ns}::{self.name}"





                                                                                                       

                                                                                   

byteT = BaseCppType("", "uint8_t")

charT = BaseCppType("", "int8_t")

shortT = BaseCppType("", "int16_t")

                                                                           

                                                                           

                                                          

int32T = BaseCppType("", "int32_t")

longT = BaseCppType("", "int64_t")

doubleT = BaseCppType("", "double")

floatT = BaseCppType("", "float")

boolT = BaseCppType("", "bool")

voidT = BaseCppType("", "void")





class CType(ABC):

    @abstractmethod

    def cpp_type(self, *, strip_ref: bool = False) -> str:

        raise NotImplementedError



    @abstractmethod

    def remove_const_ref(self) -> CType:

        return self





@dataclass(frozen=True)

class BaseCType(CType):

    type: BaseCppType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

        return str(self.type)



    def remove_const_ref(self) -> CType:

        return self





@dataclass(frozen=True)

class ConstRefCType(CType):

    elem: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

        if strip_ref:

            return self.elem.cpp_type(strip_ref=strip_ref)

        return f"const {self.elem.cpp_type()} &"



    def remove_const_ref(self) -> CType:

        return self.elem.remove_const_ref()





@dataclass(frozen=True)

class VectorCType(CType):

    elem: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

                                              

        return f"::std::vector<{self.elem.cpp_type()}>"



    def remove_const_ref(self) -> CType:

        return VectorCType(self.elem.remove_const_ref())





@dataclass(frozen=True)

class ArrayCType(CType):

    elem: CType

    size: int



    def cpp_type(self, *, strip_ref: bool = False) -> str:

                                              

        return f"::std::array<{self.elem.cpp_type()},{self.size}>"



    def remove_const_ref(self) -> CType:

        return ArrayCType(self.elem.remove_const_ref(), self.size)





@dataclass(frozen=True)

class TupleCType(CType):

    elems: list[CType]



    def cpp_type(self, *, strip_ref: bool = False) -> str:

                                              

        return f"::std::tuple<{','.join([e.cpp_type() for e in self.elems])}>"



    def remove_const_ref(self) -> CType:

        return TupleCType([e.remove_const_ref() for e in self.elems])





@dataclass(frozen=True)

class MutRefCType(CType):

    elem: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

        if strip_ref:

            return self.elem.cpp_type(strip_ref=strip_ref)

        return f"{self.elem.cpp_type()} &"



    def remove_const_ref(self) -> CType:

        return self.elem.remove_const_ref()





                                                                                              

                                                                           

                                                                        

                                                                               

                                                                             

 





@dataclass(frozen=True)

class NamedCType:

    name: ArgName

    type: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

        return self.type.cpp_type(strip_ref=strip_ref)



    def remove_const_ref(self) -> NamedCType:

        return NamedCType(self.name, self.type.remove_const_ref())



    def with_name(self, name: str) -> NamedCType:

        return NamedCType(name, self.type)





                                                                   

                                                                

                                                                  

                                                                   

                                                           





@dataclass(frozen=True)

class Binding:

    name: str

    nctype: NamedCType

    argument: Argument | TensorOptionsArguments | SelfArgument

                                              

    default: str | None = None



    def rename(self, name: str) -> Binding:

        return Binding(

            name=name,

            nctype=self.nctype,

            argument=self.argument,

            default=self.default,

        )



    @property

    def type(self) -> str:

        return self.nctype.cpp_type()



    def no_default(self) -> Binding:

        return Binding(

            name=self.name,

            nctype=self.nctype,

            default=None,

            argument=self.argument,

        )



    def decl(self, *, func_ptr_cast: bool = False) -> str:

        mb_default = ""

        if self.default is not None:

            mb_default = f"={self.default}"



                                             

        if func_ptr_cast:

            return f"{self.type}"

        else:

            return f"{self.type} {self.name}{mb_default}"



    def defn(self) -> str:

        return f"{self.type} {self.name}"



    def with_name(self, name: str) -> Binding:

        return Binding(

            name=name, nctype=self.nctype, argument=self.argument, default=self.default

        )





                                                                            

                                             





@dataclass(frozen=True)

class Expr:

    expr: str

    type: NamedCType

