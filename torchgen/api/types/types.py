



from __future__ import annotations



from dataclasses import dataclass



from torchgen.api.types.types_base import (

    BaseCppType,

    BaseCType,

    boolT,

    byteT,

    charT,

    CType,

    doubleT,

    floatT,

    int32T,

    longT,

    shortT,

)

from torchgen.model import BaseTy, ScalarType





TENSOR_LIST_LIKE_CTYPES = [

    "at::TensorList",

    "const c10::List<::std::optional<at::Tensor>> &",

    "const at::ITensorListRef &",

]





halfT = BaseCppType("at", "Half")

complexHalfT = BaseCppType(

    "c10", "complex<c10::Half>"

)                                            

complexFloatT = BaseCppType("c10", "complex<float>")

complexDoubleT = BaseCppType("c10", "complex<double>")

bfloat16T = BaseCppType("at", "BFloat16")

float8_e5m2T = BaseCppType("at", "Float8_e5m2")

float8_e5m2fnuzT = BaseCppType("at", "Float8_e5m2fnuz")

float8_e4m3fnT = BaseCppType("at", "Float8_e4m3fn")

float8_e4m3fnuzT = BaseCppType("at", "Float8_e4m3fnuz")

float8_e8m0fnuT = BaseCppType("at", "Float8_e8m0fnu")

stringT = BaseCppType("c10", "string_view")

generatorT = BaseCppType("at", "Generator")

scalarTypeT = BaseCppType("at", "ScalarType")

tensorT = BaseCppType("at", "Tensor")

optionalTensorRefT = BaseCppType("at", "OptionalTensorRef")

tensorListT = BaseCppType("at", "TensorList")

iTensorListRefT = BaseCppType("at", "ITensorListRef")

iOptTensorListRefT = BaseCppType("at", "IOptTensorListRef")

dimnameT = BaseCppType("at", "Dimname")

dimnameListT = BaseCppType("at", "DimnameList")

dimVectorT = BaseCppType("at", "DimVector")

layoutT = BaseCppType("at", "Layout")

deviceT = BaseCppType("at", "Device")

deviceIndexT = BaseCppType("at", "DeviceIndex")

scalarT = BaseCppType("at", "Scalar")

optionalScalarRefT = BaseCppType("at", "OptionalScalarRef")

memoryFormatT = BaseCppType("at", "MemoryFormat")

qschemeT = BaseCppType("at", "QScheme")

storageT = BaseCppType("at", "Storage")

streamT = BaseCppType("at", "Stream")

intArrayRefT = BaseCppType("at", "IntArrayRef")

optionalIntArrayRefT = BaseCppType("at", "OptionalIntArrayRef")

optionalSymIntArrayRefT = BaseCppType("at", "OptionalSymIntArrayRef")

tensorOptionsT = BaseCppType("at", "TensorOptions")

typeAndSizeT = BaseCppType("torch::autograd::generated", "TypeAndSize")

tensorGeometryT = BaseCppType("at", "TensorGeometry")

SymIntT = BaseCppType("c10", "SymInt")

symIntArrayRefT = BaseCppType("c10", "SymIntArrayRef")



                                                                             

                                                                   

scalar_t = BaseCppType("", "scalar_t")

opmath_t = BaseCppType("", "opmath_t")



ScalarTypeToCppMapping: dict[ScalarType, BaseCppType] = {

    ScalarType.Byte: byteT,

    ScalarType.Char: charT,

    ScalarType.Short: shortT,

    ScalarType.Int: int32T,

    ScalarType.Long: longT,

    ScalarType.Half: halfT,

    ScalarType.Float: floatT,

    ScalarType.Double: doubleT,

    ScalarType.ComplexHalf: complexHalfT,

    ScalarType.ComplexFloat: complexFloatT,

    ScalarType.ComplexDouble: complexDoubleT,

    ScalarType.Bool: boolT,

    ScalarType.Float8_e5m2: float8_e5m2T,

    ScalarType.Float8_e5m2fnuz: float8_e5m2fnuzT,

    ScalarType.Float8_e4m3fn: float8_e4m3fnT,

    ScalarType.Float8_e4m3fnuz: float8_e4m3fnuzT,

    ScalarType.Float8_e8m0fnu: float8_e8m0fnuT,

}



BaseTypeToCppMapping: dict[BaseTy, BaseCppType] = {

    BaseTy.int: longT,

    BaseTy.float: doubleT,

    BaseTy.bool: boolT,

    BaseTy.str: stringT,

    BaseTy.Generator: generatorT,

    BaseTy.ScalarType: scalarTypeT,

    BaseTy.Tensor: tensorT,

    BaseTy.Dimname: dimnameT,

    BaseTy.DimVector: dimVectorT,

    BaseTy.Layout: layoutT,

    BaseTy.Device: deviceT,

    BaseTy.DeviceIndex: deviceIndexT,

    BaseTy.Scalar: scalarT,

    BaseTy.MemoryFormat: memoryFormatT,

    BaseTy.QScheme: qschemeT,

    BaseTy.Storage: storageT,

    BaseTy.Stream: streamT,

    BaseTy.SymInt: SymIntT,

}



                                                             





@dataclass(frozen=True)

class OptionalCType(CType):

    elem: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

                                              

        return f"::std::optional<{self.elem.cpp_type()}>"



    def remove_const_ref(self) -> CType:

        return OptionalCType(self.elem.remove_const_ref())





@dataclass(frozen=True)

class ListCType(CType):

    elem: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

                                              

        return f"c10::List<{self.elem.cpp_type()}>"



    def remove_const_ref(self) -> CType:

        return ListCType(self.elem.remove_const_ref())





@dataclass(frozen=True)

class ArrayRefCType(CType):

    elem: CType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

                                              

        return f"at::ArrayRef<{self.elem.cpp_type()}>"



    def remove_const_ref(self) -> CType:

        return ArrayRefCType(self.elem.remove_const_ref())





@dataclass(frozen=True)

class VectorizedCType(CType):

                                                                

                                                                            

                                                                     

                          

    elem: BaseCType



    def cpp_type(self, *, strip_ref: bool = False) -> str:

        return f"at::vec::Vectorized<{self.elem.cpp_type()}>"



    def remove_const_ref(self) -> CType:

        return self

