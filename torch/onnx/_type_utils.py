                          

"""Utilities for converting and operating on ONNX, JIT and torch types."""



from __future__ import annotations



import enum

import typing

from typing import Literal



import torch

from torch._C import _onnx as _C_onnx

from torch.onnx import errors





if typing.TYPE_CHECKING:

                                                   

    from torch import _C              



ScalarName = Literal[

    "Byte",

    "Char",

    "Double",

    "Float",

    "Half",

    "Int",

    "Long",

    "Short",

    "Bool",

    "ComplexHalf",

    "ComplexFloat",

    "ComplexDouble",

    "QInt8",

    "QUInt8",

    "QInt32",

    "BFloat16",

    "Float8E5M2",

    "Float8E4M3FN",

    "Float8E5M2FNUZ",

    "Float8E4M3FNUZ",

    "Undefined",

]



TorchName = Literal[

    "bool",

    "uint8_t",

    "int8_t",

    "double",

    "float",

    "half",

    "int",

    "int64_t",

    "int16_t",

    "complex32",

    "complex64",

    "complex128",

    "qint8",

    "quint8",

    "qint32",

    "bfloat16",

    "float8_e5m2",

    "float8_e4m3fn",

    "float8_e5m2fnuz",

    "float8_e4m3fnuz",

]





class JitScalarType(enum.IntEnum):

    



                                                                                                                             

    UINT8 = 0

    INT8 = enum.auto()     

    INT16 = enum.auto()     

    INT = enum.auto()     

    INT64 = enum.auto()     

    HALF = enum.auto()     

    FLOAT = enum.auto()     

    DOUBLE = enum.auto()     

    COMPLEX32 = enum.auto()     

    COMPLEX64 = enum.auto()     

    COMPLEX128 = enum.auto()      

    BOOL = enum.auto()      

    QINT8 = enum.auto()      

    QUINT8 = enum.auto()      

    QINT32 = enum.auto()      

    BFLOAT16 = enum.auto()      

    FLOAT8E5M2 = enum.auto()      

    FLOAT8E4M3FN = enum.auto()      

    FLOAT8E5M2FNUZ = enum.auto()      

    FLOAT8E4M3FNUZ = enum.auto()      

    UNDEFINED = enum.auto()      



    @classmethod

    def _from_name(cls, name: ScalarName | TorchName | str | None) -> JitScalarType:

        

        if name is None:

            raise errors.OnnxExporterError("Scalar type name cannot be None")

        if valid_scalar_name(name):

            return _SCALAR_NAME_TO_TYPE[name]                       

        if valid_torch_name(name):

            return _TORCH_NAME_TO_SCALAR_TYPE[name]                       



        raise errors.OnnxExporterError(f"Unknown torch or scalar type: '{name}'")



    @classmethod

    def from_dtype(cls, dtype: torch.dtype | None) -> JitScalarType:

        

        if dtype not in _DTYPE_TO_SCALAR_TYPE:

            raise errors.OnnxExporterError(f"Unknown dtype: {dtype}")

        return _DTYPE_TO_SCALAR_TYPE[dtype]



    @classmethod

    def from_onnx_type(

        cls, onnx_type: int | _C_onnx.TensorProtoDataType | None

    ) -> JitScalarType:

        

        if onnx_type not in _ONNX_TO_SCALAR_TYPE:

            raise errors.OnnxExporterError(f"Unknown onnx_type: {onnx_type}")

        return _ONNX_TO_SCALAR_TYPE[typing.cast(_C_onnx.TensorProtoDataType, onnx_type)]



    @classmethod

    def from_value(

        cls, value: None | torch._C.Value | torch.Tensor, default=None

    ) -> JitScalarType:

        



        if not isinstance(value, (torch._C.Value, torch.Tensor)) or (

            isinstance(value, torch._C.Value) and value.node().mustBeNone()

        ):

                                                                                     

            if default is None:

                raise errors.OnnxExporterError(

                    "value must be either torch._C.Value or torch.Tensor objects."

                )

            elif not isinstance(default, JitScalarType):

                raise errors.OnnxExporterError(

                    "default value must be a JitScalarType object."

                )

            return default



                                                                  

        if isinstance(value, torch.Tensor):

            return cls.from_dtype(value.dtype)

        if isinstance(value.type(), torch.ListType):

            try:

                return cls.from_dtype(value.type().getElementType().dtype())

            except RuntimeError:

                return cls._from_name(str(value.type().getElementType()))

        if isinstance(value.type(), torch._C.OptionalType):

            if value.type().getElementType().dtype() is None:

                if isinstance(default, JitScalarType):

                    return default

                raise errors.OnnxExporterError(

                    "default value must be a JitScalarType object."

                )

            return cls.from_dtype(value.type().getElementType().dtype())



        scalar_type = None

        if value.node().kind() != "prim::Constant" or not isinstance(

            value.type(), torch._C.NoneType

        ):

                                                            

            scalar_type = value.type().scalarType()



        if scalar_type is not None:

            return cls._from_name(scalar_type)



                                                 

        if default is not None:

            return default

        raise errors.SymbolicValueError(

            f"Cannot determine scalar type for this '{type(value.type())}' instance and "

            "a default value was not provided.",

            value,

        )



    def scalar_name(self) -> ScalarName:

        

        return _SCALAR_TYPE_TO_NAME[self]



    def torch_name(self) -> TorchName:

        

        return _SCALAR_TYPE_TO_TORCH_NAME[self]



    def dtype(self) -> torch.dtype:

        

        return _SCALAR_TYPE_TO_DTYPE[self]



    def onnx_type(self) -> _C_onnx.TensorProtoDataType:

        

        if self not in _SCALAR_TYPE_TO_ONNX:

            raise errors.OnnxExporterError(

                f"Scalar type {self} cannot be converted to ONNX"

            )

        return _SCALAR_TYPE_TO_ONNX[self]



    def onnx_compatible(self) -> bool:

        

        return (

            self in _SCALAR_TYPE_TO_ONNX

            and self != JitScalarType.UNDEFINED

            and self != JitScalarType.COMPLEX32

        )





def valid_scalar_name(scalar_name: ScalarName | str) -> bool:

    

    return scalar_name in _SCALAR_NAME_TO_TYPE





def valid_torch_name(torch_name: TorchName | str) -> bool:

    

    return torch_name in _TORCH_NAME_TO_SCALAR_TYPE





                                                                                                        

_SCALAR_TYPE_TO_NAME: dict[JitScalarType, ScalarName] = {

    JitScalarType.BOOL: "Bool",

    JitScalarType.UINT8: "Byte",

    JitScalarType.INT8: "Char",

    JitScalarType.INT16: "Short",

    JitScalarType.INT: "Int",

    JitScalarType.INT64: "Long",

    JitScalarType.HALF: "Half",

    JitScalarType.FLOAT: "Float",

    JitScalarType.DOUBLE: "Double",

    JitScalarType.COMPLEX32: "ComplexHalf",

    JitScalarType.COMPLEX64: "ComplexFloat",

    JitScalarType.COMPLEX128: "ComplexDouble",

    JitScalarType.QINT8: "QInt8",

    JitScalarType.QUINT8: "QUInt8",

    JitScalarType.QINT32: "QInt32",

    JitScalarType.BFLOAT16: "BFloat16",

    JitScalarType.FLOAT8E5M2: "Float8E5M2",

    JitScalarType.FLOAT8E4M3FN: "Float8E4M3FN",

    JitScalarType.FLOAT8E5M2FNUZ: "Float8E5M2FNUZ",

    JitScalarType.FLOAT8E4M3FNUZ: "Float8E4M3FNUZ",

    JitScalarType.UNDEFINED: "Undefined",

}



_SCALAR_NAME_TO_TYPE: dict[ScalarName, JitScalarType] = {

    v: k for k, v in _SCALAR_TYPE_TO_NAME.items()

}



_SCALAR_TYPE_TO_TORCH_NAME: dict[JitScalarType, TorchName] = {

    JitScalarType.BOOL: "bool",

    JitScalarType.UINT8: "uint8_t",

    JitScalarType.INT8: "int8_t",

    JitScalarType.INT16: "int16_t",

    JitScalarType.INT: "int",

    JitScalarType.INT64: "int64_t",

    JitScalarType.HALF: "half",

    JitScalarType.FLOAT: "float",

    JitScalarType.DOUBLE: "double",

    JitScalarType.COMPLEX32: "complex32",

    JitScalarType.COMPLEX64: "complex64",

    JitScalarType.COMPLEX128: "complex128",

    JitScalarType.QINT8: "qint8",

    JitScalarType.QUINT8: "quint8",

    JitScalarType.QINT32: "qint32",

    JitScalarType.BFLOAT16: "bfloat16",

    JitScalarType.FLOAT8E5M2: "float8_e5m2",

    JitScalarType.FLOAT8E4M3FN: "float8_e4m3fn",

    JitScalarType.FLOAT8E5M2FNUZ: "float8_e5m2fnuz",

    JitScalarType.FLOAT8E4M3FNUZ: "float8_e4m3fnuz",

}



_TORCH_NAME_TO_SCALAR_TYPE: dict[TorchName, JitScalarType] = {

    v: k for k, v in _SCALAR_TYPE_TO_TORCH_NAME.items()

}



_SCALAR_TYPE_TO_ONNX = {

    JitScalarType.BOOL: _C_onnx.TensorProtoDataType.BOOL,

    JitScalarType.UINT8: _C_onnx.TensorProtoDataType.UINT8,

    JitScalarType.INT8: _C_onnx.TensorProtoDataType.INT8,

    JitScalarType.INT16: _C_onnx.TensorProtoDataType.INT16,

    JitScalarType.INT: _C_onnx.TensorProtoDataType.INT32,

    JitScalarType.INT64: _C_onnx.TensorProtoDataType.INT64,

    JitScalarType.HALF: _C_onnx.TensorProtoDataType.FLOAT16,

    JitScalarType.FLOAT: _C_onnx.TensorProtoDataType.FLOAT,

    JitScalarType.DOUBLE: _C_onnx.TensorProtoDataType.DOUBLE,

    JitScalarType.COMPLEX64: _C_onnx.TensorProtoDataType.COMPLEX64,

    JitScalarType.COMPLEX128: _C_onnx.TensorProtoDataType.COMPLEX128,

    JitScalarType.BFLOAT16: _C_onnx.TensorProtoDataType.BFLOAT16,

    JitScalarType.UNDEFINED: _C_onnx.TensorProtoDataType.UNDEFINED,

    JitScalarType.COMPLEX32: _C_onnx.TensorProtoDataType.UNDEFINED,

    JitScalarType.QINT8: _C_onnx.TensorProtoDataType.INT8,

    JitScalarType.QUINT8: _C_onnx.TensorProtoDataType.UINT8,

    JitScalarType.QINT32: _C_onnx.TensorProtoDataType.INT32,

    JitScalarType.FLOAT8E5M2: _C_onnx.TensorProtoDataType.FLOAT8E5M2,

    JitScalarType.FLOAT8E4M3FN: _C_onnx.TensorProtoDataType.FLOAT8E4M3FN,

    JitScalarType.FLOAT8E5M2FNUZ: _C_onnx.TensorProtoDataType.FLOAT8E5M2FNUZ,

    JitScalarType.FLOAT8E4M3FNUZ: _C_onnx.TensorProtoDataType.FLOAT8E4M3FNUZ,

}



_ONNX_TO_SCALAR_TYPE = {v: k for k, v in _SCALAR_TYPE_TO_ONNX.items()}



                    

                                                                                   

_SCALAR_TYPE_TO_DTYPE = {

    JitScalarType.BOOL: torch.bool,

    JitScalarType.UINT8: torch.uint8,

    JitScalarType.INT8: torch.int8,

    JitScalarType.INT16: torch.short,

    JitScalarType.INT: torch.int,

    JitScalarType.INT64: torch.int64,

    JitScalarType.HALF: torch.half,

    JitScalarType.FLOAT: torch.float,

    JitScalarType.DOUBLE: torch.double,

    JitScalarType.COMPLEX32: torch.complex32,

    JitScalarType.COMPLEX64: torch.complex64,

    JitScalarType.COMPLEX128: torch.complex128,

    JitScalarType.QINT8: torch.qint8,

    JitScalarType.QUINT8: torch.quint8,

    JitScalarType.QINT32: torch.qint32,

    JitScalarType.BFLOAT16: torch.bfloat16,

    JitScalarType.FLOAT8E5M2: torch.float8_e5m2,

    JitScalarType.FLOAT8E4M3FN: torch.float8_e4m3fn,

    JitScalarType.FLOAT8E5M2FNUZ: torch.float8_e5m2fnuz,

    JitScalarType.FLOAT8E4M3FNUZ: torch.float8_e4m3fnuz,

}



_DTYPE_TO_SCALAR_TYPE = {v: k for k, v in _SCALAR_TYPE_TO_DTYPE.items()}

