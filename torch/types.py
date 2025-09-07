                                                                

                                                                  

                                                                      

                          

import os

from builtins import (              

    bool as _bool,

    bytes as _bytes,

    complex as _complex,

    float as _float,

    int as _int,

    str as _str,

)

from collections.abc import Sequence

from typing import Any, IO, TYPE_CHECKING, Union

from typing_extensions import Self, TypeAlias



                                                                                                        

from torch import (              

    device as _device,

    DispatchKey as DispatchKey,

    dtype as _dtype,

    layout as _layout,

    qscheme as _qscheme,

    Size as Size,

    SymBool as SymBool,

    SymFloat as SymFloat,

    SymInt as SymInt,

    Tensor as Tensor,

)





if TYPE_CHECKING:

    from torch.autograd.graph import GradientEdge





__all__ = ["Number", "Device", "FileLike", "Storage"]



                                                             

                          

_TensorOrTensors: TypeAlias = Union[Tensor, Sequence[Tensor]]                

_TensorOrTensorsOrGradEdge: TypeAlias = Union[                

    Tensor,

    Sequence[Tensor],

    "GradientEdge",

    Sequence["GradientEdge"],

]



_size: TypeAlias = Union[Size, list[int], tuple[int, ...]]                       

_symsize: TypeAlias = Union[Size, Sequence[Union[int, SymInt]]]                       

_dispatchkey: TypeAlias = Union[str, DispatchKey]                       



               

IntLikeType: TypeAlias = Union[int, SymInt]

                   

FloatLikeType: TypeAlias = Union[float, SymFloat]

                 

BoolLikeType: TypeAlias = Union[bool, SymBool]



py_sym_types = (SymInt, SymFloat, SymBool)                                   

PySymType: TypeAlias = Union[SymInt, SymFloat, SymBool]



                                                  

Number: TypeAlias = Union[int, float, bool]

                                         

                                                     

_Number = (int, float, bool)



FileLike: TypeAlias = Union[str, os.PathLike[str], IO[bytes]]



                                                                          

                                                                                

                                                   

Device: TypeAlias = Union[_device, str, int, None]





                                                            

class Storage:

    _cdata: int

    device: _device

    dtype: _dtype

    _torch_load_uninitialized: bool



    def __deepcopy__(self, memo: dict[int, Any]) -> Self:

        raise NotImplementedError



    def _new_shared(self, size: int) -> Self:

        raise NotImplementedError



    def _write_file(

        self,

        f: Any,

        is_real_file: bool,

        save_size: bool,

        element_size: int,

    ) -> None:

        raise NotImplementedError



    def element_size(self) -> int:

        raise NotImplementedError



    def is_shared(self) -> bool:

        raise NotImplementedError



    def share_memory_(self) -> Self:

        raise NotImplementedError



    def nbytes(self) -> int:

        raise NotImplementedError



    def cpu(self) -> Self:

        raise NotImplementedError



    def data_ptr(self) -> int:

        raise NotImplementedError



    def from_file(

        self,

        filename: str,

        shared: bool = False,

        nbytes: int = 0,

    ) -> Self:

        raise NotImplementedError



    def _new_with_file(

        self,

        f: Any,

        element_size: int,

    ) -> Self:

        raise NotImplementedError

