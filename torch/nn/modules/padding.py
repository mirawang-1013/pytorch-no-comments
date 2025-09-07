                          

from collections.abc import Sequence



import torch.nn.functional as F

from torch import Tensor

from torch.nn.common_types import _size_2_t, _size_4_t, _size_6_t



from .module import Module

from .utils import _ntuple, _pair, _quadruple





                                        



__all__ = [

    "CircularPad1d",

    "CircularPad2d",

    "CircularPad3d",

    "ConstantPad1d",

    "ConstantPad2d",

    "ConstantPad3d",

    "ReflectionPad1d",

    "ReflectionPad2d",

    "ReflectionPad3d",

    "ReplicationPad1d",

    "ReplicationPad2d",

    "ReplicationPad3d",

    "ZeroPad1d",

    "ZeroPad2d",

    "ZeroPad3d",

]





class _CircularPadNd(Module):

    __constants__ = ["padding"]

    padding: Sequence[int]



    def _check_input_dim(self, input):

        raise NotImplementedError



    def forward(self, input: Tensor) -> Tensor:

        self._check_input_dim(input)

        return F.pad(input, self.padding, "circular")



    def extra_repr(self) -> str:

        return f"{self.padding}"





class CircularPad1d(_CircularPadNd):

    



    padding: tuple[int, int]



    def __init__(self, padding: _size_2_t) -> None:

        super().__init__()

        self.padding = _pair(padding)



    def _check_input_dim(self, input) -> None:

        if input.dim() != 2 and input.dim() != 3:

            raise ValueError(f"expected 2D or 3D input (got {input.dim()}D input)")





class CircularPad2d(_CircularPadNd):

    



    padding: tuple[int, int, int, int]



    def __init__(self, padding: _size_4_t) -> None:

        super().__init__()

        self.padding = _quadruple(padding)



    def _check_input_dim(self, input) -> None:

        if input.dim() != 3 and input.dim() != 4:

            raise ValueError(f"expected 3D or 4D input (got {input.dim()}D input)")





class CircularPad3d(_CircularPadNd):

    



    padding: tuple[int, int, int, int, int, int]



    def __init__(self, padding: _size_6_t) -> None:

        super().__init__()

        self.padding = _ntuple(6)(padding)



    def _check_input_dim(self, input) -> None:

        if input.dim() != 4 and input.dim() != 5:

            raise ValueError(f"expected 4D or 5D input (got {input.dim()}D input)")





class _ConstantPadNd(Module):

    __constants__ = ["padding", "value"]

    value: float

    padding: Sequence[int]



    def __init__(self, value: float) -> None:

        super().__init__()

        self.value = value



    def forward(self, input: Tensor) -> Tensor:

        return F.pad(input, self.padding, "constant", self.value)



    def extra_repr(self) -> str:

        return f"padding={self.padding}, value={self.value}"





class ConstantPad1d(_ConstantPadNd):

    



    padding: tuple[int, int]



    def __init__(self, padding: _size_2_t, value: float) -> None:

        super().__init__(value)

        self.padding = _pair(padding)





class ConstantPad2d(_ConstantPadNd):

    



    __constants__ = ["padding", "value"]

    padding: tuple[int, int, int, int]



    def __init__(self, padding: _size_4_t, value: float) -> None:

        super().__init__(value)

        self.padding = _quadruple(padding)





class ConstantPad3d(_ConstantPadNd):

    



    padding: tuple[int, int, int, int, int, int]



    def __init__(self, padding: _size_6_t, value: float) -> None:

        super().__init__(value)

        self.padding = _ntuple(6)(padding)





class _ReflectionPadNd(Module):

    __constants__ = ["padding"]

    padding: Sequence[int]



    def forward(self, input: Tensor) -> Tensor:

        return F.pad(input, self.padding, "reflect")



    def extra_repr(self) -> str:

        return f"{self.padding}"





class ReflectionPad1d(_ReflectionPadNd):

    



    padding: tuple[int, int]



    def __init__(self, padding: _size_2_t) -> None:

        super().__init__()

        self.padding = _pair(padding)





class ReflectionPad2d(_ReflectionPadNd):

    



    padding: tuple[int, int, int, int]



    def __init__(self, padding: _size_4_t) -> None:

        super().__init__()

        self.padding = _quadruple(padding)





class ReflectionPad3d(_ReflectionPadNd):

    



    padding: tuple[int, int, int, int, int, int]



    def __init__(self, padding: _size_6_t) -> None:

        super().__init__()

        self.padding = _ntuple(6)(padding)





class _ReplicationPadNd(Module):

    __constants__ = ["padding"]

    padding: Sequence[int]



    def forward(self, input: Tensor) -> Tensor:

        return F.pad(input, self.padding, "replicate")



    def extra_repr(self) -> str:

        return f"{self.padding}"





class ReplicationPad1d(_ReplicationPadNd):

    



    padding: tuple[int, int]



    def __init__(self, padding: _size_2_t) -> None:

        super().__init__()

        self.padding = _pair(padding)





class ReplicationPad2d(_ReplicationPadNd):

    



    padding: tuple[int, int, int, int]



    def __init__(self, padding: _size_4_t) -> None:

        super().__init__()

        self.padding = _quadruple(padding)





class ReplicationPad3d(_ReplicationPadNd):

    



    padding: tuple[int, int, int, int, int, int]



    def __init__(self, padding: _size_6_t) -> None:

        super().__init__()

        self.padding = _ntuple(6)(padding)





class ZeroPad1d(ConstantPad1d):

    



    padding: tuple[int, int]



    def __init__(self, padding: _size_2_t) -> None:

        super().__init__(padding, 0.0)



    def extra_repr(self) -> str:

        

        return f"{self.padding}"





class ZeroPad2d(ConstantPad2d):

    



    padding: tuple[int, int, int, int]



    def __init__(self, padding: _size_4_t) -> None:

        super().__init__(padding, 0.0)



    def extra_repr(self) -> str:

        

        return f"{self.padding}"





class ZeroPad3d(ConstantPad3d):

    



    padding: tuple[int, int, int, int, int, int]



    def __init__(self, padding: _size_6_t) -> None:

        super().__init__(padding, 0.0)



    def extra_repr(self) -> str:

        

        return f"{self.padding}"

