                          

import math

from typing import Any



import torch

from torch import Tensor

from torch.nn import functional as F, init

from torch.nn.parameter import Parameter, UninitializedParameter



from .lazy import LazyModuleMixin

from .module import Module





__all__ = [

    "Bilinear",

    "Identity",

    "LazyLinear",

    "Linear",

]





class Identity(Module):

    



    def __init__(self, *args: Any, **kwargs: Any) -> None:

        super().__init__()



    def forward(self, input: Tensor) -> Tensor:

        

        return input





class Linear(Module):

    



    __constants__ = ["in_features", "out_features"]

    in_features: int

    out_features: int

    weight: Tensor



    def __init__(

        self,

        in_features: int,

        out_features: int,

        bias: bool = True,

        device=None,

        dtype=None,

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__()

        self.in_features = in_features

        self.out_features = out_features

        self.weight = Parameter(

            torch.empty((out_features, in_features), **factory_kwargs)

        )

        if bias:

            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))

        else:

            self.register_parameter("bias", None)

        self.reset_parameters()



    def reset_parameters(self) -> None:

        

                                                                               

                                                                              

                                                         

        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:

            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)

            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0

            init.uniform_(self.bias, -bound, bound)



    def forward(self, input: Tensor) -> Tensor:

        

        return F.linear(input, self.weight, self.bias)



    def extra_repr(self) -> str:

        

        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"





                                                                              

                                                                      

                                                 

                                                                         

                                          

class NonDynamicallyQuantizableLinear(Linear):

    def __init__(

        self,

        in_features: int,

        out_features: int,

        bias: bool = True,

        device=None,

        dtype=None,

    ) -> None:

        super().__init__(

            in_features, out_features, bias=bias, device=device, dtype=dtype

        )





class Bilinear(Module):

    



    __constants__ = ["in1_features", "in2_features", "out_features"]

    in1_features: int

    in2_features: int

    out_features: int

    weight: Tensor



    def __init__(

        self,

        in1_features: int,

        in2_features: int,

        out_features: int,

        bias: bool = True,

        device=None,

        dtype=None,

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__()

        if in1_features <= 0:

            raise ValueError(f"in1_features must be > 0, but got {in1_features}")

        self.in1_features = in1_features

        self.in2_features = in2_features

        self.out_features = out_features

        self.weight = Parameter(

            torch.empty((out_features, in1_features, in2_features), **factory_kwargs)

        )



        if bias:

            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))

        else:

            self.register_parameter("bias", None)

        self.reset_parameters()



    def reset_parameters(self) -> None:

        

        bound = 1 / math.sqrt(self.weight.size(1))

        init.uniform_(self.weight, -bound, bound)

        if self.bias is not None:

            init.uniform_(self.bias, -bound, bound)



    def forward(self, input1: Tensor, input2: Tensor) -> Tensor:

        

        return F.bilinear(input1, input2, self.weight, self.bias)



    def extra_repr(self) -> str:

        

        return (

            f"in1_features={self.in1_features}, in2_features={self.in2_features}, "

            f"out_features={self.out_features}, bias={self.bias is not None}"

        )





class LazyLinear(LazyModuleMixin, Linear):

    



    cls_to_become = Linear                            

    weight: UninitializedParameter

    bias: UninitializedParameter                            



    def __init__(

        self, out_features: int, bias: bool = True, device=None, dtype=None

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

                                                             

                                        

        super().__init__(0, 0, False)

        self.weight = UninitializedParameter(**factory_kwargs)

        self.out_features = out_features

        if bias:

            self.bias = UninitializedParameter(**factory_kwargs)



    def reset_parameters(self) -> None:

        

        if not self.has_uninitialized_params() and self.in_features != 0:

            super().reset_parameters()



    def initialize_parameters(self, input) -> None:                          

        

        if self.has_uninitialized_params():

            with torch.no_grad():

                self.in_features = input.shape[-1]

                self.weight.materialize((self.out_features, self.in_features))

                if self.bias is not None:

                    self.bias.materialize((self.out_features,))

                self.reset_parameters()

        if self.in_features == 0:

            assert input.shape[-1] == self.weight.shape[-1], (

                f"The in_features inferred from input: {input.shape[-1]} "

                f"is not equal to in_features from self.weight: "

                f"{self.weight.shape[-1]}"

            )

            self.in_features = input.shape[-1]





                                        

