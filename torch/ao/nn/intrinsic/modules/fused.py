                          

import torch

from torch.nn import (

    BatchNorm1d,

    BatchNorm2d,

    BatchNorm3d,

    Conv1d,

    Conv2d,

    Conv3d,

    Linear,

    ReLU,

)

from torch.nn.utils.parametrize import type_before_parametrizations





__all__ = [

    "ConvReLU1d",

    "ConvReLU2d",

    "ConvReLU3d",

    "LinearReLU",

    "ConvBn1d",

    "ConvBn2d",

    "ConvBnReLU1d",

    "ConvBnReLU2d",

    "ConvBn3d",

    "ConvBnReLU3d",

    "BNReLU2d",

    "BNReLU3d",

    "LinearBn1d",

    "LinearLeakyReLU",

    "LinearTanh",

    "ConvAdd2d",

    "ConvAddReLU2d",

]





                                                             

class _FusedModule(torch.nn.Sequential):

    pass





class ConvReLU1d(_FusedModule):

    



    def __init__(self, conv, relu):

        assert (

            type_before_parametrizations(conv) == Conv1d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(conv, relu)





class ConvReLU2d(_FusedModule):

    



    def __init__(self, conv, relu):

        assert (

            type_before_parametrizations(conv) == Conv2d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(conv, relu)





class ConvReLU3d(_FusedModule):

    



    def __init__(self, conv, relu):

        assert (

            type_before_parametrizations(conv) == Conv3d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(conv, relu)





class LinearReLU(_FusedModule):

    



    def __init__(self, linear, relu):

        assert (

            type_before_parametrizations(linear) == Linear

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(linear)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(linear, relu)





class ConvBn1d(_FusedModule):

    



    def __init__(self, conv, bn):

        assert (

            type_before_parametrizations(conv) == Conv1d

            and type_before_parametrizations(bn) == BatchNorm1d

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(bn)}"

        )

        super().__init__(conv, bn)





class ConvBn2d(_FusedModule):

    



    def __init__(self, conv, bn):

        assert (

            type_before_parametrizations(conv) == Conv2d

            and type_before_parametrizations(bn) == BatchNorm2d

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(bn)}"

        )

        super().__init__(conv, bn)





class ConvBnReLU1d(_FusedModule):

    



    def __init__(self, conv, bn, relu):

        assert (

            type_before_parametrizations(conv) == Conv1d

            and type_before_parametrizations(bn) == BatchNorm1d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(bn)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(conv, bn, relu)





class ConvBnReLU2d(_FusedModule):

    



    def __init__(self, conv, bn, relu):

        assert (

            type_before_parametrizations(conv) == Conv2d

            and type_before_parametrizations(bn) == BatchNorm2d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(bn)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(conv, bn, relu)





class ConvBn3d(_FusedModule):

    



    def __init__(self, conv, bn):

        assert (

            type_before_parametrizations(conv) == Conv3d

            and type_before_parametrizations(bn) == BatchNorm3d

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(bn)}"

        )

        super().__init__(conv, bn)





class ConvBnReLU3d(_FusedModule):

    



    def __init__(self, conv, bn, relu):

        assert (

            type_before_parametrizations(conv) == Conv3d

            and type_before_parametrizations(bn) == BatchNorm3d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(conv)}"

            f"{type_before_parametrizations(bn)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(conv, bn, relu)





class BNReLU2d(_FusedModule):

    



    def __init__(self, batch_norm, relu):

        assert (

            type_before_parametrizations(batch_norm) == BatchNorm2d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(batch_norm)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(batch_norm, relu)





class BNReLU3d(_FusedModule):

    



    def __init__(self, batch_norm, relu):

        assert (

            type_before_parametrizations(batch_norm) == BatchNorm3d

            and type_before_parametrizations(relu) == ReLU

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(batch_norm)}"

            f"{type_before_parametrizations(relu)}"

        )

        super().__init__(batch_norm, relu)





class LinearBn1d(_FusedModule):

    



    def __init__(self, linear, bn):

        assert (

            type_before_parametrizations(linear) == Linear

            and type_before_parametrizations(bn) == BatchNorm1d

        ), (

            f"Incorrect types for input modules{type_before_parametrizations(linear)}"

            f"{type_before_parametrizations(bn)}"

        )

        super().__init__(linear, bn)





class LinearLeakyReLU(_FusedModule):

    



    def __init__(self, linear, leaky_relu):

        assert type(linear) == Linear and type(leaky_relu) == torch.nn.LeakyReLU, (

            f"Incorrect types for input modules{type(linear)}{type(leaky_relu)}"

        )

        super().__init__(linear, leaky_relu)





class LinearTanh(_FusedModule):

    



    def __init__(self, linear, tanh):

        assert type(linear) == Linear and type(tanh) == torch.nn.Tanh, (

            f"Incorrect types for input modules{type(linear)}{type(tanh)}"

        )

        super().__init__(linear, tanh)





class ConvAdd2d(_FusedModule):

    



    def __init__(self, conv, add):

        super().__init__(conv)

        self.add = add



    def forward(self, x1, x2):                          

        return self.add(self[0](x1), x2)





class ConvAddReLU2d(_FusedModule):

    



    def __init__(self, conv, add, relu):

        super().__init__(conv)

        self.add = add

        self.relu = relu



    def forward(self, x1, x2):                          

        return self.relu(self.add(self[0](x1), x2))

