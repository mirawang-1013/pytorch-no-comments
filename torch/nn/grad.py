                          

"""Gradient interface."""



import torch

from torch.nn.modules.utils import _pair, _single, _triple





def conv1d_input(

    input_size,

    weight,

    grad_output,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

):

    

    input = grad_output.new_empty(1).expand(input_size)



    return torch.ops.aten.convolution_backward(

        grad_output,

        input,

        weight,

        None,

        _single(stride),

        _single(padding),

        _single(dilation),

        False,

        [0],

        groups,

        (True, False, False),

    )[0]





def conv1d_weight(

    input,

    weight_size,

    grad_output,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

):

    

    weight = grad_output.new_empty(1).expand(weight_size)



    return torch.ops.aten.convolution_backward(

        grad_output,

        input,

        weight,

        None,

        _single(stride),

        _single(padding),

        _single(dilation),

        False,

        [0],

        groups,

        (False, True, False),

    )[1]





def conv2d_input(

    input_size,

    weight,

    grad_output,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

):

    

    input = grad_output.new_empty(1).expand(input_size)



    return torch.ops.aten.convolution_backward(

        grad_output,

        input,

        weight,

        None,

        _pair(stride),

        _pair(padding),

        _pair(dilation),

        False,

        [0],

        groups,

        (True, False, False),

    )[0]





def conv2d_weight(

    input,

    weight_size,

    grad_output,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

):

    

    weight = grad_output.new_empty(1).expand(weight_size)



    return torch.ops.aten.convolution_backward(

        grad_output,

        input,

        weight,

        None,

        _pair(stride),

        _pair(padding),

        _pair(dilation),

        False,

        [0],

        groups,

        (False, True, False),

    )[1]





def conv3d_input(

    input_size,

    weight,

    grad_output,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

):

    

    input = grad_output.new_empty(1).expand(input_size)



    return torch.ops.aten.convolution_backward(

        grad_output,

        input,

        weight,

        None,

        _triple(stride),

        _triple(padding),

        _triple(dilation),

        False,

        [0],

        groups,

        (True, False, False),

    )[0]





def conv3d_weight(

    input,

    weight_size,

    grad_output,

    stride=1,

    padding=0,

    dilation=1,

    groups=1,

):

    

    weight = grad_output.new_empty(1).expand(weight_size)



    return torch.ops.aten.convolution_backward(

        grad_output,

        input,

        weight,

        None,

        _triple(stride),

        _triple(padding),

        _triple(dilation),

        False,

        [0],

        groups,

        (False, True, False),

    )[1]

