import torch

from torch import Tensor





def sgd_out_of_place(param, grad, weight_decay, lr, maximize) -> Tensor:

    

    return torch.ops.libtorch_agnostic.sgd_out_of_place.default(

        param, grad, weight_decay, lr, maximize

    )





def identity(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.identity.default(t)





def my_abs(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_abs.default(t)





def my_is_cpu(t) -> bool:

    

    return torch.ops.libtorch_agnostic.my_is_cpu.default(t)





def my_ones_like(tensor, device) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_ones_like.default(tensor, device)





def exp_neg_is_leaf(t1, t2, t3) -> tuple[Tensor, Tensor, bool]:

    

    return torch.ops.libtorch_agnostic.exp_neg_is_leaf.default(t1, t2, t3)





def neg_exp(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.neg_exp.default(t)





def divide_neg_exp(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.divide_neg_exp.default(t)





def is_contiguous(t) -> bool:

    

    return torch.ops.libtorch_agnostic.is_contiguous.default(t)





def my_transpose(t, dim0, dim1) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_transpose.default(t, dim0, dim1)





def my_empty_like(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_empty_like.default(t)





def my_zero_(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_zero_.default(t)





def my_amax(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_amax.default(t)





def my_amax_vec(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_amax_vec.default(t)





def fill_infinity(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.fill_infinity.default(t)





def test_default_constructor(defined) -> bool:

    

    return torch.ops.libtorch_agnostic.test_default_constructor.default(defined)





def my_pad(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_pad.default(t)





def my_narrow(t, dim, start, length) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_narrow.default(t, dim, start, length)





def test_device_guard(device_index) -> int:

    

    return torch.ops.libtorch_agnostic.test_device_guard.default(device_index)





def test_device_guard_set_index() -> int:

    

    return torch.ops.libtorch_agnostic.test_device_guard_set_index.default()





def test_stream(device_index) -> int:

    

    return torch.ops.libtorch_agnostic.test_stream.default(device_index)





def test_get_current_device_index() -> int:

    

    return torch.ops.libtorch_agnostic.test_get_current_device_index.default()





def my_new_empty_dtype_variant(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_new_empty_dtype_variant.default(t)





def my_new_zeros_dtype_variant(t) -> Tensor:

    

    return torch.ops.libtorch_agnostic.my_new_zeros_dtype_variant.default(t)

