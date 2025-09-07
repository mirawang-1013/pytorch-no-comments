                     



r"""Importing this file includes common utility methods for checking quantized
tensors and modules.
"""

import numpy as np

import torch

from torch import Tensor

from contextlib import contextmanager

from torch.testing._internal.common_utils import TEST_WITH_TSAN, IS_PPC, IS_MACOS, IS_WINDOWS



supported_qengines = torch.backends.quantized.supported_engines

                                                                                               

                                 

if 'qnnpack' in supported_qengines and any([IS_PPC, TEST_WITH_TSAN, IS_MACOS, IS_WINDOWS]):

    supported_qengines.remove('qnnpack')



def _conv_output_shape(input_size, kernel_size, padding, stride, dilation,

                       output_padding=0):

    

    return np.floor((input_size + 2 * padding - kernel_size - (kernel_size - 1)

                     * (dilation - 1)) / stride) + 2 * output_padding + 1



                         

def _quantize(x, scale, zero_point, qmin=None, qmax=None, dtype=np.uint8):

    

    if qmin is None:

        qmin = np.iinfo(dtype).min

    if qmax is None:

        qmax = np.iinfo(dtype).max

    qx = np.round(x / scale + zero_point).astype(np.int64)

    qx = np.clip(qx, qmin, qmax)

    qx = qx.astype(dtype)

    return qx





def _dequantize(qx, scale, zero_point):

    

    x = (qx.astype(float) - zero_point) * scale

    return x





def _requantize(x, multiplier, zero_point, qmin=0, qmax=255, qtype=np.uint8):

    

    qx = (x * multiplier).round() + zero_point

    qx = np.clip(qx, qmin, qmax).astype(qtype)

    return qx



def _calculate_dynamic_qparams(X, dtype, reduce_range=False, qscheme=torch.per_tensor_affine):

    

    assert qscheme in (torch.per_tensor_affine, torch.per_tensor_symmetric)

    if qscheme == torch.per_tensor_symmetric:

        assert dtype == torch.qint8

    if isinstance(X, torch.Tensor):

        X = X.numpy()

    if dtype == torch.qint8:

        if reduce_range:

            qmin, qmax = -64, 63

        else:

            qmin, qmax = -128, 127

    else:                         

        if reduce_range:

            qmin, qmax = 0, 127

        else:

            qmin, qmax = 0, 255

    min_val = X.min()

    max_val = X.max()

    is_symmetric = (qscheme == torch.per_tensor_symmetric)

    if min_val == max_val:

        scale = 1.0

        zero_point = 0

    else:

        if is_symmetric:

            max_val = max(max_val, -min_val)

            min_val = -max_val

            scale = (max_val - min_val) / (qmax - qmin)

            scale = max(scale, np.finfo(np.float32).eps)

            zero_point = 0

        else:

            max_val = max(max_val, 0.0)

            min_val = min(min_val, 0.0)

            scale = (max_val - min_val) / (qmax - qmin)

            scale = max(scale, np.finfo(np.float32).eps)

            zero_point = qmin - round(min_val / scale)

            zero_point = max(qmin, zero_point)

            zero_point = min(qmax, zero_point)

    return [float(scale), int(zero_point)]



def _calculate_dynamic_per_channel_qparams(X, dtype):

    

    if isinstance(X, torch.Tensor):

        X = X.numpy()

    qmin, qmax = torch.iinfo(dtype).min, torch.iinfo(dtype).max

    n_levels = qmax - qmin

    scale = np.zeros(X.shape[0], dtype=np.float64)

    zero_point = np.zeros(X.shape[0], dtype=np.int64)

    for i in range(zero_point.shape[0]):

        min_val = X.min()

        max_val = X.max()

        if min_val == max_val:

            scale[i] = 1.0

            zero_point[i] = 0

        else:

            max_val = max(max_val, 0.0)

            min_val = min(min_val, 0.0)

            scale[i] = (max_val - min_val) / n_levels

            scale[i] = max(scale[i], np.finfo(np.float32).eps)

            zero_point[i] = qmin - round(min_val / scale[i])

            zero_point[i] = max(qmin, zero_point[i])

            zero_point[i] = min(qmax, zero_point[i])



    return scale, zero_point



def _snr(x, x_hat):

    

    if isinstance(x, (list, tuple)):

        assert len(x) == len(x_hat)

        res = [_snr(x[idx], x_hat[idx]) for idx in range(len(x))]

        return res

    if x_hat.is_quantized:

        x_hat = x_hat.dequantize()

    if x.is_quantized:

        x = x.dequantize()

    noise = (x - x_hat).norm()

    if noise == 0:

        return 0.0, float('inf'), float('inf')

    signal = x.norm()

    snr = signal / noise

    snr_db = 20 * snr.log10()

    return signal, noise, snr_db



@contextmanager

def override_quantized_engine(qengine):

    previous = torch.backends.quantized.engine

    torch.backends.quantized.engine = qengine

    try:

        yield

    finally:

        torch.backends.quantized.engine = previous



@contextmanager

def override_cpu_allocator_for_qnnpack(qengine_is_qnnpack):

    try:

        if qengine_is_qnnpack:

            torch._C._set_default_mobile_cpu_allocator()

        yield

    finally:

        if qengine_is_qnnpack:

            torch._C._unset_default_mobile_cpu_allocator()



                                                            

                                                                      

                        

def override_qengines(qfunction):

    def test_fn(*args, **kwargs):

        for qengine in supported_qengines:

            with override_quantized_engine(qengine):

                                                       

                qfunction(*args, **kwargs)

    return test_fn



def qengine_is_fbgemm():

    return torch.backends.quantized.engine == 'fbgemm'

def qengine_is_qnnpack():

    return torch.backends.quantized.engine == 'qnnpack'

def qengine_is_onednn():

    return torch.backends.quantized.engine == 'onednn'

def qengine_is_x86():

    return torch.backends.quantized.engine == 'x86'



                                                                          

def _permute_to_axis_zero(X, axis):

    new_axis_list = list(range(X.dim()))

    new_axis_list[axis] = 0

    new_axis_list[0] = axis

    y = X.permute(tuple(new_axis_list))

    return y, new_axis_list



                                    

                                                                                                                        

def _fake_quantize_per_channel_affine_reference(X, per_channel_scale, per_channel_zero_point, axis, quant_min, quant_max):

    dtype = X.dtype

    X, permute_axis_list = _permute_to_axis_zero(X.to(torch.float32), axis)

    res = torch.zeros_like(X)



    for i in range(X.size()[0]):

        res[i] = (torch.clamp(torch.round(X[i] * (1.0 / per_channel_scale[i]) +

                  per_channel_zero_point[i]), quant_min, quant_max) - per_channel_zero_point[i]) * per_channel_scale[i]



    out = res.permute(tuple(permute_axis_list))

    return out.to(dtype)



                                                                 

                                                                                                                        

def _fake_quantize_per_channel_affine_grad_reference(dY, X, per_channel_scale, per_channel_zero_point, axis, quant_min, quant_max):

    dtype = X.dtype

    X, permute_axis_list = _permute_to_axis_zero(X.to(torch.float32), axis)

    Xq = torch.zeros_like(X)

    for i in range(X.size()[0]):

        Xq[i] = torch.round(X[i] * (1.0 / per_channel_scale[i]) + per_channel_zero_point[i])

    Xq = Xq.permute(tuple(permute_axis_list))

    mask = (Xq >= quant_min) * (Xq <= quant_max)

    res = torch.zeros_like(dY)

    res[mask] = dY[mask]

    return res.to(dtype)



def to_tensor(X, device):

    if not isinstance(X, torch.Tensor):

        X = torch.tensor(X)

    else:

        X = X.detach().clone()

    return X.to(device=torch.device(device), dtype=torch.float32)



                  

                                                                                                                                

def _n_ones(n: int) -> int:

    return (1 << n) - 1



EBITS_F32, MBITS_F32 = 8, 23

F32_EXP_BIAS = _n_ones(EBITS_F32 - 1)



                  

                                                                                                                                

def _f32_to_floatx_unpacked(x: Tensor, ebits: int, mbits: int) -> Tensor:

    

    assert x.dtype == torch.float

    assert 1 + ebits + mbits <= 8



                         

    exp_bias = _n_ones(ebits - 1)

    max_int = _n_ones(ebits + mbits)

    sign_mask = 1 << (ebits + mbits)



                               

    magic_adder = _n_ones(MBITS_F32 - mbits - 1)



                                  

    max_normal = 2 ** (_n_ones(ebits) - exp_bias) * (_n_ones(mbits + 1) / (2**mbits))



                            

    min_normal = 2 ** (1 - exp_bias)



    denorm_exp = (

                                             

        (F32_EXP_BIAS - exp_bias)

                                                    

        + (MBITS_F32 - mbits)

                                                              

        + 1

    )

    denorm_mask_int = denorm_exp << MBITS_F32



                                  

    denorm_mask_float = torch.tensor(denorm_mask_int, dtype=torch.int32).view(

        torch.float32

    )



                   

                                                                      

                                              

    x = x.view(torch.int32)

    sign = x & 0x80000000



                                                               

    x = x ^ sign



                                                                           

                                                      

    x = x.view(torch.float)



                                                                           

                                                

    saturate_mask = x >= max_normal

    denormal_mask = torch.logical_and(torch.logical_not(saturate_mask), x < min_normal)

    normal_mask = torch.logical_not(torch.logical_or(saturate_mask, denormal_mask))



     

                                                                              

                    

     



     

                                                                          

     

    denormal_x = x + denorm_mask_float

    denormal_x = denormal_x.view(torch.int32)

    denormal_x -= denorm_mask_int

    denormal_x = denormal_x.to(torch.uint8)



     

                                                                   

     

    normal_x = x.view(torch.int32)

                               

    mant_odd = (normal_x >> (MBITS_F32 - mbits)) & 1

                                           

    val_to_add = ((exp_bias - F32_EXP_BIAS) << MBITS_F32) + magic_adder

    normal_x += val_to_add

                          

    normal_x += mant_odd

                    

    normal_x = normal_x >> (MBITS_F32 - mbits)

    normal_x = normal_x.to(torch.uint8)



     

                          

     

    x = torch.full_like(x, max_int, dtype=torch.uint8)

    x = torch.where(denormal_mask, denormal_x, x)

    x = torch.where(normal_mask, normal_x, x)



                   

    sign_lp = sign >> (MBITS_F32 + EBITS_F32 - mbits - ebits)

    sign_lp = sign_lp.to(torch.uint8)

                                                                             

                                                                               

                                                                          

                 

    sign_lp = sign_lp & sign_mask

    x = x | sign_lp



    return x.to(torch.uint8)





                  

                                                                                                                       

def _floatx_unpacked_to_f32(x: Tensor, ebits: int, mbits: int) -> Tensor:

    

    assert x.dtype == torch.uint8

    assert 1 + ebits + mbits <= 8



    sign_mask = 1 << (ebits + mbits)

    exp_bias = _n_ones(ebits - 1)

    mantissa_mask = _n_ones(mbits)



                   

    sign_lp = x & sign_mask



                                                               

    x_pos = x ^ sign_lp



     

                            

     

    zero_mask = x_pos == 0



     

                                         

     

    denormal_mask = torch.logical_and((x_pos > 0), ((x_pos >> mbits) == 0))



     

                                  

     



                                                                       

    exp_biased_lp = x_pos >> mbits

    exp_biased_f32 = exp_biased_lp - exp_bias + F32_EXP_BIAS

    exp_biased_f32 = exp_biased_f32.to(torch.int32) << MBITS_F32



                                                    

    mantissa_lp_int32 = (x_pos & mantissa_mask).to(torch.int32)

    mantissa_f32 = mantissa_lp_int32 << (MBITS_F32 - mbits)

    result = exp_biased_f32 | mantissa_f32



     

                                                                          

     

    result[zero_mask] = 0



    denormal_exp_biased = 1 - exp_bias + F32_EXP_BIAS



                

                                                            

    if mbits == 1:

        result[denormal_mask] = (denormal_exp_biased - mbits) << MBITS_F32



    else:

                                                      

                  

                      

                                

                   

        for i in range(mbits):

            for mantissa_cmp in range(1 << i, 1 << (i + 1)):

                                                                               

                                                      

                left_shift = mbits - i

                mantissa_f32 = (mantissa_cmp - (1 << i)) << (

                    left_shift + MBITS_F32 - mbits

                )

                exp_biased_f32 = (denormal_exp_biased - left_shift) << MBITS_F32



                                                                            

                                                                                                    

                                                 

                mantissa_lp_int32[mantissa_lp_int32 == mantissa_cmp] = (

                    exp_biased_f32 + mantissa_f32

                )



        result = torch.where(denormal_mask, mantissa_lp_int32, result)



                   

    sign_f32 = sign_lp.to(torch.int32) << (MBITS_F32 - mbits + EBITS_F32 - ebits)

    result = result | sign_f32



    return result.view(torch.float)



                                                                                                           

def ceil_div(a, b):

    return (a + b - 1) // b



def to_blocked(input_matrix) -> torch.Tensor:

    

    rows, cols = input_matrix.shape

    n_row_blocks = ceil_div(rows, 128)

    n_col_blocks = ceil_div(cols, 4)



                                

    padded_rows = n_row_blocks * 128

    padded_cols = n_col_blocks * 4



    padded = input_matrix

                                                                                     

    if (rows, cols) != (padded_rows, padded_cols):

        padded = torch.zeros((padded_rows, padded_cols), device=input_matrix.device, dtype=input_matrix.dtype)

        padded[:rows, :cols] = input_matrix



                          

    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)

    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)



    return rearranged.flatten()

