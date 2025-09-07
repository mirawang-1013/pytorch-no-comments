                                    



import torch

from torch import quantize_per_tensor

from torch.ao.quantization.observer import MinMaxObserver

from torch.ao.quantization.experimental.observer import APoTObserver

from torch.ao.quantization.experimental.quantizer import APoTQuantizer, quantize_APoT, dequantize_APoT

import unittest

import random



class TestQuantizer(unittest.TestCase):

    

    def test_quantize_APoT_rand_k1(self):

                                                                 

        size = random.randint(1, 20)



                                                                 

        tensor2quantize = 1000 * torch.rand(size, dtype=torch.float)



        apot_observer = APoTObserver(b=8, k=1)

        apot_observer(tensor2quantize)

        alpha, gamma, quantization_levels, level_indices = apot_observer.calculate_qparams(signed=False)



                                          

        qtensor = quantize_APoT(tensor2quantize=tensor2quantize,

                                alpha=alpha,

                                gamma=gamma,

                                quantization_levels=quantization_levels,

                                level_indices=level_indices)



                                                          

        uniform_observer = MinMaxObserver()

        uniform_observer(tensor2quantize)

        scale, zero_point = uniform_observer.calculate_qparams()



        uniform_quantized = quantize_per_tensor(input=tensor2quantize,

                                                scale=scale,

                                                zero_point=zero_point,

                                                dtype=torch.quint8).int_repr()



        qtensor_data = qtensor.data.int()

        uniform_quantized_tensor = uniform_quantized.data.int()



        self.assertTrue(torch.equal(qtensor_data, uniform_quantized_tensor))



    r""" Tests quantize_APoT for k != 1.
        Tests quantize_APoT result on random 1-dim tensor and hardcoded values for
        b=4, k=2 by comparing results to hand-calculated results from APoT paper
        https://arxiv.org/pdf/1909.13144.pdf
        * tensor2quantize: Tensor
        * b: 4
        * k: 2
    """

    def test_quantize_APoT_k2(self):

        



                                               

        tensor2quantize = torch.tensor([0, 0.0215, 0.1692, 0.385, 1, 0.0391])



        observer = APoTObserver(b=4, k=2)

        observer.forward(tensor2quantize)

        alpha, gamma, quantization_levels, level_indices = observer.calculate_qparams(signed=False)



                                          

        qtensor = quantize_APoT(tensor2quantize=tensor2quantize,

                                alpha=alpha,

                                gamma=gamma,

                                quantization_levels=quantization_levels,

                                level_indices=level_indices)



        qtensor_data = qtensor.data.int()



                                                     

                                                                   

                                              

              

                                                                                               

        expected_qtensor = torch.tensor([0, 3, 8, 13, 5, 12], dtype=torch.int32)



        self.assertTrue(torch.equal(qtensor_data, expected_qtensor))



    r""" Tests dequantize_apot result on random 1-dim tensor
        and hardcoded values for b, k.
        Dequant -> quant an input tensor and verify that
        result is equivalent to input
        * tensor2quantize: Tensor
        * b: 4
        * k: 2
    """

    def test_dequantize_quantize_rand_b4(self):

                       

        observer = APoTObserver(4, 2)



                                                                 

        size = random.randint(1, 20)



                                                                  

        tensor2quantize = 1000 * torch.rand(size, dtype=torch.float)



        observer.forward(tensor2quantize)



        alpha, gamma, quantization_levels, level_indices = observer.calculate_qparams(signed=False)



                               

        original_apot = quantize_APoT(tensor2quantize=tensor2quantize,

                                      alpha=alpha,

                                      gamma=gamma,

                                      quantization_levels=quantization_levels,

                                      level_indices=level_indices)



        original_input = torch.clone(original_apot.data).int()



                                

        dequantize_result = dequantize_APoT(apot_tensor=original_apot)



                              

        final_apot = quantize_APoT(tensor2quantize=dequantize_result,

                                   alpha=alpha,

                                   gamma=gamma,

                                   quantization_levels=quantization_levels,

                                   level_indices=level_indices)



        result = final_apot.data.int()



        self.assertTrue(torch.equal(original_input, result))



    r""" Tests dequantize_apot result on random 1-dim tensor
        and hardcoded values for b, k.
        Dequant -> quant an input tensor and verify that
        result is equivalent to input
        * tensor2quantize: Tensor
        * b: 12
        * k: 4
    """

    def test_dequantize_quantize_rand_b6(self):

                       

        observer = APoTObserver(12, 4)



                                                                 

        size = random.randint(1, 20)



                                                                  

        tensor2quantize = 1000 * torch.rand(size, dtype=torch.float)



        observer.forward(tensor2quantize)



        alpha, gamma, quantization_levels, level_indices = observer.calculate_qparams(signed=False)



                               

        original_apot = quantize_APoT(tensor2quantize=tensor2quantize,

                                      alpha=alpha,

                                      gamma=gamma,

                                      quantization_levels=quantization_levels,

                                      level_indices=level_indices)



        original_input = torch.clone(original_apot.data).int()



                                

        dequantize_result = dequantize_APoT(apot_tensor=original_apot)



                              

        final_apot = quantize_APoT(tensor2quantize=dequantize_result,

                                   alpha=alpha,

                                   gamma=gamma,

                                   quantization_levels=quantization_levels,

                                   level_indices=level_indices)



        result = final_apot.data.int()



        self.assertTrue(torch.equal(original_input, result))



    r""" Tests for correct dimensions in dequantize_apot result
         on random 3-dim tensor with random dimension sizes
         and hardcoded values for b, k.
         Dequant an input tensor and verify that
         dimensions are same as input.
         * tensor2quantize: Tensor
         * b: 4
         * k: 2
    """

    def test_dequantize_dim(self):

                       

        observer = APoTObserver(4, 2)



                                                                 

        size1 = random.randint(1, 20)

        size2 = random.randint(1, 20)

        size3 = random.randint(1, 20)



                                                                  

        tensor2quantize = 1000 * torch.rand(size1, size2, size3, dtype=torch.float)



        observer.forward(tensor2quantize)



        alpha, gamma, quantization_levels, level_indices = observer.calculate_qparams(signed=False)



                               

        original_apot = quantize_APoT(tensor2quantize=tensor2quantize,

                                      alpha=alpha,

                                      gamma=gamma,

                                      quantization_levels=quantization_levels,

                                      level_indices=level_indices)



                                

        dequantize_result = dequantize_APoT(apot_tensor=original_apot)



        self.assertEqual(original_apot.data.size(), dequantize_result.size())



    def test_q_apot_alpha(self):

        with self.assertRaises(NotImplementedError):

            APoTQuantizer.q_apot_alpha(self)



if __name__ == '__main__':

    unittest.main()

