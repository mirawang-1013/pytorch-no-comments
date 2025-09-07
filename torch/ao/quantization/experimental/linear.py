                          

import numpy as np

import numpy.typing as npt



import torch

from torch.ao.nn.quantized.modules.utils import WeightedQuantizedModule

from torch.ao.quantization.experimental.observer import APoTObserver

from torch.ao.quantization.experimental.quantizer import quantize_APoT





class LinearAPoT(WeightedQuantizedModule):

    



    def __init__(self, weight2quantize: torch.Tensor, b: int, k: int):

        assert weight2quantize.dim() == 2

        assert b % k == 0



        super().__init__()



        self.b = b

        self.k = k

        self.n = self.b // self.k



        observer = APoTObserver(b=self.b, k=self.k)



        observer(weight2quantize)



        (

            self.alpha,

            self.gamma,

            self.quantization_levels,

            self.level_indices,

        ) = observer.calculate_qparams(signed=False)



        quantized_weight = quantize_APoT(

            weight2quantize,

            self.alpha,

            self.gamma,

            self.quantization_levels,

            self.level_indices,

        )

        self.weight = quantized_weight.data

        self.weight_transposed = torch.transpose(self.weight, 0, 1)



    def decompose_APoT(self, x):

        

                                                       

        x = x[2:]



                                   

        blocks = []



        while x:

            blocks.append(x[0 : self.k])

            x = x[self.k :]



        return blocks



    def bitshift_mul(self, weight_val, r):

        

        product = 0



        idx = len(weight_val) - 1

        place = 0



        while idx >= 0:

            block = weight_val[idx]



                                     

            block = block[::-1]



            curr_block_result = 0



            for ele in block:

                if int(ele):

                    curr_block_result += r << place

                place += 1



            idx -= 1

            product += curr_block_result



        return product



    def matmul(self, decomposed_weight, activation):

        

        rows1 = activation.size(dim=0)

        rows2 = decomposed_weight.shape[0]

        cols2 = decomposed_weight.shape[1]



        result = torch.zeros(rows1, cols2)



                                                      

        for i in range(rows1):

            for j in range(cols2):

                for k in range(rows2):

                    weight_val = decomposed_weight[k][j]

                    r = int(activation[i][k])



                    product = self.bitshift_mul(weight_val, r)



                    result[i][j] += product



        return result



    def forward(self, activation: torch.Tensor) -> torch.FloatTensor:

        

        assert activation.dim() == 2



        weight_rows = self.weight_transposed.size()[0]

        weight_cols = self.weight_transposed.size()[1]



        decomposed_weight: npt.NDArray = np.empty(

            shape=(weight_rows, weight_cols), dtype=object

        )

        for row in range(weight_rows):

            for col in range(weight_cols):

                decomposed_weight[row][col] = self.decompose_APoT(

                    bin(self.weight_transposed[row][col])

                )



        result = self.matmul(decomposed_weight, activation).type(torch.FloatTensor)



        return result



    @classmethod

    def from_reference(                          

        cls,

        ref_qlinear,

        alpha: torch.Tensor,

        gamma: torch.Tensor,

        quantization_levels: torch.Tensor,

        level_indices: torch.Tensor,

    ):

        raise NotImplementedError

