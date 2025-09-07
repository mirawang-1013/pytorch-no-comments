                                               

              

import torch

from torch.testing._internal.common_utils import TEST_NUMPY





if TEST_NUMPY:

    import numpy as np



                                                               

                                              



                

reveal_type(torch.tensor([[0.1, 1.2], [2.2, 3.1], [4.9, 5.2]]))               

reveal_type(torch.tensor([0, 1]))               

reveal_type(

    torch.tensor(

        [[0.11111, 0.222222, 0.3333333]],

        dtype=torch.float64,

        device=torch.device("cuda:0"),

    )

)               

reveal_type(torch.tensor(3.14159))               



                         

i = torch.tensor([[0, 1, 1], [2, 0, 2]])               

v = torch.tensor([3, 4, 5], dtype=torch.float32)               

reveal_type(torch.sparse_coo_tensor(i, v, [2, 4]))               

reveal_type(torch.sparse_coo_tensor(i, v))               

reveal_type(

    torch.sparse_coo_tensor(

        i, v, [2, 4], dtype=torch.float64, device=torch.device("cuda:0")

    )

)               

reveal_type(torch.sparse_coo_tensor(torch.empty([1, 0]), [], [1]))               

reveal_type(

    torch.sparse_coo_tensor(torch.empty([1, 0]), torch.empty([0, 2]), [1, 2])

)               



                 

if TEST_NUMPY:

    a = np.array([1, 2, 3])

    reveal_type(torch.as_tensor(a))               

    reveal_type(torch.as_tensor(a, device=torch.device("cuda")))               



                  

x = torch.randn(3, 3)

reveal_type(torch.as_strided(x, (2, 2), (1, 2)))               

reveal_type(torch.as_strided(x, (2, 2), (1, 2), 1))               



                  

if TEST_NUMPY:

    a = np.array([1, 2, 3])

    reveal_type(torch.from_numpy(a))               



                        

reveal_type(torch.zeros(2, 3))               

reveal_type(torch.zeros(5))               

reveal_type(torch.zeros_like(torch.empty(2, 3)))               



                      

reveal_type(torch.ones(2, 3))               

reveal_type(torch.ones(5))               

reveal_type(torch.ones_like(torch.empty(2, 3)))               



              

reveal_type(torch.arange(5))               

reveal_type(torch.arange(1, 4))               

reveal_type(torch.arange(1, 2.5, 0.5))               



             

reveal_type(torch.range(1, 4))               

reveal_type(torch.range(1, 4, 0.5))               



                

reveal_type(torch.linspace(3, 10, steps=5))               

reveal_type(torch.linspace(-10, 10, steps=5))               

reveal_type(torch.linspace(start=-10, end=10, steps=5))               

reveal_type(torch.linspace(start=-10, end=10, steps=1))               



                

reveal_type(torch.logspace(start=-10, end=10, steps=5))               

reveal_type(torch.logspace(start=0.1, end=1.0, steps=5))               

reveal_type(torch.logspace(start=0.1, end=1.0, steps=1))               

reveal_type(torch.logspace(start=2, end=2, steps=1, base=2))               



           

reveal_type(torch.eye(3))               



                                      

reveal_type(torch.empty(2, 3))               

reveal_type(torch.empty_like(torch.empty(2, 3), dtype=torch.int64))               

reveal_type(torch.empty_strided((2, 3), (1, 2)))               



                      

reveal_type(torch.full((2, 3), 3.141592))               

reveal_type(torch.full_like(torch.full((2, 3), 3.141592), 2.71828))               



                           

reveal_type(

    torch.quantize_per_tensor(

        torch.tensor([-1.0, 0.0, 1.0, 2.0]), 0.1, 10, torch.quint8

    )

)               



                            

x = torch.tensor([[-1.0, 0.0], [1.0, 2.0]])

quant = torch.quantize_per_channel(

    x, torch.tensor([0.1, 0.01]), torch.tensor([10, 0]), 0, torch.quint8

)

reveal_type(x)               



                  

reveal_type(torch.dequantize(x))               



               

real = torch.tensor([1, 2], dtype=torch.float32)

imag = torch.tensor([3, 4], dtype=torch.float32)

reveal_type(torch.complex(real, imag))               



             

abs = torch.tensor([1, 2], dtype=torch.float64)

pi = torch.acos(torch.zeros(1)).item() * 2

angle = torch.tensor([pi / 2, 5 * pi / 4], dtype=torch.float64)

reveal_type(torch.polar(abs, angle))               



                 

inp = torch.tensor([-1.5, 0, 2.0])

values = torch.tensor([0.5])

reveal_type(torch.heaviside(inp, values))               



          

inp = torch.tensor([1, 2, 3])

reveal_type(inp.__contains__(2))           

