                          

import torch



from torch.export import Dim



x = torch.randn(3, 2)

dim1_x = Dim("dim1_x")



class ScalarOutput(torch.nn.Module):

    

    def __init__(self) -> None:

        super().__init__()



    def forward(self, x):

        return x.shape[1] + 1



example_args = (x,)

tags = {"torch.dynamic-shape"}

dynamic_shapes = {"x": {1: dim1_x}}

model = ScalarOutput()

