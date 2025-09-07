                          

import torch



class DynamicShapeConstructor(torch.nn.Module):

    



    def forward(self, x):

        return torch.zeros(x.shape[0] * 2)



example_args = (torch.randn(3, 2),)

tags = {"torch.dynamic-shape"}

model = DynamicShapeConstructor()

