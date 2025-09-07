                          

import torch



class DynamicShapeIfGuard(torch.nn.Module):

    



    def forward(self, x):

        if x.shape[0] == 3:

            return x.cos()



        return x.sin()



example_args = (torch.randn(3, 2, 2),)

tags = {"torch.dynamic-shape", "python.control-flow"}

model = DynamicShapeIfGuard()

