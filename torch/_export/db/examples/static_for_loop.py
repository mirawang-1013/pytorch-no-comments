                          

import torch



class StaticForLoop(torch.nn.Module):

    



    def forward(self, x):

                  

        ret = [i + x for i in range(10)]

        return ret



example_args = (torch.randn(3, 2),)

tags = {"python.control-flow"}

model = StaticForLoop()

