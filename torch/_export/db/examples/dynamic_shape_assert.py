                          

import torch



class DynamicShapeAssert(torch.nn.Module):

    



    def forward(self, x):

                                      

        assert x.shape[0] > 2, f"{x.shape[0]} is greater than 2"

                                         

        assert x.shape[0] > 1

        return x



example_args = (torch.randn(3, 2),)

tags = {"python.assert"}

model = DynamicShapeAssert()

