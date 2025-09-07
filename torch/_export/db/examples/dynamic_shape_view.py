                          

import torch



class DynamicShapeView(torch.nn.Module):

    



    def forward(self, x):

        new_x_shape = x.size()[:-1] + (2, 5)

        x = x.view(*new_x_shape)

        return x.permute(0, 2, 1)



example_args = (torch.randn(10, 10),)

tags = {"torch.dynamic-shape"}

model = DynamicShapeView()

