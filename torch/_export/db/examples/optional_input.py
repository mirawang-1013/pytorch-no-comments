                          

import torch

from torch._export.db.case import SupportLevel





class OptionalInput(torch.nn.Module):

    



    def forward(self, x, y=torch.randn(2, 3)):

        if y is not None:

            return x + y

        return x





example_args = (torch.randn(2, 3),)

tags = {"python.object-model"}

support_level = SupportLevel.NOT_SUPPORTED_YET

model = OptionalInput()

