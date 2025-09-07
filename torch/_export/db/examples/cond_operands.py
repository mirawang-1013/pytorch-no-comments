                          

import torch



from torch.export import Dim



x = torch.randn(3, 2)

y = torch.randn(2)

dim0_x = Dim("dim0_x")



class CondOperands(torch.nn.Module):

    



    def forward(self, x, y):

        def true_fn(x, y):

            return x + y



        def false_fn(x, y):

            return x - y



        return torch.cond(x.shape[0] > 2, true_fn, false_fn, [x, y])



example_args = (x, y)

tags = {

    "torch.cond",

    "torch.dynamic-shape",

}

extra_inputs = (torch.randn(2, 2), torch.randn(2))

dynamic_shapes = {"x": {0: dim0_x}, "y": None}

model = CondOperands()

