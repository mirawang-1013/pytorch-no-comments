                          

import torch





class ConstrainAsSizeExample(torch.nn.Module):

    



    def forward(self, x):

        a = x.item()

        torch._check_is_size(a)

        torch._check(a <= 5)

        return torch.zeros((a, 5))





example_args = (torch.tensor(4),)

tags = {

    "torch.dynamic-value",

    "torch.escape-hatch",

}

model = ConstrainAsSizeExample()

