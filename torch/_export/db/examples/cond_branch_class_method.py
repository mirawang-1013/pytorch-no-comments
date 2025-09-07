                          

import torch



from functorch.experimental.control_flow import cond



class MySubModule(torch.nn.Module):

    def foo(self, x):

        return x.cos()



    def forward(self, x):

        return self.foo(x)



class CondBranchClassMethod(torch.nn.Module):

    



    def __init__(self) -> None:

        super().__init__()

        self.subm = MySubModule()



    def bar(self, x):

        return x.sin()



    def forward(self, x):

        return cond(x.shape[0] <= 2, self.subm.forward, self.bar, [x])



example_args = (torch.randn(3),)

tags = {

    "torch.cond",

    "torch.dynamic-shape",

}

model = CondBranchClassMethod()

