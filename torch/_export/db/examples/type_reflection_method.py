                          

import torch



class A:

    @classmethod

    def func(cls, x):

        return 1 + x



class TypeReflectionMethod(torch.nn.Module):

    



    def forward(self, x):

        a = A()

        return type(a).func(x)





example_args = (torch.randn(3, 4),)

tags = {"python.builtin"}

model = TypeReflectionMethod()

