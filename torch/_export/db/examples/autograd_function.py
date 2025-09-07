                          

import torch



class MyAutogradFunction(torch.autograd.Function):

    @staticmethod

    def forward(ctx, x):

        return x.clone()



    @staticmethod

    def backward(ctx, grad_output):

        return grad_output + 1



class AutogradFunction(torch.nn.Module):

    



    def forward(self, x):

        return MyAutogradFunction.apply(x)



example_args = (torch.randn(3, 2),)

model = AutogradFunction()

