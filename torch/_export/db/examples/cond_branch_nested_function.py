                          

import torch



from functorch.experimental.control_flow import cond



class CondBranchNestedFunction(torch.nn.Module):

    



    def forward(self, x):

        def true_fn(x):

            def inner_true_fn(y):

                return x + y



            return inner_true_fn(x)



        def false_fn(x):

            def inner_false_fn(y):

                return x - y



            return inner_false_fn(x)



        return cond(x.shape[0] < 10, true_fn, false_fn, [x])



example_args = (torch.randn(3),)

tags = {

    "torch.cond",

    "torch.dynamic-shape",

}

model = CondBranchNestedFunction()

