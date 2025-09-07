                          

import torch



from functorch.experimental.control_flow import cond



class CondBranchNonlocalVariables(torch.nn.Module):

    



    def forward(self, x):

        my_tensor_var = x + 100

        my_primitive_var = 3.14



        def true_fn(x, y, z):

            return x + y + z



        def false_fn(x, y, z):

            return x - y - z



        return cond(

            x.shape[0] > 5,

            true_fn,

            false_fn,

            [x, my_tensor_var, torch.tensor(my_primitive_var)],

        )



example_args = (torch.randn(6),)

tags = {

    "torch.cond",

    "torch.dynamic-shape",

}

model = CondBranchNonlocalVariables()

