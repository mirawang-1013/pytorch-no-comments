                          



import torch



class ListUnpack(torch.nn.Module):

    



    def forward(self, args: list[torch.Tensor]):

        

        x, *y = args

        return x + y[0]



example_args = ([torch.randn(3, 2), torch.tensor(4), torch.tensor(5)],)

tags = {"python.control-flow", "python.data-structure"}

model = ListUnpack()

