                          

import contextlib



import torch



class NullContextManager(torch.nn.Module):

    



    def forward(self, x):

        

        ctx = contextlib.nullcontext()

        with ctx:

            return x.sin() + x.cos()



example_args = (torch.randn(3, 2),)

tags = {"python.context-manager"}

model = NullContextManager()

