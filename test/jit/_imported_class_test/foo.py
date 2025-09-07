import torch



from . import bar





                                                   

                                                          





@torch.jit.script              

class FooSameName:

    def __init__(self, x):

        self.x = x

        self.nested = bar.FooSameName(x)

