import torch





                                            

lib = torch.library.Library("openreg", "IMPL", "Meta")                





@torch.library.impl(lib, "custom_abs")

def custom_abs(self):

    return torch.empty_like(self)





                                          

