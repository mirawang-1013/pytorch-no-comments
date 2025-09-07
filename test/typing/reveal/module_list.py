import torch





                                         

class FooModule(torch.nn.Module):

    pass





class BarModule(torch.nn.Module):

    pass





ml: torch.nn.ModuleList = torch.nn.ModuleList([FooModule(), BarModule()])

ml[0].children() == []              

reveal_type(ml)                   

