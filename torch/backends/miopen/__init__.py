                          

import sys

from contextlib import contextmanager



import torch

from torch.backends import __allow_nonbracketed_mutation, ContextProp, PropModule





def set_flags(

    _immediate=None,

):

    orig_flags = (torch._C._get_miopen_immediate(),)

    if _immediate is not None:

        torch._C._set_miopen_immediate(_immediate)

    return orig_flags





@contextmanager

def flags(

    immediate=False,

):

    with __allow_nonbracketed_mutation():

        orig_flags = set_flags(

            immediate,

        )

    try:

        yield

    finally:

                                     

        with __allow_nonbracketed_mutation():

            set_flags(*orig_flags)





                                                            

 

                                                   





class MiopenModule(PropModule):

    def __init__(self, m, name):

        super().__init__(m, name)



    immediate = ContextProp(

        torch._C._get_miopen_immediate, torch._C._set_miopen_immediate

    )





                                                

                                                                                 

sys.modules[__name__] = MiopenModule(sys.modules[__name__], __name__)



                                             

immediate: bool

