                                                                    

                                                                 

import sys

import warnings



import torch

from torch.distributed.checkpoint import *              





with warnings.catch_warnings():

    warnings.simplefilter("always")

    warnings.warn(

        "`torch.distributed._shard.checkpoint` will be deprecated, "

        "use `torch.distributed.checkpoint` instead",

        DeprecationWarning,

        stacklevel=2,

    )



sys.modules["torch.distributed._shard.checkpoint"] = torch.distributed.checkpoint

