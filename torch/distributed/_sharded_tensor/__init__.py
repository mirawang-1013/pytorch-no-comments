                                                                    

                                                             

import sys

import warnings



import torch

from torch.distributed._shard.sharded_tensor import *              





with warnings.catch_warnings():

    warnings.simplefilter("always")

    warnings.warn(

        "`torch.distributed._sharded_tensor` will be deprecated, "

        "use `torch.distributed._shard.sharded_tensor` instead",

        DeprecationWarning,

        stacklevel=2,

    )



sys.modules["torch.distributed._sharded_tensor"] = (

    torch.distributed._shard.sharded_tensor

)

