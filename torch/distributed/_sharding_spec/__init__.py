                                                                    

                                                             

import sys

import warnings



import torch

from torch.distributed._shard.sharding_spec import *              





with warnings.catch_warnings():

    warnings.simplefilter("always")

    warnings.warn(

        "`torch.distributed._sharding_spec` will be deprecated, "

        "use `torch.distributed._shard.sharding_spec` instead",

        DeprecationWarning,

        stacklevel=2,

    )



import torch.distributed._shard.sharding_spec as _sharding_spec





sys.modules["torch.distributed._sharding_spec"] = _sharding_spec

