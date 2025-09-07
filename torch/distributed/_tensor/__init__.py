



import sys

from importlib import import_module





submodules = [

                                                                             

    "_shards_wrapper",

    "_utils",

    "experimental",

    "device_mesh",

]



                  

for submodule in submodules:

    full_module_name = f"torch.distributed.tensor.{submodule}"

    sys.modules[f"torch.distributed._tensor.{submodule}"] = import_module(

        full_module_name

    )



from torch.distributed.tensor import (              

    DeviceMesh,

    distribute_module,

    distribute_tensor,

    DTensor,

    empty,

    full,

    init_device_mesh,

    ones,

    Partial,

    Placement,

    rand,

    randn,

    Replicate,

    Shard,

    zeros,

)

