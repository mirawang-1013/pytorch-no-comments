                                                   



import torch

import torch.distributed.tensor._ops                                         

from torch.distributed.device_mesh import DeviceMesh, init_device_mesh              

from torch.distributed.tensor._api import (

    distribute_module,

    distribute_tensor,

    DTensor,

    empty,

    full,

    ones,

    rand,

    randn,

    zeros,

)

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)

from torch.optim.optimizer import (

    _foreach_supported_types as _optim_foreach_supported_types,

)

from torch.utils._foreach_utils import (

    _foreach_supported_types as _util_foreach_supported_types,

)





                                      

__all__ = [

    "DTensor",

    "distribute_tensor",

    "distribute_module",

    "Shard",

    "Replicate",

    "Partial",

    "Placement",

    "ones",

    "empty",

    "full",

    "rand",

    "randn",

    "zeros",

]



                             

from ._dtensor_spec import DTensorSpec as _DTensorSpec, TensorMeta as _TensorMeta





torch.serialization.add_safe_globals(

    [

        DeviceMesh,

        _DTensorSpec,

        _TensorMeta,

        DTensor,

        Partial,

        Replicate,

        Shard,

    ]

)





                                                                                        

                                                                                                  

if DTensor not in _optim_foreach_supported_types:

    _optim_foreach_supported_types.append(DTensor)



if DTensor not in _util_foreach_supported_types:

    _util_foreach_supported_types.append(DTensor)                          





                                         

DTensor.__module__ = "torch.distributed.tensor"

distribute_tensor.__module__ = "torch.distributed.tensor"

distribute_module.__module__ = "torch.distributed.tensor"

ones.__module__ = "torch.distributed.tensor"

empty.__module__ = "torch.distributed.tensor"

full.__module__ = "torch.distributed.tensor"

rand.__module__ = "torch.distributed.tensor"

randn.__module__ = "torch.distributed.tensor"

zeros.__module__ = "torch.distributed.tensor"

