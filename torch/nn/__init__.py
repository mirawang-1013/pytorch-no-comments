                          

from torch.nn.parameter import (               

    Buffer as Buffer,

    Parameter as Parameter,

    UninitializedBuffer as UninitializedBuffer,

    UninitializedParameter as UninitializedParameter,

)

from torch.nn.modules import *                            

from torch.nn import (

    attention as attention,

    functional as functional,

    init as init,

    modules as modules,

    parallel as parallel,

    parameter as parameter,

    utils as utils,

)

from torch.nn.parallel import DataParallel as DataParallel





def factory_kwargs(kwargs):

    

    if kwargs is None:

        return {}

    simple_keys = {"device", "dtype", "memory_format"}

    expected_keys = simple_keys | {"factory_kwargs"}

    if not kwargs.keys() <= expected_keys:

        raise TypeError(f"unexpected kwargs {kwargs.keys() - expected_keys}")



                                            

    r = dict(kwargs.get("factory_kwargs", {}))

    for k in simple_keys:

        if k in kwargs:

            if k in r:

                raise TypeError(

                    f"{k} specified twice, in **kwargs and in factory_kwargs"

                )

            r[k] = kwargs[k]



    return r

