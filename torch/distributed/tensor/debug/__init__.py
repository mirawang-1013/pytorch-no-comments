                          

from torch.distributed.tensor.debug._comm_mode import CommDebugMode

from torch.distributed.tensor.debug._visualize_sharding import visualize_sharding





__all__ = ["CommDebugMode", "visualize_sharding"]





def _get_sharding_prop_cache_info():

    

    from torch.distributed.tensor._api import DTensor



    return (

        DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding.cache_info()                             

    )





                                         

CommDebugMode.__module__ = "torch.distributed.tensor.debug"

visualize_sharding.__module__ = "torch.distributed.tensor.debug"

