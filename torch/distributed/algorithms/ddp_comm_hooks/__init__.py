                          

from enum import Enum

from functools import partial



import torch.distributed as dist



from . import (

    debugging_hooks as debugging,

    default_hooks as default,

    optimizer_overlap_hooks as optimizer_overlap,

    powerSGD_hook as powerSGD,

    quantization_hooks as quantization,

)





__all__ = ["DDPCommHookType", "register_ddp_comm_hook"]





def _ddp_comm_hook_wrapper(comm_hook, model, state):

    model.register_comm_hook(state, comm_hook)





def _powerSGD_comm_hook_wrapper(

    comm_hook,

    model,

    state,

    matrix_approximation_rank,

    start_powerSGD_iter=1_000,

):

    

    powerSGD_state = powerSGD.PowerSGDState(

        process_group=state,

        matrix_approximation_rank=matrix_approximation_rank,

        start_powerSGD_iter=start_powerSGD_iter,

    )

    model.register_comm_hook(powerSGD_state, comm_hook)





class DDPCommHookType(Enum):

    



    ALLREDUCE = partial(_ddp_comm_hook_wrapper, comm_hook=default.allreduce_hook)

    FP16_COMPRESS = partial(

        _ddp_comm_hook_wrapper, comm_hook=default.fp16_compress_hook

    )

    BF16_COMPRESS = partial(

        _ddp_comm_hook_wrapper, comm_hook=default.bf16_compress_hook

    )

    QUANTIZE_PER_TENSOR = partial(

        _ddp_comm_hook_wrapper, comm_hook=quantization.quantization_pertensor_hook

    )

    QUANTIZE_PER_CHANNEL = partial(

        _ddp_comm_hook_wrapper, comm_hook=quantization.quantization_perchannel_hook

    )

    POWER_SGD = partial(

        _powerSGD_comm_hook_wrapper,

        comm_hook=powerSGD.powerSGD_hook,

        matrix_approximation_rank=1,

    )

                                                                                 

                                                  

    POWER_SGD_RANK2 = partial(

        _powerSGD_comm_hook_wrapper,

        comm_hook=powerSGD.powerSGD_hook,

        matrix_approximation_rank=2,

    )

                                                                     

    BATCHED_POWER_SGD = partial(

        _powerSGD_comm_hook_wrapper,

        comm_hook=powerSGD.batched_powerSGD_hook,

        matrix_approximation_rank=1,

    )

    BATCHED_POWER_SGD_RANK2 = partial(

        _powerSGD_comm_hook_wrapper,

        comm_hook=powerSGD.batched_powerSGD_hook,

        matrix_approximation_rank=2,

    )

    NOOP = partial(

        _ddp_comm_hook_wrapper,

        comm_hook=debugging.noop_hook,

    )





def register_ddp_comm_hook(comm_hook_type: DDPCommHookType, model, state=None):

    

    comm_hook_type.value(model=model, state=state)

