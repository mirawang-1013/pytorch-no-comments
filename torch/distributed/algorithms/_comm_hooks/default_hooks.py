                          

import functools

from typing import Optional



import torch

import torch.distributed as dist





class DefaultState:

    



    __slots__ = [

        "process_group",

        "world_size",

        "gradient_predivide_factor",

        "gradient_postdivide_factor",

    ]



    def __init__(self, process_group: dist.ProcessGroup):

        if process_group is None:

            raise ValueError(f"Expected to pass in an explicit ProcessGroup to {self}.")

        self.process_group = process_group

        self.world_size = dist.get_world_size(process_group)

                                                              

                                                                               

        self.gradient_predivide_factor = self._get_gradient_predivide_factor(

            self.world_size

        )

        self.gradient_postdivide_factor = (

            self.world_size / self.gradient_predivide_factor

        )



    @staticmethod

    def _get_gradient_predivide_factor(world_size: int) -> float:

        factor: int = 1

        while world_size % factor == 0 and world_size / factor > factor:

            factor *= 2

        return float(factor)





class LowPrecisionState(DefaultState):

    



    __slots__ = [

        "parameter_type",

    ]



    def __init__(

        self,

        process_group,

        parameter_type=torch.float32,

    ):

        super().__init__(process_group)

        self.parameter_type = parameter_type





def _decompress(state: LowPrecisionState, grad: torch.Tensor):

    

    orig_grad_data = grad.data

    grad.data = grad.data.to(state.parameter_type)

    device_type = ""

    try:

        if grad.device.type == "privateuse1":

            device_type = torch._C._get_privateuse1_backend_name()

        else:

            device_type = grad.device.type

        backend = getattr(torch, device_type)

    except AttributeError as e:

        raise AttributeError(

            f"Device {grad.device}  does not have a \
                corresponding backend registered as 'torch.device_type'."

        ) from e



                                                                

    orig_grad_data.record_stream(backend.current_stream())                          





def allreduce_hook(state: DefaultState, grad: torch.Tensor):

    

                                                                                  

                                                                                            

                                                                           

    if state.gradient_predivide_factor > 1:

        grad.div_(state.gradient_predivide_factor)

    dist.all_reduce(grad, group=state.process_group)

                                           

    if state.gradient_postdivide_factor > 1:

        grad.div_(state.gradient_postdivide_factor)





def reduce_scatter_hook(state: DefaultState, grad: torch.Tensor, output: torch.Tensor):

    

                                          

    if state.gradient_predivide_factor > 1:

        grad.div_(state.gradient_predivide_factor)

    dist.reduce_scatter_tensor(output, grad, group=state.process_group)

                                                   

    if state.gradient_postdivide_factor > 1:

        output.div_(state.gradient_postdivide_factor)





def _low_precision_hook(

    prec: torch.dtype,

    state: LowPrecisionState,

    grad: torch.Tensor,

    output: Optional[torch.Tensor],

):

    if grad.dtype != prec:

        grad.data = grad.data.to(prec)

    if output is not None:

        if output.dtype != prec:

            output.data = output.data.to(prec)

        reduce_scatter_hook(state, grad, output)

        _decompress(state, output)

    else:

        allreduce_hook(state, grad)

        _decompress(state, grad)





def fp16_compress_hook(

    state: LowPrecisionState, grad: torch.Tensor, output: Optional[torch.Tensor] = None

):

    

    fp16_hook = functools.partial(_low_precision_hook, torch.float16)

    return fp16_hook(state, grad, output)





def bf16_compress_hook(

    state: LowPrecisionState, grad: torch.Tensor, output: Optional[torch.Tensor] = None

):

    

    bf16_hook = functools.partial(_low_precision_hook, torch.bfloat16)

    return bf16_hook(state, grad, output)

