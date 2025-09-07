                                

                          

import functools

from collections import defaultdict

from typing import Callable



import torch

import torch._decomp as decomp

from torch._decomp import get_decompositions

from torch._ops import OpOverload





aten = torch.ops.aten



rng_decompositions: dict[str, dict[OpOverload, Callable]] = defaultdict(dict)





def register_rng_decomposition(aten_op):

    return decomp.register_decomposition(aten_op, rng_decompositions)





def throw_on_non_cuda(device):

    raise RuntimeError(

        f"You are trying to functionalize a {device.type} RNG operator but {device.type} does not "

        f"use Philox/counter-based RNG. Therefore, functionalizing a {device.type} RNG operator is "

        "not supported. We are discussing the possibility of a Philox-based RNG implementation for CPU."

    )





                                                                                

                                                                                

@register_rng_decomposition(aten.rand)

def rand(shape, dtype=None, layout=torch.strided, device=None, pin_memory=False):

    if device and device.type != "cuda":

        throw_on_non_cuda(device)

    seed, offset = PhiloxStateTracker.get_state_as_tuple()

    dtype = dtype or torch.float32

    out, offset_jump = torch.ops.rngprims.philox_rand(

        shape, seed, offset, None, device, dtype

    )

    PhiloxStateTracker.advance_offset(offset_jump)

    return out





@register_rng_decomposition(aten.rand_like)

def rand_like(

    x: torch.Tensor,

    dtype=None,

    layout=None,

    device=None,

    pin_memory=False,

    memory_format=torch.preserve_format,

):

    device = device or x.device

    if device.type != "cuda":

        throw_on_non_cuda(device)

    dtype = dtype or x.dtype

    seed, offset = PhiloxStateTracker.get_state_as_tuple()

    out, offset_jump = torch.ops.rngprims.philox_rand(

        x.shape, seed, offset, None, device, dtype

    )

    PhiloxStateTracker.advance_offset(offset_jump)

    return out





class PhiloxState:

    



    def __init__(self) -> None:

        self.reset()



    def reset(self):

        self.seed = torch.tensor(())

        self.base_offset = torch.tensor(())

        self.relative_offset = 0

        self.offset_advanced_alteast_once = False



    def validate_state(self):

        assert self.seed.numel() != 0 and self.base_offset.numel() != 0



    def advance_offset(self, consumed_offset):

        self.offset_advanced_alteast_once = True

        self.relative_offset = self.relative_offset + consumed_offset



    def set_state(self, seed, base_offset, relative_offset=0):

        self.seed = seed

        self.base_offset = base_offset

        self.relative_offset = relative_offset



    def get_state_as_tuple(self):

        self.validate_state()

        return (self.seed, self.base_offset + self.relative_offset)



    def get_state_as_tensor(self):

                                                        

        self.validate_state()

        return torch.stack([self.seed, self.base_offset + self.relative_offset])



    def set_state_from_tensor(self, state):

                                                        

        self.seed, self.base_offset = torch.unbind(state)

        self.relative_offset = 0





class PhiloxStateTracker:

    



    running_state: PhiloxState

    fwd_state: PhiloxState

    bwd_state: PhiloxState



    def __enter__(self):

        PhiloxStateTracker.reset()

        return self



    def __exit__(self, exc_type, exc_cal, exc_tb):

        PhiloxStateTracker.reset()



    @classmethod

    def reset(cls):

        cls.running_state = PhiloxState()

        cls.fwd_state = PhiloxState()

        cls.bwd_state = PhiloxState()



    @classmethod

    def mark_beginning_of_forward(cls):

                                                                 

        cls.running_state = cls.fwd_state



    @classmethod

    def mark_beginning_of_backward(cls):

                                                                 

        cls.running_state = cls.bwd_state



    @classmethod

    def record_state(cls, seed, offset, mode):

                                                                               

                                                

        if mode == "forward":

            cls.fwd_state.set_state(seed, offset)

            cls.mark_beginning_of_forward()

        else:

            assert mode == "backward"

            cls.bwd_state.set_state(seed, offset)



    @classmethod

    def get_state_as_tensor(cls):

                                                                              

                                                                              

                                                                              

                            



                                                                            

                                                                           

                                                                             

                                                                          



                                                                              

                                                            

        return cls.running_state.get_state_as_tensor()



    @classmethod

    def get_state_as_tuple(cls):

        return cls.running_state.get_state_as_tuple()



    @classmethod

    def set_state_from_tensor(cls, x):

                                                                            

                                                  

        cls.running_state.set_state_from_tensor(x)



    @classmethod

    def advance_offset(cls, consumed_offset):

        cls.running_state.advance_offset(consumed_offset)



    @classmethod

    def get_current_relative_offset(cls):

        return cls.running_state.relative_offset



    @staticmethod

    def multiple_of_4(offset):

                                                                               

                                                                                

                               

        return (offset + 3) // 4 * 4



    @classmethod

    def get_updated_fwd_offset(cls):

                                                    

        if not cls.fwd_state.offset_advanced_alteast_once:

            return cls.fwd_state.base_offset

        return cls.multiple_of_4(

            cls.fwd_state.base_offset + cls.fwd_state.relative_offset

        )



    @classmethod

    def get_updated_bwd_offset(cls):

                                                    

        if not cls.bwd_state.offset_advanced_alteast_once:

            return cls.bwd_state.base_offset

        return cls.multiple_of_4(

            cls.bwd_state.base_offset + cls.bwd_state.relative_offset

        )





                                                                           

                                                                               

                                                                             

                              

 

                                                                              

                                                                             

                                                                   

extra_random_decomps = get_decompositions(

    [

        aten.cauchy,

        aten.cauchy_,

        aten.exponential,

        aten.exponential_,

        aten.geometric,

        aten.geometric_,

        aten.native_dropout,

        aten.normal,

        aten.normal_,

        aten.normal_functional,

        aten.log_normal,

        aten.log_normal_,

        aten.rrelu_with_noise,

        aten.rrelu_with_noise_,

        aten.uniform_,

    ]

)

register_extra_random_decomp = functools.partial(

    decomp.register_decomposition, registry=extra_random_decomps

)





@register_extra_random_decomp([aten.bernoulli_])

def bernoulli_(self, p=0.5):

    if self.device == torch.device("cpu"):

        return NotImplemented

    return self.copy_(torch.rand_like(self, dtype=torch.float32) < p)





@register_extra_random_decomp([aten.bernoulli.p])

def bernoulli_p(self, p=0.5, *, generator=None):

    if self.device == torch.device("cpu"):

        return NotImplemented

    assert generator is None

    return torch.rand_like(self, dtype=torch.float32) < p





rng_decompositions.update(extra_random_decomps)                          

