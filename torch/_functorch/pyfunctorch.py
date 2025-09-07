                          

import contextlib

from abc import ABC, abstractmethod

from functools import cached_property

from typing import Any



import torch

import torch.utils._pytree as pytree

from torch._C._functorch import (

    CFunctionalizeInterpreterPtr,

    CGradInterpreterPtr,

    CInterpreter,

    CJvpInterpreterPtr,

    CVmapInterpreterPtr,

    pop_dynamic_layer_stack,

    push_dynamic_layer_stack,

    RandomnessType,

    TransformType,

)

from torch.autograd.forward_ad import _set_fwd_grad_enabled





"""
This file contains the functorch integration with PyDispatcher.

PyDispatcher does not understand functorch's DynamicLayerStack dispatching
logic because it is entirely implemented in C++ in the fallbacks for two
dispatch keys, FuncTorchDynamicLayer{Front, Back}Mode (PyDispatcher is unable
to directly reuse C++ boxed fallbacks).

Instead of trying to hammer PyDispatcher into understanding those fallbacks,
we re-implement the logic of peeking the top of the stack for an interpreter,
selecting the interpreter to dispatch on, etc, in Python. This leads to a
simpler design.

The main difference between C++ functorch and PyDispatcher's functorch logic
is that:
- C++ functorch needs to manually tweak dispatch keys to ping-pong between
  DynamicLayerFrontMode and DynamicLayerBackMode.
- PyDispatcher's functorch logic pops an Interpreter from the top of the stack
  and asks it to execute the rule associated with the Interpreter.

In C++ we do the ping-pong because e.g. vmap rules are associated with the
batched DispatchKey, but in PyDispatcher we are able to avoid this by asking
the user to register a batching rule directly to a transform that an
interpreter then invokes.
"""





                                                                        

                                                    

                                                           

 

                                                                     

class FuncTorchInterpreter(ABC):

    def __init__(self, cptr: Any):

        self._cptr = cptr



                                                                          

                                                                   

    @abstractmethod

    def process(self, op, args, kwargs):

        pass



                                                                                    

                                                                            

                                                                                 

    def lower(self):

        return temporarily_pop_interpreter_stack()



    def level(self):

        return self._cptr.level()



    def key(self):

        return self._cptr.key()



    def get_state(self):

        raise NotImplementedError



    def check_state(self, state):

        return state == self.get_state()



    def __getstate__(self):

        state = self.__dict__.copy()

        state.pop("_cptr", None)

        return state





@contextlib.contextmanager

def temporarily_pop_interpreter_stack():

    try:

        saved = pop_dynamic_layer_stack()

        yield

    finally:

        push_dynamic_layer_stack(saved)





@contextlib.contextmanager

def temporarily_clear_interpreter_stack():

    stack = []

    try:

        while torch._C._functorch.peek_interpreter_stack() is not None:

            stack.append(pop_dynamic_layer_stack())

        yield list(stack)

    finally:

        while stack:

            push_dynamic_layer_stack(stack.pop())





@contextlib.contextmanager

def temporarily_restore_interpreter_stack(stack):

    pushed = []

    try:

        for s in reversed(stack):

            push_dynamic_layer_stack(s)

            pushed.append(s)

        yield

    finally:

        for s in reversed(pushed):

                                                                             

                                                     

            pop_dynamic_layer_stack()





class VmapInterpreter(FuncTorchInterpreter):

    def __init__(self, cdata: CInterpreter):

        assert cdata.key() == TransformType.Vmap

                                           

                                                                              

                                                                        

        self._cdata = cdata



    @cached_property

    def _cptr(self):

        return CVmapInterpreterPtr(self._cdata)



    def process(self, op, args, kwargs):

        kernel = op.functorch_table[TransformType.Vmap]

        return kernel(self, *args, **kwargs)



    def batch_size(self):

        return self._cptr.batchSize()



    def randomness(self):

        typ = self._cptr.randomness()

        if typ == RandomnessType.Error:

            return "error"

        elif typ == RandomnessType.Same:

            return "same"

        elif typ == RandomnessType.Different:

            return "different"

        raise RuntimeError(f"Unknown RandomnessType: {typ}")



    def get_state(self):

        return (self.key().name, self.level(), self.randomness())





@contextlib.contextmanager

def nested(*contexts):

    with contextlib.ExitStack() as stack:

        for ctx in contexts:

            stack.enter_context(ctx)

        yield contexts





class GradInterpreter(FuncTorchInterpreter):

    def __init__(self, cdata: CInterpreter):

        assert cdata.key() == TransformType.Grad

                                               

        self._cdata = cdata



    @cached_property

    def _cptr(self):

        return CGradInterpreterPtr(self._cdata)



    def lift(self, args, kwargs):

        args, kwargs = pytree.tree_map_only(

            torch.Tensor, self._cptr.lift, [args, kwargs]

        )

        return args, kwargs



    def process(self, op, args, kwargs):

        kernel = op.functorch_table[TransformType.Grad]

        args, kwargs = self.lift(args, kwargs)

        return kernel(self, *args, **kwargs)



                                                                         

                                                      

                                                                               

    def lower(self):

        prev_grad_mode = self.prev_grad_mode()

        if not prev_grad_mode:

            return nested(torch.no_grad(), super().lower())

        return super().lower()



    def prev_grad_mode(self):

        return self._cptr.prevGradMode()



    def get_state(self):

        return (self.key().name, self.level(), self.prev_grad_mode())





class JvpInterpreter(FuncTorchInterpreter):

    def __init__(self, cdata: CInterpreter):

        assert cdata.key() == TransformType.Jvp

                                               

        self._cdata = cdata



    @cached_property

    def _cptr(self):

        return CJvpInterpreterPtr(self._cdata)



    def lift(self, args, kwargs):

        args, kwargs = pytree.tree_map_only(

            torch.Tensor, self._cptr.lift, [args, kwargs]

        )

        return args, kwargs



    def process(self, op, args, kwargs):

        kernel = op.functorch_table[TransformType.Jvp]

        args, kwargs = self.lift(args, kwargs)

        return kernel(self, *args, **kwargs)



                                                                 

                                                                        

                                                                              

    def lower(self):

        prev_fwd_grad_mode = self.prev_fwd_grad_mode()

        if not prev_fwd_grad_mode:

            return nested(_set_fwd_grad_enabled(False), super().lower())

        return super().lower()



    def prev_fwd_grad_mode(self):

        return self._cptr.prevFwdGradMode()



    def get_state(self):

        return (self.key().name, self.level(), self.prev_fwd_grad_mode())





class FunctionalizeInterpreter(FuncTorchInterpreter):

    def __init__(self, cdata: CInterpreter):

        assert cdata.key() == TransformType.Functionalize

        self._cdata = cdata



    @cached_property

    def _cptr(self):

        return CFunctionalizeInterpreterPtr(self._cdata)



    def process(self, op, args, kwargs):

        kernel = op.functorch_table[TransformType.Functionalize]

        return kernel(self, *args, **kwargs)



    def functionalize_add_back_views(self):

        return self._cptr.functionalizeAddBackViews()



    def get_state(self):

        return (self.key().name, self.level())





def coerce_cinterpreter(cinterpreter: CInterpreter) -> FuncTorchInterpreter:

    key = cinterpreter.key()

    if key == TransformType.Grad:

        return GradInterpreter(cinterpreter)

    if key == TransformType.Vmap:

        return VmapInterpreter(cinterpreter)

    if key == TransformType.Jvp:

        return JvpInterpreter(cinterpreter)

    if key == TransformType.Functionalize:

        return FunctionalizeInterpreter(cinterpreter)

    raise RuntimeError(f"NYI: PyDispatcher has not implemented support for {key}")





def retrieve_current_functorch_interpreter() -> FuncTorchInterpreter:

    interpreter = torch._C._functorch.peek_interpreter_stack()

    assert interpreter is not None

    return coerce_cinterpreter(interpreter)





def retrieve_all_functorch_interpreters() -> list[FuncTorchInterpreter]:

    cis = torch._C._functorch.get_interpreter_stack()

    if cis is None:

        return []

    return [coerce_cinterpreter(ci) for ci in cis]





def compare_functorch_state(states: list[tuple[Any, ...]]) -> bool:

                                                 

                                                                             

                                                                             

                                                                  

                                                                                  

    peek = torch._C._functorch.peek_interpreter_stack()

    if (peek is None and len(states) != 0) or (peek is not None and len(states) == 0):

        return False



    cis = retrieve_all_functorch_interpreters()

    return len(cis) == len(states) and all(

        ci.check_state(state) for ci, state in zip(cis, states)

    )





def dispatch_functorch(op, args, kwargs):

    interpreter = retrieve_current_functorch_interpreter()

                                                                             

                                                                           

                                                                               

                                                              

                                                                      

    args, kwargs = pytree.tree_map_only(

        torch.Tensor, torch._C._functorch.unwrap_if_dead, (args, kwargs)

    )

    return interpreter.process(op, args, kwargs)

