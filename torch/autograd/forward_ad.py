                          

import os

from typing import Any, NamedTuple, Optional



import torch



from .grad_mode import _DecoratorContextManager





__all__ = [

    "UnpackedDualTensor",

    "enter_dual_level",

    "exit_dual_level",

    "make_dual",

    "unpack_dual",

    "dual_level",

]



                                                            

_current_level = -1





def enter_dual_level():

    

    global _current_level

    new_level = torch._C._enter_dual_level()

    if new_level != _current_level + 1:

        raise RuntimeError(

            "Entering a new forward AD level but the current level "

            "is not valid. Make sure you did not modified it directly."

        )

    _current_level = new_level

    return new_level





def exit_dual_level(*, level=None):

    

    global _current_level

    if level is None:

        level = _current_level

    if level != _current_level:

        raise RuntimeError(

            "Trying to exit a forward AD level that was not the last one "

            "that was created. This is not supported."

        )

    torch._C._exit_dual_level(level=level)

    _current_level = level - 1





def _maybe_load_decompositions():

    if os.environ.get("PYTORCH_JIT", "1") == "1" and __debug__:

        from torch._decomp import decompositions_for_jvp              





def make_dual(tensor, tangent, *, level=None):

    

                                                          

     

                                                                         

                                                

     

                                                           

                                                                                        

                      

     

                                                                                            

                                 

                                                       

               

                        

                                             

                                                       

    _maybe_load_decompositions()



    if level is None:

        level = _current_level



    if level < 0:

        raise RuntimeError(

            "Trying to create a dual Tensor for forward AD but no level "

            "exists, make sure to enter_dual_level() first."

        )

    if not (tensor.is_floating_point() or tensor.is_complex()):

        raise ValueError(

            f"Expected primal to be floating point or complex, but got: {tensor.dtype}"

        )

    if not (tangent.is_floating_point() or tangent.is_complex()):

        raise ValueError(

            f"Expected tangent to be floating point or complex, but got: {tangent.dtype}"

        )



    return torch._VF._make_dual(tensor, tangent, level=level)





class UnpackedDualTensor(NamedTuple):

    



    primal: torch.Tensor

    tangent: Optional[torch.Tensor]





def unpack_dual(tensor, *, level=None):

    

    if level is None:

        level = _current_level



    if level < 0:

        return UnpackedDualTensor(tensor, None)



    primal, dual = torch._VF._unpack_dual(tensor, level=level)



    return UnpackedDualTensor(primal, dual)





class dual_level(_DecoratorContextManager):

    



    def __enter__(self):

        return enter_dual_level()



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        exit_dual_level()





                          

_is_fwd_grad_enabled = torch._C._is_fwd_grad_enabled





                                                        

                                                                                      

class _set_fwd_grad_enabled(_DecoratorContextManager):

    def __init__(self, mode: bool) -> None:

        self.prev = _is_fwd_grad_enabled()

        torch._C._set_fwd_grad_enabled(mode)



    def __enter__(self) -> None:

        pass



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        torch._C._set_fwd_grad_enabled(self.prev)

