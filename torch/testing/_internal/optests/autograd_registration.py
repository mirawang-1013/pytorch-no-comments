                     



import contextlib



import torch

import torch.utils._pytree as pytree





@contextlib.contextmanager

def set_autograd_fallback_mode(mode):

    prev = torch._C._get_autograd_fallback_mode()

    try:

        torch._C._set_autograd_fallback_mode(mode)

        yield

    finally:

        torch._C._set_autograd_fallback_mode(prev)





def autograd_registration_check(op, args, kwargs):

    

    assert isinstance(op, torch._ops.OpOverload)

                            

                                                     

                                                                        

                                                                

                                                                 

                                                         

                                                                         

                                                                         

                           

     

                                                                        

                                    

                                                                          

                                         

                        

                                                                          

                                                                      

                                                                  

                                                                      

                                                

     

                                                                          

                                                                     

                                                                    

                                                        



    flat_args = pytree.arg_tree_leaves(*args, **kwargs)

    all_tensors = [arg for arg in flat_args if isinstance(arg, torch.Tensor)]

    if not any(t.requires_grad for t in all_tensors):

        raise RuntimeError(

            "autograd_registration_check: no inputs have requires_grad=True so "

            "we are unable to actually perform this test. Please pass inputs "

            "that do require grad."

        )



                                                  

    all_device_types = {arg.device.type for arg in all_tensors}

    if not all_device_types.issubset(["cpu", "cuda", "xpu"]):

                                              

        raise NotImplementedError(

            f"autograd_registration_check: NYI devices other than CPU/CUDA/XPU, got {all_device_types}"

        )

    if "cuda" in all_device_types:

        key = "AutogradCUDA"

    elif "cpu" in all_device_types:

        key = "AutogradCPU"

    elif "xpu" in all_device_types:

        key = "AutogradXPU"



    if torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), key):

        return

    if torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), "Autograd"):

        return

    if torch._C._dispatch_has_kernel_for_dispatch_key(

        op.name(), "CompositeImplicitAutograd"

    ):

        return



                                                                                

                                                

    with set_autograd_fallback_mode("nothing"):

        all_outs = op(*args, **kwargs)



    inp_ids = {id(arg) for arg in flat_args}



    def not_an_input_and_requires_grad(tensor):

        if not tensor.requires_grad:

            return False

        if id(tensor) in inp_ids:

            return False

        return True



    if not pytree.tree_any_only(torch.Tensor, not_an_input_and_requires_grad, all_outs):

        return



    raise AssertionError(

        f"{op.name()}: at least one output of this operator has requires_grad=True "

        f"but the operator does not have an autograd kernel defined at an autograd "

        f"key (e.g. DispatchKey::Autograd). This could mean that you have "

        f"incorrectly registered an autograd kernel to a non-Autograd DispatchKey, "

        f"which may lead to silently incorrect results. If your operator consists "

        f"of regular PyTorch operations, consider not using an operator at all "

        f"or registering your operator as CompositeImplicitAutograd. If you have "

        f"an autograd.Function registered to a backend (CPU/CUDA/XPU) key, the correct "

        f"location for it is the Autograd key."

    )

