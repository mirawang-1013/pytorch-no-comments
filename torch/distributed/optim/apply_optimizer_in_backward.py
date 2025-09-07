from collections.abc import Iterable

from typing import Any, no_type_check



import torch





__all__: list[str] = []



                                                                              

                                  

                                                                          

                                                                      

param_to_optim_hook_handle_map = torch.utils.weak.WeakTensorKeyDictionary()

param_to_acc_grad_map = torch.utils.weak.WeakTensorKeyDictionary()





@no_type_check

def _apply_optimizer_in_backward(

    optimizer_class: type[torch.optim.Optimizer],

    params: Iterable[torch.nn.Parameter],

    optimizer_kwargs: dict[str, Any],

    register_hook: bool = True,

) -> None:

    

    torch._C._log_api_usage_once("torch.distributed.optim.apply_optimizer_in_backward")



    @no_type_check

    def _apply_optimizer_in_backward_to_param(param: torch.nn.Parameter) -> None:

                                                                               

                                                                            

                                                                         

                                                                         



                                                            

                                                                                 

        if param not in param_to_acc_grad_map:

            param_to_acc_grad_map[param] = param.view_as(param).grad_fn.next_functions[

                0

            ][0]



        optimizer = optimizer_class([param], **optimizer_kwargs)



        if not hasattr(param, "_in_backward_optimizers"):

            param._in_backward_optimizers = []                              

                                                                                  

                                                           

            param._optimizer_classes = []                              

            param._optimizer_kwargs = []                              



        param._in_backward_optimizers.append(optimizer)                              

        param._optimizer_classes.append(optimizer_class)                              

        param._optimizer_kwargs.append(optimizer_kwargs)                              



        if not register_hook:

            return



        def optimizer_hook(*_unused) -> None:

            for opt in param._in_backward_optimizers:                              

                opt.step()



            param.grad = None



        handle = param_to_acc_grad_map[param].register_hook(optimizer_hook)                              

        if param not in param_to_optim_hook_handle_map:

            param_to_optim_hook_handle_map[param] = []

        param_to_optim_hook_handle_map[param].append(handle)



    for param in params:

        _apply_optimizer_in_backward_to_param(param)





def _get_in_backward_optimizers(module: torch.nn.Module) -> list[torch.optim.Optimizer]:

    

    optims: list[torch.optim.Optimizer] = []

    for param in module.parameters():

        optims.extend(getattr(param, "_in_backward_optimizers", []))



    return optims

