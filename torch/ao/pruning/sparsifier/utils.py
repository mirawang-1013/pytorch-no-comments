                          

from itertools import chain

from typing import Any, Optional



from torch import nn

from torch.nn.utils.parametrize import is_parametrized, type_before_parametrizations





__all__ = [

    "module_contains_param",

    "swap_module",

    "module_to_fqn",

    "fqn_to_module",

    "get_arg_info_from_tensor_fqn",

    "FakeSparsity",

]





def module_contains_param(module: nn.Module, parametrization: type[nn.Module]) -> bool:

    if is_parametrized(module):

                                                                                                        

        return any(

            any(isinstance(param, parametrization) for param in param_list)

            for key, param_list in module.parametrizations.items()                                     

        )

    return False





def swap_module(

    mod: nn.Module, mapping: dict[type[nn.Module], type[nn.Module]]

) -> nn.Module:

    

    if type_before_parametrizations(mod) in mapping:

        sparse_mod = mapping[type_before_parametrizations(mod)]



                                                                             

        new_mod = sparse_mod.from_dense(mod)                              



                                                                                   

        for pre_hook_fn in mod._forward_pre_hooks.values():

            new_mod.register_forward_pre_hook(pre_hook_fn)

                                                                            

                                                          

        for hook_fn in mod._forward_hooks.values():

            new_mod.register_forward_hook(hook_fn)



                                                       

        devices = {p.device for p in chain(mod.parameters(), mod.buffers())}

        assert len(devices) <= 1, (

            f"swap_module only works with cpu or single-device CUDA modules, but got devices {devices}"

        )

        device = next(iter(devices)) if len(devices) > 0 else None

        if device:

            new_mod.to(device)



        return new_mod



    else:

        return mod





def module_to_fqn(

    model: nn.Module, module: nn.Module, prefix: str = ""

) -> Optional[str]:

    

    if module is model:

        return ""

    for name, child in model.named_children():

        fqn = module_to_fqn(child, module, ".")

        if isinstance(fqn, str):

            return prefix + name + fqn

    return None





def fqn_to_module(model: Optional[nn.Module], path: str) -> Optional[nn.Module]:

    

    if path != "":

        for name in path.split("."):

            model = getattr(model, name, None)

    return model





def get_arg_info_from_tensor_fqn(model: nn.Module, tensor_fqn: str) -> dict[str, Any]:

    

                                                                      

                                                                                   

                                                                                                

    tensor_name = tensor_fqn.rsplit(".", maxsplit=1)[-1]

    module_fqn = tensor_fqn[: -len(tensor_name) - ("." in tensor_fqn)]



    module = fqn_to_module(model, module_fqn)



    return {

        "module_fqn": module_fqn,

        "module": module,

        "tensor_name": tensor_name,

        "tensor_fqn": tensor_fqn,

    }





                  

class FakeSparsity(nn.Module):

    



    def __init__(self, mask):

        super().__init__()

        self.register_buffer("mask", mask)



    def forward(self, x):

        assert self.mask.shape == x.shape

        return self.mask * x



    def state_dict(self, *args, **kwargs):

                                                                     

                                                                              

                                           

        return {}

