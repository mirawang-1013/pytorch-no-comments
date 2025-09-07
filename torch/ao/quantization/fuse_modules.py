                          

import copy

from typing import Optional



import torch.nn as nn



                            

from torch.ao.quantization.fuser_method_mappings import (                            

    fuse_conv_bn,

    fuse_conv_bn_relu,

    get_fuser_method,

)

from torch.nn.utils.parametrize import type_before_parametrizations





__all__ = [

    "fuse_known_modules",

    "fuse_modules",

    "fuse_modules_qat",

]





                           

def _get_module(model, submodule_key):

    tokens = submodule_key.split(".")

    cur_mod = model

    for s in tokens:

        cur_mod = getattr(cur_mod, s)

    return cur_mod





                           

def _set_module(model, submodule_key, module):

    tokens = submodule_key.split(".")

    sub_tokens = tokens[:-1]

    cur_mod = model

    for s in sub_tokens:

        cur_mod = getattr(cur_mod, s)



    setattr(cur_mod, tokens[-1], module)





def fuse_known_modules(mod_list, is_qat, additional_fuser_method_mapping=None):

    

    types = tuple(type_before_parametrizations(m) for m in mod_list)

    fuser_method = get_fuser_method(types, additional_fuser_method_mapping)

    if fuser_method is None:

        raise NotImplementedError(f"Cannot fuse modules: {types}")

    new_mod: list[Optional[nn.Module]] = [None] * len(mod_list)

    fused = fuser_method(is_qat, *mod_list)

                                                                                                    

                                                                         

    for pre_hook_fn in mod_list[0]._forward_pre_hooks.values():

        fused.register_forward_pre_hook(pre_hook_fn)

    mod_list[0]._forward_pre_hooks.clear()

                                                                          

    for hook_fn in mod_list[-1]._forward_hooks.values():

        fused.register_forward_hook(hook_fn)

    mod_list[-1]._forward_hooks.clear()

    new_mod[0] = fused



    for i in range(1, len(mod_list)):

        identity = nn.Identity()

        identity.training = mod_list[0].training

        new_mod[i] = identity



    return new_mod





def _fuse_modules_helper(

    model,

    modules_to_fuse,

    is_qat,

    fuser_func=fuse_known_modules,

    fuse_custom_config_dict=None,

):

    if fuse_custom_config_dict is None:

        fuse_custom_config_dict = {}

    additional_fuser_method_mapping = fuse_custom_config_dict.get(

        "additional_fuser_method_mapping", {}

    )

    mod_list = [_get_module(model, item) for item in modules_to_fuse]



                          

    new_mod_list = fuser_func(mod_list, is_qat, additional_fuser_method_mapping)



                                                         

    for i, item in enumerate(modules_to_fuse):

        _set_module(model, item, new_mod_list[i])





def _fuse_modules(

    model,

    modules_to_fuse,

    is_qat,

    inplace=False,

    fuser_func=fuse_known_modules,

    fuse_custom_config_dict=None,

):

    if not inplace:

        model = copy.deepcopy(model)



    if all(isinstance(module_element, str) for module_element in modules_to_fuse):

                                                     

        _fuse_modules_helper(

            model, modules_to_fuse, is_qat, fuser_func, fuse_custom_config_dict

        )

    else:

                                                              

        for module_list in modules_to_fuse:

            _fuse_modules_helper(

                model, module_list, is_qat, fuser_func, fuse_custom_config_dict

            )

    return model





def fuse_modules(

    model,

    modules_to_fuse,

    inplace=False,

    fuser_func=fuse_known_modules,

    fuse_custom_config_dict=None,

):

    

    return _fuse_modules(

        model,

        modules_to_fuse,

        is_qat=False,

        inplace=inplace,

        fuser_func=fuser_func,

        fuse_custom_config_dict=fuse_custom_config_dict,

    )





def fuse_modules_qat(

    model,

    modules_to_fuse,

    inplace=False,

    fuser_func=fuse_known_modules,

    fuse_custom_config_dict=None,

):

    

    return _fuse_modules(

        model,

        modules_to_fuse,

        is_qat=True,

        inplace=inplace,

        fuser_func=fuser_func,

        fuse_custom_config_dict=fuse_custom_config_dict,

    )

