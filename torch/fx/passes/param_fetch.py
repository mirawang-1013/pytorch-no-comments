from typing import Any, Callable



import torch

import torch.nn as nn

from torch.fx._compatibility import compatibility

from torch.fx.graph_module import GraphModule





__all__ = [

    "default_matching",

    "extract_attrs_for_lowering",

    "lift_lowering_attrs_to_nodes",

]





                                                                                                         

@compatibility(is_backward_compatible=False)

def default_matching(name: str, target_version: int) -> str:

    

    return name





                                                                                                        

                                                                                                                

                                                                                                                 

module_fetch_book: dict[type, tuple[int, list[str], Callable[[str, int], str]]] = {

    torch.nn.modules.linear.Linear: (1, ["weight", "bias"], default_matching),

    torch.nn.modules.conv.Conv2d: (

        1,

        [

            "weight",

            "bias",

            "kernel_size",

            "stride",

            "padding",

            "dilation",

            "groups",

            "padding_mode",

        ],

        default_matching,

    ),

    torch.nn.modules.batchnorm.BatchNorm2d: (

        2,

        ["weight", "bias", "running_mean", "running_var", "eps"],

        default_matching,

    ),

    torch.nn.modules.pooling.AdaptiveAvgPool2d: (1, [], default_matching),

    torch.nn.modules.pooling.MaxPool2d: (

        1,

        ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],

        default_matching,

    ),

    torch.nn.modules.activation.ReLU: (1, ["inplace"], default_matching),

}





@compatibility(is_backward_compatible=False)

def extract_attrs_for_lowering(mod: nn.Module) -> dict[str, Any]:

    

    attrs_for_lowering: dict[str, Any] = {}

    attrs_for_lowering["name"] = torch.typename(mod)



    if type(mod) in module_fetch_book:

        version, param_to_fetch, matching_method = module_fetch_book[type(mod)]

        if version < mod._version:

            raise RuntimeError(

                f"Fetcher version {version} try to fetch {torch.typename(mod)} version {mod._version}, "

                "please upgrade the module_fetch_book, open an issue and @842974287 "

                "or report a bug to AIACC team directly."

            )

        for attr in param_to_fetch:

            attrs_for_lowering[attr] = getattr(mod, matching_method(attr, mod._version))

    else:

        raise RuntimeError(

            f"{torch.typename(mod)} is not in the module_fetch_book yet, "

            "please add it to the module_fetch_book, open an issue and @842974287 "

            "or report a bug to AIACC team directly."

        )

    return attrs_for_lowering





@compatibility(is_backward_compatible=False)

def lift_lowering_attrs_to_nodes(fx_module: GraphModule) -> None:

    

    submodules = dict(fx_module.named_modules())



    for node in fx_module.graph.nodes:

        if node.op == "call_module":

            if isinstance(submodules[node.target], GraphModule):

                lift_lowering_attrs_to_nodes(submodules[node.target])

            else:

                node.attrs_for_lowering = extract_attrs_for_lowering(

                    submodules[node.target]

                )

