                          

"""Freezing.

This is not intended to be imported directly; please use the exposed
functionalities in `torch.jit`.
"""



from typing import Optional



import torch

from torch.jit._script import RecursiveScriptModule, ScriptModule





def freeze(

    mod, preserved_attrs: Optional[list[str]] = None, optimize_numerics: bool = True

):

    

    if not isinstance(mod, ScriptModule):

        raise RuntimeError(

            "Freezing expects a ScriptModule as input. "

            "Please use torch.jit.script or torch.jit.trace to script your 'nn.Module'."

        )



    if mod.training:

        raise RuntimeError(

            "Freezing is currently only implemented for modules in eval mode. "

            "Please call .eval() on your module before freezing."

        )



    preserved_attrs = preserved_attrs if preserved_attrs is not None else []



    out = RecursiveScriptModule(torch._C._freeze_module(mod._c, preserved_attrs))

    RecursiveScriptModule._finalize_scriptmodule(out)



    preserved_methods = [x for x in preserved_attrs if mod._c._has_method(x)]

    run_frozen_optimizations(out, optimize_numerics, preserved_methods)



    return out





def run_frozen_optimizations(

    mod, optimize_numerics: bool = True, preserved_methods: Optional[list[str]] = None

):

    

    if mod._c._has_method("forward"):

        torch._C._jit_pass_optimize_frozen_graph(mod.graph, optimize_numerics)



    if preserved_methods is None:

        preserved_methods = []



    for method in preserved_methods:

        torch._C._jit_pass_optimize_frozen_graph(

            mod.__getattr__(method).graph, optimize_numerics

        )





def optimize_for_inference(

    mod: ScriptModule, other_methods: Optional[list[str]] = None

) -> ScriptModule:

    

    if not isinstance(mod, ScriptModule):

        raise RuntimeError(

            "optimize_for_inference expects a ScriptModule as input. "

            "Please use torch.jit.script or torch.jit.trace to script your 'nn.Module'."

        )



    if other_methods is None:

        other_methods = []



    if hasattr(mod, "training"):

        mod = freeze(mod.eval(), preserved_attrs=other_methods)



    torch._C._jit_pass_optimize_for_inference(mod._c, other_methods)



    return mod

