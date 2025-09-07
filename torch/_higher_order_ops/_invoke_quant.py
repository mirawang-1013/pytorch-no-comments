                          

                                                  



import dataclasses

from typing import Optional



import torch

from torch._higher_order_ops.base_hop import BaseHOP, FunctionWithNoFreeVars





class InvokeQuantTracer(BaseHOP):

    def __init__(self) -> None:

        super().__init__("invoke_quant_packed")



    def __call__(self, subgraph, *operands, scheme=None, quant_options=None):

        subgraph = FunctionWithNoFreeVars(subgraph)

        return super().__call__(

            subgraph, *operands, scheme=scheme, quant_options=quant_options

        )





invoke_quant_packed = InvokeQuantTracer()





class InvokeQuantUnpacked(BaseHOP):

    def __init__(self) -> None:

        super().__init__("invoke_quant")



    def __call__(self, subgraph, *operands, scheme=None):

        return super().__call__(subgraph, *operands, scheme=scheme)





invoke_quant = InvokeQuantUnpacked()





@dataclasses.dataclass(frozen=True, repr=True)

class InvokeQuant:

    



    codegen_low_precision: bool = True



    def __call__(

        self,

        *args,

        scheme: Optional[str] = None,

        **kwargs,

    ):

        if not torch.compiler.is_compiling():

            return args[0](*args[1:], **kwargs)



        if scheme is not None:

            kwargs["scheme"] = scheme



        return invoke_quant_packed(*args, **kwargs, quant_options=self)                          

