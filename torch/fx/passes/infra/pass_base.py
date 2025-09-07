                          

import abc

from collections import namedtuple

from typing import Optional



from torch.fx._compatibility import compatibility

from torch.fx.graph_module import GraphModule





__all__ = ["PassResult", "PassBase"]





@compatibility(is_backward_compatible=False)

class PassResult(namedtuple("PassResult", ["graph_module", "modified"])):

    



    __slots__ = ()



    def __new__(cls, graph_module, modified):

        return super().__new__(cls, graph_module, modified)





@compatibility(is_backward_compatible=False)

class PassBase(abc.ABC):

    



    def __call__(self, graph_module: GraphModule) -> Optional[PassResult]:

        



        self.requires(graph_module)

        res = self.call(graph_module)

        self.ensures(graph_module)

        return res



    @abc.abstractmethod

    def call(self, graph_module: GraphModule) -> Optional[PassResult]:

        



    def requires(self, graph_module: GraphModule) -> None:              

        



    def ensures(self, graph_module: GraphModule) -> None:              

        

