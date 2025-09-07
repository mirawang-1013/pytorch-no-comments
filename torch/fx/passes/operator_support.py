                          

import abc

import typing as t



import torch

import torch.fx

from torch.fx._compatibility import compatibility



from .shape_prop import TensorMetadata

from .tools_common import CALLABLE_NODE_OPS, get_node_target





__all__ = [

    "OperatorSupportBase",

    "OperatorSupport",

    "create_op_support",

    "chain",

    "OpSupports",

    "any_chain",

]



                                                             

TargetTypeName = str



                                                           

SupportedArgumentDTypes = t.Optional[

    tuple[

        t.Sequence[t.Sequence[torch.dtype]],

        dict[str, t.Sequence[torch.dtype]],

    ]

]



SupportDict = t.Mapping[TargetTypeName, SupportedArgumentDTypes]





@compatibility(is_backward_compatible=False)

class OperatorSupportBase(abc.ABC):

    



    @abc.abstractmethod

    def is_node_supported(

        self, submodules: t.Mapping[str, torch.nn.Module], node: torch.fx.Node

    ) -> bool:

        raise NotImplementedError





@compatibility(is_backward_compatible=False)

class OperatorSupport(OperatorSupportBase):

    



    _support_dict: SupportDict



    def __init__(self, support_dict: t.Optional[SupportDict] = None):

        self._support_dict = support_dict or {}



    def is_node_supported(

        self, submodules: t.Mapping[str, torch.nn.Module], node: torch.fx.Node

    ) -> bool:

        

        if node.op not in CALLABLE_NODE_OPS:

            return True



        target = get_node_target(submodules, node)



                                                                                        

        if target not in self._support_dict:

            return False



                                                                      

        if self._support_dict[target] is None:

            return True



        args_dtypes, kwargs_dtypes = self._support_dict[target]                      



                           

        for i, dtypes in enumerate(args_dtypes):

            if len(node.args) <= i:

                break



                                                                     

            if dtypes is None:

                continue



                                                         

            if not isinstance(node.args[i], torch.fx.Node):

                continue



            arg_dtype = _get_arg_dtype(node.args[i])                          

            if arg_dtype not in dtypes:

                return False



                             

        for k, dtypes in kwargs_dtypes.items():

            if k not in node.kwargs:

                continue



                                                         

            if not isinstance(node.kwargs[k], torch.fx.Node):

                continue



            kwarg_dtype = _get_arg_dtype(node.kwargs[k])                          

            if kwarg_dtype not in dtypes:

                return False



        return True





                                                                        

                                                                           

                                           

                                                                        



IsNodeSupported = t.Callable[[t.Mapping[str, torch.nn.Module], torch.fx.Node], bool]





@compatibility(is_backward_compatible=False)

def create_op_support(is_node_supported: IsNodeSupported) -> OperatorSupportBase:

    



    class FunctionalOperatorSupport(OperatorSupportBase):

        def is_node_supported(

            self, submodules: t.Mapping[str, torch.nn.Module], node: torch.fx.Node

        ) -> bool:

            return is_node_supported(submodules, node)



    return FunctionalOperatorSupport()





@compatibility(is_backward_compatible=False)

def chain(*op_support: OperatorSupportBase) -> OperatorSupportBase:

    



    def _chain(submods, node) -> bool:

        return all(x.is_node_supported(submods, node) for x in op_support)



    return create_op_support(_chain)





@compatibility(is_backward_compatible=False)

def any_chain(*op_support: OperatorSupportBase) -> OperatorSupportBase:

    



    def _any_chain(submods, node) -> bool:

        return any(x.is_node_supported(submods, node) for x in op_support)



    return create_op_support(_any_chain)





@compatibility(is_backward_compatible=False)

class OpSupports:

    



    @classmethod

    def decline_if_input_dtype(cls, dtype: torch.dtype) -> OperatorSupportBase:

        



        def _decline_if_input_dtype(

            submodules: t.Mapping[str, torch.nn.Module],

            node: torch.fx.Node,

        ) -> bool:

            for arg in node.all_input_nodes:

                arg_dtype = _get_arg_dtype(arg)

                if arg_dtype == dtype:

                    return False

            return True



        return create_op_support(_decline_if_input_dtype)



    @classmethod

    def decline_if_node_in_names(cls, disallow_set: set[str]) -> OperatorSupportBase:

        



        def _decline_if_node_in_names(

            submodules: t.Mapping[str, torch.nn.Module],

            node: torch.fx.Node,

        ) -> bool:

            return node.name not in disallow_set



        return create_op_support(_decline_if_node_in_names)





def _get_arg_dtype(arg: torch.fx.Node) -> t.Any:

    assert isinstance(arg, torch.fx.Node)

    tensor_meta = arg.meta.get("tensor_meta")                            

    dtype = (

        tensor_meta.dtype

        if isinstance(tensor_meta, TensorMetadata)

        else arg.meta["type"]

    )

    return dtype

