                          

from abc import ABC

from typing import Callable, Optional



import torch

from torch.ao.quantization.backend_config import (

    BackendConfig,

    DTypeConfig,

    ObservationType,

)

from torch.ao.quantization.utils import NodePattern, Pattern, QuantizerCls

from torch.fx.graph import Node



from .utils import all_node_args_have_no_tensors





__all__ = [

    "QuantizeHandler",

    "BinaryOpQuantizeHandler",

    "CatQuantizeHandler",

    "ConvReluQuantizeHandler",

    "LinearReLUQuantizeHandler",

    "BatchNormQuantizeHandler",

    "EmbeddingQuantizeHandler",

    "RNNDynamicQuantizeHandler",

    "DefaultNodeQuantizeHandler",

    "FixedQParamsOpQuantizeHandler",

    "CopyNodeQuantizeHandler",

    "GeneralTensorShapeOpQuantizeHandler",

    "CustomModuleQuantizeHandler",

    "StandaloneModuleQuantizeHandler",

]





def _default_root_node_getter(node_pattern):

    if node_pattern is None:

        return node_pattern

    while not isinstance(node_pattern, Node):

        node_pattern = node_pattern[-1]

    return node_pattern





                      

class QuantizeHandler(ABC):              

    



    def __init__(

        self,

        node_pattern: NodePattern,

        modules: dict[str, torch.nn.Module],

        root_node_getter: Optional[Callable] = None,

        is_custom_module=False,

        is_standalone_module=False,

    ):

        

        self.node_pattern = node_pattern

        self.modules = modules

        if root_node_getter is None:

            root_node_getter = _default_root_node_getter

        self.root_node = root_node_getter(node_pattern)

        self.is_custom_module_ = is_custom_module

        self.is_standalone_module_ = is_standalone_module

        self.num_tensor_args = 0

                                                                               

                                                                        

        if isinstance(self.root_node, Node):

            cache_for_no_tensor_check: dict[Node, bool] = {}

            for arg_idx in range(len(self.root_node.args)):

                arg = self.root_node.args[arg_idx]

                if isinstance(arg, Node) and (

                    not all_node_args_have_no_tensors(

                        arg, self.modules, cache_for_no_tensor_check

                    )

                ):

                    self.num_tensor_args += 1



    def is_general_tensor_value_op(self) -> bool:

        

        return False



    def is_custom_module(self):

        return self.is_custom_module_



    def is_standalone_module(self):

        return self.is_standalone_module_





def _get_quantize_handler_cls(

    observation_type: ObservationType,

    dtype_configs: list[DTypeConfig],

    num_tensor_args_to_observation_type: dict[int, ObservationType],

) -> type[QuantizeHandler]:

    



    class ConfigurableQuantizeHandler(QuantizeHandler):

        def __init__(

            self,

            node_pattern: NodePattern,

            modules: dict[str, torch.nn.Module],

            root_node_getter: Optional[Callable] = None,

        ):

            super().__init__(node_pattern, modules, root_node_getter)

            if num_tensor_args_to_observation_type:

                assert self.num_tensor_args in num_tensor_args_to_observation_type, (

                    f"Must provide observation_type config for tensor number {self.num_tensor_args}"

                    f" in num_tensor_args_to_observation_type for {node_pattern}"

                )

                self.observation_type = num_tensor_args_to_observation_type[

                    self.num_tensor_args

                ]

            else:

                self.observation_type = observation_type

            self.dtype_configs = dtype_configs



        def is_general_tensor_value_op(self) -> bool:

            return (

                self.observation_type

                == ObservationType.OUTPUT_SHARE_OBSERVER_WITH_INPUT

            )



    return ConfigurableQuantizeHandler





def _get_pattern_to_quantize_handlers(

    backend_config: BackendConfig,

) -> dict[Pattern, QuantizerCls]:

    

    pattern_to_quantize_handlers = {}

    for pattern, config in backend_config._pattern_complex_format_to_config.items():

        observation_type = config.observation_type

        dtype_configs = config.dtype_configs

        num_tensor_args_to_observation_type = (

            config._num_tensor_args_to_observation_type

        )

        pattern_to_quantize_handlers[pattern] = _get_quantize_handler_cls(

            observation_type, dtype_configs, num_tensor_args_to_observation_type

        )

    return pattern_to_quantize_handlers





                                                                         

                                   

class BinaryOpQuantizeHandler(QuantizeHandler):

    pass





class CatQuantizeHandler(QuantizeHandler):

    pass





                         

class ConvReluQuantizeHandler(QuantizeHandler):

    pass





                         

class LinearReLUQuantizeHandler(QuantizeHandler):

    pass





                         

class BatchNormQuantizeHandler(QuantizeHandler):

    pass





                         

class EmbeddingQuantizeHandler(QuantizeHandler):

    pass





                         

class RNNDynamicQuantizeHandler(QuantizeHandler):

    pass





                         

class DefaultNodeQuantizeHandler(QuantizeHandler):

    





                         

class FixedQParamsOpQuantizeHandler(QuantizeHandler):

    pass





              

class CopyNodeQuantizeHandler(QuantizeHandler):

    pass





              

class GeneralTensorShapeOpQuantizeHandler(QuantizeHandler):

    pass





                                                                                    

class CustomModuleQuantizeHandler(QuantizeHandler):

    pass





                                                                                    

class StandaloneModuleQuantizeHandler(QuantizeHandler):

    pass

