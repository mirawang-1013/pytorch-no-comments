                          

import operator

import warnings

from collections import namedtuple

from typing import Any, Optional



import torch

import torch.ao.nn.intrinsic as nni

import torch.nn as nn

import torch.nn.functional as F

from torch.ao.quantization.fx.graph_module import _get_observed_graph_module_attr

from torch.ao.quantization.observer import (

    _with_args,

    ObserverBase,

    PerChannelMinMaxObserver,

)

from torch.ao.quantization.utils import _parent_name, check_min_max_valid

from torch.fx import GraphModule

from torch.fx.graph import Node



from .utils import (

    get_new_attr_name_with_prefix,

    maybe_get_next_module,

    node_arg_is_weight,

)





CUSTOM_MODULE_SUPP_LIST: list[Any] = []





def reshape_scale(scale: torch.Tensor, axis: int, input: torch.Tensor) -> torch.Tensor:

    

    new_shape = [1] * input.ndim

    new_shape[axis] = input.size(axis)

    return scale.view(new_shape)





qsheme_mapping_per_tensor_to_per_channel = {

    torch.per_tensor_affine: torch.per_channel_affine,

    torch.per_tensor_symmetric: torch.per_channel_symmetric,

}





class _InputEqualizationObserver(nn.Module):

    



    def __init__(

        self,

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        quant_min=None,

        quant_max=None,

        factory_kwargs=None,

    ) -> None:

        super().__init__()



        if qscheme not in {torch.per_tensor_affine, torch.per_tensor_symmetric}:

            raise TypeError("Input qscheme must be per-tensor")



        self.dtype = dtype

        self.qscheme = qscheme



        per_channel_qscheme = qsheme_mapping_per_tensor_to_per_channel[qscheme]

        self.input_obs = PerChannelMinMaxObserver(

            ch_axis=1,

            dtype=dtype,

            qscheme=per_channel_qscheme,

            quant_min=quant_min,

            quant_max=quant_max,

            factory_kwargs=factory_kwargs,

        )



        self.equalization_scale = torch.tensor(1)

        self.equalization_shape: list[int] = []



    def forward(self, x_orig):

        if not (x_orig.ndim >= 2 and x_orig.ndim <= 5):

            raise ValueError(

                "InputEqualizationObserver only supports Linear and Conv layers"

            )



                                                                                                     

        self.equalization_shape = [1] * x_orig.ndim

        self.equalization_shape[1] = x_orig.size(1)



        return self.input_obs(x_orig)



    def get_input_minmax(self):

        return (self.input_obs.min_val, self.input_obs.max_val)



    def set_equalization_scale(self, equalization_scale):

                                                                       

                                                

        if equalization_scale.nelement() == 1 and equalization_scale == torch.tensor(1):

            return

        self.equalization_scale = torch.reshape(

            equalization_scale, self.equalization_shape

        )



    def calculate_scaled_minmax(self):

        

        if (

            self.equalization_scale.nelement() == 1

            and self.equalization_scale == torch.tensor(1)

        ):

            warnings.warn(

                "Must call calculate_equalization_scale before calling calculate_scaled_minmax. "

                + "Will not scale the next quantization observer."

            )

            return None, None



                                                         

                                                                              

               

        (min_inputs, max_inputs) = self.get_input_minmax()

        equalization_scale_reshaped = reshape_scale(

            self.equalization_scale, 0, min_inputs

        )

        min_input_scaled = torch.min(torch.mul(min_inputs, equalization_scale_reshaped))

        max_input_scaled = torch.max(torch.mul(max_inputs, equalization_scale_reshaped))



        return min_input_scaled, max_input_scaled



    with_args = classmethod(_with_args)





class _WeightEqualizationObserver(nn.Module):

    



    def __init__(

        self,

        dtype=torch.qint8,

        qscheme=torch.per_tensor_affine,

        quant_min=None,

        quant_max=None,

        factory_kwargs=None,

    ) -> None:

        super().__init__()



        self.dtype = dtype

        self.qscheme = qscheme

        self.ch_axis = 1



        per_channel_qscheme = qscheme

        if qscheme in {torch.per_tensor_affine, torch.per_tensor_symmetric}:

            per_channel_qscheme = qsheme_mapping_per_tensor_to_per_channel[qscheme]

        self.weight_col_obs = PerChannelMinMaxObserver(

            ch_axis=1,

            dtype=dtype,

            qscheme=per_channel_qscheme,

            quant_min=quant_min,

            quant_max=quant_max,

            factory_kwargs=factory_kwargs,

        )



        self.equalization_scale = torch.tensor(1)



    def forward(self, w_orig):

        if not (w_orig.ndim >= 2 and w_orig.ndim <= 5):

            raise ValueError(

                "InputEqualizationObserver only supports Linear and Conv layers"

            )



        return self.weight_col_obs(w_orig)



    def get_weight_col_minmax(self):

        return (self.weight_col_obs.min_val, self.weight_col_obs.max_val)



    def set_equalization_scale(self, equalization_scale):

        self.equalization_scale = equalization_scale



    with_args = classmethod(_with_args)





def calculate_equalization_scale(

    input_obs: _InputEqualizationObserver, weight_obs: _WeightEqualizationObserver

) -> torch.Tensor:

    



    (min_inputs, max_inputs) = input_obs.get_input_minmax()

    (min_weights, max_weights) = weight_obs.get_weight_col_minmax()



    if not (

        check_min_max_valid(min_inputs, max_inputs)

        and check_min_max_valid(min_weights, max_weights)

    ):

        warnings.warn(

            "Must run observer before calling calculate_equalization_scale. "

            + "Returning default equalization scale torch.tensor(1)."

        )

        return torch.tensor(1)



    if not (min_inputs.shape == min_weights.shape):

        raise ValueError(

            "Input and Weight must have the same column dimension. "

            + f"Found {min_inputs.shape} and {min_weights.shape} shapes instead."

        )



    equalization_scale = torch.sqrt(

        (max_weights - min_weights) / (max_inputs - min_inputs)

    )

                                                             

    equalization_scale[equalization_scale == 0.0] = 1

    equalization_scale = torch.nan_to_num(equalization_scale, nan=1, posinf=1, neginf=1)

    return equalization_scale





class EqualizationQConfig(

    namedtuple("EqualizationQConfig", ["input_activation", "weight"])

):

    



    __slots__ = ()



    def __new__(cls, input_activation=torch.nn.Identity, weight=torch.nn.Identity):

        if isinstance(input_activation, nn.Module) or isinstance(weight, nn.Module):

            raise ValueError(

                "EqualizationQConfig received observer instance, please pass observer class instead. "

                + "Use MyObserver.with_args(x=1) to override arguments to constructor if needed"

            )

        self = super().__new__(cls, input_activation, weight)

        return self





input_equalization_observer = _InputEqualizationObserver.with_args(

    dtype=torch.quint8, qscheme=torch.per_tensor_symmetric

)

weight_equalization_observer = _WeightEqualizationObserver.with_args(

    dtype=torch.qint8, qscheme=torch.per_channel_symmetric

)

default_equalization_qconfig = EqualizationQConfig(

    input_activation=input_equalization_observer, weight=weight_equalization_observer

)





def fused_module_supports_equalization(module) -> bool:

    

    return type(module) in [

        nni.LinearReLU,

        nni.ConvReLU1d,

        nni.ConvReLU2d,

        nni.ConvReLU3d,

    ]





def nn_module_supports_equalization(module) -> bool:

    

    return type(module) in [nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d]





def custom_module_supports_equalization(module) -> bool:

    

    return type(module) in CUSTOM_MODULE_SUPP_LIST





def node_supports_equalization(node: Node, modules) -> bool:

    

    if node.op == "call_module":

        return (

            nn_module_supports_equalization(modules[str(node.target)])

            or fused_module_supports_equalization(modules[str(node.target)])

            or custom_module_supports_equalization(modules[str(node.target)])

        )

    elif node.op == "call_function":

        return node.target in [F.linear, F.conv1d, F.conv2d, F.conv3d]

    return False





def is_equalization_observer(observer: nn.Module) -> bool:

    return isinstance(

        observer, (_InputEqualizationObserver, _WeightEqualizationObserver)

    )





                                                                               

                                                                               

                                                                               





def get_op_node_and_weight_eq_obs(

    input_eq_obs_node: Node, model: GraphModule, modules: dict[str, nn.Module]

) -> tuple[Optional[Node], Optional[_WeightEqualizationObserver]]:

    



                                                                                

    op_node = None

    for user in input_eq_obs_node.users.keys():

        if node_supports_equalization(user, modules):

            op_node = user

            break



    assert op_node is not None

    if op_node.op == "call_module":

                                                                  

                                                  

        maybe_equalization_node_name_to_config = _get_observed_graph_module_attr(

            model, "equalization_node_name_to_qconfig"

        )

        assert maybe_equalization_node_name_to_config is not None

        equalization_node_name_to_qconfig: dict[str, Any] = (

            maybe_equalization_node_name_to_config                            

        )

        assert equalization_node_name_to_qconfig.get(op_node.name, None) is not None

        weight_eq_obs = equalization_node_name_to_qconfig.get(                            

            op_node.name, None

        ).weight()



        assert isinstance(weight_eq_obs, _WeightEqualizationObserver)

        return op_node, weight_eq_obs



    elif op_node.op == "call_function":

        weight_node = maybe_get_weight_eq_obs_node(op_node, modules)

        if weight_node is not None:

            weight_eq_obs = modules[str(weight_node.target)]

            assert isinstance(weight_eq_obs, _WeightEqualizationObserver)

            return op_node, weight_eq_obs



    return None, None





def maybe_get_weight_eq_obs_node(

    op_node: Node, modules: dict[str, nn.Module]

) -> Optional[Node]:

    

    assert op_node.op == "call_function"

    for node_arg in op_node.args:

        if node_arg_is_weight(op_node, node_arg):

            assert (

                isinstance(node_arg, Node)

                and node_arg.op == "call_module"

                and isinstance(

                    modules[str(node_arg.target)], _WeightEqualizationObserver

                )

            )

            return node_arg

    return None





def maybe_get_next_input_eq_obs(

    node: Node, modules: dict[str, nn.Module]

) -> Optional[_InputEqualizationObserver]:

    



    assert node_supports_equalization(node, modules)



                                                              

    maybe_relu_node = maybe_get_next_module(node, modules, nn.ReLU)

    if maybe_relu_node is None:

        maybe_relu_node = maybe_get_next_module(

            node, modules, target_functional_type=F.relu

        )



                                                        

                                              

    maybe_obs_node = (

        maybe_get_next_module(node, modules, ObserverBase)

        if maybe_relu_node is None

        else maybe_get_next_module(maybe_relu_node, modules, ObserverBase)

    )

    if maybe_obs_node is None:

        return None



    maybe_eq_obs_node = maybe_get_next_module(

        maybe_obs_node, modules, _InputEqualizationObserver

    )

    if maybe_eq_obs_node is None:

        return None



    maybe_eq_obs = modules[str(maybe_eq_obs_node)]

    assert isinstance(maybe_eq_obs, _InputEqualizationObserver)

    return maybe_eq_obs





def maybe_get_next_equalization_scale(

    node: Node, modules: dict[str, nn.Module]

) -> Optional[torch.Tensor]:

    

    next_inp_eq_obs = maybe_get_next_input_eq_obs(node, modules)

    if next_inp_eq_obs:

        if (

            next_inp_eq_obs.equalization_scale.nelement() == 1

            and next_inp_eq_obs.equalization_scale == torch.tensor(1)

        ):

            return None

        return next_inp_eq_obs.equalization_scale

    return None





def scale_input_observer(node: Node, modules: dict[str, nn.Module]) -> None:

    

    input_eq_obs = modules[str(node.target)]

    assert isinstance(input_eq_obs, _InputEqualizationObserver)



    input_quant_obs_node = node.args[0]

    assert isinstance(input_quant_obs_node, Node)



    input_quant_obs = modules[str(input_quant_obs_node.target)]

    if not isinstance(input_quant_obs, ObserverBase):

        return



    min_input_scaled, max_input_scaled = input_eq_obs.calculate_scaled_minmax()

    if min_input_scaled is None and max_input_scaled is None:

        return

    input_quant_obs.min_val = min_input_scaled

    input_quant_obs.max_val = max_input_scaled





def scale_weight_node(

    node: Node,

    modules: dict[str, nn.Module],

    equalization_scale: torch.Tensor,

    next_equalization_scale: Optional[torch.Tensor],

) -> None:

    

    if equalization_scale is None:

        return



    if fused_module_supports_equalization(modules[str(node.target)]):

        op_module = modules[str(node.target)][0]                       

    else:

        op_module = modules[str(node.target)]

    assert nn_module_supports_equalization(

        op_module

    ) or custom_module_supports_equalization(op_module)



                                                     

                                                                                  

    weight = op_module.weight

    assert isinstance(weight, torch.Tensor)



                                                                   

                                                                                          

    equalization_scale_reshaped = reshape_scale(equalization_scale, 1, weight)

    scaled_weight = torch.mul(weight, torch.reciprocal(equalization_scale_reshaped))



    if next_equalization_scale is None:

        op_module.weight = nn.Parameter(scaled_weight)

        return



                                                                  

                                                                                          

    next_equalization_scale_reshaped = reshape_scale(next_equalization_scale, 0, weight)

    scaled_weight = torch.mul(scaled_weight, next_equalization_scale_reshaped)



    op_module.weight = nn.Parameter(scaled_weight)



                                                                   

    bias = op_module.bias

    if bias is None:

        return

    assert isinstance(bias, torch.Tensor)



                                                                                        

    next_equalization_scale_reshaped = reshape_scale(next_equalization_scale, 0, bias)

    scaled_bias = torch.mul(bias, next_equalization_scale_reshaped)

    op_module.bias = nn.Parameter(scaled_bias)





def scale_weight_functional(

    op_node: Node,

    model: GraphModule,

    modules: dict[str, nn.Module],

    equalization_scale: torch.Tensor,

    next_equalization_scale: Optional[torch.Tensor],

) -> None:

    

    if equalization_scale is None:

        return



                                                  

                                                                        

                                                                                

                                                                            

                                            



                                        

    weight_eq_obs_node = maybe_get_weight_eq_obs_node(op_node, modules)

    if weight_eq_obs_node is None:

        return



                                        

    weight_quant_obs_node = weight_eq_obs_node.args[0]

    if weight_quant_obs_node is None:

        return

    assert isinstance(weight_quant_obs_node, Node) and isinstance(

        modules[str(weight_quant_obs_node.target)], ObserverBase

    )



                                   

    weight_node = weight_quant_obs_node.args[0]

    if weight_node is None:

        return

    assert isinstance(weight_node, Node) and weight_node.op == "get_attr"



    weight_parent_name, weight_name = _parent_name(weight_node.target)

    weight = getattr(modules[weight_parent_name], weight_name)



                                                     

                                                                                  

                                                                                          

    equalization_scale_reshaped = reshape_scale(equalization_scale, 1, weight)

    scaled_weight = torch.mul(weight, torch.reciprocal(equalization_scale_reshaped))



    if next_equalization_scale is None:

        setattr(modules[weight_parent_name], weight_name, scaled_weight)

        return



                                                                  

                                                                                          

    next_equalization_scale_reshaped = reshape_scale(

        next_equalization_scale, 0, scaled_weight

    )

    scaled_weight = torch.mul(scaled_weight, next_equalization_scale_reshaped)



    setattr(modules[weight_parent_name], weight_name, scaled_weight)

    assert torch.allclose(model.get_buffer(str(weight_node.target)), scaled_weight)



                                                                   

    bias_node = None

    for node in op_node.args:

                                                    

        if isinstance(node, Node) and node.op == "get_attr" and "bias" in node.name:

            bias_node = node

            break

    if bias_node is None:

        return



    bias_parent_name, bias_name = _parent_name(bias_node.target)

    bias = getattr(modules[bias_parent_name], bias_name)



                                                                                        

    next_equalization_scale_reshaped = reshape_scale(next_equalization_scale, 0, bias)

    scaled_bias = torch.mul(bias, next_equalization_scale_reshaped)

    setattr(modules[bias_parent_name], bias_name, scaled_bias)





def clear_weight_quant_obs_node(op_node: Node, modules: dict[str, nn.Module]) -> None:

    

    weight_eq_obs_node = maybe_get_weight_eq_obs_node(op_node, modules)

    if weight_eq_obs_node is None:

        return



    weight_quant_obs_node = weight_eq_obs_node.args[0]

    if weight_quant_obs_node is None:

        return

    assert isinstance(weight_quant_obs_node, Node)



    weight_quant_obs = modules[str(weight_quant_obs_node.target)]

    assert isinstance(modules[str(weight_quant_obs_node.target)], ObserverBase)

    weight_quant_obs.reset_min_max_vals()                          





def remove_node(model: GraphModule, node: Node, prev_node: Node):

    

                                                                        

                                          

    orig_users = list(node.users.keys())

    for user_node in orig_users:

        user_node.replace_input_with(node, prev_node)



                                              

    model.graph.erase_node(node)





def update_obs_for_equalization(

    model: GraphModule, modules: dict[str, nn.Module]

) -> dict[str, _WeightEqualizationObserver]:

    

    weight_eq_obs_dict = {}

    for node in model.graph.nodes:

        if node.op == "call_module" and isinstance(

            modules[node.target], _InputEqualizationObserver

        ):

            input_eq_obs = modules[node.target]

            assert isinstance(input_eq_obs, _InputEqualizationObserver)

            op_node, weight_eq_obs = get_op_node_and_weight_eq_obs(node, model, modules)



            if op_node is None or weight_eq_obs is None:

                continue



            if op_node.op == "call_module":

                                                                              

                              

                if fused_module_supports_equalization(modules[str(op_node.target)]):

                    module = modules[str(op_node.target)][0]                       

                    assert nn_module_supports_equalization(module)

                    weight_eq_obs(module.weight)

                else:

                    weight_eq_obs(modules[str(op_node.target)].weight)



                                                             

            equalization_scale = calculate_equalization_scale(

                input_eq_obs, weight_eq_obs

            )

            input_eq_obs.set_equalization_scale(equalization_scale)

            weight_eq_obs.set_equalization_scale(equalization_scale)



            weight_eq_obs_dict[op_node.name] = weight_eq_obs



    return weight_eq_obs_dict





def convert_eq_obs(

    model: GraphModule,

    modules: dict[str, nn.Module],

    weight_eq_obs_dict: dict[str, _WeightEqualizationObserver],

) -> None:

    

    for node in model.graph.nodes:

        if node.op == "call_module" and isinstance(

            modules[node.target], _InputEqualizationObserver

        ):

            inp_quant_obs_node = node.args[0]

            prev_node = inp_quant_obs_node.args[0]



                                                                              

                                                                               

                                                                             



                                                                                                                           

                                                                                                  

            if (

                node_supports_equalization(prev_node, modules)

                or "relu" in prev_node.name

            ):

                remove_node(model, node, inp_quant_obs_node)

                continue



                                                                               

            scale_input_observer(node, modules)



                                                                             

                                                                                      

                                                                    

                                                          



                                                             

            with model.graph.inserting_before(inp_quant_obs_node):

                get_new_eq_scale_name = get_new_attr_name_with_prefix(

                    prev_node.name + "_equalization_scale"

                )

                name = get_new_eq_scale_name(modules)

                setattr(model, name, modules[node.target].equalization_scale)

                eq_scale_node = model.graph.create_node("get_attr", name)



                                                                             

            with model.graph.inserting_after(eq_scale_node):

                inputs = (prev_node, eq_scale_node)

                mul_node = model.graph.create_node("call_function", torch.mul, inputs)



                                                                               

                               

            inp_quant_obs_node.replace_input_with(prev_node, mul_node)

            remove_node(model, node, inp_quant_obs_node)



        elif weight_eq_obs_dict.get(node.name, None) is not None:

            weight_eq_obs = weight_eq_obs_dict.get(node.name)

            assert isinstance(weight_eq_obs, _WeightEqualizationObserver)

            equalization_scale = weight_eq_obs.equalization_scale



            if (

                equalization_scale.nelement() == 1

                and equalization_scale == torch.tensor(1)

            ):

                equalization_scale = None                            

            maybe_next_equalization_scale = maybe_get_next_equalization_scale(

                node, modules

            )



                                    

            if node.op == "call_module":

                scale_weight_node(

                    node, modules, equalization_scale, maybe_next_equalization_scale

                )

            elif node.op == "call_function":

                scale_weight_functional(

                    node,

                    model,

                    modules,

                    equalization_scale,

                    maybe_next_equalization_scale,

                )



                weight_eq_obs_node = maybe_get_weight_eq_obs_node(node, modules)

                if weight_eq_obs_node is None:

                    return

                assert isinstance(

                    modules[str(weight_eq_obs_node.target)], _WeightEqualizationObserver

                )



                                                                               

                                                                     

                clear_weight_quant_obs_node(node, modules)



                                                             

                prev_node = weight_eq_obs_node.args[0]

                remove_node(model, weight_eq_obs_node, prev_node)                          

            else:

                raise ValueError(

                    "Expected operation node to be 'call_module' or 'call_function"

                    + f"Instead got node {node.name} as '{node.op}'."

                )





def _convert_equalization_ref(model: GraphModule):

    

    modules = dict(model.named_modules(remove_duplicate=False))



                                                                            

                                  

    weight_eq_obs_dict = update_obs_for_equalization(model, modules)

    convert_eq_obs(model, modules, weight_eq_obs_dict)



    return GraphModule(model, model.graph)





                                                                               

                                                                               

                                                                               





def get_layer_sqnr_dict(

    model_a: nn.Module, model_b: nn.Module, x: torch.Tensor

) -> dict[str, float]:

    

    import torch.ao.ns._numeric_suite_fx as ns

    from torch.ao.ns.fx.mappings import get_unmatchable_types_map



    unmatchable_types_map = get_unmatchable_types_map()

    unmatchable_types_map["funs_unmatchable"].add(torch.mul)



    model_a_ns, model_b_ns = ns.add_loggers(

        "fp32",

        model_a,

        "int8",

        model_b,

        ns.OutputLogger,

        unmatchable_types_map=unmatchable_types_map,

    )



    model_a_ns(x)

    model_b_ns(x)



    activation_comparison_dict = ns.extract_logger_info(

        model_a_ns, model_b_ns, ns.OutputLogger, "int8"

    )

    ns.extend_logger_results_with_comparison(

        activation_comparison_dict,

        "fp32",

        "int8",

        torch.ao.ns.fx.utils.compute_sqnr,

        "sqnr",

    )



                                                                   

    layer_sqnr_dict = {}

    for key in activation_comparison_dict:

        layer = activation_comparison_dict[key]["node_output"]["int8"][0]["fqn"]

        sqnr = activation_comparison_dict[key]["node_output"]["int8"][0]["sqnr"][0]

        layer_sqnr_dict[layer] = sqnr



    return layer_sqnr_dict





def get_equalization_qconfig_dict(

    layer_sqnr_dict: dict[str, float], num_layers_to_equalize: int

) -> Any:

    



                                                                              

                                                   

    layer_sqnr_sorted = sorted(layer_sqnr_dict.items(), key=operator.itemgetter(1))

    layers_to_equalize = layer_sqnr_sorted[:num_layers_to_equalize]



                                                                             

                                                     

    module_to_qconfig_list = [

        (item[0], default_equalization_qconfig) for item in layers_to_equalize

    ]

    equalization_qconfig_dict = {"module_name": module_to_qconfig_list}

    return equalization_qconfig_dict

