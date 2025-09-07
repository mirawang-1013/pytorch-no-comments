                          

from abc import ABC, abstractmethod

from typing import Any, Callable



import torch

import torch.ao.nn.qat as nnqat

import torch.nn as nn

from torch.ao.quantization.fake_quantize import FakeQuantize

from torch.ao.quantization.fx._equalize import (

    default_equalization_qconfig,

    EqualizationQConfig,

)

from torch.ao.quantization.fx._model_report.model_report_observer import (

    ModelReportObserver,

)

from torch.ao.quantization.fx.graph_module import GraphModule

from torch.ao.quantization.observer import (

    _is_activation_post_process,

    default_dynamic_quant_observer,

    default_observer,

    default_per_channel_weight_observer,

    default_weight_observer,

    ObserverBase,

)

from torch.ao.quantization.qconfig import (

    _assert_valid_qconfig,

    default_qconfig,

    QConfig,

)





                                

DETECTOR_TARGET_NODE_KEY = "target_node"

DETECTOR_OBS_TO_INSERT_KEY = "observer_to_insert"

DETECTOR_IS_POST_OBS_KEY = "is_post_observer"

DETECTOR_OBS_ARGS_KEY = "observer_args"





                      

class DetectorQConfigInfo:

    



    def __init__(self, module_fqn: str):

        super().__init__()

        self.module_fqn = module_fqn



                                                                              

                                                                  

        self.is_activation_dynamic = False

        self.is_weight_per_channel = False



                                      

        self.is_equalization_recommended = False



    def generate_quantization_qconfig(self, module: torch.nn.Module) -> QConfig:

        

                                          

        module_qconfig = default_qconfig



                                                               

        recommendations_list = []

                                             

        recommendations_list.append(

            (self.is_activation_dynamic, self.is_weight_per_channel)

        )

        recommendations_list.append(

            (self.is_activation_dynamic, False)

        )                           

        recommendations_list.append(

            (False, self.is_weight_per_channel)

        )                       



                                             

        for rec in recommendations_list:

                                           

                                               

            activation = default_dynamic_quant_observer if rec[0] else default_observer

            weight = (

                default_per_channel_weight_observer

                if rec[1]

                else default_weight_observer

            )

            test_config = QConfig(activation, weight)

            try:

                _assert_valid_qconfig(test_config, module)

                module_qconfig = test_config

                break

            except AssertionError:

                                                                                      

                continue



                                   

        return module_qconfig



    def generate_equalization_qconfig(self) -> EqualizationQConfig:

        

                                                                  

                                                                     

                          

        return default_equalization_qconfig





                                 

class DetectorBase(ABC):

    



    def __init__(self) -> None:

        super().__init__()

        self.detector_config_info = None



    @abstractmethod

    def determine_observer_insert_points(self, model) -> dict:

        



    @abstractmethod

    def get_detector_name(self) -> str:

        



    @abstractmethod

    def get_qconfig_info(self, model) -> dict[str, DetectorQConfigInfo]:

        



    def _get_targeting_node(

        self, prepared_fx_model: GraphModule, target_fqn: str

    ) -> torch.fx.node.Node:

        

        for node in prepared_fx_model.graph.nodes:

                                                           

            if node.target == target_fqn:

                return node



                                           

                                                     

        parent_fqn_sep_index = target_fqn.rfind(".")

        if parent_fqn_sep_index == -1:

            raise ValueError("passed in target_fqn not found in graph's targets.")

        else:

                                                 

            return self._get_targeting_node(

                prepared_fx_model, target_fqn[:parent_fqn_sep_index]

            )



    @abstractmethod

    def generate_detector_report(self, model) -> tuple[str, dict[str, Any]]:

        





class PerChannelDetector(DetectorBase):

    



                                

    BACKEND_KEY = "backend"

    PER_CHAN_SUPPORTED_KEY = "per_channel_quantization_supported"

    PER_CHAN_USED_KEY = "per_channel_quantization_used"



                                                                                                    

    DEFAULT_BACKEND_PER_CHANNEL_SUPPORTED_MODULES: dict[str, set[Any]] = {

        "fbgemm": {

            nn.Linear,

            nn.Conv1d,

            nn.Conv2d,

            nn.Conv3d,

            nnqat.Linear,

            nnqat.Conv1d,

            nnqat.Conv2d,

            nnqat.Conv3d,

        },

        "qnnpack": {

            nn.Linear,

            nn.Conv1d,

            nn.Conv2d,

            nn.Conv3d,

            nnqat.Linear,

            nnqat.Conv1d,

            nnqat.Conv2d,

            nnqat.Conv3d,

        },

        "onednn": {

            nn.Linear,

            nn.Conv1d,

            nn.Conv2d,

            nn.Conv3d,

            nnqat.Linear,

            nnqat.Conv1d,

            nnqat.Conv2d,

            nnqat.Conv3d,

        },

        "x86": {

            nn.Linear,

            nn.Conv1d,

            nn.Conv2d,

            nn.Conv3d,

            nnqat.Linear,

            nnqat.Conv1d,

            nnqat.Conv2d,

            nnqat.Conv3d,

        },

    }



    def __init__(self, backend: str = torch.backends.quantized.engine):

        super().__init__()



                                       

        self.backend_chosen = backend

        self.supported_modules = set()

        if self.backend_chosen in self.DEFAULT_BACKEND_PER_CHANNEL_SUPPORTED_MODULES:

            self.supported_modules = self.DEFAULT_BACKEND_PER_CHANNEL_SUPPORTED_MODULES[

                self.backend_chosen

            ]

        else:

            raise ValueError(

                f"Not configured to work with {self.backend_chosen}. Try a different default backend"

            )



    def get_detector_name(self) -> str:

        

        return "per_channel_detector"



    def get_qconfig_info(self, model) -> dict[str, DetectorQConfigInfo]:

        

                                                            

        per_channel_info = self._detect_per_channel_helper(model)



                                                                  

        module_fqn_to_detector_qconfig_info = {}



        for module_fqn in per_channel_info:

                                             

            detector_qconfig_info = DetectorQConfigInfo(module_fqn)



                                                          

            per_chan_supported: bool = per_channel_info[module_fqn][

                self.PER_CHAN_SUPPORTED_KEY

            ]

            detector_qconfig_info.is_weight_per_channel = per_chan_supported

            module_fqn_to_detector_qconfig_info[module_fqn] = detector_qconfig_info



        return module_fqn_to_detector_qconfig_info



    def determine_observer_insert_points(self, model: nn.Module) -> dict:

        

        return {}



    def _detect_per_channel_helper(self, model: nn.Module):

        

                                    

        per_channel_info: dict = {}



                                                                                                               

        for fqn, module in model.named_modules():

            is_in_include_list = any(

                isinstance(module, x) for x in self.supported_modules

            )



                                                          

                              

            per_channel_supported = False



            if is_in_include_list:

                per_channel_supported = True



                                           

                q_config_file = module.qconfig

                assert isinstance(q_config_file, QConfig)



                                                                     

                q_or_s_obj = module.qconfig.weight.p.func()

                assert isinstance(q_or_s_obj, (FakeQuantize, ObserverBase))



                per_channel_used = False                                    



                if hasattr(

                    q_or_s_obj, "ch_axis"

                ):                                                   

                                                                                       

                    if isinstance(q_or_s_obj, FakeQuantize):

                        if (

                            hasattr(q_or_s_obj, "is_per_channel")

                            and q_or_s_obj.is_per_channel

                        ):

                            per_channel_used = True

                    elif isinstance(q_or_s_obj, ObserverBase):

                                                         

                        per_channel_used = True

                    else:

                        raise ValueError("Should be either observer or fake quant")



                per_channel_info[fqn] = {

                    self.PER_CHAN_SUPPORTED_KEY: per_channel_supported,

                    self.PER_CHAN_USED_KEY: per_channel_used,

                    self.BACKEND_KEY: self.backend_chosen,

                }



        return per_channel_info



    def generate_detector_report(self, model: nn.Module) -> tuple[str, dict[str, Any]]:

        



                                                            

        per_channel_info = self._detect_per_channel_helper(model)



                                                              

        further_optims_str = (

            f"Further Optimizations for backend {self.backend_chosen}: \n"

        )



        optimizations_possible = False

        for fqn in per_channel_info:

            fqn_dict = per_channel_info[fqn]

            if (

                fqn_dict[self.PER_CHAN_SUPPORTED_KEY]

                and not fqn_dict[self.PER_CHAN_USED_KEY]

            ):

                optimizations_possible = True

                further_optims_str += (

                    f"Module {fqn} can be configured to use per_channel quantization.\n"

                )



        if optimizations_possible:

            further_optims_str += "To use per_channel quantization, make sure the qconfig has a per_channel weight observer."

        else:

            further_optims_str += "No further per_channel optimizations possible."



                                                                       

        return (further_optims_str, per_channel_info)





class DynamicStaticDetector(DetectorBase):

    



                                                            

    DEFAULT_PRE_OBSERVER_NAME = "model_report_pre_observer"

    DEFAULT_POST_OBSERVER_NAME = "model_report_post_observer"



                                                              

    STATIONARY_STR = "stationary"

    NON_STATIONARY_STR = "non-stationary"



                           

    INPUT_ACTIVATION_PREFIX = "input_activation_"

    OUTPUT_ACTIVATION_PREFIX = "output_activation_"



                                                               

    TOLERANCE_KEY = "dynamic_static_tolerance"

    DEFAULT_DYNAMIC_REC_KEY = "dynamic_recommended"

    PRE_OBS_COMP_STAT_KEY = INPUT_ACTIVATION_PREFIX + "dynamic_static_comp_stat"

    POST_OBS_COMP_STAT_KEY = OUTPUT_ACTIVATION_PREFIX + "dynamic_static_comp_stat"

    PRE_OBS_DATA_DIST_KEY = (

        INPUT_ACTIVATION_PREFIX + "dynamic_static_data_classification"

    )

    POST_OBS_DATA_DIST_KEY = (

        OUTPUT_ACTIVATION_PREFIX + "dynamic_static_data_classification"

    )

    IS_CURRENTLY_SUPPORTED_KEY = "is_dynamic_supported"



                                                                                 

    DEFAULT_DYNAMIC_STATIC_CHECK_SUPPORTED = {nn.Linear}



                                                  

    DEFAULT_DYNAMIC_STATIC_FUTURE_SUPPORTED = {nn.Conv1d, nn.Conv2d, nn.Conv3d}



    def __init__(self, tolerance=0.5):

        super().__init__()



                                                                                        

        self.tolerance = tolerance

        self.useful_observer_fqns: set[str] = set()



    def determine_observer_insert_points(

        self, prepared_fx_model: GraphModule

    ) -> dict[str, dict[str, Any]]:

        



                                                           

        obs_ctr = ModelReportObserver



                     

        obs_fqn_to_info: dict[str, dict[str, Any]] = {}



        for fqn, module in prepared_fx_model.named_modules():

                                           

            if self._is_supported(module, insert=True):

                                                                                                 

                targeted_node = self._get_targeting_node(prepared_fx_model, fqn)



                                            

                pre_obs_fqn = fqn + "." + self.DEFAULT_PRE_OBSERVER_NAME



                obs_fqn_to_info[pre_obs_fqn] = {

                    DETECTOR_TARGET_NODE_KEY: targeted_node,

                    DETECTOR_OBS_TO_INSERT_KEY: obs_ctr(),

                    DETECTOR_IS_POST_OBS_KEY: False,

                    DETECTOR_OBS_ARGS_KEY: targeted_node.args,

                }



                                             

                post_obs_fqn = fqn + "." + self.DEFAULT_POST_OBSERVER_NAME



                obs_fqn_to_info[post_obs_fqn] = {

                    DETECTOR_TARGET_NODE_KEY: targeted_node,

                    DETECTOR_OBS_TO_INSERT_KEY: obs_ctr(),

                    DETECTOR_IS_POST_OBS_KEY: True,

                    DETECTOR_OBS_ARGS_KEY: (targeted_node,),

                }



        return obs_fqn_to_info



    def get_detector_name(self) -> str:

        

        return "dynamic_vs_static_detector"



    def get_qconfig_info(self, model) -> dict[str, DetectorQConfigInfo]:

        

                                                            

        dynamic_static_info = self._generate_dict_info(model)



                                                                  

        module_fqn_to_detector_qconfig_info = {}



        for module_fqn in dynamic_static_info:

                                             

            detector_qconfig_info = DetectorQConfigInfo(module_fqn)



                                                          

            dynamic_static_recommended: bool = dynamic_static_info[module_fqn][

                self.DEFAULT_DYNAMIC_REC_KEY

            ]

            detector_qconfig_info.is_activation_dynamic = dynamic_static_recommended

            module_fqn_to_detector_qconfig_info[module_fqn] = detector_qconfig_info



        return module_fqn_to_detector_qconfig_info



    def _is_supported(self, module: nn.Module, insert: bool = False) -> bool:

        

                                                       

        is_supported_type = any(

            isinstance(module, x) for x in self.DEFAULT_DYNAMIC_STATIC_CHECK_SUPPORTED

        )



                                       

        future_supported_type = any(

            isinstance(module, x) for x in self.DEFAULT_DYNAMIC_STATIC_FUTURE_SUPPORTED

        )



                   

        supported = is_supported_type or future_supported_type



                                              

        if insert:

            return supported

        else:

                                                                                       

            has_obs = hasattr(module, self.DEFAULT_PRE_OBSERVER_NAME) and hasattr(

                module, self.DEFAULT_POST_OBSERVER_NAME

            )

            return supported and has_obs



    def _generate_dict_info(self, model: GraphModule) -> dict[str, Any]:

        

                                                     

        module_dynamic_static_info = {}



                                                                                                                       

                                                                                                                           

                                                                                               



                                                          

        for fqn, module in model.named_modules():

                                                                            

            if self._is_supported(module):

                                                           

                pre_obs = getattr(module, self.DEFAULT_PRE_OBSERVER_NAME)

                post_obs = getattr(module, self.DEFAULT_POST_OBSERVER_NAME)



                                                    

                pre_stat = pre_obs.get_batch_to_epoch_ratio()

                post_stat = post_obs.get_batch_to_epoch_ratio()



                                                                                                    

                                                                                                     

                dynamic_recommended = post_stat <= self.tolerance



                                                                                                                    

                pre_obs_dist_classif = (

                    self.STATIONARY_STR

                    if pre_stat > self.tolerance

                    else self.NON_STATIONARY_STR

                )

                post_obs_dist_classif = (

                    self.STATIONARY_STR

                    if post_stat > self.tolerance

                    else self.NON_STATIONARY_STR

                )



                                                            

                is_supported_type = any(

                    isinstance(module, x)

                    for x in self.DEFAULT_DYNAMIC_STATIC_CHECK_SUPPORTED

                )



                                                                        

                module_info = {

                    self.TOLERANCE_KEY: self.tolerance,

                    self.DEFAULT_DYNAMIC_REC_KEY: dynamic_recommended,

                    self.PRE_OBS_COMP_STAT_KEY: pre_stat,

                    self.PRE_OBS_DATA_DIST_KEY: pre_obs_dist_classif,

                    self.POST_OBS_COMP_STAT_KEY: post_stat,

                    self.POST_OBS_DATA_DIST_KEY: post_obs_dist_classif,

                    self.IS_CURRENTLY_SUPPORTED_KEY: is_supported_type,

                }



                module_dynamic_static_info[fqn] = module_info



        return module_dynamic_static_info



    def generate_detector_report(

        self, model: GraphModule

    ) -> tuple[str, dict[str, Any]]:

        



                                                                           

        module_dynamic_static_info = self._generate_dict_info(model)



        dynamic_vs_static_string = "Dynamic vs. Static Quantization suggestions: \n"



        modules_added: bool = False                                               



        dynamic_benefit = (

            " You will get more accurate results if you use dynamic quantization"

        )

        static_benefit = (

            " You can increase model efficiency if you use static quantization"

        )

        future_support_str = (

            ". This layer is not yet supported for dynamic quantization"

        )

                                                                                                 

                                                                                                  

                                                                                



        for module_fqn in module_dynamic_static_info.keys():

                                                       

            modules_added = True

            module_info = module_dynamic_static_info[module_fqn]

            suggestion_string_template = (

                "For module {} it is suggested to use {} quantization because {}.\n"

            )



                                                          

            quantization_type = ""

            quantization_reasoning = "the distribution of data before {} is {} and the distribution after is {}."



            benefit_str = ""



                                                                   

            recommend_per_tensor = (

                ". We recommend to add a {} before this module if it is static."

            )

            rec_lay_to_add = "dynamic quantize per tensor layer"

            dynamic_per_tensor_string = recommend_per_tensor.format(rec_lay_to_add)

            dynamic_per_tensor_reasoning_string = " This is because the input to this module has a non-stationary distribution"



                                         

            if module_info[self.DEFAULT_DYNAMIC_REC_KEY]:

                quantization_type = "dynamic"

                                                                  

                benefit_str = dynamic_benefit

                if not module_info[self.IS_CURRENTLY_SUPPORTED_KEY]:

                    benefit_str += future_support_str

            else:

                quantization_type = "static"

                benefit_str = static_benefit



                                                         

            quantization_reasoning = (

                quantization_reasoning.format(

                    module_fqn,

                    module_info[self.PRE_OBS_DATA_DIST_KEY],

                    module_info[self.POST_OBS_DATA_DIST_KEY],

                )

                + benefit_str

            )



                                                                                           

                                                                                                                    

            if (

                module_info[self.PRE_OBS_DATA_DIST_KEY] == self.NON_STATIONARY_STR

                and module_info[self.POST_OBS_DATA_DIST_KEY] == self.STATIONARY_STR

            ):

                quantization_reasoning = (

                    quantization_reasoning

                    + dynamic_per_tensor_string

                    + dynamic_per_tensor_reasoning_string

                )



                                                                           

            module_suggestion_string = suggestion_string_template.format(

                module_fqn, quantization_type, quantization_reasoning

            )



                                          

            dynamic_vs_static_string += module_suggestion_string



        if not modules_added:

            dynamic_vs_static_string += "No applicable layers for suggestions. Only linear and conv are valid.\n"



                                                                    

        return (dynamic_vs_static_string, module_dynamic_static_info)





class InputWeightEqualizationDetector(DetectorBase):

    



    SUPPORTED_MODULES: set[Callable] = {

        nn.Linear,

        nn.Conv1d,

        nn.Conv2d,

        nn.Conv3d,

        nnqat.Linear,

        nnqat.Conv1d,

        nnqat.Conv2d,

        nnqat.Conv3d,

    }



                                                            

    DEFAULT_PRE_OBSERVER_NAME: str = "model_report_pre_observer"



                                                           

    WEIGHT_PREFIX = "weight_"

    ACTIVATION_PREFIX = "input_activation_"



                                                

    PER_CHANNEL_MAX_KEY = "per_channel_max"

    PER_CHANNEL_MIN_KEY = "per_channel_min"

    GLOBAL_MAX_KEY = "global_max"

    GLOBAL_MIN_KEY = "global_min"



                                             

    RECOMMENDED_KEY = "input_weight_equalization_recommended"

    COMP_METRIC_KEY = "input_weight_channel_comparison_metrics"

    THRESHOLD_KEY = "input_weight_threshold"

    CHANNEL_KEY = "input_weight_channel_axis"



                                     

    WEIGHT_STR = "weight"

    INPUT_STR = "input"



                                                      

    DEFAULT_RECOMMEND_INPUT_WEIGHT_CHANNEL_RATIO = 0.4



    def __init__(self, ratio_threshold: float, ch_axis: int = 1):

                                           

        if ratio_threshold <= 0 or ratio_threshold >= 1:

            raise ValueError("Make sure threshold is > 0 and < 1")



                                             

        self.ratio_threshold: float = ratio_threshold

        self.ch_axis: int = ch_axis



    def _is_supported(self, module: nn.Module, insert: bool = False) -> bool:

        

                                                       

        is_supported_type = any(type(module) is x for x in self.SUPPORTED_MODULES)



                                              

        if insert:

            return is_supported_type

        else:

                                                                                       

            has_obs = hasattr(module, self.DEFAULT_PRE_OBSERVER_NAME)

            return is_supported_type and has_obs



    def get_qconfig_info(self, model) -> dict[str, DetectorQConfigInfo]:

        

                                                            

                                  

        input_values: dict[str, dict] = self._extract_input_info(model)



                                   

        weight_values: dict[str, dict] = self._extract_weight_info(model)



                                                        

        comp_stats: dict[str, torch.Tensor] = self._generate_comparison_values(

            input_values, weight_values

        )



                                        

        input_weight_equalization_info: dict[str, dict] = self._generate_dict_info(

            input_values, weight_values, comp_stats

        )



                                                                  

        module_fqn_to_detector_qconfig_info = {}



        for module_fqn in input_weight_equalization_info:

                                             

            detector_qconfig_info = DetectorQConfigInfo(module_fqn)



                                                          

            input_weight_recommended: bool = input_weight_equalization_info[module_fqn][

                self.RECOMMENDED_KEY

            ]

            detector_qconfig_info.is_equalization_recommended = input_weight_recommended

            module_fqn_to_detector_qconfig_info[module_fqn] = detector_qconfig_info



        return module_fqn_to_detector_qconfig_info



    def determine_observer_insert_points(

        self, prepared_fx_model: GraphModule

    ) -> dict[str, dict[str, Any]]:

        



                                                           

        obs_ctr = ModelReportObserver



                     

        obs_fqn_to_info: dict[str, dict[str, Any]] = {}



        for fqn, module in prepared_fx_model.named_modules():

                                                           

            if self._is_supported(module, insert=True):

                                                                                                 

                targeted_node = self._get_targeting_node(prepared_fx_model, fqn)



                                            

                pre_obs_fqn = fqn + "." + self.DEFAULT_PRE_OBSERVER_NAME



                obs_fqn_to_info[pre_obs_fqn] = {

                    DETECTOR_TARGET_NODE_KEY: targeted_node,

                    DETECTOR_OBS_TO_INSERT_KEY: obs_ctr(ch_axis=self.ch_axis),

                    DETECTOR_IS_POST_OBS_KEY: False,

                    DETECTOR_OBS_ARGS_KEY: targeted_node.args,

                }



        return obs_fqn_to_info



    def get_detector_name(self) -> str:

        

        return "input_weight_equalization_detector"



    def _extract_input_info(self, model: GraphModule) -> dict[str, dict]:

        



                                                                 

        input_info: dict[str, dict] = {}



        for fqn, module in model.named_modules():

                                                              

            if self._is_supported(module):

                                                 

                pre_obs = getattr(module, self.DEFAULT_PRE_OBSERVER_NAME)



                input_info[fqn] = {

                    self.ACTIVATION_PREFIX + self.PER_CHANNEL_MAX_KEY: pre_obs.max_val,

                    self.ACTIVATION_PREFIX + self.PER_CHANNEL_MIN_KEY: pre_obs.min_val,

                    self.ACTIVATION_PREFIX + self.GLOBAL_MAX_KEY: max(pre_obs.max_val),

                    self.ACTIVATION_PREFIX + self.GLOBAL_MIN_KEY: min(pre_obs.min_val),

                }



        return input_info



    def _extract_weight_info(self, model: GraphModule) -> dict[str, dict]:

        

                                                                 

        weight_info: dict[str, dict] = {}



        for fqn, module in model.named_modules():

                                                              

            if self._is_supported(module):

                                                                        

                                            

                device = module.weight.device

                min_val: torch.Tensor = torch.tensor([float("inf")], device=device)

                max_val: torch.Tensor = torch.tensor([float("-inf")], device=device)

                x_copy = module.weight

                x_dim = x_copy.size()



                new_axis_list = [i for i in range(len(x_dim))]              

                new_axis_list[self.ch_axis] = 0

                new_axis_list[0] = self.ch_axis

                y = x_copy.permute(new_axis_list)



                                                                               

                                                                           

                y = y.to(min_val.dtype)

                y = torch.flatten(y, start_dim=1)

                if min_val.numel() == 0 or max_val.numel() == 0:

                    min_val, max_val = torch.aminmax(y, dim=1)

                else:

                    min_val_cur, max_val_cur = torch.aminmax(y, dim=1)

                    min_val = torch.min(min_val_cur, min_val)

                    max_val = torch.max(max_val_cur, max_val)



                weight_info[fqn] = {

                    self.WEIGHT_PREFIX + self.PER_CHANNEL_MAX_KEY: max_val,

                    self.WEIGHT_PREFIX + self.PER_CHANNEL_MIN_KEY: min_val,

                    self.WEIGHT_PREFIX + self.GLOBAL_MAX_KEY: max(max_val),

                    self.WEIGHT_PREFIX + self.GLOBAL_MIN_KEY: min(min_val),

                }



        return weight_info



    def _calculate_range_ratio(

        self, info_dict: dict, info_str: str, module_fqn: str

    ) -> torch.Tensor:

        

                                          

                            

        prefix_str = (

            self.ACTIVATION_PREFIX if info_str == self.INPUT_STR else self.WEIGHT_PREFIX

        )



        per_channel_range = (

            info_dict[prefix_str + self.PER_CHANNEL_MAX_KEY]

            - info_dict[prefix_str + self.PER_CHANNEL_MIN_KEY]

        )

        global_range = (

            info_dict[prefix_str + self.GLOBAL_MAX_KEY]

            - info_dict[prefix_str + self.GLOBAL_MIN_KEY]

        )



        if global_range == 0:

            range_zero_explanation = "We recommend removing this channel as it doesn't provide any useful information."

            raise ValueError(

                f"The range of the {info_str} data for module {module_fqn} is 0, "

                f"which means you have a constant value channel. {range_zero_explanation}"

            )



        ratio = per_channel_range / global_range



        return ratio



    def _generate_comparison_values(

        self, input_info: dict, weight_info: dict

    ) -> dict[str, torch.Tensor]:

        

                                                    

        module_fqn_to_channel: dict[str, torch.Tensor] = {}



                                                                      

        for module_fqn in input_info:

                                               

            if module_fqn not in weight_info:

                raise KeyError(

                    f"Unable to find weight range stats for module {module_fqn}"

                )



                                                                    

            weight_ratio = self._calculate_range_ratio(

                weight_info[module_fqn], self.WEIGHT_STR, module_fqn

            )

            input_ratio = self._calculate_range_ratio(

                input_info[module_fqn], self.INPUT_STR, module_fqn

            )



                                                                                               

            weight_channels = len(weight_ratio)

            input_channels = len(input_ratio)

            if weight_channels != input_channels:

                                     

                assert input_channels % weight_channels == 0, (

                    "input channels should be divisible by weight channels."

                )

                                        

                rep_factor: int = input_channels // weight_channels



                                                                                               

                weight_ratio = weight_ratio.repeat(rep_factor)



                                                

            s = torch.sqrt(weight_ratio) / torch.sqrt(input_ratio)

            module_fqn_to_channel[module_fqn] = s



                                         

        return module_fqn_to_channel



    def _generate_dict_info(

        self, input_info: dict, weight_info: dict, comp_stats: dict

    ) -> dict[str, dict]:

        

                                                      

        input_weight_equalization_info: dict[str, dict] = {}



                                                            

        for module_fqn in input_info:

                                               

            mod_input_info: dict = input_info[module_fqn]

            mod_weight_info: dict = weight_info[module_fqn]

            mod_comp_stat: dict = comp_stats[module_fqn]



                                                                                 

            channel_rec_vals: list = []



            for val in mod_comp_stat:

                float_rep: float = val.item()



                                                                  

                recommended: bool = (

                    float_rep >= self.ratio_threshold

                    and float_rep <= 1 / self.ratio_threshold

                )

                channel_rec_vals.append(recommended)



                                         

                                                        

            input_weight_equalization_info[module_fqn] = {

                self.RECOMMENDED_KEY: channel_rec_vals,

                self.COMP_METRIC_KEY: mod_comp_stat,

                self.THRESHOLD_KEY: self.ratio_threshold,

                self.CHANNEL_KEY: self.ch_axis,

                **mod_input_info,

                **mod_weight_info,

            }



                                                  

        return input_weight_equalization_info



    def generate_detector_report(

        self, model: GraphModule

    ) -> tuple[str, dict[str, Any]]:

        



                                  

        input_values: dict[str, dict] = self._extract_input_info(model)



                                   

        weight_values: dict[str, dict] = self._extract_weight_info(model)



                                                        

        comp_stats: dict[str, torch.Tensor] = self._generate_comparison_values(

            input_values, weight_values

        )



                                        

        input_weight_equalization_info: dict[str, dict] = self._generate_dict_info(

            input_values, weight_values, comp_stats

        )



                                                              

        input_weight_string = "Input-Weight Equalization suggestions: \n"



                                                                        

        module_suggestion_str = "For Module {} looked at with axis {}: \n"

        channel_suggestion_str = (

            "\tWe suggest {} input weight equalization because {}\n"

        )

        use_str = "to use"

        no_use_str = "to not use"

        input_weight_benefit_str = "{}/{} channels would benefit and we expect significant reduction in quantization error."

        input_weight_non_benefit_reasoning = (

            "{}/{} channels benefitting from input-weight equalization being applied."

        )

        input_weight_non_benefit_str = "we don't expect much improvement from input-weight equalization based on {}"



                            

        added_module: bool = False



                                       

        for module_fqn in input_weight_equalization_info:

                                        

            added_module = True

                                              

            input_weight_string += module_suggestion_str.format(

                module_fqn, self.ch_axis

            )



            mod_info: dict[str, Any] = input_weight_equalization_info[module_fqn]



                                                                                  

            recommendation_per_channel: torch.Tensor = mod_info[self.RECOMMENDED_KEY]

            num_recs = sum(recommendation_per_channel)



            if (

                num_recs / len(recommendation_per_channel)

                >= self.DEFAULT_RECOMMEND_INPUT_WEIGHT_CHANNEL_RATIO

            ):

                input_benefit_formatted = input_weight_benefit_str.format(

                    num_recs, len(recommendation_per_channel)

                )

                channel_str = channel_suggestion_str.format(

                    use_str, input_benefit_formatted

                )

                input_weight_string += channel_str

            else:

                non_benefit_reason_formatted = (

                    input_weight_non_benefit_reasoning.format(

                        num_recs, len(recommendation_per_channel)

                    )

                )

                non_benefit_str = input_weight_non_benefit_str.format(

                    non_benefit_reason_formatted

                )

                channel_str = channel_suggestion_str.format(no_use_str, non_benefit_str)

                input_weight_string += channel_str



                                                      

        if not added_module:

            input_weight_string += (

                "No applicable layers for suggestions. Only linear and conv valid.\n"

            )



                                                                               

        return (input_weight_string, input_weight_equalization_info)





class OutlierDetector(DetectorBase):

    



                                                   

    DEFAULT_PRE_OBSERVER_NAME: str = "model_report_pre_observer"



                           

    INPUT_ACTIVATION_PREFIX = "input_activation_"



                         

    OUTLIER_KEY = "outliers_detected"

    NUM_BATCHES_KEY = "outlier_detection_batches_used"

    IS_SUFFICIENT_BATCHES_KEY = "outlier_detection_is_sufficient_batches"

    COMP_METRIC_KEY = "outlier_detection_percentile_ratios"

    RATIO_THRES_KEY = "outlier_detection_ratio_threshold"

    REF_PERCENTILE_KEY = "outlier_detection_reference_percentile"

    CHANNEL_AXIS_KEY = "outlier_detection_channel_axis"

    MAX_VALS_KEY = INPUT_ACTIVATION_PREFIX + "per_channel_max"

    CONSTANT_COUNTS_KEY = "constant_batch_counts"



    def __init__(

        self,

        ratio_threshold: float = 3.5,

        reference_percentile: float = 0.975,

        fraction_batches_used_threshold: float = 0.95,

        ch_axis: int = 1,

    ):

                                              

        self.ratio_threshold = ratio_threshold



                                                 

        assert reference_percentile >= 0 and reference_percentile <= 1

        assert (

            fraction_batches_used_threshold >= 0

            and fraction_batches_used_threshold <= 1

        )

        self.reference_percentile = reference_percentile

        self.fraction_batches_used_threshold = fraction_batches_used_threshold

        self.ch_axis = ch_axis



    def get_detector_name(self) -> str:

        

        return "outlier_detector"



    def _supports_insertion(self, module: nn.Module) -> bool:

        

                                      

                                                                 

        num_children = len(list(module.children()))

        return num_children == 0 and not _is_activation_post_process(module)



    def get_qconfig_info(self, model) -> dict[str, DetectorQConfigInfo]:

        

                                                            

        return {}



    def _supports_report_gen(self, module: nn.Module) -> bool:

        

        return hasattr(module, self.DEFAULT_PRE_OBSERVER_NAME)



    def determine_observer_insert_points(

        self, prepared_fx_model: GraphModule

    ) -> dict[str, dict[str, Any]]:

        

                                                           

        obs_ctr = ModelReportObserver



                     

        obs_fqn_to_info: dict[str, dict[str, Any]] = {}



        for fqn, module in prepared_fx_model.named_modules():

                                                           

            if self._supports_insertion(module):

                                                                                                 

                targeted_node = self._get_targeting_node(prepared_fx_model, fqn)



                                            

                pre_obs_fqn = fqn + "." + self.DEFAULT_PRE_OBSERVER_NAME



                obs_fqn_to_info[pre_obs_fqn] = {

                    DETECTOR_TARGET_NODE_KEY: targeted_node,

                    DETECTOR_OBS_TO_INSERT_KEY: obs_ctr(

                        ch_axis=self.ch_axis, comp_percentile=self.reference_percentile

                    ),

                    DETECTOR_IS_POST_OBS_KEY: False,

                    DETECTOR_OBS_ARGS_KEY: targeted_node.args,

                }



        return obs_fqn_to_info



    def _calculate_outlier_info(

        self,

        percentile_ratios: torch.Tensor,

        counted_batches: torch.Tensor,

        total_batches: int,

    ) -> dict[str, list[bool]]:

        

        outlier_dict: dict[str, list[bool]] = {

            self.OUTLIER_KEY: [],

            self.IS_SUFFICIENT_BATCHES_KEY: [],

        }



                                                      

        ratios_list: list = percentile_ratios.tolist()

        num_batches_list: list = counted_batches.tolist()



                                                                   

        significant_size = [

            batch_size / total_batches >= self.fraction_batches_used_threshold

            for batch_size in num_batches_list

        ]

        outlier_dict[self.IS_SUFFICIENT_BATCHES_KEY] = significant_size



                                                                                  

        outlier_detected = [ratio > self.ratio_threshold for ratio in ratios_list]

        outlier_dict[self.OUTLIER_KEY] = outlier_detected



                                                  

        return outlier_dict



    def _generate_info_dict(self, model: GraphModule) -> dict[str, dict]:

        

                                                                 

        info_dict: dict[str, dict] = {}



        for fqn, module in model.named_modules():

                                                              

            if self._supports_report_gen(module):

                                                 

                pre_obs: ModelReportObserver = getattr(

                    module, self.DEFAULT_PRE_OBSERVER_NAME

                )



                                                                           

                num_batches: torch.Tensor = pre_obs.percentile_batches_tracked

                average_ratios: torch.Tensor = pre_obs.average_percentile_ratio

                channel_batch_cnts: torch.Tensor = pre_obs.constant_channels

                total_batches: int = pre_obs.num_batches_tracked



                                         

                max_vals: torch.Tensor = pre_obs.max_val



                                                                                                        

                for index, ratio_val in enumerate(average_ratios):

                                                       

                                                                                                    

                                                                                                   

                                                                                             

                    if ratio_val.item() < 0:

                                                

                        average_ratios[index] = -ratio_val



                    if ratio_val.item() < 1:

                                                                         

                        average_ratios[index] = 1 / ratio_val



                outlier_calcs = self._calculate_outlier_info(

                    average_ratios, num_batches, total_batches

                )



                                                        

                info_dict[fqn] = {

                    self.CHANNEL_AXIS_KEY: self.ch_axis,

                    self.REF_PERCENTILE_KEY: self.reference_percentile,

                    self.RATIO_THRES_KEY: self.ratio_threshold,

                    self.COMP_METRIC_KEY: average_ratios,

                    self.NUM_BATCHES_KEY: num_batches,

                    self.OUTLIER_KEY: outlier_calcs[self.OUTLIER_KEY],

                    self.IS_SUFFICIENT_BATCHES_KEY: outlier_calcs[

                        self.IS_SUFFICIENT_BATCHES_KEY

                    ],

                    self.CONSTANT_COUNTS_KEY: channel_batch_cnts,

                    self.MAX_VALS_KEY: max_vals,

                }



        return info_dict



    def generate_detector_report(

        self, model: GraphModule

    ) -> tuple[str, dict[str, Any]]:

        

                                                                    

        info_dict = self._generate_info_dict(model)



                                                              

        outlier_string = "Outlier detection report: \n"



                            

        added_module: bool = False



                                                                        

        module_suggestion_str = "For Module {} looked at with axis {}: \n"

        channel_suggestion_str = "\tFor channel {}, we found outliers in the preceding activation data with {}.\n"

        channel_max_value_str = "a max value across all batches of {}"

        note_string = "Note: outlier detection is only reliable for {}. We recommend {} to ensure the most accurate results."

        note_distribution = "stationary distributions"

        note_rec = "running the static vs. dynamic detector to ensure activation data before modules above is stationary"



                                                                                

        constant_str = "\tFor channel {}, we found {} constant value batches. {}\n"

        constant_suggestion = "We recommend taking a look at the dict and data to see how frequent this occurred and why."



                                       

        for module_fqn in info_dict:

                                      

            mod_info: dict[str, Any] = info_dict[module_fqn]

                                                                    

            added_model_desc = False

                                                                  

            for index, outlier_detected in enumerate(mod_info[self.OUTLIER_KEY]):

                if outlier_detected:

                                                 

                    if not added_model_desc:

                                                          

                        outlier_string += module_suggestion_str.format(

                            module_fqn, self.ch_axis

                        )

                        added_model_desc = True



                                                                

                    added_module = True

                    max_value_found_str = channel_max_value_str.format(

                        mod_info[self.MAX_VALS_KEY][index]

                    )

                    channel_str = channel_suggestion_str.format(

                        index, max_value_found_str

                    )

                    outlier_string += channel_str



                                                       

                if mod_info[self.CONSTANT_COUNTS_KEY][index] != 0:

                                                                

                    if not added_model_desc:

                                                          

                        outlier_string += module_suggestion_str.format(

                            module_fqn, self.ch_axis

                        )

                        added_model_desc = True



                    constant_values_for_channel = mod_info[self.CONSTANT_COUNTS_KEY][

                        index

                    ]

                    formatted_str = constant_str.format(

                        index, constant_values_for_channel, constant_suggestion

                    )

                    outlier_string += formatted_str

                                                                     

                    added_module = True



                                                                       

        if added_module:

                                     

            note_composed = note_string.format(note_distribution, note_rec)

            outlier_string += note_composed

        else:

            outlier_string += "There were no outliers found in the activations.\n"



        return (outlier_string, info_dict)

