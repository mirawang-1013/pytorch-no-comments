                          

from collections import OrderedDict

from typing import Any, Callable



import torch

from torch.ao.quantization.fx._equalize import EqualizationQConfig

from torch.ao.quantization.fx._model_report.detector import (

    DETECTOR_IS_POST_OBS_KEY,

    DETECTOR_OBS_ARGS_KEY,

    DETECTOR_OBS_TO_INSERT_KEY,

    DETECTOR_TARGET_NODE_KEY,

    DetectorBase,

    DetectorQConfigInfo,

)

from torch.ao.quantization.fx._model_report.model_report_visualizer import (

    ModelReportVisualizer,

)

from torch.ao.quantization.fx.graph_module import GraphModule

from torch.ao.quantization.observer import ObserverBase

from torch.ao.quantization.qconfig_mapping import QConfig, QConfigMapping





class ModelReport:

    



    def __init__(self, model: GraphModule, desired_report_detectors: set[DetectorBase]):

        if len(desired_report_detectors) == 0:

            raise ValueError("Should include at least 1 desired report")



                                                                

        self._model: GraphModule = model



                                                            

        self._desired_report_detectors = desired_report_detectors

        self._desired_detector_names = {

            detector.get_detector_name() for detector in desired_report_detectors

        }



                                                                    

                                                                                 

                                                                                    

        self._detector_name_to_observer_fqns: dict[str, set[str]] = {}



                                                                           

        for desired_report in self._desired_detector_names:

            self._detector_name_to_observer_fqns[desired_report] = set()



                                                                            

        self._prepared_flag = False

        self._removed_observers = False



                                                                        

                                                    

        self._generated_reports: dict[str, dict] = {}



    def get_desired_reports_names(self) -> set[str]:

        

        return self._desired_detector_names.copy()



    def get_observers_of_interest(self) -> dict[str, set[str]]:

        

        return self._detector_name_to_observer_fqns.copy()



    def prepare_detailed_calibration(self) -> GraphModule:

        



                                                        

        if self._prepared_flag:

            raise ValueError(

                "Already ran preparing detailed calibration. Run the report generation next after calibration."

            )



                                                                                     

        insert_observers_fqns: dict[str, Any] = {}



        for detector in self._desired_report_detectors:

                                                         

            obs_fqn_to_info = detector.determine_observer_insert_points(self._model)

                                                          

            insert_observers_fqns.update(obs_fqn_to_info)

                                                                 

            self._detector_name_to_observer_fqns[detector.get_detector_name()] = set(

                obs_fqn_to_info.keys()

            )



                                                                 

        for observer_fqn in insert_observers_fqns:

            target_node = insert_observers_fqns[observer_fqn][DETECTOR_TARGET_NODE_KEY]

            insert_obs = insert_observers_fqns[observer_fqn][DETECTOR_OBS_TO_INSERT_KEY]

            insert_post = insert_observers_fqns[observer_fqn][DETECTOR_IS_POST_OBS_KEY]

            observer_args = insert_observers_fqns[observer_fqn][DETECTOR_OBS_ARGS_KEY]

            self._insert_observer_around_module(

                observer_fqn, target_node, insert_obs, observer_args, insert_post

            )



        self._prepared_flag = True



        return self._model



    def _insert_observer_around_module(

        self,

        obs_fqn: str,

        target_node: torch.fx.node.Node,

        obs_to_insert: ObserverBase,

        observer_args: tuple,

        insert_post: bool,

    ):

        

                                                                         

        if insert_post:

            target_node = target_node.next



        with self._model.graph.inserting_before(target_node):

            self._model.add_submodule(obs_fqn, obs_to_insert)

            self._model.graph.create_node(

                op="call_module", target=obs_fqn, args=observer_args

            )



                                                

        self._model.recompile()



    def _get_node_from_fqn(self, node_fqn: str) -> torch.fx.node.Node:

        

        node_to_return = None

        for node in self._model.graph.nodes:

                                                                             

            if node.target == node_fqn:

                node_to_return = node

                break



        if node_to_return is None:

            raise ValueError("The node_fqn is was not found within the module.")



                         

        assert isinstance(node_to_return, torch.fx.node.Node)



        return node_to_return



    def generate_model_report(

        self, remove_inserted_observers: bool

    ) -> dict[str, tuple[str, dict]]:

        

                                                                                            

        if not self._prepared_flag:

            raise Exception(                

                "Cannot generate report without preparing model for calibration"

            )



                                                                        

        if self._removed_observers:

            raise Exception(                

                "Cannot generate report on model you already removed observers from"

            )



                                                                     

        reports_of_interest = {}



        for detector in self._desired_report_detectors:

                                                             

            report_output = detector.generate_detector_report(self._model)

            reports_of_interest[detector.get_detector_name()] = report_output



                                                                          

        if remove_inserted_observers:

            self._removed_observers = True

                                                                                   

            all_observers_of_interest: set[str] = set()

            for desired_report in self._detector_name_to_observer_fqns:

                observers_of_interest = self._detector_name_to_observer_fqns[

                    desired_report

                ]

                all_observers_of_interest.update(observers_of_interest)



                                                                                           

            for observer_fqn in all_observers_of_interest:

                                                    

                self._model.delete_submodule(observer_fqn)



                                                              

                node_obj = self._get_node_from_fqn(observer_fqn)



                if node_obj:

                    self._model.graph.erase_node(node_obj)

                else:

                    raise ValueError("Node no longer exists in GraphModule structure")



                                             

            self._model.recompile()



                                                               

        saved_reports: dict[str, dict] = {

            report_name: report_tuple[1]

            for report_name, report_tuple in reports_of_interest.items()

        }



        self._generated_reports = saved_reports



                                        

        return reports_of_interest



    def _is_same_info_for_same_key(self, info_dict_a: dict, info_dict_b: dict) -> bool:

        

                                      

        dict_a_keys: set = set(info_dict_a.keys())

        dict_b_keys: set = set(info_dict_b.keys())



                                                                          

        intersecting_keys: set = dict_a_keys.intersection(dict_b_keys)



        for key in intersecting_keys:

            dict_a_val = info_dict_a[key]

            dict_b_val = info_dict_b[key]



                                                           

            if type(dict_a_val) == torch.Tensor:

                                                               

                if (

                    type(dict_b_val) != torch.Tensor

                    or sum(dict_a_val != dict_b_val) != 0

                ):

                    return False

            else:

                                     

                if dict_a_val != dict_b_val:

                    return False



                                                           

        return True



    def _reformat_reports_for_visualizer(self) -> OrderedDict:

        

                                                                                            

                            



                                                                                             

        module_fqns_to_features: dict[str, dict] = {}



        for report_name in self._generated_reports:

                                                    

            module_info = self._generated_reports[report_name]



            for module_fqn in module_info:

                                                           

                if module_fqn in module_fqns_to_features:

                                                        

                    new_info: dict = module_info[module_fqn]

                    present_info: dict = module_fqns_to_features[module_fqn]



                                                                   

                                                                          



                                                                             

                    if self._is_same_info_for_same_key(new_info, present_info):

                        module_fqns_to_features[module_fqn] = {

                            **new_info,

                            **present_info,

                        }

                    else:

                        error_str = "You have the same key with different values across detectors. "

                        error_str += "Someone incorrectly implemented a detector with conflicting keys to existing detectors."

                        raise ValueError(error_str)

                else:

                                    

                    module_fqns_to_features[module_fqn] = module_info[module_fqn]



                                                                                              

        features_by_module: OrderedDict[str, dict] = OrderedDict()



                                                   

        for fqn, _module in self._model.named_modules():

                                               

            if fqn in module_fqns_to_features:

                                            

                features_by_module[fqn] = module_fqns_to_features[fqn]



                                                    

        return features_by_module



    def generate_visualizer(self) -> ModelReportVisualizer:

        

                                                           

        if len(self._generated_reports) == 0:

            raise Exception(                

                "Unable to generate visualizers without first generating reports"

            )



                                                                                              

        module_fqns_to_features: OrderedDict = self._reformat_reports_for_visualizer()



                                                          

        visualizer: ModelReportVisualizer = ModelReportVisualizer(

            module_fqns_to_features

        )



        return visualizer



    def _generate_qconfig_mapping_helper(

        self,

        detector_qconfig_info_combined: dict[str, DetectorQConfigInfo],

        generation_function: Callable,

    ) -> QConfigMapping:

        

                                          

        qconfig_mapping = QConfigMapping()



                                                                             

        for fqn, module in self._model.named_modules():

                                                       

            if fqn in detector_qconfig_info_combined:

                qconfig_info_compiled = detector_qconfig_info_combined[fqn]



                                                                    

                generated_qconfig = generation_function(qconfig_info_compiled, module)



                                   

                qconfig_mapping.set_module_name(fqn, generated_qconfig)



                                 

        return qconfig_mapping



    def _update_detector_quantizaiton_qconfig_info(

        self, combined_info: DetectorQConfigInfo, new_info: DetectorQConfigInfo

    ):

        

        combined_info.is_activation_dynamic = (

            combined_info.is_activation_dynamic or new_info.is_activation_dynamic

        )

        combined_info.is_weight_per_channel = (

            combined_info.is_weight_per_channel or new_info.is_weight_per_channel

        )



    def _update_detector_equalization_qconfig_info(

        self, combined_info: DetectorQConfigInfo, new_info: DetectorQConfigInfo

    ):

        

        is_equalization_recommended = (

            combined_info.is_equalization_recommended

            or new_info.is_equalization_recommended

        )

        combined_info.is_equalization_recommended = is_equalization_recommended



    def _generate_module_fqn_to_detector_info_mapping(

        self, update_qconfig_info_function: Callable

    ) -> dict[str, DetectorQConfigInfo]:

        

                                                                                             

        if not self._prepared_flag:

            raise Exception(                

                "Cannot generate report without preparing model for calibration"

            )



                                                                

        if self._removed_observers:

            raise Exception(                

                "Cannot generate report on model you already removed observers from"

            )



                                                                     

        detector_qconfig_info_combined: dict[str, DetectorQConfigInfo] = {}



        for detector in self._desired_report_detectors:

                                            

            detector_info: dict[str, DetectorQConfigInfo] = detector.get_qconfig_info(

                self._model

            )



                                       

            for module_fqn in detector_info:

                                                   

                if module_fqn in detector_qconfig_info_combined:

                                                                       

                    current_options = detector_qconfig_info_combined[module_fqn]

                    detector_options = detector_info[module_fqn]



                    update_qconfig_info_function(current_options, detector_options)

                else:

                                              

                    detector_qconfig_info_combined[module_fqn] = detector_info[

                        module_fqn

                    ]



        return detector_qconfig_info_combined



    def generate_qconfig_mapping(self) -> QConfigMapping:

        

                              

        detector_qconfig_info_combined = (

            self._generate_module_fqn_to_detector_info_mapping(

                self._update_detector_quantizaiton_qconfig_info

            )

        )



                                                                                                 



                                                             

        mapping: QConfigMapping = self._generate_qconfig_mapping_helper(

            detector_qconfig_info_combined, self._quantization_config_generator

        )



                                      

        return mapping



    def _quantization_config_generator(

        self, detector_qconfig_info: DetectorQConfigInfo, module: torch.nn.Module

    ) -> QConfig:

        

        return detector_qconfig_info.generate_quantization_qconfig(module)



    def _equalization_config_generator(

        self, detector_qconfig_info: DetectorQConfigInfo, module: torch.nn.Module

    ) -> EqualizationQConfig:

        

        return detector_qconfig_info.generate_equalization_qconfig()



    def generate_equalization_mapping(self) -> QConfigMapping:

        

                              

        detector_qconfig_info_combined = (

            self._generate_module_fqn_to_detector_info_mapping(

                self._update_detector_equalization_qconfig_info

            )

        )



                                                             

        mapping: QConfigMapping = self._generate_qconfig_mapping_helper(

            detector_qconfig_info_combined, self._equalization_config_generator

        )



                                      

        return mapping

