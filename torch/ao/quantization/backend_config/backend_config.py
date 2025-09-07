                          

from __future__ import annotations



from dataclasses import dataclass

from enum import Enum

from typing import Any, Callable, Optional, TYPE_CHECKING, Union



import torch





if TYPE_CHECKING:

    from torch.ao.quantization.utils import Pattern





__all__ = [

    "BackendConfig",

    "BackendPatternConfig",

    "DTypeConfig",

    "DTypeWithConstraints",

    "ObservationType",

]





                       

INPUT_DTYPE_DICT_KEY = "input_dtype"

OUTPUT_DTYPE_DICT_KEY = "output_dtype"

WEIGHT_DTYPE_DICT_KEY = "weight_dtype"

BIAS_DTYPE_DICT_KEY = "bias_dtype"

IS_DYNAMIC_DICT_KEY = "is_dynamic"



                         

NAME_DICT_KEY = "name"

CONFIGS_DICT_KEY = "configs"



                                

PATTERN_DICT_KEY = "pattern"

PATTERN_COMPLEX_FORMAT_DICT_KEY = "pattern_complex_format"

OBSERVATION_TYPE_DICT_KEY = "observation_type"

DTYPE_CONFIGS_DICT_KEY = "dtype_configs"

ROOT_MODULE_DICT_KEY = "root_module"

QAT_MODULE_DICT_KEY = "qat_module"

REFERENCE_QUANTIZED_MODULE_DICT_KEY = "reference_quantized_module_for_root"

FUSED_MODULE_DICT_KEY = "fused_module"

FUSER_METHOD_DICT_KEY = "fuser_method"

ROOT_NODE_GETTER_DICT_KEY = "root_node_getter"

EXTRA_INPUTS_GETTER_DICT_KEY = "extra_inputs_getter"

NUM_TENSOR_ARGS_TO_OBSERVATION_TYPE_DICT_KEY = "num_tensor_args_to_observation_type"

INPUT_TYPE_TO_INDEX_DICT_KEY = "input_type_to_index"





                                                                     

                  

class ObservationType(Enum):

    



    OUTPUT_USE_DIFFERENT_OBSERVER_AS_INPUT = 0

    """this means input and output are observed with different observers, based
    on qconfig.activation
    example: conv, linear, softmax
    """



    OUTPUT_SHARE_OBSERVER_WITH_INPUT = 1

    """this means the output will use the same observer instance as input, based
    on qconfig.activation
    example: torch.cat, maxpool
    """



    INPUT_OUTPUT_NOT_OBSERVED = 2

    """this means the input and output are never observed
    example: x.shape, x.size
    """





@dataclass

class DTypeWithConstraints:

    



    dtype: Optional[torch.dtype] = None

    quant_min_lower_bound: Union[int, float, None] = None

    quant_max_upper_bound: Union[int, float, None] = None

    scale_min_lower_bound: Union[int, float, None] = None

    scale_max_upper_bound: Union[int, float, None] = None

    scale_exact_match: Optional[float] = None

    zero_point_exact_match: Optional[int] = None





@dataclass

class DTypeConfig:

    



    input_dtype_with_constraints: DTypeWithConstraints

    output_dtype_with_constraints: DTypeWithConstraints

    weight_dtype_with_constraints: DTypeWithConstraints

    bias_dtype: Optional[torch.dtype]

    is_dynamic: Optional[bool]



    def __init__(

        self,

        input_dtype: Union[torch.dtype, DTypeWithConstraints, None] = None,

        output_dtype: Union[torch.dtype, DTypeWithConstraints, None] = None,

        weight_dtype: Union[torch.dtype, DTypeWithConstraints, None] = None,

        bias_dtype: Optional[torch.dtype] = None,

        is_dynamic: Optional[bool] = None,

    ):

        if isinstance(input_dtype, DTypeWithConstraints):

            self.input_dtype_with_constraints = input_dtype

        else:

            self.input_dtype_with_constraints = DTypeWithConstraints(dtype=input_dtype)



        if isinstance(output_dtype, DTypeWithConstraints):

            self.output_dtype_with_constraints = output_dtype

        else:

            self.output_dtype_with_constraints = DTypeWithConstraints(

                dtype=output_dtype

            )



        if isinstance(weight_dtype, DTypeWithConstraints):

            self.weight_dtype_with_constraints = weight_dtype

        else:

            self.weight_dtype_with_constraints = DTypeWithConstraints(

                dtype=weight_dtype

            )



        self.bias_dtype = bias_dtype

        self.is_dynamic = is_dynamic



    @property

    def input_dtype(self) -> Optional[torch.dtype]:

        return self.input_dtype_with_constraints.dtype



    @property

    def output_dtype(self) -> Optional[torch.dtype]:

        return self.output_dtype_with_constraints.dtype



    @property

    def weight_dtype(self) -> Optional[torch.dtype]:

        return self.weight_dtype_with_constraints.dtype



    @classmethod

    def from_dict(cls, dtype_config_dict: dict[str, Any]) -> DTypeConfig:

        

        input_dtype = dtype_config_dict.get(INPUT_DTYPE_DICT_KEY, None)

        if input_dtype is not None and not isinstance(

            input_dtype, (torch.dtype, DTypeWithConstraints)

        ):

            raise ValueError(

                "Expected input_dtype to be a torch.dtype or DTypeWithConstraints"

            )

        output_dtype = dtype_config_dict.get(OUTPUT_DTYPE_DICT_KEY, None)

        if output_dtype is not None and not isinstance(

            output_dtype, (torch.dtype, DTypeWithConstraints)

        ):

            raise ValueError(

                "Expected output_dtype to be a torch.dtype or DTypeWithConstraints"

            )

        weight_dtype = dtype_config_dict.get(WEIGHT_DTYPE_DICT_KEY, None)

        if weight_dtype is not None and not isinstance(

            weight_dtype, (torch.dtype, DTypeWithConstraints)

        ):

            raise ValueError(

                "Expected weight_dtype to be a torch.dtype or DTypeWithConstraints"

            )

        bias_dtype = dtype_config_dict.get(BIAS_DTYPE_DICT_KEY, None)

        is_dynamic = dtype_config_dict.get(IS_DYNAMIC_DICT_KEY, None)

        return cls(input_dtype, output_dtype, weight_dtype, bias_dtype, is_dynamic)



    def to_dict(self) -> dict[str, Any]:

        

        dtype_config_dict: dict[str, Any] = {}

        if self.input_dtype is not None:

            dtype_config_dict[INPUT_DTYPE_DICT_KEY] = self.input_dtype_with_constraints

        if self.output_dtype is not None:

            dtype_config_dict[OUTPUT_DTYPE_DICT_KEY] = (

                self.output_dtype_with_constraints

            )

        if self.weight_dtype is not None:

            dtype_config_dict[WEIGHT_DTYPE_DICT_KEY] = (

                self.weight_dtype_with_constraints

            )

        if self.bias_dtype is not None:

            dtype_config_dict[BIAS_DTYPE_DICT_KEY] = self.bias_dtype

        if self.is_dynamic is not None:

            dtype_config_dict[IS_DYNAMIC_DICT_KEY] = self.is_dynamic

        return dtype_config_dict





class BackendConfig:

                                                                 

    



    def __init__(self, name: str = ""):

        self.name = name

                                                                       

                                                                           

                                                                          

                                                                         

        self._pattern_complex_format_to_config: dict[Pattern, BackendPatternConfig] = {}



    def __repr__(self):

        return f"BackendConfig({self.__dict__})"



    def set_name(self, name: str) -> BackendConfig:

        

        self.name = name

        return self



    def set_backend_pattern_config(self, config: BackendPatternConfig) -> BackendConfig:

        

                                     

        pattern_complex_format = torch.ao.quantization.backend_config.utils._get_pattern_in_reversed_nested_tuple_format(

            config

        )                              

        self._pattern_complex_format_to_config[pattern_complex_format] = config

        return self



    def set_backend_pattern_configs(

        self, configs: list[BackendPatternConfig]

    ) -> BackendConfig:

        

        for conf in configs:

            self.set_backend_pattern_config(conf)

        return self



    @property

    def configs(self) -> list[BackendPatternConfig]:

        

        return list(self._pattern_complex_format_to_config.values())



    @classmethod

    def from_dict(cls, backend_config_dict: dict[str, Any]) -> BackendConfig:

        

        conf = cls(backend_config_dict.get(NAME_DICT_KEY, ""))

        for d in backend_config_dict.get(CONFIGS_DICT_KEY, []):

            if isinstance(d, BackendPatternConfig):

                conf.set_backend_pattern_config(d)

            elif isinstance(d, dict):

                conf.set_backend_pattern_config(BackendPatternConfig.from_dict(d))

            else:

                raise ValueError(

                    f"Expected backend_config_dict['{CONFIGS_DICT_KEY}'] to be a dictionary"

                )

        return conf



    def to_dict(self) -> dict[str, Any]:

        

        return {

            NAME_DICT_KEY: self.name,

            CONFIGS_DICT_KEY: [c.to_dict() for c in self.configs],

        }





class BackendPatternConfig:

    



    def __init__(self, pattern: Optional[Pattern] = None):

        self.pattern: Optional[Pattern] = pattern

        self.observation_type = ObservationType.OUTPUT_USE_DIFFERENT_OBSERVER_AS_INPUT

        self.dtype_configs: list[DTypeConfig] = []

        self.root_module: Optional[type[torch.nn.Module]] = None

        self.qat_module: Optional[type[torch.nn.Module]] = None

        self.reference_quantized_module: Optional[type[torch.nn.Module]] = None

        self.fused_module: Optional[type[torch.nn.Module]] = None

        self.fuser_method: Optional[Callable] = None



                                    

        self._root_node_getter: Optional[Callable] = None

        self._extra_inputs_getter: Optional[Callable] = None

        self._num_tensor_args_to_observation_type: dict[int, ObservationType] = {}

        self._input_type_to_index: dict[str, int] = {}

        self._pattern_complex_format: Optional[Pattern] = None



    def __repr__(self):

        dict_nonempty = {

            k: v

            for k, v in self.__dict__.items()

            if (

                (not isinstance(v, (list, dict)) and v is not None)

                or (isinstance(v, (list, dict)) and len(v) > 0)

            )

        }

        return f"BackendPatternConfig({dict_nonempty})"



    def set_pattern(self, pattern: Pattern) -> BackendPatternConfig:

        

        if self._pattern_complex_format is not None:

            raise ValueError(

                "Only one of 'pattern' or 'pattern_complex_format' can be set"

            )

        self.pattern = pattern

        return self



    def set_observation_type(

        self, observation_type: ObservationType

    ) -> BackendPatternConfig:

        

        self.observation_type = observation_type

        return self



    def add_dtype_config(self, dtype_config: DTypeConfig) -> BackendPatternConfig:

        

        self.dtype_configs.append(dtype_config)

        return self



    def set_dtype_configs(

        self, dtype_configs: list[DTypeConfig]

    ) -> BackendPatternConfig:

        

        self.dtype_configs = dtype_configs

        return self



    def set_root_module(

        self, root_module: type[torch.nn.Module]

    ) -> BackendPatternConfig:

        

        self.root_module = root_module

        return self



    def set_qat_module(self, qat_module: type[torch.nn.Module]) -> BackendPatternConfig:

        

        self.qat_module = qat_module

        return self



    def set_reference_quantized_module(

        self, reference_quantized_module: type[torch.nn.Module]

    ) -> BackendPatternConfig:

        

        self.reference_quantized_module = reference_quantized_module

        return self



    def set_fused_module(

        self, fused_module: type[torch.nn.Module]

    ) -> BackendPatternConfig:

        

        self.fused_module = fused_module

        return self



    def set_fuser_method(self, fuser_method: Callable) -> BackendPatternConfig:

        

        self.fuser_method = fuser_method

        return self



    def _set_root_node_getter(self, root_node_getter: Callable) -> BackendPatternConfig:

        self._root_node_getter = root_node_getter

        return self



    def _set_extra_inputs_getter(

        self, extra_inputs_getter: Callable

    ) -> BackendPatternConfig:

        self._extra_inputs_getter = extra_inputs_getter

        return self



    def _set_num_tensor_args_to_observation_type(

        self, num_tensor_args_to_observation_type: dict[int, ObservationType]

    ) -> BackendPatternConfig:

        self._num_tensor_args_to_observation_type = num_tensor_args_to_observation_type

        return self



    def _set_input_type_to_index(

        self, input_type_to_index: dict[str, int]

    ) -> BackendPatternConfig:

        self._input_type_to_index = input_type_to_index

        return self



    def _set_pattern_complex_format(self, pattern: Pattern) -> BackendPatternConfig:

        

        if self.pattern is not None:

            raise ValueError(

                "Only one of 'pattern' or 'pattern_complex_format' can be set"

            )

        self._pattern_complex_format = pattern

        return self



    @classmethod

    def from_dict(

        cls, backend_pattern_config_dict: dict[str, Any]

    ) -> BackendPatternConfig:

        



        def _get_dtype_config(obj: Any) -> DTypeConfig:

            

            if isinstance(obj, DTypeConfig):

                return obj

            if isinstance(obj, dict):

                return DTypeConfig.from_dict(obj)

            raise ValueError(

                f"Expected a list of DTypeConfigs in "

                f"backend_pattern_config_dict[\"{DTYPE_CONFIGS_DICT_KEY}\"], got '{type(obj)}'"

            )



        conf = cls()

        if PATTERN_DICT_KEY in backend_pattern_config_dict:

            conf.set_pattern(backend_pattern_config_dict[PATTERN_DICT_KEY])

        if OBSERVATION_TYPE_DICT_KEY in backend_pattern_config_dict:

            conf.set_observation_type(

                backend_pattern_config_dict[OBSERVATION_TYPE_DICT_KEY]

            )

        for d in backend_pattern_config_dict.get(DTYPE_CONFIGS_DICT_KEY, []):

            conf.add_dtype_config(_get_dtype_config(d))

        conf.set_root_module(

            backend_pattern_config_dict.get(ROOT_MODULE_DICT_KEY, None)                          

        )

        conf.set_qat_module(backend_pattern_config_dict.get(QAT_MODULE_DICT_KEY, None))                          

        conf.set_reference_quantized_module(

            backend_pattern_config_dict.get(REFERENCE_QUANTIZED_MODULE_DICT_KEY, None)                          

        )

        conf.set_fused_module(

            backend_pattern_config_dict.get(FUSED_MODULE_DICT_KEY, None)                          

        )

        conf.set_fuser_method(

            backend_pattern_config_dict.get(FUSER_METHOD_DICT_KEY, None)                          

        )

        conf._set_root_node_getter(

            backend_pattern_config_dict.get(ROOT_NODE_GETTER_DICT_KEY, None)                          

        )

        conf._set_extra_inputs_getter(

            backend_pattern_config_dict.get(EXTRA_INPUTS_GETTER_DICT_KEY, None)                          

        )

        conf._set_num_tensor_args_to_observation_type(

            backend_pattern_config_dict.get(

                NUM_TENSOR_ARGS_TO_OBSERVATION_TYPE_DICT_KEY, {}

            )

        )

        conf._set_input_type_to_index(

            backend_pattern_config_dict.get(INPUT_TYPE_TO_INDEX_DICT_KEY, {})

        )

        if PATTERN_COMPLEX_FORMAT_DICT_KEY in backend_pattern_config_dict:

            conf._set_pattern_complex_format(

                backend_pattern_config_dict[PATTERN_COMPLEX_FORMAT_DICT_KEY]

            )

        return conf



    def to_dict(self) -> dict[str, Any]:

        

        backend_pattern_config_dict: dict[str, Any] = {

            OBSERVATION_TYPE_DICT_KEY: self.observation_type,

            DTYPE_CONFIGS_DICT_KEY: [c.to_dict() for c in self.dtype_configs],

        }

        if self.pattern is not None:

            backend_pattern_config_dict[PATTERN_DICT_KEY] = self.pattern

        if self.root_module is not None:

            backend_pattern_config_dict[ROOT_MODULE_DICT_KEY] = self.root_module

        if self.qat_module is not None:

            backend_pattern_config_dict[QAT_MODULE_DICT_KEY] = self.qat_module

        if self.reference_quantized_module is not None:

            backend_pattern_config_dict[REFERENCE_QUANTIZED_MODULE_DICT_KEY] = (

                self.reference_quantized_module

            )

        if self.fused_module is not None:

            backend_pattern_config_dict[FUSED_MODULE_DICT_KEY] = self.fused_module

        if self.fuser_method is not None:

            backend_pattern_config_dict[FUSER_METHOD_DICT_KEY] = self.fuser_method

        if self._root_node_getter is not None:

            backend_pattern_config_dict[ROOT_NODE_GETTER_DICT_KEY] = (

                self._root_node_getter

            )

        if self._extra_inputs_getter is not None:

            backend_pattern_config_dict[EXTRA_INPUTS_GETTER_DICT_KEY] = (

                self._extra_inputs_getter

            )

        if len(self._num_tensor_args_to_observation_type) > 0:

            backend_pattern_config_dict[

                NUM_TENSOR_ARGS_TO_OBSERVATION_TYPE_DICT_KEY

            ] = self._num_tensor_args_to_observation_type

        if len(self._input_type_to_index) > 0:

            backend_pattern_config_dict[INPUT_TYPE_TO_INDEX_DICT_KEY] = (

                self._input_type_to_index

            )

        if self._pattern_complex_format is not None:

            backend_pattern_config_dict[PATTERN_COMPLEX_FORMAT_DICT_KEY] = (

                self._pattern_complex_format

            )

        return backend_pattern_config_dict

