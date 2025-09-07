                          

from __future__ import annotations



from collections import OrderedDict

from typing import Any, Callable, Union



import torch



from .fake_quantize import default_weight_fake_quant, FixedQParamsFakeQuantize

from .observer import (

    _PartialWrapper,

    default_fixed_qparams_range_0to1_observer,

    default_fixed_qparams_range_neg1to1_observer,

    default_placeholder_observer,

    default_weight_observer,

)

from .qconfig import (

    default_quint8_weight_qconfig,

    default_reuse_input_qconfig,

    default_symmetric_qnnpack_qat_qconfig,

    default_symmetric_qnnpack_qconfig,

    get_default_qat_qconfig,

    get_default_qconfig,

    QConfig,

    QConfigAny,

)





__all__ = [

    "get_default_qconfig_mapping",

    "get_default_qat_qconfig_mapping",

    "QConfigMapping",

]





                                               

_GLOBAL_DICT_KEY = ""

_OBJECT_TYPE_DICT_KEY = "object_type"

_MODULE_NAME_REGEX_DICT_KEY = "module_name_regex"

_MODULE_NAME_DICT_KEY = "module_name"

_MODULE_NAME_OBJECT_TYPE_ORDER_DICT_KEY = "module_name_object_type_order"



                                              

_FIXED_QPARAMS_OP_TO_OBSERVER: dict[Union[Callable, str], _PartialWrapper] = {

    torch.nn.Hardsigmoid: default_fixed_qparams_range_0to1_observer,

    torch.nn.functional.hardsigmoid: default_fixed_qparams_range_0to1_observer,

    "hardsigmoid": default_fixed_qparams_range_0to1_observer,

    "hardsigmoid_": default_fixed_qparams_range_0to1_observer,

    torch.nn.Sigmoid: default_fixed_qparams_range_0to1_observer,

    torch.sigmoid: default_fixed_qparams_range_0to1_observer,

    "sigmoid": default_fixed_qparams_range_0to1_observer,

    "sigmoid_": default_fixed_qparams_range_0to1_observer,

    torch.nn.Softmax: default_fixed_qparams_range_0to1_observer,

    torch.nn.Tanh: default_fixed_qparams_range_neg1to1_observer,

    torch.tanh: default_fixed_qparams_range_neg1to1_observer,

    "tanh": default_fixed_qparams_range_neg1to1_observer,

    "tanh_": default_fixed_qparams_range_neg1to1_observer,

}





def _get_default_qconfig_mapping(

    is_qat: bool, backend: str, version: int

) -> QConfigMapping:

    

    if is_qat:

        qconfig = get_default_qat_qconfig(backend, version)

    else:

        qconfig = get_default_qconfig(backend, version)

    default_weight = default_weight_fake_quant if is_qat else default_weight_observer



                                                                                         

                                                                                    

                                    

                                                         

    if backend in ("fbgemm", "x86"):

        qconfig_transpose = QConfig(

            activation=qconfig.activation, weight=default_weight

        )

    else:

        qconfig_transpose = qconfig



                                                     

                                                                                          

    qconfig_layernorm = QConfig(

        activation=qconfig.activation, weight=default_placeholder_observer

    )



    qconfig_mapping = (

        QConfigMapping()

        .set_global(qconfig)

        .set_object_type("reshape", default_reuse_input_qconfig)

        .set_object_type(torch.nn.ConvTranspose1d, qconfig_transpose)

        .set_object_type(torch.nn.ConvTranspose2d, qconfig_transpose)

        .set_object_type(torch.nn.ConvTranspose3d, qconfig_transpose)

        .set_object_type(torch.nn.functional.conv_transpose1d, qconfig_transpose)

        .set_object_type(torch.nn.functional.conv_transpose2d, qconfig_transpose)

        .set_object_type(torch.nn.functional.conv_transpose3d, qconfig_transpose)

        .set_object_type(torch.nn.functional.layer_norm, qconfig_layernorm)

        .set_object_type(torch.nn.LayerNorm, qconfig_layernorm)

        .set_object_type(torch.nn.PReLU, default_quint8_weight_qconfig)

    )

                                                      

    fixed_qparams_observer_to_qconfig: dict[Any, QConfigAny] = {}

    for fixed_qparams_op, observer in _FIXED_QPARAMS_OP_TO_OBSERVER.items():

        if observer in fixed_qparams_observer_to_qconfig:

            fixed_qparams_qconfig = fixed_qparams_observer_to_qconfig[observer]

        else:

            if is_qat:

                activation = FixedQParamsFakeQuantize.with_args(observer=observer)

            else:

                activation = observer

            fixed_qparams_qconfig = QConfig(

                activation=activation, weight=default_weight

            )

            fixed_qparams_observer_to_qconfig[observer] = fixed_qparams_qconfig

        qconfig_mapping.set_object_type(fixed_qparams_op, fixed_qparams_qconfig)



                                                                                                

                                                                           



    return qconfig_mapping





def get_default_qconfig_mapping(backend="x86", version=0) -> QConfigMapping:

    

                                          

    return _get_default_qconfig_mapping(False, backend, version)





def get_default_qat_qconfig_mapping(backend="x86", version=1) -> QConfigMapping:

    

    return _get_default_qconfig_mapping(True, backend, version)





def _get_symmetric_qnnpack_qconfig_mapping() -> QConfigMapping:

    

    default_qconfig = default_symmetric_qnnpack_qconfig

    return _get_default_qconfig_mapping_with_default_qconfig(

        False, "qnnpack", default_qconfig

    )





def _get_symmetric_qnnpack_qat_qconfig_mapping() -> QConfigMapping:

    

    default_qconfig = default_symmetric_qnnpack_qat_qconfig

    return _get_default_qconfig_mapping_with_default_qconfig(

        True, "qnnpack", default_qconfig

    )





def _get_default_qconfig_mapping_with_default_qconfig(

    is_qat: bool,

    backend: str,

    default_qconfig: QConfig,

) -> QConfigMapping:

    

    if is_qat:

        qconfig_mapping = get_default_qat_qconfig_mapping(backend)

    else:

        qconfig_mapping = get_default_qconfig_mapping(backend)

    qconfig_mapping.set_global(default_qconfig)

    for pattern in qconfig_mapping.object_type_qconfigs.keys():

        if pattern not in _FIXED_QPARAMS_OP_TO_OBSERVER:

            qconfig_mapping.set_object_type(pattern, default_qconfig)

    return qconfig_mapping





_QCONFIG_STYLE_ORDER: list[str] = [

    "global_qconfig",

    "object_type_qconfigs",

    "module_name_regex_qconfigs",

    "module_name_qconfigs",

    "module_name_object_type_order_qconfigs",

]





class QConfigMapping:

    



    def __init__(self) -> None:

                                       

        self.global_qconfig: QConfigAny = None

        self.object_type_qconfigs: OrderedDict[Union[Callable, str], QConfigAny] = (

            OrderedDict()

        )

        self.module_name_regex_qconfigs: OrderedDict[str, QConfigAny] = OrderedDict()

        self.module_name_qconfigs: OrderedDict[str, QConfigAny] = OrderedDict()

        self.module_name_object_type_order_qconfigs: OrderedDict[

            tuple[str, Callable, int], QConfigAny

        ] = OrderedDict()



    def set_global(self, global_qconfig: QConfigAny) -> QConfigMapping:

        

        self.global_qconfig = global_qconfig

        return self



    def set_object_type(

        self, object_type: Union[Callable, str], qconfig: QConfigAny

    ) -> QConfigMapping:

        

        self.object_type_qconfigs[object_type] = qconfig

        return self



    def set_module_name_regex(

        self, module_name_regex: str, qconfig: QConfigAny

    ) -> QConfigMapping:

        

        self.module_name_regex_qconfigs[module_name_regex] = qconfig

        return self



    def set_module_name(self, module_name: str, qconfig: QConfigAny) -> QConfigMapping:

        

        self.module_name_qconfigs[module_name] = qconfig

        return self



    def set_module_name_object_type_order(

        self, module_name: str, object_type: Callable, index: int, qconfig: QConfigAny

    ) -> QConfigMapping:

        

        self.module_name_object_type_order_qconfigs[

            (module_name, object_type, index)

        ] = qconfig

        return self



    def __repr__(self) -> str:

        output = self.__class__.__name__ + " ("

        for style_name in _QCONFIG_STYLE_ORDER:

            output += f"\n {style_name}"

            qconfigs = getattr(self, style_name)

            if isinstance(qconfigs, OrderedDict) and len(qconfigs) > 0:

                for key, qconfig in qconfigs.items():

                    output += f"\n  {key}: {qconfig}"

            else:

                output += f"\n  {qconfigs}"

        return output + "\n)"



                       

    def to_dict(self) -> dict[str, Any]:

        

        return {

            _GLOBAL_DICT_KEY: self.global_qconfig,

            _OBJECT_TYPE_DICT_KEY: list(self.object_type_qconfigs.items()),

            _MODULE_NAME_REGEX_DICT_KEY: list(self.module_name_regex_qconfigs.items()),

            _MODULE_NAME_DICT_KEY: list(self.module_name_qconfigs.items()),

            _MODULE_NAME_OBJECT_TYPE_ORDER_DICT_KEY: [

                (*k, v) for k, v in self.module_name_object_type_order_qconfigs.items()

            ],

        }



                       

    @classmethod

    def from_dict(cls, qconfig_dict: dict[str, Any]) -> QConfigMapping:

        

        conf = cls()

        if _GLOBAL_DICT_KEY in qconfig_dict:

            conf.set_global(qconfig_dict[_GLOBAL_DICT_KEY])

        for object_type, qconfig in qconfig_dict.get(_OBJECT_TYPE_DICT_KEY, []):

            conf.set_object_type(object_type, qconfig)

        for module_name_regex, qconfig in qconfig_dict.get(

            _MODULE_NAME_REGEX_DICT_KEY, []

        ):

            conf.set_module_name_regex(module_name_regex, qconfig)

        for module_name, qconfig in qconfig_dict.get(_MODULE_NAME_DICT_KEY, []):

            conf.set_module_name(module_name, qconfig)

        for module_name, object_type, index, qconfig in qconfig_dict.get(

            _MODULE_NAME_OBJECT_TYPE_ORDER_DICT_KEY, []

        ):

            conf.set_module_name_object_type_order(

                module_name, object_type, index, qconfig

            )

        return conf

