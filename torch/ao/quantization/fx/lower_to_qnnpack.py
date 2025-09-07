from torch.ao.quantization.qconfig import QConfigAny

from torch.fx import GraphModule



from ._lower_to_native_backend import _lower_to_native_backend





__all__ = ["lower_to_qnnpack"]





def lower_to_qnnpack(

    model: GraphModule,

    qconfig_map: dict[str, QConfigAny],

    node_name_to_scope: dict[str, tuple[str, type]],

) -> GraphModule:

    

    return _lower_to_native_backend(model, qconfig_map, node_name_to_scope)

