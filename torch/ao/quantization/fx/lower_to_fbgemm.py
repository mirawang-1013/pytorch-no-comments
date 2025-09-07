from torch.ao.quantization.qconfig import QConfigAny

from torch.fx import GraphModule



from ._lower_to_native_backend import _lower_to_native_backend





__all__ = ["lower_to_fbgemm"]





def lower_to_fbgemm(

    model: GraphModule,

    qconfig_map: dict[str, QConfigAny],

    node_name_to_scope: dict[str, tuple[str, type]],

    keep_original_weights: bool = False,

) -> GraphModule:

    

    return _lower_to_native_backend(

        model, qconfig_map, node_name_to_scope, keep_original_weights

    )

