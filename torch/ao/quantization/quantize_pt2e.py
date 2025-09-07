import typing_extensions



import torch

from torch._export.passes.constant_folding import constant_fold

from torch.ao.quantization.pt2e.duplicate_dq_pass import DuplicateDQPass

from torch.ao.quantization.pt2e.port_metadata_pass import PortNodeMetaForQDQ

from torch.ao.quantization.quantizer import (              

    DerivedQuantizationSpec,

    FixedQParamsQuantizationSpec,

    QuantizationAnnotation,

    QuantizationSpec,

    QuantizationSpecBase,

    Quantizer,

    SharedQuantizationSpec,

)

from torch.fx import GraphModule, Node

from torch.fx.passes.infra.pass_manager import PassManager



from .pt2e.prepare import prepare

from .pt2e.qat_utils import _fold_conv_bn_qat, _fuse_conv_bn_qat

from .pt2e.representation import reference_representation_rewrite

from .pt2e.utils import _disallow_eval_train, _fuse_conv_bn_, _get_node_name_to_scope

from .quantize_fx import _convert_to_reference_decomposed_fx

from .utils import DEPRECATION_WARNING





__all__ = [

    "prepare_pt2e",

    "prepare_qat_pt2e",

    "convert_pt2e",

]





@typing_extensions.deprecated(DEPRECATION_WARNING)

def prepare_pt2e(

    model: GraphModule,

    quantizer: Quantizer,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_pt2e.prepare_pt2e")

    original_graph_meta = model.meta

    node_name_to_scope = _get_node_name_to_scope(model)

                                                                              

                                   

                                                       

    _fuse_conv_bn_(model)

    model = quantizer.transform_for_annotation(model)

    quantizer.annotate(model)

    quantizer.validate(model)

    model = prepare(

        model,

        node_name_to_scope,

        is_qat=False,

        obs_or_fq_callback=quantizer.prepare_obs_or_fq_callback,

    )

    model.meta.update(original_graph_meta)

    model = _disallow_eval_train(model)

    return model





@typing_extensions.deprecated(DEPRECATION_WARNING)

def prepare_qat_pt2e(

    model: GraphModule,

    quantizer: Quantizer,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_pt2e.prepare_qat_pt2e")

    original_graph_meta = model.meta

    node_name_to_scope = _get_node_name_to_scope(model)

    model = quantizer.transform_for_annotation(model)

    quantizer.annotate(model)

    quantizer.validate(model)

                                                                      

                                              

                                                                        

    _fuse_conv_bn_qat(model)

    model = prepare(

        model,

        node_name_to_scope,

        is_qat=True,

        obs_or_fq_callback=quantizer.prepare_obs_or_fq_callback,

    )

    model.meta.update(original_graph_meta)

    model = _disallow_eval_train(model)

    return model





_QUANT_OPS = [

    torch.ops.quantized_decomposed.quantize_per_tensor.default,

    torch.ops.quantized_decomposed.quantize_per_tensor.tensor,

    torch.ops.quantized_decomposed.quantize_per_channel.default,

    torch.ops.pt2e_quant.quantize_affine,

]





def _quant_node_constraint(n: Node) -> bool:

    

    return n.op == "call_function" and n.target in _QUANT_OPS





@typing_extensions.deprecated(DEPRECATION_WARNING)

def convert_pt2e(

    model: GraphModule,

    use_reference_representation: bool = False,

    fold_quantize: bool = True,

) -> GraphModule:

    

    torch._C._log_api_usage_once("quantization_api.quantize_pt2e.convert_pt2e")

    if not isinstance(use_reference_representation, bool):

        raise ValueError(

            "Unexpected argument type for `use_reference_representation`, "

            f"please make sure you intend to pass argument {use_reference_representation} to convert_pt2e"

        )

    original_graph_meta = model.meta

    model = _convert_to_reference_decomposed_fx(model)

    model = _fold_conv_bn_qat(model)



    pm = PassManager([DuplicateDQPass()])

    model = pm(model).graph_module



    pm = PassManager([PortNodeMetaForQDQ()])

    model = pm(model).graph_module



    if fold_quantize:

        constant_fold(model, _quant_node_constraint)



    if use_reference_representation:

        model = reference_representation_rewrite(model)



    model.meta.update(original_graph_meta)

    model = _disallow_eval_train(model)

    return model

