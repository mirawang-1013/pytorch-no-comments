                          



import torch

from torch.ao.quantization.qconfig import QConfig

from torch.ao.quantization.quant_type import QuantType

from torch.jit._recursive import wrap_cpp_module





__all__ = [

    "script_qconfig",

    "script_qconfig_dict",

    "fuse_conv_bn_jit",

    "prepare_jit",

    "prepare_dynamic_jit",

    "convert_jit",

    "convert_dynamic_jit",

    "quantize_jit",

    "quantize_dynamic_jit",

]





def _check_is_script_module(model):

    if not isinstance(model, torch.jit.ScriptModule):

        raise ValueError("input must be a script module, got: " + str(type(model)))





def _check_forward_method(model):

    if not model._c._has_method("forward"):

        raise ValueError("input script module does not have forward method")





def script_qconfig(qconfig):

    

    return QConfig(

        activation=torch.jit.script(qconfig.activation())._c,

        weight=torch.jit.script(qconfig.weight())._c,

    )





def script_qconfig_dict(qconfig_dict):

    

    return {k: script_qconfig(v) if v else None for k, v in qconfig_dict.items()}





def fuse_conv_bn_jit(model, inplace=False):

    

    torch._C._log_api_usage_once("quantization_api.quantize_jit.fuse_conv_bn_jit")

    model_c = model._c

    model_c = torch._C._jit_pass_fold_convbn(model_c)

    if inplace:

        model._reconstruct(model_c)

    else:

        model = wrap_cpp_module(model_c)

    return model





def _prepare_jit(model, qconfig_dict, inplace=False, quant_type=QuantType.STATIC):

    _check_is_script_module(model)

    _check_forward_method(model)

    if not all(isinstance(x, str) for x in qconfig_dict.keys()):

        raise ValueError("qconfig_dict should only contain names(str) as keys.")

    scripted_qconfig_dict = script_qconfig_dict(qconfig_dict)

    model = fuse_conv_bn_jit(model, inplace)

    model_c = torch._C._jit_pass_insert_observers(

        model._c, "forward", scripted_qconfig_dict, inplace, quant_type

    )

    if inplace:

        model._reconstruct(model_c)

    else:

        model = wrap_cpp_module(model_c)

    return model





def _prepare_ondevice_jit(

    model,

    qconfig_dict,

    method_name="forward",

    inplace=False,

    quant_type=QuantType.STATIC,

):

    _check_is_script_module(model)

    if not all(isinstance(x, str) for x in qconfig_dict.keys()):

        raise ValueError("qconfig_dict should only contain names(str) as keys.")

    scripted_qconfig_dict = script_qconfig_dict(qconfig_dict)

    method_graph = model._c._get_method(method_name).graph

    torch._C._jit_pass_inline(method_graph)

    model = fuse_conv_bn_jit(model, inplace)

    model_c = torch._C._jit_pass_insert_observer_method_for_ondevice_ptq(

        model._c, method_name, scripted_qconfig_dict, inplace, quant_type

    )

    if inplace:

        model._reconstruct(model_c)

    else:

        model = wrap_cpp_module(model_c)

    return model





def prepare_jit(model, qconfig_dict, inplace=False):

    torch._C._log_api_usage_once("quantization_api.quantize_jit.prepare_jit")

    return _prepare_jit(model, qconfig_dict, inplace, quant_type=QuantType.STATIC)





def prepare_dynamic_jit(model, qconfig_dict, inplace=False):

    torch._C._log_api_usage_once("quantization_api.quantize_jit.prepare_dynamic_jit")

    return _prepare_jit(model, qconfig_dict, inplace, quant_type=QuantType.DYNAMIC)





def _prepare_ondevice_dynamic_jit(

    model, qconfig_dict, method_name="forward", inplace=False

):

    return _prepare_ondevice_jit(

        model, qconfig_dict, method_name, inplace, quant_type=QuantType.DYNAMIC

    )





def _convert_jit(

    model, inplace=False, debug=False, quant_type=QuantType.STATIC, preserved_attrs=None

):

    _check_is_script_module(model)

    model.eval()

    model_c = model._c

    model_c = torch._C._jit_pass_insert_quant_dequant(

        model_c, "forward", inplace, debug, quant_type

    )

    if not debug:

        is_xpu = all(p.device.type == "xpu" for p in model.parameters())

        if not is_xpu:

                                                                      

                                                         

            model.cpu()

        if preserved_attrs is None:

            preserved_attrs = []

        model_c = torch._C._jit_pass_quant_finalize(

            model_c, quant_type, preserved_attrs

        )

    if inplace:

        model._reconstruct(model_c)

    else:

        model = wrap_cpp_module(model_c)

    torch._C._jit_pass_constant_propagation(model.graph)

    torch._C._jit_pass_dce(model.graph)

    return model





def _convert_ondevice_jit(

    model, method_name, inplace=False, debug=False, quant_type=QuantType.STATIC

):

    _check_is_script_module(model)

    assert quant_type == QuantType.DYNAMIC, (

        "This API, while should work for static quant, is only tested for dynamic quant."

    )

    assert not method_name.startswith("observe_"), (

        "Pass in valid method to be quantized, e.g. forward"

    )

    observe_method_name = "observe_" + method_name

    quantize_method_name = "quantize_" + method_name

    model_c = model._c

    model_c = torch._C._jit_pass_insert_quant_dequant_for_ondevice_ptq(

        model._c, observe_method_name, inplace, debug, QuantType.DYNAMIC

    )

    model_c = torch._C._jit_pass_quant_finalize_for_ondevice_ptq(

        model_c, QuantType.DYNAMIC, quantize_method_name

    )

    if inplace:

        model._reconstruct(model_c)

    else:

        model = wrap_cpp_module(model_c)

    return model





def convert_jit(model, inplace=False, debug=False, preserved_attrs=None):

    torch._C._log_api_usage_once("quantization_api.quantize_jit.convert_jit")

    return _convert_jit(

        model,

        inplace,

        debug,

        quant_type=QuantType.STATIC,

        preserved_attrs=preserved_attrs,

    )





def convert_dynamic_jit(model, inplace=False, debug=False, preserved_attrs=None):

    torch._C._log_api_usage_once("quantization_api.quantize_jit.convert_dynamic_jit")

    return _convert_jit(

        model,

        inplace,

        debug,

        quant_type=QuantType.DYNAMIC,

        preserved_attrs=preserved_attrs,

    )





def _convert_ondevice_dynamic_jit(model, method_name, inplace=False, debug=False):

    return _convert_ondevice_jit(

        model, method_name, inplace, debug, quant_type=QuantType.DYNAMIC

    )





def _quantize_ondevice_dynamic_jit_impl(

    model, qconfig_dict, method_name, inplace=False

):

    model = _prepare_ondevice_dynamic_jit(model, qconfig_dict, method_name, inplace)

    model = _convert_ondevice_dynamic_jit(model, method_name, inplace)

    return model





def _quantize_jit(

    model,

    qconfig_dict,

    run_fn=None,

    run_args=None,

    inplace=False,

    debug=False,

    quant_type=QuantType.STATIC,

):

                                                             

                                                 

    if quant_type == QuantType.DYNAMIC:

        model = prepare_dynamic_jit(model, qconfig_dict, inplace)

        model = convert_dynamic_jit(model, True, debug)

    else:

        assert run_fn, (

            "Must provide calibration function for post training static quantization"

        )

        assert run_args, (

            "Must provide calibration dataset for post training static quantization"

        )

        model = prepare_jit(model, qconfig_dict, inplace)

        run_fn(model, *run_args)

        model = convert_jit(model, True, debug)



    torch._C._jit_pass_constant_propagation(model.graph)

    torch._C._jit_pass_dce(model.graph)

    return model





def quantize_jit(model, qconfig_dict, run_fn, run_args, inplace=False, debug=False):

    

    torch._C._log_api_usage_once("quantization_api.quantize_jit.quantize_jit")

    return _quantize_jit(

        model,

        qconfig_dict,

        run_fn,

        run_args,

        inplace,

        debug,

        quant_type=QuantType.STATIC,

    )





def quantize_dynamic_jit(model, qconfig_dict, inplace=False, debug=False):

    

    torch._C._log_api_usage_once("quantization_api.quantize_jit.quantize_dynamic_jit")

    return _quantize_jit(

        model, qconfig_dict, inplace=inplace, debug=debug, quant_type=QuantType.DYNAMIC

    )





def _quantize_ondevice_dynamic_jit(

    model, qconfig_dict, method_name="forward", inplace=False

):

    

    return _quantize_ondevice_dynamic_jit_impl(

        model, qconfig_dict, method_name, inplace=inplace

    )

