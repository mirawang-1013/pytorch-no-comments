                          

"""Utilities for manipulating the onnx and onnx-script dependencies and ONNX proto."""



from __future__ import annotations



import glob

import os

import shutil

from typing import Any, TYPE_CHECKING



import torch

import torch.jit._trace

import torch.serialization

from torch.onnx import errors

from torch.onnx._internal import jit_utils, registration





if TYPE_CHECKING:

    import io

    from collections.abc import Mapping





def export_as_test_case(

    model_bytes: bytes, inputs_data, outputs_data, name: str, dir: str

) -> str:

    

    try:

        import onnx

    except ImportError as exc:

        raise ImportError(

            "Export test case to ONNX format failed: Please install ONNX."

        ) from exc



    test_case_dir = os.path.join(dir, "test_" + name)

    os.makedirs(test_case_dir, exist_ok=True)

    _export_file(

        model_bytes,

        os.path.join(test_case_dir, "model.onnx"),

        {},

    )

    data_set_dir = os.path.join(test_case_dir, "test_data_set_0")

    if os.path.exists(data_set_dir):

        shutil.rmtree(data_set_dir)

    os.makedirs(data_set_dir)



    proto = onnx.load_model_from_string(model_bytes)                              



    for i, (input_proto, input) in enumerate(zip(proto.graph.input, inputs_data)):

        export_data(input, input_proto, os.path.join(data_set_dir, f"input_{i}.pb"))

    for i, (output_proto, output) in enumerate(zip(proto.graph.output, outputs_data)):

        export_data(output, output_proto, os.path.join(data_set_dir, f"output_{i}.pb"))



    return test_case_dir





def load_test_case(dir: str) -> tuple[bytes, Any, Any]:

    

    try:

        import onnx

        from onnx import numpy_helper                              

    except ImportError as exc:

        raise ImportError(

            "Load test case from ONNX format failed: Please install ONNX."

        ) from exc



    with open(os.path.join(dir, "model.onnx"), "rb") as f:

        model_bytes = f.read()



    test_data_dir = os.path.join(dir, "test_data_set_0")



    inputs = {}

    input_files = glob.glob(os.path.join(test_data_dir, "input_*.pb"))

    for input_file in input_files:

        tensor = onnx.load_tensor(input_file)                              

        inputs[tensor.name] = numpy_helper.to_array(tensor)

    outputs = {}

    output_files = glob.glob(os.path.join(test_data_dir, "output_*.pb"))

    for output_file in output_files:

        tensor = onnx.load_tensor(output_file)                              

        outputs[tensor.name] = numpy_helper.to_array(tensor)



    return model_bytes, inputs, outputs





def export_data(data, value_info_proto, f: str) -> None:

    

    try:

        from onnx import numpy_helper                              

    except ImportError as exc:

        raise ImportError(

            "Export data to ONNX format failed: Please install ONNX."

        ) from exc



    with open(f, "wb") as opened_file:

        if value_info_proto.type.HasField("map_type"):

            opened_file.write(

                numpy_helper.from_dict(data, value_info_proto.name).SerializeToString()

            )

        elif value_info_proto.type.HasField("sequence_type"):

            opened_file.write(

                numpy_helper.from_list(data, value_info_proto.name).SerializeToString()

            )

        elif value_info_proto.type.HasField("optional_type"):

            opened_file.write(

                numpy_helper.from_optional(

                    data, value_info_proto.name

                ).SerializeToString()

            )

        else:

            assert value_info_proto.type.HasField("tensor_type")

            opened_file.write(

                numpy_helper.from_array(data, value_info_proto.name).SerializeToString()

            )





def _export_file(

    model_bytes: bytes,

    f: io.BytesIO | str,

    export_map: Mapping[str, bytes],

) -> None:

    

    assert len(export_map) == 0

    with torch.serialization._open_file_like(f, "wb") as opened_file:

        opened_file.write(model_bytes)





def _add_onnxscript_fn(

    model_bytes: bytes,

    custom_opsets: Mapping[str, int],

) -> bytes:

    

    try:

        import onnx

    except ImportError as e:

        raise errors.OnnxExporterError("Module onnx is not installed!") from e



                                                                        

                                                                          

                                                                            

                                                                           

                                                   

    model_proto = onnx.load_model_from_string(model_bytes)                              



                                                            

                                     

    onnx_function_list = []                               

    included_node_func: set[str] = set()

                                                                     

    _find_onnxscript_op(

        model_proto.graph, included_node_func, custom_opsets, onnx_function_list

    )



    if onnx_function_list:

        model_proto.functions.extend(onnx_function_list)

        model_bytes = model_proto.SerializeToString()

    return model_bytes





def _find_onnxscript_op(

    graph_proto,

    included_node_func: set[str],

    custom_opsets: Mapping[str, int],

    onnx_function_list: list,

):

    

    for node in graph_proto.node:

        node_kind = node.domain + "::" + node.op_type

                                                                                      

        for attr in node.attribute:

            if attr.g is not None:

                _find_onnxscript_op(

                    attr.g, included_node_func, custom_opsets, onnx_function_list

                )

                                                                                                 

        onnx_function_group = registration.registry.get_function_group(node_kind)

                                                       

        if (

            node.domain

            and not jit_utils.is_aten(node.domain)

            and not jit_utils.is_prim(node.domain)

            and not jit_utils.is_onnx(node.domain)

            and onnx_function_group is not None

            and node_kind not in included_node_func

        ):

            specified_version = custom_opsets.get(node.domain, 1)

            onnx_fn = onnx_function_group.get(specified_version)

            if onnx_fn is not None:

                if hasattr(onnx_fn, "to_function_proto"):

                    onnx_function_proto = onnx_fn.to_function_proto()                              

                    onnx_function_list.append(onnx_function_proto)

                    included_node_func.add(node_kind)

                continue



            raise errors.UnsupportedOperatorError(

                node_kind,

                specified_version,

                onnx_function_group.get_min_supported()

                if onnx_function_group

                else None,

            )

    return onnx_function_list, included_node_func

