                            



from __future__ import annotations



import contextlib

import dataclasses

import io

import os

import unittest

from collections.abc import Collection, Iterable, Mapping, Sequence

from typing import Any, Callable, Optional, Union



import numpy as np

import onnxruntime

import pytest

import pytorch_test_common



import torch

from torch import export as torch_export

from torch.onnx import _constants, verification

from torch.testing._internal import common_utils

from torch.testing._internal.opinfo import core as opinfo_core

from torch.types import Number





_NumericType = Union[Number, torch.Tensor, np.ndarray]

_ModelType = Union[torch.nn.Module, Callable, torch_export.ExportedProgram]

_InputArgsType = Optional[

    Union[torch.Tensor, int, float, bool, Sequence[Any], Mapping[str, Any]]

]

_OutputsType = Sequence[_NumericType]



onnx_model_dir = os.path.join(

    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),

    "repos",

    "onnx",

    "onnx",

    "backend",

    "test",

    "data",

)

pytorch_converted_dir = os.path.join(onnx_model_dir, "pytorch-converted")

pytorch_operator_dir = os.path.join(onnx_model_dir, "pytorch-operator")





def run_model_test(test_suite: _TestONNXRuntime, *args, **kwargs):

    options = verification.VerificationOptions()



    kwargs["opset_version"] = test_suite.opset_version

    kwargs["keep_initializers_as_inputs"] = test_suite.keep_initializers_as_inputs

    if hasattr(test_suite, "check_shape"):

        options.check_shape = test_suite.check_shape

    if hasattr(test_suite, "check_dtype"):

        options.check_dtype = test_suite.check_dtype



    names = {f.name for f in dataclasses.fields(options)}

    keywords_to_pop = []

    for k, v in kwargs.items():

        if k in names:

            setattr(options, k, v)

            keywords_to_pop.append(k)

    for k in keywords_to_pop:

        kwargs.pop(k)



    return verification.verify(*args, options=options, **kwargs)





def parameterize_class_name(cls: type, idx: int, input_dicts: Mapping[Any, Any]):

    

    suffix = "_".join(f"{k}_{v}" for k, v in input_dicts.items())

    return f"{cls.__name__}_{suffix}"





class _TestONNXRuntime(pytorch_test_common.ExportTestCase):

    opset_version = _constants.ONNX_DEFAULT_OPSET

    keep_initializers_as_inputs = True                                 

    is_script = False

    check_shape = True

    check_dtype = True



    def setUp(self):

        super().setUp()

        onnxruntime.set_seed(0)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(0)

        os.environ["ALLOW_RELEASED_ONNX_OPSET_ONLY"] = "0"

        self.is_script_test_enabled = True



                                                                                                   

                                                                                      

                                                                    

                                                                                                          

    def run_test(

        self,

        model,

        input_args,

        input_kwargs=None,

        rtol=1e-3,

        atol=1e-7,

        do_constant_folding=True,

        dynamic_axes=None,

        additional_test_inputs=None,

        input_names=None,

        output_names=None,

        fixed_batch_size=False,

        training=torch.onnx.TrainingMode.EVAL,

        remained_onnx_input_idx=None,

        verbose=False,

    ):

        def _run_test(m, remained_onnx_input_idx, flatten=True, ignore_none=True):

            return run_model_test(

                self,

                m,

                input_args=input_args,

                input_kwargs=input_kwargs,

                rtol=rtol,

                atol=atol,

                do_constant_folding=do_constant_folding,

                dynamic_axes=dynamic_axes,

                additional_test_inputs=additional_test_inputs,

                input_names=input_names,

                output_names=output_names,

                fixed_batch_size=fixed_batch_size,

                training=training,

                remained_onnx_input_idx=remained_onnx_input_idx,

                flatten=flatten,

                ignore_none=ignore_none,

                verbose=verbose,

            )



        if isinstance(remained_onnx_input_idx, dict):

            scripting_remained_onnx_input_idx = remained_onnx_input_idx["scripting"]

            tracing_remained_onnx_input_idx = remained_onnx_input_idx["tracing"]

        else:

            scripting_remained_onnx_input_idx = remained_onnx_input_idx

            tracing_remained_onnx_input_idx = remained_onnx_input_idx



        is_model_script = isinstance(

            model, (torch.jit.ScriptModule, torch.jit.ScriptFunction)

        )



        if self.is_script_test_enabled and self.is_script:

            script_model = model if is_model_script else torch.jit.script(model)

            _run_test(

                script_model,

                scripting_remained_onnx_input_idx,

                flatten=False,

                ignore_none=False,

            )

        if not is_model_script and not self.is_script:

            _run_test(model, tracing_remained_onnx_input_idx)





def run_ort(

    onnx_model: Union[str, torch.onnx.ONNXProgram],

    pytorch_inputs: Sequence[_InputArgsType],

) -> _OutputsType:

    

    if isinstance(onnx_model, torch.onnx.ONNXProgram):

        buffer = io.BytesIO()

        onnx_model.save(buffer)

        ort_model = buffer.getvalue()

    else:

        ort_model = onnx_model



                                                   

    session_options = onnxruntime.SessionOptions()

    session_options.log_severity_level = 3         

    session = onnxruntime.InferenceSession(

        ort_model, providers=["CPUExecutionProvider"], sess_options=session_options

    )

    input_names = [ort_input.name for ort_input in session.get_inputs()]



    if len(input_names) != len(pytorch_inputs):

        raise AssertionError(

            f"Expected {len(input_names)} inputs, got {len(pytorch_inputs)}"

        )



    ort_input = {

        k: torch.Tensor.numpy(v, force=True)

        for k, v in zip(input_names, pytorch_inputs)

    }

    return session.run(None, ort_input)





                                        

MIN_ONNX_OPSET_VERSION = 9

                                        

MAX_ONNX_OPSET_VERSION = _constants.ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET

TESTED_OPSETS = range(MIN_ONNX_OPSET_VERSION, MAX_ONNX_OPSET_VERSION + 1)



BOOL_TYPES = (torch.bool,)



INT_TYPES = (

                 

                  

    torch.int32,

    torch.int64,

                  

)



QINT_TYPES = (

    torch.qint8,

    torch.quint8,

)



FLOAT_TYPES = (

    torch.float16,

    torch.float32,

                                         

)



COMPLEX_TYPES = (

                                                                      

    torch.complex64,

                                            

)



TESTED_DTYPES = (

             

    torch.bool,

              

    *INT_TYPES,

                    

    *FLOAT_TYPES,

                   

    *COMPLEX_TYPES,

)





@dataclasses.dataclass

class DecorateMeta:

    



    op_name: str

    variant_name: str

    decorator: Callable

    opsets: Optional[Collection[Union[int, Callable[[int], bool]]]]

    dtypes: Optional[Collection[torch.dtype]]

    reason: str

    test_behavior: str

    matcher: Optional[Callable[[Any], bool]] = None

    enabled_if: bool = True

    model_type: Optional[pytorch_test_common.TorchModelType] = None



    def contains_opset(self, opset: int) -> bool:

        if self.opsets is None:

            return True

        return any(

            opset == opset_spec if isinstance(opset_spec, int) else opset_spec(opset)

            for opset_spec in self.opsets

        )





def xfail(

    op_name: str,

    variant_name: str = "",

    *,

    reason: str,

    opsets: Optional[Collection[Union[int, Callable[[int], bool]]]] = None,

    dtypes: Optional[Collection[torch.dtype]] = None,

    matcher: Optional[Callable[[Any], bool]] = None,

    enabled_if: bool = True,

    model_type: Optional[pytorch_test_common.TorchModelType] = None,

):

    

    return DecorateMeta(

        op_name=op_name,

        variant_name=variant_name,

        decorator=unittest.expectedFailure,

        opsets=opsets,

        dtypes=dtypes,

        enabled_if=enabled_if,

        matcher=matcher,

        reason=reason,

        test_behavior="xfail",

        model_type=model_type,

    )





def skip(

    op_name: str,

    variant_name: str = "",

    *,

    reason: str,

    opsets: Optional[Collection[Union[int, Callable[[int], bool]]]] = None,

    dtypes: Optional[Collection[torch.dtype]] = None,

    matcher: Optional[Callable[[Any], Any]] = None,

    enabled_if: bool = True,

    model_type: Optional[pytorch_test_common.TorchModelType] = None,

):

    

    return DecorateMeta(

        op_name=op_name,

        variant_name=variant_name,

        decorator=unittest.skip(f"Skip: {reason}"),

        opsets=opsets,

        dtypes=dtypes,

        reason=reason,

        matcher=matcher,

        enabled_if=enabled_if,

        test_behavior="skip",

        model_type=model_type,

    )





def skip_slow(

    op_name: str,

    variant_name: str = "",

    *,

    reason: str,

    opsets: Optional[Collection[Union[int, Callable[[int], bool]]]] = None,

    dtypes: Optional[Collection[torch.dtype]] = None,

    matcher: Optional[Callable[[Any], Any]] = None,

    model_type: Optional[pytorch_test_common.TorchModelType] = None,

):

    

    return DecorateMeta(

        op_name=op_name,

        variant_name=variant_name,

        decorator=common_utils.slowTest,

        opsets=opsets,

        dtypes=dtypes,

        reason=reason,

        matcher=matcher,

        enabled_if=not common_utils.TEST_WITH_SLOW,

        test_behavior="skip",

        model_type=model_type,

    )





def add_decorate_info(

    all_opinfos: Sequence[opinfo_core.OpInfo],

    test_class_name: str,

    base_test_name: str,

    opset: int,

    skip_or_xfails: Iterable[DecorateMeta],

):

    

    ops_mapping = {(info.name, info.variant_test_name): info for info in all_opinfos}

    for decorate_meta in skip_or_xfails:

        if not decorate_meta.contains_opset(opset):

                                               

            continue

        opinfo = ops_mapping.get((decorate_meta.op_name, decorate_meta.variant_name))

        assert opinfo is not None, (

            f"Couldn't find OpInfo for {decorate_meta}. Did you need to specify variant_name?"

        )

        assert decorate_meta.model_type is None, (

            f"Tested op: {decorate_meta.op_name} in wrong position! "

            "If model_type needs to be specified, it should be "

            "put under SKIP_XFAIL_SUBTESTS_WITH_MATCHER_AND_MODEL_TYPE."

        )

        decorators = list(opinfo.decorators)

        new_decorator = opinfo_core.DecorateInfo(

            decorate_meta.decorator,

            test_class_name,

            base_test_name,

            dtypes=decorate_meta.dtypes,

            active_if=decorate_meta.enabled_if,

        )

        decorators.append(new_decorator)

        opinfo.decorators = tuple(decorators)



                                                 

    def wrapped(fn):

        return fn



    return wrapped





def opsets_before(opset: int) -> Callable[[int], bool]:

    



    def compare(other_opset: int):

        return other_opset < opset



    return compare





def opsets_after(opset: int) -> Callable[[int], bool]:

    



    def compare(other_opset: int):

        return other_opset > opset



    return compare





def reason_onnx_script_does_not_support(

    operator: str, dtypes: Optional[Sequence[str]] = None

) -> str:

    

    return f"{operator} on {dtypes or 'dtypes'} not supported by ONNX script"





def reason_onnx_runtime_does_not_support(

    operator: str, dtypes: Optional[Sequence[str]] = None

) -> str:

    

    return f"{operator} on {dtypes or 'dtypes'} not supported by ONNX Runtime"





def reason_onnx_does_not_support(

    operator: str, dtypes: Optional[Sequence[str]] = None

) -> str:

    

    return f"{operator} on {dtypes or 'certain dtypes'} not supported by the ONNX Spec"





def reason_dynamo_does_not_support(

    operator: str, dtypes: Optional[Sequence[str]] = None

) -> str:

    

    return (

        f"{operator} on {dtypes or 'certain dtypes'} not supported by the Dynamo Spec"

    )





def reason_jit_tracer_error(info: str) -> str:

    

    return f"JIT tracer error on {info}"





def reason_flaky() -> str:

    

    return "flaky test"





@contextlib.contextmanager

def normal_xfail_skip_test_behaviors(

    test_behavior: Optional[str] = None, reason: Optional[str] = None

):

    



                                                                            

    if test_behavior == "skip":

        pytest.skip(reason=reason)



    try:

        yield

                                                                                   

                                                                 

    except Exception as e:                                          

        if test_behavior is None:

            raise e

        if test_behavior == "xfail":

            pytest.xfail(reason=reason)

    else:

        if test_behavior == "xfail":

            pytest.fail("Test unexpectedly passed")

