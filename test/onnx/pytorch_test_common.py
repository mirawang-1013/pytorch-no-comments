                            

from __future__ import annotations



import functools

import os

import random

import sys

import unittest

from enum import auto, Enum

from typing import Optional



import numpy as np

import packaging.version

import pytest



import torch

from torch.autograd import function

from torch.testing._internal import common_utils





pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

sys.path.insert(-1, pytorch_test_dir)



torch.set_default_dtype(torch.float)



BATCH_SIZE = 2



RNN_BATCH_SIZE = 7

RNN_SEQUENCE_LENGTH = 11

RNN_INPUT_SIZE = 5

RNN_HIDDEN_SIZE = 3





class TorchModelType(Enum):

    TORCH_NN_MODULE = auto()

    TORCH_EXPORT_EXPORTEDPROGRAM = auto()





def _skipper(condition, reason):

    def decorator(f):

        @functools.wraps(f)

        def wrapper(*args, **kwargs):

            if condition():

                raise unittest.SkipTest(reason)

            return f(*args, **kwargs)



        return wrapper



    return decorator





skipIfNoCuda = _skipper(lambda: not torch.cuda.is_available(), "CUDA is not available")



skipIfTravis = _skipper(lambda: os.getenv("TRAVIS"), "Skip In Travis")



skipIfNoBFloat16Cuda = _skipper(

    lambda: not torch.cuda.is_bf16_supported(), "BFloat16 CUDA is not available"

)



skipIfQuantizationBackendQNNPack = _skipper(

    lambda: torch.backends.quantized.engine == "qnnpack",

    "Not compatible with QNNPack quantization backend",

)





                                                       

                                                                 

                                   

def skipIfUnsupportedMinOpsetVersion(min_opset_version):

    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.opset_version < min_opset_version:

                raise unittest.SkipTest(

                    f"Unsupported opset_version: {self.opset_version} < {min_opset_version}"

                )

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





                                                       

                                                                 

                                  

def skipIfUnsupportedMaxOpsetVersion(max_opset_version):

    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.opset_version > max_opset_version:

                raise unittest.SkipTest(

                    f"Unsupported opset_version: {self.opset_version} > {max_opset_version}"

                )

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





                                     

def skipForAllOpsetVersions():

    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.opset_version:

                raise unittest.SkipTest(

                    "Skip verify test for unsupported opset_version"

                )

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def skipTraceTest(skip_before_opset_version: Optional[int] = None, reason: str = ""):

    



    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if skip_before_opset_version is not None:

                self.skip_this_opset = self.opset_version < skip_before_opset_version

            else:

                self.skip_this_opset = True

            if self.skip_this_opset and not self.is_script:

                raise unittest.SkipTest(f"Skip verify test for torch trace. {reason}")

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def skipScriptTest(skip_before_opset_version: Optional[int] = None, reason: str = ""):

    



    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if skip_before_opset_version is not None:

                self.skip_this_opset = self.opset_version < skip_before_opset_version

            else:

                self.skip_this_opset = True

            if self.skip_this_opset and self.is_script:

                raise unittest.SkipTest(f"Skip verify test for TorchScript. {reason}")

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





                                                                                        

                                                            

def skip_min_ort_version(reason: str, version: str, dynamic_only: bool = False):

    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if (

                packaging.version.parse(self.ort_version).release

                < packaging.version.parse(version).release

            ):

                if dynamic_only and not self.dynamic_shapes:

                    return func(self, *args, **kwargs)



                raise unittest.SkipTest(

                    f"ONNX Runtime version: {version} is older than required version {version}. "

                    f"Reason: {reason}."

                )

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def xfail_dynamic_fx_test(

    error_message: str,

    model_type: Optional[TorchModelType] = None,

    reason: Optional[str] = None,

):

    



    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.dynamic_shapes and (

                not model_type or self.model_type == model_type

            ):

                return xfail(error_message, reason)(func)(self, *args, **kwargs)

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def skip_dynamic_fx_test(reason: str, model_type: TorchModelType = None):

    



    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.dynamic_shapes and (

                not model_type or self.model_type == model_type

            ):

                raise unittest.SkipTest(

                    f"Skip verify dynamic shapes test for FX. {reason}"

                )

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def skip_in_ci(reason: str):

    



    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if os.getenv("CI"):

                raise unittest.SkipTest(f"Skip test in CI. {reason}")

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def xfail(error_message: str, reason: Optional[str] = None):

    



    def wrapper(func):

        @functools.wraps(func)

        def inner(self, *args, **kwargs):

            try:

                func(self, *args, **kwargs)

            except Exception as e:

                assert error_message in str(e), (

                    f"Expected error message: {error_message} NOT in {str(e)}"

                )

                pytest.xfail(reason if reason else f"Expected failure: {error_message}")

            else:

                pytest.fail("Unexpected success!")



        return inner



    return wrapper





                                                                      

                                                                            

                                                                              

def skipIfUnsupportedOpsetVersion(unsupported_opset_versions):

    def skip_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.opset_version in unsupported_opset_versions:

                raise unittest.SkipTest(

                    "Skip verify test for unsupported opset_version"

                )

            return func(self, *args, **kwargs)



        return wrapper



    return skip_dec





def skipShapeChecking(func):

    @functools.wraps(func)

    def wrapper(self, *args, **kwargs):

        self.check_shape = False

        return func(self, *args, **kwargs)



    return wrapper





def skipDtypeChecking(func):

    @functools.wraps(func)

    def wrapper(self, *args, **kwargs):

        self.check_dtype = False

        return func(self, *args, **kwargs)



    return wrapper





def xfail_if_model_type_is_exportedprogram(

    error_message: str, reason: Optional[str] = None

):

    



    def xfail_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.model_type == TorchModelType.TORCH_EXPORT_EXPORTEDPROGRAM:

                return xfail(error_message, reason)(func)(self, *args, **kwargs)

            return func(self, *args, **kwargs)



        return wrapper



    return xfail_dec





def xfail_if_model_type_is_not_exportedprogram(

    error_message: str, reason: Optional[str] = None

):

    



    def xfail_dec(func):

        @functools.wraps(func)

        def wrapper(self, *args, **kwargs):

            if self.model_type != TorchModelType.TORCH_EXPORT_EXPORTEDPROGRAM:

                return xfail(error_message, reason)(func)(self, *args, **kwargs)

            return func(self, *args, **kwargs)



        return wrapper



    return xfail_dec





def flatten(x):

    return tuple(function._iter_filter(lambda o: isinstance(o, torch.Tensor))(x))





def set_rng_seed(seed):

    torch.manual_seed(seed)

    random.seed(seed)

    np.random.seed(seed)





class ExportTestCase(common_utils.TestCase):

    



    def setUp(self):

        super().setUp()

                                                                

        set_rng_seed(0)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(0)

