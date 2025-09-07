                     



import collections

import collections.abc

import contextlib

import logging

import math

import operator

import unittest

from abc import ABC, abstractmethod

from collections.abc import Iterable

from dataclasses import asdict, dataclass, field

from enum import Enum

from functools import partial

from itertools import product

from typing import Any, Callable, Optional, TypeVar, Union



import torch

from torch.testing import make_tensor

from torch.testing._internal.common_device_type import (

    skipCPUIfNoFFT,

    tol,

    toleranceOverride,

)

from torch.testing._internal.common_dtype import (

    _dispatch_dtypes,

    floating_and_complex_types,

    floating_and_complex_types_and,

    floating_types,

    get_all_dtypes,

)

from torch.testing._internal.common_utils import (

    extract_test_fn,

    IS_FBCODE,

    is_iterable_of_tensors,

    noncontiguous_like,

    OPINFO_SAMPLE_INPUT_INDEX,

    TEST_WITH_ROCM,

    torch_to_numpy_dtype_dict,

    TrackedInputIter,

    USE_PYTEST,

)

from torch.testing._internal.opinfo import utils

from torchgen.utils import dataclass_repr





               

log = logging.getLogger(__name__)



                                         

L = 20

M = 10

S = 5

XS = 3



                                                        

_NOTHING = object()





                                                 

                                                               

def _getattr_qual(obj, name, default=_NOTHING):

    try:

        for path in name.split("."):

            obj = getattr(obj, path)

        return obj

    except AttributeError:

        if default is not _NOTHING:

            return default

        else:

            raise





class DecorateInfo:

    



    __slots__ = [

        "decorators",

        "cls_name",

        "test_name",

        "device_type",

        "dtypes",

        "active_if",

    ]



    def __init__(

        self,

        decorators,

        cls_name=None,

        test_name=None,

        *,

        device_type=None,

        dtypes=None,

        active_if=True,

    ):

        self.decorators = (

            list(decorators)

            if isinstance(decorators, collections.abc.Sequence)

            else [decorators]

        )

        self.cls_name = cls_name

        self.test_name = test_name

        self.device_type = device_type

        self.dtypes = dtypes

        self.active_if = active_if



                         

        if self.dtypes is not None:

            for dtype in self.dtypes:

                assert isinstance(dtype, torch.dtype)



    def is_active(self, cls_name, test_name, device_type, dtype, param_kwargs):

        return (

            self.active_if

            and (self.cls_name is None or self.cls_name == cls_name)

            and (self.test_name is None or self.test_name == test_name)

            and (self.device_type is None or self.device_type == device_type)

            and (self.dtypes is None or dtype in self.dtypes)

                                                                                    

            and (

                self.active_if(param_kwargs)

                if isinstance(self.active_if, Callable)

                else self.active_if

            )

        )





       

                                                                                          

                                                                                    

                           

class SampleInput:

    



    __slots__ = [

        "input",

        "args",

        "kwargs",

        "output_process_fn_grad",

        "broadcasts_input",

        "name",

    ]



    def __init__(

        self,

        input,

        *var_args,

        args=None,

        kwargs=None,

        output_process_fn_grad=None,

        broadcasts_input=None,

        name=None,

        **var_kwargs,

    ):

                                                                                                               

                                                                                          

        self.input = input



                                                                                     

                                                                          

        if args is not None or kwargs is not None:

            assert not var_args and not var_kwargs, """
A SampleInput can be constructed "naturally" with *args and **kwargs or by
explicitly setting the "args" and "kwargs" parameters, but the two
methods of construction cannot be mixed!"""

        elif len(var_args) or len(var_kwargs):

            assert (

                output_process_fn_grad is None

                and broadcasts_input is None

                and name is None

            ), """
A SampleInput constructed "naturally" with *args and **kwargs
cannot specify additional metadata in keyword arguments"""



        self.args = args if args is not None else var_args

        assert isinstance(self.args, tuple)

        self.kwargs = kwargs if kwargs is not None else var_kwargs

        assert isinstance(self.kwargs, dict)



        self.output_process_fn_grad = (

            output_process_fn_grad

            if output_process_fn_grad is not None

            else lambda x: x

        )

        self.name = name if name is not None else ""



                                                          

                                                        

                                                                        

         

                                                                  

                                                                       

                                                                         

                                                             

        self.broadcasts_input = (

            broadcasts_input if broadcasts_input is not None else False

        )



    def with_metadata(

        self, *, output_process_fn_grad=None, broadcasts_input=None, name=None

    ):

        if output_process_fn_grad is not None:

            self.output_process_fn_grad = output_process_fn_grad

        if broadcasts_input is not None:

            self.broadcasts_input = broadcasts_input

        if name is not None:

            self.name = name

        return self



    def _repr_helper(self, formatter):

                                                                           

                                                                   

                                                                          

                                                   

                                               

        arguments = [

            f"input={formatter(self.input)}",

            f"args={formatter(self.args)}",

            f"kwargs={formatter(self.kwargs)}",

            f"broadcasts_input={self.broadcasts_input}",

            f"name={repr(self.name)}",

        ]



        return f"SampleInput({', '.join(a for a in arguments if a is not None)})"



    def __repr__(self):

        return self._repr_helper(lambda x: x)



    def summary(self):

                                                   

                          

                                              

                                             

        def formatter(arg):

                                                                               

                                    

                                                                       

            if isinstance(arg, torch.Tensor):

                shape = str(tuple(arg.shape))

                dtype = str(arg.dtype)

                device = str(arg.device)

                contiguity_suffix = ""

                                                                          

                is_sparse = arg.is_sparse or arg.layout == torch.sparse_csr

                if not is_sparse and not arg.is_contiguous():

                    contiguity_suffix = ", contiguous=False"

                return f'Tensor[size={shape}, device="{device}", dtype={dtype}{contiguity_suffix}]'

            elif isinstance(arg, dict):

                return {k: formatter(v) for k, v in arg.items()}

            elif is_iterable_of_tensors(arg):

                return "TensorList[" + ", ".join(map(formatter, arg)) + "]"

            elif isinstance(arg, (list, tuple)):                      

                return "(" + ",".join(map(formatter, arg)) + ")"



            return repr(arg)



        return self._repr_helper(formatter)



                                                                                 

    def transform(self, f):

        def tt(t):

            def _tt(t):

                with torch.no_grad():

                    return f(t)



            if isinstance(t, torch.Tensor):

                return _tt(t)

            elif isinstance(t, torch.dtype):

                return _tt(t)

            elif isinstance(t, list):

                return list(map(tt, t))

            elif isinstance(t, tuple):

                return tuple(map(tt, t))

            elif isinstance(t, dict):

                return {k: tt(v) for k, v in t.items()}

            else:

                return t



        sample_tt_input, tt_args, tt_kwargs = (

            tt(self.input),

            tt(self.args),

            tt(self.kwargs),

        )



                                                                                                       

        return SampleInput(

            sample_tt_input,

            args=tt_args,

            kwargs=tt_kwargs,

            output_process_fn_grad=self.output_process_fn_grad,

            broadcasts_input=self.broadcasts_input,

            name=self.name + "_transformed",

        )



                                                                                                        

                                                                             

                                                                       

    def numpy(self):

        def to_numpy(t):

            if isinstance(t, torch.Tensor):

                if t.dtype is torch.bfloat16:

                    return t.detach().cpu().to(torch.float32).numpy()

                if t.dtype is torch.chalf:

                    return t.detach().cpu().to(torch.cfloat).numpy()

                return t.detach().cpu().numpy()

            elif isinstance(t, torch.dtype):

                return torch_to_numpy_dtype_dict[t]



            return t



        return self.transform(to_numpy)



    def noncontiguous(self):

        def to_noncontiguous(t):

            if isinstance(t, torch.Tensor):

                return noncontiguous_like(t)

            elif isinstance(t, torch.dtype):

                return t



            return t



        return self.transform(to_noncontiguous)





NumericsFilter = collections.namedtuple("NumericsFilter", ["condition", "safe_val"])





class ErrorInput:

    



    __slots__ = ["sample_input", "error_type", "error_regex"]



    def __init__(self, sample_input, *, error_type=RuntimeError, error_regex):

        self.sample_input = sample_input

        self.error_type = error_type

        self.error_regex = error_regex





class AliasInfo:

    



    def __init__(self, alias_name):

        self.name = alias_name

        self.op = _getattr_qual(torch, alias_name)

        self.method_variant = getattr(torch.Tensor, alias_name, None)

        self.inplace_variant = getattr(torch.Tensor, alias_name + "_", None)



    def __call__(self, *args, **kwargs):

        return self.op(*args, **kwargs)





                

                

 

                                                                              

                                                                          

                

 

                                                                                

                                                                             

                                              

                                                              

                                                                     

                                                                            

 

                                                                           

                                                                                

                                                       

 

              

              

 

                                                      

 

                                                               

                                                                 

                                                                        

                                       

 

                                                                         

                                                                         

                                      

 

                                                                                

                                                                                  

                                                                                    

                                                                                 

                                                                             

                                                                         

                       

 

                                                                          

                                                                         

 

                                                                          

             

 

                                                                                 

                                                                                

                                                                   

 

                                                                  

                                                                  

                                 

 

                   

                   

 

                                                                                    

                                                                            

                                                          

 

                                                                           

                               

                                                                          

            

                                                                               

 

                                                       

 

                            

                            

 

                                                                           

                                                                                    

                                                                               

                                                                          

                                                                            

                                                                        

                                                 

 

                                                                           

 

                                                                            

                                                                     

                                                                        

           

 

                                                                            

                                                                           

                                                                               

            

 

                                                                       

                                                                           

                                                                      

                                                                        

 

                                                                             

 

                                                                             

                                                                         

                                                                         

                             

                                                                        

                                                                      

                                                                      

                                                                             

                                                                        

 

                                                                               

                                                                                

                                                                        

                                                                          

                                                            

 

                                                                             

                    

 

                                                             

                                                           

                                                              

                                                                 

                                                           

                                                           

                                                                

                                                        

                         

 

                                      

                                      

 

                                                                             

                                                                           

                                                  

 

                                                                          

                                                                         

                                                                     

 

                                                                        

                                                                

 

                          

                          

 

                                                                               

                                                                       

                                                                            

                                                           

                                          

 

                

                

 

                                                                              

              

 

                                                       

                                                                                        

                                                                      

                                                                                              

                                                        

                                                                                

                                                                             

                           

                                                            

                                                                              

                                                                               

                                                                           

                             

                                                                            

                     

                                                                     

                                                                              

                                     

                                                                              

                                                                                          

                                                                                     

                                                                                     

                                                                                    

                                                                                 

                                                       

 

                                                                               

                                                                            

                

 

                                                                    

                                                              

 

                                                                             

                            

 

                                                                                    

                                                                         

                                                                         

                                                                      

                                                                        

                                                                         

                                                                  

                      

 

 

                     

                     

 

                                                                           

                                                                    

                                                                          

                                                                         

                                                                           

                                                                            

                                                                          

                       

 

                                                                               

                                                                         

                                            

 

                                                                          

                       

 

                        

                        

 

                                                                     

           

               

                   

                   

                         

                                                 

 

                                                                  

                                                                                    

                                                                        

                                                                                

                          

 

                                             

                                             

 

                                                                                

                                                                           

                                                                       

 

                                                                            

                                                                          

                                                                       

                                                                         

                                                                            

                                                                           

                                      

 

                                                                              

                                                                          

                                                                             

           

 

                                                                             

                                           

 

                                                                        

                                                                

                                                                             

                                                                    

                                                                           

                                                                        

                                                                  

 

                                          

                                          

 

                                                              

                                                       

 





                                               

@dataclass

class OpInfo:

    



                                     

    name: str



                                                                                

                                                                                        

    ref: Optional[Callable] = None



                                                                                          



                                                           

    aliases: Iterable = None



                                                   

                                                       

                                                         

                                     

    variant_test_name: str = ""



                                                                              

    op: Callable = None



                                                                             

                                                                                              

                                                                                 

                                                                                             

    method_variant: Callable = _NOTHING



                                                                              

                                                                                              

                                                                                          

                                                                                                      

    inplace_variant: Callable = _NOTHING



                                                                               

                                                                                              

                                                                                   

                                                                                               

    operator_variant: Callable = _NOTHING



                                                                                       

                                                                                              

                                                                                           

                                                                                                       

    inplace_operator_variant: Callable = _NOTHING



                                                                                



                                           

    skips: tuple = ()



                                            

    decorators: tuple = ()



                                                                                   



                                                             

    sample_inputs_func: Callable = None



                                                                                     

    reference_inputs_func: Callable = None



                                                        

    error_inputs_func: Callable = None



                                                                                         

    error_inputs_sparse_func: Callable = None



                                                                

    sample_inputs_sparse_coo_func: Callable = None



                                                                

    sample_inputs_sparse_csr_func: Callable = None



                                                                

    sample_inputs_sparse_csc_func: Callable = None



                                                                

    sample_inputs_sparse_bsr_func: Callable = None



                                                                

    sample_inputs_sparse_bsc_func: Callable = None



                                                                                                  



                                                 

                                                                         

    dtypes: _dispatch_dtypes = None



                                                                                                  

                                                                                                       

                                                                                              

    dtypesIf: dict[str, _dispatch_dtypes] = field(default_factory=dict)



    def __getattribute__(self, name: str) -> Any:

        if name.startswith("dtypesIf") and name != "dtypesIf":

                                

            dev_name = name.removeprefix("dtypesIf").lower()

            return self.dtypesIf.get(dev_name)

        return super().__getattribute__(name)



    def __setattr__(self, name: str, value: Any) -> None:

                                                           

        if name.startswith("dtypesIf") and name != "dtypesIf":

            assert isinstance(value, (_dispatch_dtypes, type(None)))

            dev_name = name.removeprefix("dtypesIf").lower()

            self.dtypesIf[dev_name] = value

            return

        super().__setattr__(name, value)



                                                           

    dtypesIfCUDA: _dispatch_dtypes = None



                                                           

    dtypesIfROCM: _dispatch_dtypes = None



    dtypesIfHpu: _dispatch_dtypes = None



                                                          

    dtypesIfXPU: _dispatch_dtypes = None



                                                            

    backward_dtypes: _dispatch_dtypes = None



                                                                    

    backward_dtypesIfCUDA: _dispatch_dtypes = None



                                                                    

    backward_dtypesIfROCM: _dispatch_dtypes = None



    backward_dtypesIfHpu: _dispatch_dtypes = None



                                                                 



                                           

                                                                 

                                                                      

    supports_out: bool = True



                                                        

                                                     

                                                            

                                  

    supports_autograd: bool = True



                                                    

                                                            

                                          

                                                                             

    supports_gradgrad: bool = None



                                                         

                                                                              

                                                                     

                        

    supports_fwgrad_bwgrad: bool = False



                                                     

                                    

                                           

    supports_inplace_autograd: bool = None



                                                   

                                                                   

                                                                         

    supports_forward_ad: bool = False



                                                 

                                                                   

    supports_varargs: bool = False



                                                                          

    supports_cow_input_no_materialize_forward: bool = True



                                                                           

    supports_cow_input_no_materialize_backward: bool = True



                                                                    

    skip_cow_input_backward: bool = False



                                                                                

                                                                               

    allow_cow_input_materialize_forward: list[Union[int, str]] = None



                                                                                 

                                                                               

    allow_cow_input_materialize_backward: list[Union[int, str]] = None



                                    

    gradcheck_wrapper: Callable = lambda op, *args, **kwargs: op(*args, **kwargs)



                                                        

                                          

    check_batched_grad: bool = None



                                                                 

                                           

    check_batched_gradgrad: bool = None



                                                                

                                                    

    check_batched_forward_grad: bool = None



                                                                

                                                           

    check_inplace_batched_forward_grad: bool = None



                                                             

    gradcheck_nondet_tol: float = 0.0



                                                                         

                                                                           

                                                                          

    gradcheck_fast_mode: bool = None



                                                                                                



                                               

    aten_name: str = None



                                                                    

    decomp_aten_name: Optional[str] = None



                                                             

    aten_backward_name: Optional[str] = None



                                                                    

    assert_autodiffed: bool = False



                                                                    

                                                                         

                                                                    

    autodiff_nonfusible_nodes: list[str] = None



                                                                               

                                                                       

                                                              

                                              

    autodiff_fusible_nodes: list[str] = None



                                                                                    



                                                                  

                                                         

    supports_sparse: bool = None



                            

    supports_scripting: bool = True



                                   

    supports_tracing: bool = True



                                                                     

                                                      



                                                                  

    supports_sparse_csr: bool = None

                                                                  

    supports_sparse_csc: bool = None

                                                                  

    supports_sparse_bsr: bool = None

                                                                  

    supports_sparse_bsc: bool = None

                                                                     

    supports_njt: bool = None



                                                     

    promotes_int_to_float: bool = False



                                                                                     



    test_conjugated_samples: bool = True



    test_neg_view: bool = True



                                                           

    assert_jit_shape_analysis: bool = False



                                                                                                          



    supports_expanded_weight: bool = False



    is_factory_function: bool = False



    skip_correctness_check_compile_vs_eager: bool = False



    def __post_init__(self):

        self._original_opinfo_args = asdict(self).copy()



        assert self.dtypes is not None, f"OpInfo for {self.name} has no dtypes!"



                                                                                

        for name, val in self.dtypesIf.items():

            if val is not None:

                assert isinstance(val, _dispatch_dtypes)

                self.dtypesIf[name] = set(val)



        if self.aten_name is None:

            self.aten_name = self.name



                                                      

        self.dynamic_dtypes = any(

            isinstance(dtypes, utils._dynamic_dispatch_dtypes)

            for dtypes in self.dtypesIf.values()

        )



        if self.dynamic_dtypes:

                                                                                     

                                                                                    

            assert isinstance(self.dtypesIfCUDA, utils._dynamic_dispatch_dtypes), (

                f"To use dynamic dtypes for operator {self.name}, "

                "acquire the dtypes dynamically for argument `dtypesIfCUDA`."

                "This is to ensure that CUDA dtypes are acquired correctly as they"

                "differ from CPU dtypes occasionally"

            )



        self.dtypes = set(self.dtypes)



                                                                      

                                                                             

                          

        self.backward_dtypesIfROCM = (

            set(self.backward_dtypesIfROCM)

            if self.backward_dtypesIfROCM is not None

            else (

                self.backward_dtypesIfCUDA

                if self.backward_dtypesIfCUDA is not None

                else self.backward_dtypes

                if self.backward_dtypes is not None

                else self.dtypesIfROCM

                if self.dtypesIfROCM is not None

                else self.dtypesIfCUDA

                if self.dtypesIfCUDA is not None

                else self.dtypes

            )

        )

        self.backward_dtypesIfCUDA = (

            set(self.backward_dtypesIfCUDA)

            if self.backward_dtypesIfCUDA is not None

            else (

                self.backward_dtypes

                if self.backward_dtypes is not None

                else self.dtypesIfCUDA

                if self.dtypesIfCUDA is not None

                else self.dtypes

            )

        )

        self.backward_dtypesIfHpu = (

            set(self.backward_dtypesIfHpu)

            if self.backward_dtypesIfHpu is not None

            else (

                self.backward_dtypes

                if self.backward_dtypes is not None

                else self.dtypes

            )

        )



        self.backward_dtypes = (

            set(self.backward_dtypes)

            if self.backward_dtypes is not None

            else self.dtypes

        )



                          

        for dev_type in ["cuda", "hpu"]:

            if self.dtypesIf.get(dev_type) is None:

                self.dtypesIf[dev_type] = self.dtypes



                           

        for dev_type in ["rocm", "xpu"]:

            if self.dtypesIf.get(dev_type) is None:

                self.dtypesIf[dev_type] = self.dtypesIf["cuda"]



                                                                                      

        if not self.op:

            self.op = _getattr_qual(torch, self.name)



        if self.method_variant is _NOTHING:

            self.method_variant = getattr(torch.Tensor, self.name, None)



                                                     

        if not callable(self.method_variant):

            self.method_variant = None



        if self.inplace_variant is _NOTHING:

            inplace_name = self.name + "_"

            self.inplace_variant = getattr(torch.Tensor, inplace_name, None)



        if self.operator_variant is _NOTHING:

            self.operator_variant = getattr(operator, self.name, None)



        if self.inplace_operator_variant is _NOTHING:

                                                                                                  

                                                                                                            

                                                                                                                    

                                                                   

            if self.inplace_variant is not None:

                inplace_operator_name = "i" + self.name

                self.inplace_operator_variant = getattr(

                    operator, inplace_operator_name, None

                )

            else:

                self.inplace_operator_variant = None



        self.decorators = (*self.decorators, *self.skips)



                                                                  

                                                                  

        if self.supports_sparse is None:

            self.supports_sparse = self.sample_inputs_sparse_coo_func is not None

        if self.sample_inputs_sparse_coo_func is None:

            self.sample_inputs_sparse_coo_func = self._sample_inputs_unspecified



        if self.supports_sparse_csr is None:

            self.supports_sparse_csr = self.sample_inputs_sparse_csr_func is not None

        if self.sample_inputs_sparse_csr_func is None:

            self.sample_inputs_sparse_csr_func = self._sample_inputs_unspecified



        if self.supports_sparse_csc is None:

            self.supports_sparse_csc = self.sample_inputs_sparse_csc_func is not None

        if self.sample_inputs_sparse_csc_func is None:

            self.sample_inputs_sparse_csc_func = self._sample_inputs_unspecified



        if self.supports_sparse_bsr is None:

            self.supports_sparse_bsr = self.sample_inputs_sparse_bsr_func is not None

        if self.sample_inputs_sparse_bsr_func is None:

            self.sample_inputs_sparse_bsr_func = self._sample_inputs_unspecified



        if self.supports_sparse_bsc is None:

            self.supports_sparse_bsc = self.sample_inputs_sparse_bsc_func is not None

        if self.sample_inputs_sparse_bsc_func is None:

            self.sample_inputs_sparse_bsc_func = self._sample_inputs_unspecified



        if self.supports_njt is None:

            self.supports_njt = False



                                                                                                

        self.sample_inputs_func = torch.no_grad()(self.sample_inputs_func)

        self.sample_inputs_sparse_coo_func = torch.no_grad()(

            self.sample_inputs_sparse_coo_func

        )

        self.sample_inputs_sparse_csr_func = torch.no_grad()(

            self.sample_inputs_sparse_csr_func

        )

        self.sample_inputs_sparse_csc_func = torch.no_grad()(

            self.sample_inputs_sparse_csc_func

        )

        self.sample_inputs_sparse_bsr_func = torch.no_grad()(

            self.sample_inputs_sparse_bsr_func

        )

        self.sample_inputs_sparse_bsc_func = torch.no_grad()(

            self.sample_inputs_sparse_bsc_func

        )

        if self.reference_inputs_func is not None:

            self.reference_inputs_func = torch.no_grad()(self.reference_inputs_func)



        if not self.autodiff_fusible_nodes:

            self.autodiff_fusible_nodes = []



        if self.autodiff_nonfusible_nodes is None:

            self.autodiff_nonfusible_nodes = ["aten::" + self.name]



                          



                                                        

                                                                           

        if self.supports_gradgrad is None:

            self.supports_gradgrad = self.supports_autograd

        else:

            assert not (self.supports_gradgrad and not self.supports_autograd), (

                "supports_gradgrad refines the part of autograd is supported, so it should "

                "not be set if supports_autograd is False"

            )

        if self.check_batched_grad is None:

            self.check_batched_grad = self.supports_autograd or self.supports_forward_ad

        else:

            assert not (

                self.check_batched_grad

                and not (self.supports_autograd or self.supports_forward_ad)

            ), (

                "check_batched_grad refines the part of autograd that will be checked (by gradcheck), so "

                "it should not be set if supports_autograd is False"

            )

        if self.check_batched_gradgrad is None:

            self.check_batched_gradgrad = self.supports_gradgrad

        else:

            assert not (self.check_batched_gradgrad and not self.supports_gradgrad), (

                "check_batched_gradgrad refines the part of autograd that will be checked (by "

                "gradgradcheck), so it should not be set if either supports_gradgrad or supports_autograd "

                "is False."

            )

        if self.check_batched_forward_grad is None:

            self.check_batched_forward_grad = self.supports_forward_ad

        else:

            assert not (

                self.check_batched_forward_grad and not self.supports_forward_ad

            ), (

                "check_batched_forward_grad should only be used when supports_forward_ad "

                "is True. It is used to disable the test in the specific cases "

                "where the op supports forward ad but fails to compute "

                "batched forward grad."

            )



        if self.check_inplace_batched_forward_grad is None:

            self.check_inplace_batched_forward_grad = self.check_batched_forward_grad

        else:

            assert not (

                self.check_inplace_batched_forward_grad

                and not self.check_batched_forward_grad

            ), (

                "check_batched_forward_grad should only be used when check_batched_forward_grad "

                "is True. It is used to disable the test in the specific cases "

                "where the op supports batched forward grad but fails to compute batched forward "

                "grad for the inplace variant of the op."

            )



        assert not (self.supports_fwgrad_bwgrad and not self.supports_autograd), (

            "supports_fwgrad_bwgrad enables forward-over-backward gradgrad checks and should only be "

            "True if backward ad is also checked, i.e., supports_forward_ad should be True.",

            self.name,

        )



                                                                       

        if self.supports_inplace_autograd is None:

            self.supports_inplace_autograd = (

                self.supports_autograd or self.supports_forward_ad

            )

        else:

            assert not (

                self.supports_inplace_autograd

                and not self.supports_autograd

                and not self.supports_forward_ad

            ), (

                "supports_inplace_autograd refines the part of autograd that is supported, so "

                "it should not be set if both supports_autograd and supports_forward_ad are False"

            )



        if self.aliases is not None:

            self.aliases = tuple(AliasInfo(a) for a in self.aliases)                            

        else:

            self.aliases = ()



    def __call__(self, *args, **kwargs):

        

        return self.op(*args, **kwargs)



    def __str__(self):

        return dataclass_repr(self)



    def get_op(self):

        

        return self.op



    def get_method(self):

        

        return self.method_variant



    def get_inplace(self):

        

        return self.inplace_variant



    def get_operator(self):

        

        return self.operator_variant



    def get_inplace_operator(self):

        

        return self.inplace_operator_variant



                                   

                                                                     

                                                                               

                                                                      

    def _maybe_skip_or_xfail(self, rules, device, sample, idx):

        def _subtest_fn(test_case, sample=sample.name, idx=idx):

            return test_case.subTest(sample=sample, idx=idx)



        if rules is None or len(rules) == 0:

            return (_subtest_fn, lambda _: contextlib.nullcontext())



                                                    

        for rule in rules:

            if rule.sample_match_fn(device, sample):

                log.debug(

                    "matched %s rule '%s': %s %s %s",

                    rule.type,

                    rule.name,

                    self.full_name,

                    device,

                    sample,

                )



                                                                             

                                                                                

                return (

                    _subtest_fn,

                    lambda test_case, rule=rule: rule.get_context(test_case),

                )



        log.debug("matched no rules: %s %s %s", self.full_name, device, sample)

        return (_subtest_fn, lambda _: contextlib.nullcontext())



    def _sample_callback_fn(self, use_subtests, device):

                                             

        sample_skips_and_xfails = getattr(

            extract_test_fn(), "sample_skips_and_xfails", None

        )



        if sample_skips_and_xfails is not None and not use_subtests:

            raise RuntimeError(

                """Sample-specific skips / xfails require use_subtests=True.
Please pass this to the sample generation function and run the test logic within the
returned contexts (NB: order matters!). For example:

def test_foo(self, device, dtype, op):
    for sample, subtest_ctx, skip_xfail_ctx in op.sample_inputs(..., use_subtests=True):
        # these contexts handle running within subtests and skips / xfails
        with subtest_ctx(self), skip_xfail_ctx(self):
            # test logic here
            ..."""

            )



        if not use_subtests:

                                                                                        

            return None



        if USE_PYTEST:

            try:

                import pytest_subtests              

            except ModuleNotFoundError:

                raise RuntimeError(

                    "Encountered an OpInfo test with use_subtests=True and pytest-subtests is "

                    "not installed. The feature will not work correctly within pytest without "

                    "this package; please install it."

                ) from None



        def _f(

            sample,

            idx,

            self=self,

            device=device,

            sample_skips_and_xfails=sample_skips_and_xfails,

            use_subtests=use_subtests,

        ):

                                                                                        

                                                  

            return (

                sample,

                *self._maybe_skip_or_xfail(

                    sample_skips_and_xfails, device, sample, idx

                ),

            )



        return _f



    def conjugate_sample_inputs(self, device, dtype, requires_grad=False, **kwargs):

        



        set_seed = kwargs.pop("set_seed", True)

        use_subtests = kwargs.pop("use_subtests", False)

        samples = self.sample_inputs_func(self, device, dtype, requires_grad, **kwargs)

        conj_samples = list(samples)



        def conjugate(tensor):

            _requires_grad = tensor.requires_grad

            tensor = tensor.conj()

            return tensor.requires_grad_(_requires_grad)



        for i, sample in enumerate(samples):

            sample = conj_samples[i]

                                                                                      

            if isinstance(sample.input, torch.Tensor):

                sample.input = conjugate(sample.input)

            else:

                sample.input[0] = conjugate(sample.input[0])



        return TrackedInputIter(

            iter(conj_samples),

            "conjugate sample input",

            item_callback=self._sample_callback_fn(use_subtests, device),

            set_seed=set_seed,

            restrict_to_index=OPINFO_SAMPLE_INPUT_INDEX,

        )



    def sample_inputs(self, device, dtype, requires_grad=False, **kwargs):

        

        set_seed = kwargs.pop("set_seed", True)

        use_subtests = kwargs.pop("use_subtests", False)

        samples = self.sample_inputs_func(self, device, dtype, requires_grad, **kwargs)



        if kwargs.get("include_conjugated_inputs", False):

            conj_samples = self.conjugate_sample_inputs(

                device, dtype, requires_grad, **kwargs

            )

            samples_list = list(samples)

            samples_list.extend(conj_samples)

            samples = tuple(samples_list)



        return TrackedInputIter(

            iter(samples),

            "sample input",

            item_callback=self._sample_callback_fn(use_subtests, device),

            set_seed=set_seed,

            restrict_to_index=OPINFO_SAMPLE_INPUT_INDEX,

        )



    def reference_inputs(self, device, dtype, requires_grad=False, **kwargs):

        

        set_seed = kwargs.pop("set_seed", True)

        use_subtests = kwargs.pop("use_subtests", False)

        if self.reference_inputs_func is None:

            samples = self.sample_inputs_func(

                self, device, dtype, requires_grad, **kwargs

            )

            return TrackedInputIter(

                iter(samples),

                "reference input",

                item_callback=self._sample_callback_fn(use_subtests, device),

                set_seed=set_seed,

                restrict_to_index=OPINFO_SAMPLE_INPUT_INDEX,

            )



        if kwargs.get("include_conjugated_inputs", False):

            raise NotImplementedError



        references = self.reference_inputs_func(

            self, device, dtype, requires_grad, **kwargs

        )

        return TrackedInputIter(

            iter(references),

            "reference input",

            item_callback=self._sample_callback_fn(use_subtests, device),

            set_seed=set_seed,

            restrict_to_index=OPINFO_SAMPLE_INPUT_INDEX,

        )



    def error_inputs(self, device, **kwargs):

        

        set_seed = kwargs.pop("set_seed", True)

        use_subtests = kwargs.pop("use_subtests", False)

        errs = self.error_inputs_func(self, device, **kwargs)



        def _error_item_callback(e, i, use_subtests=use_subtests, device=device):

            cb = self._sample_callback_fn(use_subtests, device)

                                                       

            if cb is None:

                return e



                                                                            

            _, subtest_ctx = cb(e.sample_input, i)

            return (e, subtest_ctx)



        return TrackedInputIter(

            iter(errs),

            "error input",

            track_callback=lambda e: e.sample_input,

            item_callback=_error_item_callback,

            set_seed=set_seed,

            restrict_to_index=OPINFO_SAMPLE_INPUT_INDEX,

        )



    def error_inputs_sparse(self, device, layout, **kwargs):

        

        if not self.supports_sparse_layout(layout):

            raise unittest.SkipTest("unsupported sparse layout")

        return self.error_inputs_sparse_func(self, device, layout, **kwargs)



    def supports_sparse_layout(self, layout):

        

        layout_name = str(layout).split(".")[-1]

                                                         

        layout_name = layout_name.replace("_coo", "")

        return getattr(self, f"supports_{layout_name}")



    def sample_inputs_sparse(

        self, layout, device, dtype, requires_grad=False, **kwargs

    ):

        

        layout_name = str(layout).split(".")[-1]

        sample_inputs_mth = getattr(self, "sample_inputs_" + layout_name)



        def non_empty_sampler(op, generator):

            found_sample = False

            for sample in generator:

                found_sample = True

                yield sample

            if not found_sample:

                raise unittest.SkipTest("NO SAMPLES!")



        return non_empty_sampler(

            self,

            sample_inputs_mth(device, dtype, requires_grad=requires_grad, **kwargs),

        )



    def _sample_inputs_unspecified(self, *args, **kwargs):

        

        raise NotImplementedError("no sample function specified")



    def sample_inputs_sparse_coo(self, device, dtype, requires_grad=False, **kwargs):

        

        return self.sample_inputs_sparse_coo_func(

            self, device, dtype, requires_grad, **kwargs

        )



    def sample_inputs_sparse_csr(self, device, dtype, requires_grad=False, **kwargs):

        

        return self.sample_inputs_sparse_csr_func(

            self, device, dtype, requires_grad, **kwargs

        )



    def sample_inputs_sparse_csc(self, device, dtype, requires_grad=False, **kwargs):

        

        return self.sample_inputs_sparse_csc_func(

            self, device, dtype, requires_grad, **kwargs

        )



    def sample_inputs_sparse_bsr(self, device, dtype, requires_grad=False, **kwargs):

        

        return self.sample_inputs_sparse_bsr_func(

            self, device, dtype, requires_grad, **kwargs

        )



    def sample_inputs_sparse_bsc(self, device, dtype, requires_grad=False, **kwargs):

        

        return self.sample_inputs_sparse_bsc_func(

            self, device, dtype, requires_grad, **kwargs

        )



    def get_decorators(self, test_class, test_name, device, dtype, param_kwargs):

        

        result = []

        for decorator in self.decorators:

            if isinstance(decorator, DecorateInfo):

                if decorator.is_active(

                    test_class, test_name, device, dtype, param_kwargs

                ):

                    result.extend(decorator.decorators)

            else:

                result.append(decorator)

        return result



    def supported_dtypes(self, device_type):

        if device_type == "privateuse1":

            device_type = torch._C._get_privateuse1_backend_name()

        device_type = torch.device(device_type).type

        if device_type == "cuda" and TEST_WITH_ROCM:

            device_type = "rocm"

        return self.dtypesIf.get(device_type, self.dtypes)



    def supported_backward_dtypes(self, device_type):

        if not self.supports_autograd:

            return set()



        if device_type == "privateuse1":

            device_type = torch._C._get_privateuse1_backend_name()

        device_type = torch.device(device_type).type

        backward_dtypes = None

        if device_type == "cuda":

            backward_dtypes = (

                self.backward_dtypesIfROCM

                if TEST_WITH_ROCM

                else self.backward_dtypesIfCUDA

            )

        elif device_type == "hpu":

            backward_dtypes = self.backward_dtypesIfHpu

        else:

            backward_dtypes = self.backward_dtypes



        allowed_backward_dtypes = floating_and_complex_types_and(

            torch.bfloat16, torch.float16, torch.complex32

        )

        return set(allowed_backward_dtypes).intersection(backward_dtypes)



    def supports_dtype(self, dtype, device_type) -> bool:

        return dtype in self.supported_dtypes(device_type)



    @property

    def full_name(self):

        

        variant = "." + self.variant_test_name if self.variant_test_name else ""

                                                                                             

        return f"{self.name}{variant}"



    @property

    def formatted_name(self):

        

        return self.full_name.replace(".", "_")





                                                                                          

                                                                                        

                                                                                            

                                 

@dataclass

class SampleRule(ABC):

                                                                                 

                                            

    op_match_fn: Callable[[str, OpInfo], bool] = None

                                                                                     

    sample_match_fn: Callable[[torch.device, SampleInput], bool] = None

                                            

    name: str = ""



    def __post_init__(self):

        if self.op_match_fn is None:

            raise ValueError("must have op_match_fn set to be useful")

        if self.sample_match_fn is None:

                                               

            self.sample_match_fn = lambda device, sample: True



                                                  

    @abstractmethod

    def type(self) -> str: ...



                                                                        

    @abstractmethod

    def get_context(self, test_case): ...





                              

@dataclass

class XFailRule(SampleRule):

                         

    error_type: TypeVar = Exception

                            

    error_msg: str = ".*"



    @property

    def type(self) -> str:

        return "xfail"



    def get_context(self, test_case):

        return test_case.assertRaisesRegex(

                                                                               

            (self.error_type, torch._dynamo.exc.BackendCompilerFailed),

            self.error_msg,

        )





                             

@dataclass

class SkipRule(SampleRule):

    @property

    def type(self):

        return "skip"



    def get_context(self, test_case):

        @contextlib.contextmanager

        def skipcontext(test_case=test_case):

            test_case.skipTest("Skipped!")

            yield



        return skipcontext()





                                                                                   

                                                                                  

                                                                     

class sample_skips_and_xfails:

    def __init__(self, rules):

        self.rules = rules



    def __call__(self, fn):

        rules = getattr(fn, "sample_skips_and_xfails", None)

        if rules is not None:

            raise RuntimeError("Multiple sets of sample_skips_and_xfails defined")



        fn.sample_skips_and_xfails = self.rules

        return fn





def _generate_reduction_inputs(device, dtype, requires_grad, **kwargs):

    

    yield make_tensor([], dtype=dtype, device=device, requires_grad=requires_grad)

    yield make_tensor([2], dtype=dtype, device=device, requires_grad=requires_grad)

    yield make_tensor([3, 5], dtype=dtype, device=device, requires_grad=requires_grad)

    yield make_tensor(

        [3, 2, 1, 2], dtype=dtype, device=device, requires_grad=requires_grad

    )





def _generate_reduction_kwargs(ndim, supports_multiple_dims=True):

    



                                  

    yield {}



                                                   

    yield {"dim": 0, "keepdim": True}

    yield {"dim": -1, "keepdim": False}



                                    

    if ndim > 2:

        yield {"dim": ndim // 2, "keepdim": True}



    if supports_multiple_dims:

                                      

        yield {"dim": tuple(range(ndim)), "keepdim": False}



                                                      

        if ndim > 1:

            yield {"dim": (0, -1), "keepdim": True}



                                                                      

        if ndim > 3:

            yield {"dim": tuple(range(1, ndim, 2)), "keepdim": False}





def sample_inputs_reduction(op_info, device, dtype, requires_grad, **kwargs):

    



                                                                   

                                                                  

    supports_multiple_dims: bool = kwargs.get("supports_multiple_dims", True)



                                                                                   

                                                

    generate_args_kwargs = kwargs.get(

        "generate_args_kwargs", lambda *args, **kwargs: (yield (), {})

    )



    for t in _generate_reduction_inputs(device, dtype, requires_grad):

        for reduction_kwargs in _generate_reduction_kwargs(

            t.ndim, supports_multiple_dims

        ):

            for args, kwargs in generate_args_kwargs(t, **reduction_kwargs):

                kwargs.update(reduction_kwargs)

                yield SampleInput(

                    t.detach().requires_grad_(requires_grad), args=args, kwargs=kwargs

                )





                    

 

                                                                       

                                                                         

                                                               

 

                                                                          

                                                                          

                                                                               

                                                                             

                                                                               

 

                                                                               

                                                                               

                                                                           

class ReductionOpInfo(OpInfo):

    



    def __init__(

        self,

        name,

        *,

                                                            

        identity: Optional[Any] = None,

                                                               

                                                              

                                                               

        nan_policy: Optional[str] = None,

                                                                     

        supports_multiple_dims: bool = True,

                                                                          

        promotes_int_to_float: bool = False,

                                                                     

        promotes_int_to_int64: bool = False,

                                                                             

                                                                              

                                                                

        result_dtype: Optional[torch.dtype] = None,

                                                                       

        complex_to_real: bool = False,

                                                                         

                                                                               

                                                                                

                                                                  

        generate_args_kwargs: Callable = lambda t, dim=None, keepdim=False: (

            yield (

                (),

                {},

            )

        ),

                                            

        **kwargs,

    ):

        self._original_reduction_args = locals().copy()

        assert nan_policy in (None, "propagate", "omit")



                                              

        assert not (result_dtype and promotes_int_to_float)

        assert not (result_dtype and promotes_int_to_int64)

        assert not (result_dtype and complex_to_real)

        assert not (promotes_int_to_float and promotes_int_to_int64)



                                                                              

                                                                           

                                                                                

        def sample_inputs_func(*args, **kwargs):

            kwargs["supports_multiple_dims"] = supports_multiple_dims

            kwargs["generate_args_kwargs"] = generate_args_kwargs

            yield from sample_inputs_reduction(*args, **kwargs)



                                                               

        kwargs.setdefault("inplace_variant", None)

        kwargs.setdefault("sample_inputs_func", sample_inputs_func)

        super().__init__(name, promotes_int_to_float=promotes_int_to_float, **kwargs)



        self.identity = identity

        self.nan_policy = nan_policy

        self.supports_multiple_dims = supports_multiple_dims

        self.promotes_int_to_int64 = promotes_int_to_int64

        self.complex_to_real = complex_to_real

        self.result_dtype = result_dtype

        self.generate_args_kwargs = generate_args_kwargs





                                                                       

def _reference_inputs_elementwise_binary(

    op, device, dtype, requires_grad, exclude_zero, **kwargs

):

    yield from op.sample_inputs_func(op, device, dtype, requires_grad, **kwargs)

    yield from generate_elementwise_binary_tensors(

        op,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )

    if dtype is not torch.bool:

        yield from generate_elementwise_binary_small_value_tensors(

            op, device=device, dtype=dtype, requires_grad=requires_grad

        )

    if dtype not in (torch.bool, torch.uint8, torch.int8):

        yield from generate_elementwise_binary_large_value_tensors(

            op, device=device, dtype=dtype, requires_grad=requires_grad

        )

    yield from generate_elementwise_binary_broadcasting_tensors(

        op,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )

    yield from generate_elementwise_binary_with_scalar_samples(

        op, device=device, dtype=dtype, requires_grad=requires_grad

    )



    yield from generate_elementwise_binary_with_scalar_and_type_promotion_samples(

        op, device=device, dtype=dtype, requires_grad=requires_grad

    )



    if dtype.is_floating_point or dtype.is_complex:

        yield from generate_elementwise_binary_extremal_value_tensors(

            op, device=device, dtype=dtype, requires_grad=requires_grad

        )





                                                                                

                                                                             

def reference_inputs_elementwise_binary(op, device, dtype, requires_grad, **kwargs):

    if hasattr(op, "rhs_make_tensor_kwargs"):

        exclude_zero = op.rhs_make_tensor_kwargs.get("exclude_zero", False)



    gen = partial(

        _reference_inputs_elementwise_binary,

        op,

        device,

        dtype,

        requires_grad,

        exclude_zero,

        **kwargs,

    )



                             

    yield from gen()



                                  

    for sample in gen():

        yield sample.noncontiguous()



    yield from generate_elementwise_binary_noncontiguous_tensors(

        op,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )



    yield from generate_elementwise_binary_arbitrarily_strided_tensors(

        op,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )





                                                                                 

                                                                            

def make_error_inputs_elementwise_binary(error_inputs_func):

    def error_inputs_func_wrapper(op, device, **kwargs):

        if error_inputs_func is not None:

            yield from error_inputs_func(op, device, **kwargs)



        if not op.supports_rhs_python_scalar:

            si = SampleInput(torch.tensor((1, 2, 3), device=device), args=(2,))

            yield ErrorInput(si, error_type=Exception, error_regex="")



        if not op.supports_one_python_scalar:

            si = SampleInput(2, args=(torch.tensor((1, 2, 3), device=device),))

            yield ErrorInput(si, error_type=Exception, error_regex="")



        if (

            not kwargs.get("skip_two_python_scalars", False)

            and not op.supports_two_python_scalars

        ):

            si = SampleInput(2, args=(3,))

            yield ErrorInput(si, error_type=Exception, error_regex="")



    return error_inputs_func_wrapper





                                                                                   





                                                                            

                                 

 

                                                                          

                                                                                  

                                                                 

 

                                                          

                                                                        

                      

def generate_elementwise_binary_tensors(

    op, *, device, dtype, requires_grad=False, exclude_zero=False

):

    shapes = (

                                  

        (0,),

        (1, 0, 3),

                                  

        (),

                         

        (20,),

                          

        (812,),

                         

        (1029, 917),

    )



    make_arg = partial(

        make_tensor,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )

    for shape in shapes:

        lhs = make_arg(shape, **op.lhs_make_tensor_kwargs)

        rhs = make_arg(shape, **op.rhs_make_tensor_kwargs)

        yield SampleInput(

            lhs, args=(rhs,), kwargs=op.sample_kwargs(device, dtype, lhs)[0]

        )





def generate_elementwise_binary_arbitrarily_strided_tensors(

    op, *, device, dtype, requires_grad=False, exclude_zero=False

):

                            

    strided_cases = (

        ((5, 6, 2), (1, 1, 7), 2),

        ((5, 5, 4), (1, 1, 7), 2),

        ((5, 5, 2), (4, 5, 7), 3),

        ((5, 5, 2), (5, 5, 7), 3),

        ((5, 5, 2), (5, 5, 5), 3),

        ((9, 5, 2), (0, 1, 7), 3),

    )



    make_arg = partial(

        make_tensor,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )

    for shape, strides, offset in strided_cases:

        a = make_arg(

            500,

        ).as_strided(shape, strides, offset)

        b = make_arg(shape)

        yield SampleInput(a, args=(b,), kwargs=op.sample_kwargs(device, dtype, a)[0])





                                                                                     

                        

 

                                                                                   

def generate_elementwise_binary_small_value_tensors(

    op, *, device, dtype, requires_grad=False, exclude_zero=None

):

    if exclude_zero is None:

        if hasattr(op, "rhs_make_tensor_kwargs"):

            exclude_zero = op.rhs_make_tensor_kwargs.get("exclude_zero", False)



                                

    _unsigned_int_vals = (0, 1, 55, 127, 128, 190, 210, 220, 254)

    _int_vals = (0, -1, 1, -55, 55, -127, 127, -128)

    _float_vals = (

        0.0,

        -0.0,

        -0.001,

        0.001,

        -0.25,

        0.25,

        -1.0,

        1.0,

        -math.pi / 2,

        math.pi / 2,

        -math.pi + 0.00001,

        math.pi - 0.00001,

        -math.pi,

        math.pi,

        -math.pi - 0.00001,

        math.pi + 0.00001,

    )



    l_vals = []

    r_vals = []



    if dtype.is_floating_point:

        prod = product(_float_vals, _float_vals)

    elif dtype.is_complex:

        complex_vals = product(_float_vals, _float_vals)

                                                                            

                                                                                          

        complex_vals = [complex(*x) for x in complex_vals]

        prod = product(complex_vals, complex_vals)

    elif dtype in (torch.int8, torch.int16, torch.int32, torch.int64):

        prod = product(_int_vals, _int_vals)

    elif dtype is torch.uint8:

        prod = product(_unsigned_int_vals, _unsigned_int_vals)

    else:

        raise ValueError("Unsupported dtype!")



    for l, r in prod:

        l_vals.append(l)

        if r == 0 and exclude_zero:

            r_vals.append(1)

        else:

            r_vals.append(r)



    lhs = torch.tensor(l_vals, device=device, dtype=dtype, requires_grad=requires_grad)

    rhs = torch.tensor(r_vals, device=device, dtype=dtype, requires_grad=requires_grad)



    yield SampleInput(lhs, args=(rhs,), kwargs=op.sample_kwargs(device, dtype, lhs)[0])





def generate_elementwise_binary_large_value_tensors(

    op, *, device, dtype, requires_grad=False

):

    _large_int_vals = (-1113, 1113, -10701, 10701)

    _large_float16_vals = (-501, 501, -1001.2, 1001.2, -13437.7, 13437.7)

    _large_float_vals = _large_float16_vals + (-4988429.2, 4988429.2, -1e20, 1e20)



    l_vals = []

    r_vals = []



    if dtype == torch.float16:

        prod = product(_large_float16_vals, _large_float16_vals)

    elif dtype.is_floating_point:

        prod = product(_large_float_vals, _large_float_vals)

    elif dtype.is_complex:

        complex_vals = product(_large_float_vals, _large_float_vals)

                                                                            

                                                                                          

        complex_vals = [complex(*x) for x in complex_vals]

        prod = product(complex_vals, complex_vals)

    elif dtype in (torch.int16, torch.int32, torch.int64):

        prod = product(_large_int_vals, _large_int_vals)

    else:

        raise ValueError("Unsupported dtype!")



    for l, r in prod:

        l_vals.append(l)

        r_vals.append(r)



    lhs = torch.tensor(l_vals, device=device, dtype=dtype, requires_grad=requires_grad)

    rhs = torch.tensor(r_vals, device=device, dtype=dtype, requires_grad=requires_grad)



    yield SampleInput(lhs, args=(rhs,), kwargs=op.sample_kwargs(device, dtype, lhs)[0])





def generate_elementwise_binary_extremal_value_tensors(

    op, *, device, dtype, requires_grad=False

):

    _float_extremals = (float("inf"), float("-inf"), float("nan"))



    l_vals = []

    r_vals = []



    if dtype.is_floating_point:

        prod = product(_float_extremals, _float_extremals)

    elif dtype.is_complex:

        complex_vals = product(_float_extremals, _float_extremals)

                                                                            

                                                                                          

        complex_vals = [complex(*x) for x in complex_vals]

        prod = product(complex_vals, complex_vals)

    else:

        raise ValueError("Unsupported dtype!")



    for l, r in prod:

        l_vals.append(l)

        r_vals.append(r)



    lhs = torch.tensor(l_vals, device=device, dtype=dtype, requires_grad=requires_grad)

    rhs = torch.tensor(r_vals, device=device, dtype=dtype, requires_grad=requires_grad)



    yield SampleInput(lhs, args=(rhs,), kwargs=op.sample_kwargs(device, dtype, lhs)[0])



                                   

    nan = (

        float("nan") if dtype.is_floating_point else complex(float("nan"), float("nan"))

    )

    lhs = make_tensor(

        (128, 128), device=device, dtype=dtype, requires_grad=requires_grad

    )

    lhs.view(-1)[::3] = nan

    rhs = make_tensor(

        (128, 128), device=device, dtype=dtype, requires_grad=requires_grad

    )

    rhs.view(-1)[::3] = nan



    yield SampleInput(lhs, args=(rhs,), kwargs=op.sample_kwargs(device, dtype, lhs)[0])





                                                                           

                        

def generate_elementwise_binary_broadcasting_tensors(

    op, *, device, dtype, requires_grad=False, exclude_zero=False

):

    shapes = (

        ((1,), ()),

        ((2,), ()),

        ((1,), (2,)),

        ((2, 1), (2,)),

        ((1, 2), (2,)),

        ((3, 2), (2,)),

        ((1, 3, 2), (2,)),

        ((1, 3, 2), (3, 2)),

        ((3, 1, 2), (3, 2)),

        ((2, 3, 2), ()),

        ((3, 1, 2), (1, 3, 2)),

    )



    make_arg = partial(

        make_tensor,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )

    for shape, noncontiguous in product(shapes, [True, False]):

        shape_lhs, shape_rhs = shape

        lhs = make_arg(

            shape_lhs, noncontiguous=noncontiguous, **op.lhs_make_tensor_kwargs

        )

        rhs = make_arg(

            shape_rhs, noncontiguous=noncontiguous, **op.rhs_make_tensor_kwargs

        )



        yield SampleInput(

            lhs,

            args=(rhs,),

            broadcasts_input=True,

            kwargs=op.sample_kwargs(device, dtype, lhs)[0],

        )





                                                                

def generate_elementwise_binary_with_scalar_samples(

    op, *, device, dtype, requires_grad=False

):

    make_arg = partial(

        make_tensor, device=device, dtype=dtype, requires_grad=requires_grad

    )



    shapes = ((), (3,), (5, 3), (0, 1, 3), (1, 5))

    if op.supports_rhs_python_scalar:

        for shape in shapes:

            lhs = make_arg(shape, **op.lhs_make_tensor_kwargs)

            rhs = make_arg(shape, **op.rhs_make_tensor_kwargs)

            lhs_scalar = make_arg((), **op.lhs_make_tensor_kwargs).item()

            rhs_scalar = make_arg((), **op.rhs_make_tensor_kwargs).item()



            yield SampleInput(

                lhs, args=(rhs_scalar,), kwargs=op.sample_kwargs(device, dtype, lhs)[0]

            )



                                 

        if op.supports_one_python_scalar:

            yield SampleInput(

                lhs_scalar,

                args=(rhs,),

                kwargs=op.sample_kwargs(device, dtype, lhs_scalar)[0],

            )



    if op.supports_two_python_scalars:

        lhs_scalar = make_arg((), **op.lhs_make_tensor_kwargs).item()

        rhs_scalar = make_arg((), **op.rhs_make_tensor_kwargs).item()



        yield SampleInput(

            lhs_scalar,

            args=(rhs_scalar,),

            kwargs=op.sample_kwargs(device, dtype, lhs_scalar)[0],

        )





                                                                                                  

def generate_elementwise_binary_with_scalar_and_type_promotion_samples(

    op, *, device, dtype, requires_grad=False

):

                                                                                                                

    if op.name in (

        "eq",

        "ne",

        "gt",

        "ge",

        "lt",

        "le",

        "logical_and",

        "logical_or",

        "logical_xor",

    ):

        make_arg = partial(

            make_tensor, device=device, dtype=dtype, requires_grad=requires_grad

        )

        shape = (

            23,

        )                                                                                  

        values = (float("nan"), float("inf"), -float("inf"))

        scalar_tensors = tuple(torch.tensor(val) for val in values)

        if op.supports_rhs_python_scalar:

            lhs = make_arg(shape, **op.lhs_make_tensor_kwargs)

            rhs = make_arg(shape, **op.rhs_make_tensor_kwargs)

            for scalar in values + scalar_tensors:

                yield SampleInput(

                    lhs, args=(scalar,), kwargs=op.sample_kwargs(device, dtype, lhs)[0]

                )

                                         

                if op.supports_one_python_scalar:

                    yield SampleInput(

                        scalar,

                        args=(rhs,),

                        kwargs=op.sample_kwargs(device, dtype, scalar)[0],

                    )





                                                       

def generate_elementwise_binary_noncontiguous_tensors(

    op, *, device, dtype, requires_grad=False, exclude_zero=False

):

    make_arg = partial(

        make_tensor,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )



                           

    lhs = make_arg((1026,), noncontiguous=True, **op.lhs_make_tensor_kwargs)

    rhs = make_arg((1026,), noncontiguous=True, **op.rhs_make_tensor_kwargs)



    yield SampleInput(

        lhs.clone(), args=(rhs.clone(),), kwargs=op.sample_kwargs(device, dtype, lhs)[0]

    )

    yield SampleInput(

        lhs.contiguous(), args=(rhs,), kwargs=op.sample_kwargs(device, dtype, lhs)[0]

    )



                

    lhs = make_arg((789, 357), **op.lhs_make_tensor_kwargs)

    rhs = make_arg((789, 357), **op.rhs_make_tensor_kwargs)



    yield SampleInput(

        lhs.T, args=(rhs.T,), kwargs=op.sample_kwargs(device, dtype, lhs)[0]

    )



                        

    shapes = ((5, 7), (1024,))



    for shape in shapes:

        lhs = make_arg(shape, **op.lhs_make_tensor_kwargs)

        rhs = make_arg(shape, **op.rhs_make_tensor_kwargs)



        lhs_non_contig = torch.empty(shape + (2,), device=device, dtype=dtype)[..., 0]

        lhs_non_contig.copy_(lhs)



        rhs_non_contig = torch.empty(shape + (2,), device=device, dtype=dtype)[..., 0]

        rhs_non_contig.copy_(rhs)



        yield SampleInput(

            lhs_non_contig.clone(),

            args=(rhs_non_contig.clone(),),

            kwargs=op.sample_kwargs(device, dtype, lhs)[0],

        )

        yield SampleInput(

            lhs_non_contig.contiguous(),

            args=(rhs_non_contig,),

            kwargs=op.sample_kwargs(device, dtype, lhs)[0],

        )



                           

    shape = (2, 2, 1, 2)

    lhs = make_arg(shape, **op.lhs_make_tensor_kwargs)

    rhs = make_arg(shape, **op.rhs_make_tensor_kwargs)



    lhs_non_contig = lhs[:, 1, ...]

    rhs_non_contig = rhs[:, 1, ...]



    yield SampleInput(

        lhs_non_contig.clone(),

        args=(rhs_non_contig.clone(),),

        kwargs=op.sample_kwargs(device, dtype, lhs)[0],

    )

    yield SampleInput(

        lhs_non_contig.contiguous(),

        args=(rhs_non_contig,),

        kwargs=op.sample_kwargs(device, dtype, lhs)[0],

    )



                      

    shapes = ((1, 3), (1, 7), (5, 7))



    for shape in shapes:

        lhs = make_arg(shape, **op.lhs_make_tensor_kwargs)

        rhs = make_arg(shape, **op.rhs_make_tensor_kwargs)



        lhs_non_contig = lhs.expand(3, -1, -1)

        rhs_non_contig = rhs.expand(3, -1, -1)



        yield SampleInput(

            lhs_non_contig,

            args=(rhs_non_contig,),

            kwargs=op.sample_kwargs(device, dtype, lhs)[0],

        )





                                                          

def sample_inputs_elementwise_binary(op, device, dtype, requires_grad, **kwargs):

    _M = S if kwargs.get("small_inputs_only", False) else M

    _S = XS if kwargs.get("small_inputs_only", False) else S



    if hasattr(op, "rhs_make_tensor_kwargs"):

        exclude_zero = op.rhs_make_tensor_kwargs.get("exclude_zero", False)



    make_arg = partial(

        make_tensor,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

        exclude_zero=exclude_zero,

    )



    shapes = (

        ((), ()),

        ((_S,), ()),

        ((_S, 1), (_S,)),

        ((_M, _S), ()),

        ((_S, _M, _S), (_M, _S)),

        ((_S, _M, _S), (_S, _M, _S)),

        ((_M, 1, _S), (_M, _S)),

        ((_M, 1, _S), (1, _M, _S)),

        ((0, 1, XS), (0, _M, XS)),

    )



    for shape_lhs, shape_rhs in shapes:

        lhs = make_arg(shape_lhs, **op.lhs_make_tensor_kwargs)

        rhs = make_arg(shape_rhs, **op.rhs_make_tensor_kwargs)

        broadcasts_input = shape_lhs != torch.broadcast_shapes(shape_lhs, shape_rhs)



        yield SampleInput(

            lhs,

            args=(rhs,),

            kwargs=op.sample_kwargs(device, dtype, lhs)[0],

            broadcasts_input=broadcasts_input,

        )





                                                                          

                                   

class BinaryUfuncInfo(OpInfo):

    



    def __init__(

        self,

        name,

        *,

        sample_inputs_func=sample_inputs_elementwise_binary,

        reference_inputs_func=reference_inputs_elementwise_binary,

        sample_kwargs=lambda device, dtype, input: ({}, {}),

        error_inputs_func=None,

        lhs_make_tensor_kwargs=None,

        rhs_make_tensor_kwargs=None,

        always_returns_bool=False,                                                     

        supports_rhs_python_scalar=True,                                                      

        supports_one_python_scalar=False,                                                                          

        supports_two_python_scalars=False,                                                      

        **kwargs,

    ):

        self._original_binary_ufunc_args = locals().copy()



                                                                                 

                                                                               

                                                                       

        common_skips = (

            DecorateInfo(

                unittest.skip("Skipping redundant test."),

                "TestCommon",

                "test_numpy_refs",

            ),

        )

        kwargs["skips"] = kwargs.get("skips", ()) + common_skips

        super().__init__(

            name,

            sample_inputs_func=sample_inputs_func,

            reference_inputs_func=reference_inputs_func,

            error_inputs_func=make_error_inputs_elementwise_binary(error_inputs_func),

            **kwargs,

        )



        self.sample_kwargs = sample_kwargs



                                                                                                                     

        if lhs_make_tensor_kwargs is None:

            lhs_make_tensor_kwargs = {}

        self.lhs_make_tensor_kwargs = lhs_make_tensor_kwargs



        if rhs_make_tensor_kwargs is None:

            rhs_make_tensor_kwargs = {}

        self.rhs_make_tensor_kwargs = rhs_make_tensor_kwargs



        self.always_returns_bool = always_returns_bool

        self.supports_rhs_python_scalar = supports_rhs_python_scalar

        self.supports_one_python_scalar = supports_one_python_scalar

        self.supports_two_python_scalars = supports_two_python_scalars



        if self.supports_two_python_scalars:

            self.supports_one_python_scalar = True



        if self.supports_one_python_scalar:

            assert supports_rhs_python_scalar, (

                "Can't support lhs and rhs Python scalars but not rhs scalars!"

            )





                                                                                  

def sample_inputs_elementwise_unary(

    op_info, device, dtype, requires_grad, op_kwargs=None, **kwargs

):

    if not op_kwargs:

        op_kwargs = {}



    _L = S if kwargs.get("small_inputs_only", False) else L



    low, high = op_info.domain

    is_floating = dtype.is_floating_point or dtype.is_complex

    low = low if low is None or not is_floating else low + op_info._domain_eps

    high = high if high is None or not is_floating else high - op_info._domain_eps

    if (

        op_info.supports_sparse_csr

        or op_info.supports_sparse_csc

        or op_info.supports_sparse_bsr

        or op_info.supports_sparse_bsc

    ):

                                                          

        yield SampleInput(

            make_tensor(

                (_L, _L),

                device=device,

                dtype=dtype,

                low=low,

                high=high,

                requires_grad=requires_grad,

            ),

            kwargs=op_kwargs,

        )

    else:

                                                

        for shape in ((_L,), (1, 0, 3), ()):

            yield SampleInput(

                make_tensor(

                    shape,

                    device=device,

                    dtype=dtype,

                    low=low,

                    high=high,

                    requires_grad=requires_grad,

                ),

                kwargs=op_kwargs,

            )





                                                                              

                                                       

def _replace_values_in_tensor(tensor, condition, safe_value):

    mask = condition(tensor)

    tensor.masked_fill_(mask, safe_value)





                                                               

def _make_unary_elementwise_tensor(shape, *, op, dtype, **kwargs):

    low, high = op.domain

    is_floating = dtype.is_floating_point or dtype.is_complex

    low = low if low is None or not is_floating else low + op._domain_eps

    high = high if high is None or not is_floating else high - op._domain_eps



    a = make_tensor(shape, low=low, high=high, dtype=dtype, **kwargs)



    if op.reference_numerics_filter is not None and dtype is not torch.bool:

        condition, safe_value = op.reference_numerics_filter

        _replace_values_in_tensor(a, condition, safe_value)



    return a





                                                         

                                  

def _filter_unary_elementwise_tensor(a, *, op):

                                        

    if a.dtype is torch.bool:

        return a



    low, high = op.domain

    is_floating = a.dtype.is_floating_point or a.dtype.is_complex

    low = low if low is None or not is_floating else low + op._domain_eps

    high = high if high is None or not is_floating else high - op._domain_eps



    if a.dtype is torch.uint8 and low is not None:

        low = max(low, 0)



    if not a.dtype.is_floating_point and not a.dtype.is_complex:

        low = math.ceil(low) if low is not None else None

        high = math.floor(high) if high is not None else None



    if op.reference_numerics_filter is not None:

        condition, safe_value = op.reference_numerics_filter

        _replace_values_in_tensor(a, condition, safe_value)



    if low is not None or high is not None:

        if a.dtype.is_complex:

            a.real.clamp_(low, high)

            a.imag.clamp_(low, high)

        else:

            a.clamp_(min=low, max=high)



    return a





def generate_elementwise_unary_tensors(op, *, device, dtype, requires_grad, **kwargs):

                        

    if dtype is torch.bool:

        tensors = (

            torch.empty(0, device=device, dtype=torch.bool),

            torch.tensor(True, device=device),

            torch.tensor(False, device=device),

            torch.tensor((True, False), device=device),

            make_tensor((812,), device=device, dtype=dtype),

            make_tensor((1029, 917), device=device, dtype=dtype),

        )

        for a in tensors:

            yield SampleInput(a, kwargs=op.sample_kwargs(device, dtype, a)[0])



    shapes = (

        (1029, 917),

        (812,),

                     

        (0,),

        (0, 3, 3),

        (1, 0, 5),

        (6, 0, 0, 0),

        (3, 0, 1, 0),

    )



    make_arg = partial(

        _make_unary_elementwise_tensor,

        op=op,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

    )

    for shape in shapes:

        a = make_arg(shape)

        yield SampleInput(a, kwargs=op.sample_kwargs(device, dtype, a)[0])





def generate_elementwise_unary_small_value_tensors(

    op, *, device, dtype, requires_grad=False

):

    for sample in generate_elementwise_binary_small_value_tensors(

        op, device=device, dtype=dtype, requires_grad=requires_grad

    ):

        a = _filter_unary_elementwise_tensor(sample.input, op=op)

        yield SampleInput(a, kwargs=op.sample_kwargs(device, dtype, a)[0])





def generate_elementwise_unary_large_value_tensors(

    op, *, device, dtype, requires_grad=False

):

    for sample in generate_elementwise_binary_large_value_tensors(

        op, device=device, dtype=dtype, requires_grad=requires_grad

    ):

        a = _filter_unary_elementwise_tensor(sample.input, op=op)

        yield SampleInput(sample.input, kwargs=op.sample_kwargs(device, dtype, a)[0])





def generate_elementwise_unary_extremal_value_tensors(

    op, *, device, dtype, requires_grad=False

):

    for sample in generate_elementwise_binary_extremal_value_tensors(

        op, device=device, dtype=dtype, requires_grad=requires_grad

    ):

        yield SampleInput(

            sample.input, kwargs=op.sample_kwargs(device, dtype, sample.input)[0]

        )





def generate_elementwise_unary_noncontiguous_tensors(

    op, *, device, dtype, requires_grad=False

):

    make_arg = partial(

        _make_unary_elementwise_tensor,

        op=op,

        device=device,

        dtype=dtype,

        requires_grad=requires_grad,

    )



                           

    t = make_arg((1026,), noncontiguous=True)

    yield SampleInput(t, kwargs=op.sample_kwargs(device, dtype, t)[0])



                

    t = make_arg((1024, 1024)).T

    yield SampleInput(t, kwargs=op.sample_kwargs(device, dtype, t)[0])



                      

    shapes = ((1, 3), (1, 7), (5, 7))



    for shape in shapes:

        t = make_arg(shape)

        t_non_contig = t.expand(3, -1, -1)

        yield SampleInput(

            t_non_contig, kwargs=op.sample_kwargs(device, dtype, t_non_contig)[0]

        )





def generate_elementwise_unary_arbitrarily_strided_tensors(

    op, *, device, dtype, requires_grad=False

):

                            

    strided_cases = (

        ((5, 6, 2), (1, 1, 7), 2),

        ((5, 5, 4), (1, 1, 7), 2),

        ((5, 5, 2), (4, 5, 7), 3),

        ((5, 5, 2), (5, 5, 7), 3),

        ((5, 5, 2), (5, 5, 5), 3),

        ((9, 5, 2), (0, 1, 7), 3),

    )



    make_arg = partial(

        make_tensor, device=device, dtype=dtype, requires_grad=requires_grad

    )

    for shape, strides, offset in strided_cases:

        a = make_arg(

            500,

        ).as_strided(shape, strides, offset)

        yield SampleInput(a, kwargs=op.sample_kwargs(device, dtype, a)[0])





                                                          

                                                                                                

def _reference_inputs_elementwise_unary(op, device, dtype, requires_grad, **kwargs):

    yield from op.sample_inputs_func(op, device, dtype, requires_grad, **kwargs)



    yield from generate_elementwise_unary_tensors(

        op, device=device, dtype=dtype, requires_grad=requires_grad, **kwargs

    )



    if dtype is not torch.bool:

        yield from generate_elementwise_unary_small_value_tensors(

            op, device=device, dtype=dtype, requires_grad=requires_grad, **kwargs

        )

    if dtype not in (torch.bool, torch.uint8, torch.int8) and (

        op.handles_large_floats

        or (not dtype.is_floating_point and not dtype.is_complex)

    ):

        yield from generate_elementwise_unary_large_value_tensors(

            op, device=device, dtype=dtype, requires_grad=requires_grad, **kwargs

        )



    if dtype.is_floating_point or (

        op.handles_complex_extremal_values and dtype.is_complex

    ):

        yield from generate_elementwise_unary_extremal_value_tensors(

            op, device=device, dtype=dtype, requires_grad=requires_grad, **kwargs

        )





def reference_inputs_elementwise_unary(op, device, dtype, requires_grad, **kwargs):

    gen = partial(

        _reference_inputs_elementwise_unary, op, device, dtype, requires_grad, **kwargs

    )



                             

    yield from gen()



                                  

    for sample in gen():

        yield sample.noncontiguous()



    yield from generate_elementwise_unary_noncontiguous_tensors(

        op, device=device, dtype=dtype, requires_grad=requires_grad, **kwargs

    )



    yield from generate_elementwise_unary_arbitrarily_strided_tensors(

        op, device=device, dtype=dtype, requires_grad=requires_grad, **kwargs

    )





                                                                              

                                         

class UnaryUfuncInfo(OpInfo):

    



    def __init__(

        self,

        name,                                   

        *,

        dtypes=floating_types(),

        domain=(None, None),                                          

        handles_complex_extremal_values=True,                                                                   

        handles_large_floats=True,                                                                   

        supports_complex_to_float=False,                                                                          

        sample_inputs_func=sample_inputs_elementwise_unary,

        reference_inputs_func=reference_inputs_elementwise_unary,

        sample_kwargs=lambda device, dtype, input: ({}, {}),

        reference_numerics_filter=None,                                                                                           

        **kwargs,

    ):

        self._original_unary_ufunc_args = locals().copy()



        super().__init__(

            name,

            dtypes=dtypes,

            sample_inputs_func=sample_inputs_func,

            reference_inputs_func=reference_inputs_func,

            **kwargs,

        )

        self.domain = domain

        self.handles_complex_extremal_values = handles_complex_extremal_values

        self.handles_large_floats = handles_large_floats

        self.supports_complex_to_float = supports_complex_to_float

        self.reference_numerics_filter = reference_numerics_filter



                                                                               

                                                                     

                                                                 

                                                          

                                                                    

                                                                     

        self.sample_kwargs = sample_kwargs



                                                                      

                                        

        self._domain_eps = 1e-5





def sample_inputs_spectral_ops(self, device, dtype, requires_grad=False, **kwargs):

    is_fp16_or_chalf = dtype == torch.complex32 or dtype == torch.half

    if not is_fp16_or_chalf:

        nd_tensor = partial(

            make_tensor,

            (S, S + 1, S + 2),

            device=device,

            dtype=dtype,

            requires_grad=requires_grad,

        )

        oned_tensor = partial(

            make_tensor, (31,), device=device, dtype=dtype, requires_grad=requires_grad

        )

    else:

                                                                        

                                                                               

                                                                                                      

        low = None

        high = None

        if self.name in ["fft.hfft", "fft.irfft", "_refs.fft.hfft", "_refs.fft.irfft"]:

            shapes = ((2, 9, 9), (33,))

        elif self.name in [

            "fft.hfft2",

            "fft.irfft2",

            "_refs.fft.hfft2",

            "_refs.fft.irfft2",

        ]:

            shapes = ((2, 8, 9), (33,))

        elif self.name in [

            "fft.hfftn",

            "fft.irfftn",

            "_refs.fft.hfftn",

            "_refs.fft.irfftn",

        ]:

            shapes = ((2, 2, 33), (33,))

                                                                                                    

                                                                

            low = -1.0

            high = 1.0

        else:

            shapes = ((2, 8, 16), (32,))

        nd_tensor = partial(

            make_tensor,

            shapes[0],

            device=device,

            low=low,

            high=high,

            dtype=dtype,

            requires_grad=requires_grad,

        )

        oned_tensor = partial(

            make_tensor,

            shapes[1],

            device=device,

            low=low,

            high=high,

            dtype=dtype,

            requires_grad=requires_grad,

        )



    if self.ndimensional == SpectralFuncType.ND:

        yield SampleInput(

            nd_tensor(),

            s=(3, 10) if not is_fp16_or_chalf else (4, 8),

            dim=(1, 2),

            norm="ortho",

        )

        yield SampleInput(nd_tensor(), norm="ortho")

        yield SampleInput(nd_tensor(), s=(8,))

        yield SampleInput(oned_tensor())

        yield from (SampleInput(nd_tensor(), dim=dim) for dim in [-1, -2, -3, (0, -1)])

    elif self.ndimensional == SpectralFuncType.TwoD:

        yield SampleInput(

            nd_tensor(),

            s=(3, 10) if not is_fp16_or_chalf else (4, 8),

            dim=(1, 2),

            norm="ortho",

        )

        yield SampleInput(nd_tensor(), norm="ortho")

        yield SampleInput(nd_tensor(), s=(6, 8) if not is_fp16_or_chalf else (4, 8))

        yield SampleInput(nd_tensor(), dim=0)

        yield SampleInput(nd_tensor(), dim=(0, -1))

        yield SampleInput(nd_tensor(), dim=(-3, -2, -1))

    else:

        yield SampleInput(

            nd_tensor(),

            n=10 if not is_fp16_or_chalf else 8,

            dim=1,

            norm="ortho",

        )

        yield SampleInput(nd_tensor(), norm="ortho")

        yield SampleInput(nd_tensor(), n=7 if not is_fp16_or_chalf else 8)

        yield SampleInput(oned_tensor())

        yield from (SampleInput(nd_tensor(), dim=dim) for dim in [-1, -2, -3])





SpectralFuncType = Enum("SpectralFuncType", ("OneD", "TwoD", "ND"))





                                                          

class SpectralFuncInfo(OpInfo):

    



    def __init__(

        self,

        name,                                   

        *,

        ref=None,                                                           

        dtypes=floating_and_complex_types(),

        ndimensional: SpectralFuncType,

        sample_inputs_func=sample_inputs_spectral_ops,

        decorators=None,

        **kwargs,

    ):

        self._original_spectral_func_args = dict(locals()).copy()

        self._original_spectral_func_args.update(kwargs)



        decorators = list(decorators) if decorators is not None else []

        decorators += [

            skipCPUIfNoFFT,

            DecorateInfo(

                toleranceOverride({torch.chalf: tol(4e-2, 4e-2)}),

                "TestCommon",

                "test_complex_half_reference_testing",

            ),

        ]



        super().__init__(

            name=name,

            dtypes=dtypes,

            decorators=decorators,

            sample_inputs_func=sample_inputs_func,

            **kwargs,

        )

        self.ref = ref

        self.ndimensional = ndimensional





class ShapeFuncInfo(OpInfo):

    



    def __init__(

        self,

        name,                                   

        *,

        ref,                        

        dtypes=floating_types(),

        dtypesIfCUDA=None,

        dtypesIfROCM=None,

        dtypesIfXPU=None,

        sample_inputs_func=None,

        **kwargs,

    ):

        super().__init__(

            name,

            dtypes=dtypes,

            dtypesIfCUDA=dtypesIfCUDA,

            dtypesIfROCM=dtypesIfROCM,

            dtypesIfXPU=dtypesIfXPU,

            sample_inputs_func=sample_inputs_func,

            **kwargs,

        )

        self.ref = ref





def sample_inputs_foreach(

    self,

    device,

    dtype,

    N,

    *,

    noncontiguous=False,

    same_size=False,

    low=None,

    high=None,

                                          

    zero_size: bool,

    requires_grad: bool,

                                                                               

    intersperse_empty_tensors: bool = False,

):

    if zero_size:

        return [torch.empty(0, dtype=dtype, device=device) for _ in range(N)]

    if same_size:

        return [

            make_tensor(

                (N, N),

                dtype=dtype,

                device=device,

                noncontiguous=noncontiguous,

                low=low,

                high=high,

                requires_grad=requires_grad,

            )

            for _ in range(N)

        ]

    else:

                                                                                        

        return [

            torch.empty(0, dtype=dtype, device=device, requires_grad=requires_grad)

            if (i % 3 == 0 or i >= N - 2) and intersperse_empty_tensors

            else make_tensor(

                (N - i, N - i),

                dtype=dtype,

                device=device,

                noncontiguous=noncontiguous,

                low=low,

                high=high,

                requires_grad=requires_grad,

            )

            for i in range(N)

        ]





def get_foreach_method_names(name):

                                          

    op_name = "_foreach_" + name

    inplace_op_name = op_name + "_"



    op = getattr(torch, op_name, None)

    inplace_op = getattr(torch, inplace_op_name, None)



    ref = getattr(torch, name, None)

    ref_inplace = getattr(torch.Tensor, name + "_", None)

    return op, inplace_op, ref, ref_inplace





@dataclass

class ForeachFuncInfo(OpInfo):

    



    supports_alpha_param: bool = False

    supports_scalar_self_arg: bool = False

    backward_requires_result: bool = False



    def __post_init__(self):

        (

            foreach_method,

            foreach_method_inplace,

            torch_ref_method,

            torch_ref_inplace,

        ) = get_foreach_method_names(self.name)

        if not self.supports_out:

                                                                                          

                                                                                               

                                                                                               

                       

            assert foreach_method is None

            assert torch_ref_method is None

            foreach_method = foreach_method_inplace

            torch_ref_method = torch_ref_inplace



                                                                                          

                            

        supported_dtypes = get_all_dtypes(include_qint=False)

        if IS_FBCODE:

            supported_dtypes = [

                x for x in supported_dtypes if x is not torch.complex128

            ]

        self.dtypes = _dispatch_dtypes(supported_dtypes)



        self.op = foreach_method

        self.method_variant = foreach_method

        self.ref = torch_ref_method

        self.inplace_variant = foreach_method_inplace

        self.ref_inplace = torch_ref_inplace

        self.has_no_in_place = self.inplace_variant is None



        name = self.name

        self.name = f"_foreach_{name}"

        if name == "norm":

            self.ref = torch.linalg.vector_norm

        elif name == "minimum":

                                                                    

            self.ref = torch.clamp_max

            self.ref_inplace = torch.Tensor.clamp_max_

        elif name == "maximum":

                                                                    

            self.ref = torch.clamp_min

            self.ref_inplace = torch.Tensor.clamp_min_



                                                                           

        super().__post_init__()



    def sample_zero_size_inputs(self, device, dtype, requires_grad=False, **kwargs):

        if not hasattr(self.sample_inputs_func, "sample_zero_size_tensor_inputs"):

            return []

        return self.sample_inputs_func.sample_zero_size_tensor_inputs(

            self, device, dtype, requires_grad, **kwargs

        )





def gradcheck_wrapper_hermitian_input(op, input, *args, **kwargs):

    

    return op(input + input.mH, *args, **kwargs)





def gradcheck_wrapper_ctc_loss(op, input, *args, **kwargs):

    

                                                         

    return op(input.log_softmax(dim=2), *args, **kwargs)





def gradcheck_wrapper_triangular_input(op, *args, upper=False, idx=0, **kwargs):

    

    triangular_arg = args[idx].triu() if upper else args[idx].tril()

    return op(*args[:idx], triangular_arg, *args[idx + 1 :], upper, **kwargs)





def gradcheck_wrapper_triangular_input_real_positive_diagonal(

    op, *args, upper=False, idx=0, **kwargs

):

    

    arg = args[idx]

    arg_diag = arg.diagonal(0, -2, -1)

    arg_diag_embed = torch.diag_embed(arg_diag)

    id_diag_tensor = torch.ones_like(arg_diag)

    id_tensor = torch.diag_embed(id_diag_tensor)

                                   

    new_arg = arg - arg_diag_embed + id_tensor

    return gradcheck_wrapper_triangular_input(

        op, *args[:idx], new_arg, *args[idx + 1 :], upper=upper, idx=idx, **kwargs

    )





def gradcheck_wrapper_masked_operation(op, input, *args, **kwargs):

    

    output = op(input, *args, **kwargs)

    mask = kwargs.get("mask")

    if mask is not None:

        output_mask = torch.masked._output_mask(op, input, *args, **kwargs)

        output = torch.where(output_mask, output, output.new_zeros([]))

    return output





def gradcheck_wrapper_masked_pointwise_operation(op, input, *args, **kwargs):

    

    output = op(input, *args, **kwargs)

    input_mask = kwargs.get("input_mask")

    other_mask = kwargs.get("other_mask")

    if input_mask is not None and other_mask is not None:

        combined_mask = torch.logical_and(input_mask, other_mask)

        new_kwargs = dict(mask=combined_mask, **kwargs)

        output_mask = torch.masked._input_mask(input, *args, **new_kwargs)

        output = torch.where(output_mask, output, output.new_zeros([]))

    return output





def clone_sample(sample, **kwargs):

    



    def clone_tensor(t):

        if isinstance(t, torch.Tensor):

            return t.detach().clone().requires_grad_(t.requires_grad)

        else:

            return t



    sample_kwargs = kwargs if kwargs else sample.kwargs



    return SampleInput(

        clone_tensor(sample.input),

        args=tuple(map(clone_tensor, sample.args)),

        kwargs={k: clone_tensor(v) for k, v in sample_kwargs.items()},

    )

