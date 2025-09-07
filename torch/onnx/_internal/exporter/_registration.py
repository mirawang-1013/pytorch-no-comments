



                                                                     

                                                                                        

                                                                                                           

                                                                                       

                                                                 



                          

from __future__ import annotations



import dataclasses

import importlib.util

import logging

import math

import operator

import types

from typing import Callable, Literal, Union

from typing_extensions import TypeAlias



import torch

import torch._ops

from torch.onnx._internal._lazy_import import onnxscript, onnxscript_apis

from torch.onnx._internal.exporter import _constants, _schemas

from torch.onnx._internal.exporter._torchlib import _torchlib_registry





TorchOp: TypeAlias = Union[torch._ops.OpOverload, types.BuiltinFunctionType, Callable]



logger = logging.getLogger(__name__)





@dataclasses.dataclass

class OnnxDecompMeta:

    



    onnx_function: Callable

    fx_target: TorchOp

    signature: _schemas.OpSignature | None

    is_custom: bool = False

    is_complex: bool = False

    opset_introduced: int = 18

    device: Literal["cuda", "cpu"] | str | None = None                

    skip_signature_inference: bool = False



    def __post_init__(self) -> None:

        if self.signature is None and not self.skip_signature_inference:

            try:

                if isinstance(self.onnx_function, onnxscript.OnnxFunction):

                    signature = _schemas.OpSignature.from_function(                              

                        self.onnx_function,

                        self.onnx_function.function_ir.domain,

                        self.onnx_function.name,

                        opset_version=self.onnx_function.opset.version,

                    )

                else:

                    signature = _schemas.OpSignature.from_function(

                        self.onnx_function, "__traced", self.onnx_function.__name__

                    )

            except Exception as e:

                                                                                      

                if not self.is_custom:

                    raise

                else:

                                                                                        

                                                                                    

                                                                                                 

                    logger.warning(

                        "Failed to infer the signature for function '%s' because '%s'"

                        "All nodes targeting `%s` will be dispatched to this function",

                        self.onnx_function,

                        e,

                        self.fx_target,

                    )

            else:

                self.signature = signature

                self.onnx_function._pt_onnx_signature = signature                              





def _get_overload(qualified_name: str) -> torch._ops.OpOverload | None:

    

                                                    

    namespace, opname_overload = qualified_name.split("::")

    op_name, *maybe_overload = opname_overload.split(".", 1)

    if namespace == "_operator":

                           

        return getattr(operator, op_name)

    if namespace == "math":

        return getattr(math, op_name)

    if namespace == "torchvision":

        if importlib.util.find_spec("torchvision") is None:

            logger.warning("torchvision is not installed. Skipping %s", qualified_name)

            return None

    try:

        op_packet = getattr(getattr(torch.ops, namespace), op_name)

        if maybe_overload:

            overload = maybe_overload[0]

        elif "default" in op_packet._overload_names or "" in op_packet._overload_names:

                                    

            overload = "default"

        else:

            logger.warning(

                "'%s' does not have a 'default' overload. This could be an error in specifying the op name. Ignoring.",

                qualified_name,

                stacklevel=1,

            )

            return None



        return getattr(op_packet, overload)                               

    except AttributeError:

        if qualified_name.endswith("getitem"):

                                                                                  

                                                              

            return None

        logger.info("'%s' is not found in this version of PyTorch.", qualified_name)

        return None

    except Exception:

        logger.exception("Failed to find torch op '%s'", qualified_name)

        return None





class ONNXRegistry:

    



    def __init__(self) -> None:

        

        self._opset_version = _constants.TORCHLIB_OPSET

        self.functions: dict[TorchOp | str, list[OnnxDecompMeta]] = {}



    @property

    def opset_version(self) -> int:

        

        return self._opset_version



    @classmethod

    def from_torchlib(cls, opset_version=_constants.TORCHLIB_OPSET) -> ONNXRegistry:

        

        registry = cls()

        registry._opset_version = opset_version

        for meta in _torchlib_registry.get_torchlib_ops():

            registry._register(meta.fx_target, meta)



                                                                             

        torchlib_ops = onnxscript_apis.get_torchlib_ops()



        for torchlib_meta in torchlib_ops:

            qualified_name = torchlib_meta.qualified_name

            overload_func = torchlib_meta.function

            try:

                                                                                     

                                                                               

                target = _get_overload(qualified_name)

                if target is None:

                    continue



                meta = OnnxDecompMeta(

                    onnx_function=overload_func,

                    fx_target=target,

                    signature=None,

                    is_custom=False,

                    is_complex=torchlib_meta.is_complex,

                )

                registry._register(target, meta)

            except Exception:

                logger.exception("Failed to register '%s'. Skipped", qualified_name)

                continue



        registry._cleanup_registry_based_on_opset_version()

        return registry



    def _register(

        self,

        target: TorchOp,

        onnx_decomposition: OnnxDecompMeta,

    ) -> None:

        

        target_or_name: str | TorchOp

        if isinstance(target, torch._ops.OpOverload):

                                                                                           

                                                         

            target_or_name = target.name()

        else:

            target_or_name = target

        if onnx_decomposition.is_custom:

            self.functions.setdefault(target_or_name, []).insert(0, onnx_decomposition)

        else:

            self.functions.setdefault(target_or_name, []).append(onnx_decomposition)



    def register_op(

        self,

        target: TorchOp,

        function: Callable,

        is_complex: bool = False,

    ) -> None:

        

        if isinstance(target, torch._ops.OpOverloadPacket):

            raise TypeError(

                f"Target '{target}' should be provided as an OpOverload instead of an "

                "OpOverloadPacket. You can get the default overload with "

                "<op>.default"

            )



        self._register(

            target,

            OnnxDecompMeta(

                onnx_function=function,

                fx_target=target,

                signature=None,

                is_custom=True,

                is_complex=is_complex,

            ),

        )



    def get_decomps(self, target: TorchOp) -> list[OnnxDecompMeta]:

        

        target_or_name: str | TorchOp

        if isinstance(target, torch._ops.OpOverload):

                                                                                           

                                                         

            target_or_name = target.name()

        else:

            target_or_name = target

        decomps = self.functions.get(target_or_name, [])

        return sorted(decomps, key=lambda x: x.is_custom, reverse=True)



    def is_registered(self, target: TorchOp) -> bool:

        

        return bool(self.get_decomps(target))



    def _cleanup_registry_based_on_opset_version(self) -> None:

        

        cleaned_functions = {}

        for target_or_name, decomps in self.functions.items():

                                                                                                

            decomps = [d for d in decomps if d.opset_introduced <= self.opset_version]



                                                                           

            if decomps:

                                                   

                max_opset = max(d.opset_introduced for d in decomps)



                                                                           

                cleaned_functions[target_or_name] = [

                    d for d in decomps if d.opset_introduced == max_opset

                ]



        self.functions = cleaned_functions



    def __repr__(self) -> str:

        return f"{self.__class__.__name__}(functions={self.functions})"

