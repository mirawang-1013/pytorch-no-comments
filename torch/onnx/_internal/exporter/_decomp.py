                          

from __future__ import annotations



import itertools

from typing import Callable, TYPE_CHECKING



import torch

import torch._ops





if TYPE_CHECKING:

    from torch.onnx._internal.exporter import _registration





def get_onnx_implemented_overloads(

    registry: _registration.ONNXRegistry,

) -> list[_registration.TorchOp]:

    

    registered_ops: list[_registration.TorchOp] = []

    for onnx_decomp_meta in registry.functions.values():

        assert len(onnx_decomp_meta) > 0

                                                              

                                  

        fx_target = onnx_decomp_meta[0].fx_target

        registered_ops.append(fx_target)

    return registered_ops





def create_onnx_friendly_decomposition_table(

    onnx_registered_ops: set[_registration.TorchOp],

) -> dict[_registration.TorchOp, Callable]:

    

    decomposition_table: dict[_registration.TorchOp, Callable] = {}



    for op_overload, decomp_fn in itertools.chain(

        torch.export.default_decompositions().items(),                              

        torch._decomp.decomposition_table.items(),                              

    ):

                                                                                                 

                            

                                                                                             

                                 

        if op_overload in onnx_registered_ops:

            continue

                                                    

        if not hasattr(op_overload, "_schema"):

            continue

                                                                 

                                                                     

                                             

        if op_overload in decomposition_table:

            continue

        decomposition_table[op_overload] = decomp_fn

    return decomposition_table

