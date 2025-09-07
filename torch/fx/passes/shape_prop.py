                     



import traceback

from typing import Any, NamedTuple, Optional



import torch

import torch.fx

from torch._dispatch.python import enable_python_dispatcher

from torch._guards import detect_fake_mode

from torch._prims_common import contiguous_for_memory_format_or_false

from torch._subclasses.meta_utils import is_sparse_any

from torch.fx._compatibility import compatibility

from torch.fx.node import map_aggregate, Node





__all__ = ["TensorMetadata", "ShapeProp"]





@compatibility(is_backward_compatible=True)

class TensorMetadata(NamedTuple):

                                                                    

                                              



                             

    shape: torch.Size

    dtype: torch.dtype

    requires_grad: bool

    stride: tuple[int, ...]

    memory_format: Optional[torch.memory_format]



                           

    is_quantized: bool

    qparams: dict[str, Any]





                                                                                              

                                                                                                     

                                                                                                  

                                  

def _extract_tensor_metadata(

    result: torch.Tensor, include_contiguity=True

) -> TensorMetadata:

    

    shape = result.shape

    dtype = result.dtype

    requires_grad = result.requires_grad

    stride = result.stride() if not is_sparse_any(result) else ()



    memory_format = None



    if include_contiguity and not is_sparse_any(result):

        memory_formats = {

            torch.contiguous_format,

            torch.channels_last,

            torch.channels_last_3d,

        }

        for query_format in memory_formats:

            if contiguous_for_memory_format_or_false(

                result, memory_format=query_format

            ):

                memory_format = query_format

                break



    is_quantized = result.is_quantized

    qparams: dict[str, Any] = {}

    if is_quantized:

        qscheme = result.qscheme()

        qparams["qscheme"] = qscheme

        if qscheme in {torch.per_tensor_affine, torch.per_tensor_symmetric}:

            qparams["scale"] = result.q_scale()                            

            qparams["zero_point"] = result.q_zero_point()                            

        elif qscheme in {

            torch.per_channel_affine,

            torch.per_channel_affine_float_qparams,

            torch.per_channel_symmetric,

        }:

                                                                              

                                                                         

                                             

            qparams["scale"] = result.q_per_channel_scales().tolist()                            

            qparams["zero_point"] = result.q_per_channel_zero_points().tolist()                            

            qparams["axis"] = result.q_per_channel_axis()                            



    return TensorMetadata(

        shape, dtype, requires_grad, stride, memory_format, is_quantized, qparams

    )





@compatibility(is_backward_compatible=True)

class ShapeProp(torch.fx.Interpreter):

    



    def __init__(self, gm, fake_mode=None):

        super().__init__(gm)

        if fake_mode is None:

            fake_mode = detect_fake_mode()

        if fake_mode is not None:

            from torch._dynamo.utils import deepcopy_to_fake_tensor



                   

                                                                                                    

                                                                                               

                                                                                         

             

                                                                                                

                                               

             

                                                                                           

            self.fake_module = deepcopy_to_fake_tensor(self.module, fake_mode)

            self.fake_mode = fake_mode

        else:

            self.fake_module = None

            self.fake_mode = None



        self.real_module = self.module



    def run_node(self, n: Node) -> Any:

        from torch.fx.experimental.symbolic_shapes import (

            compute_unbacked_bindings,

            rebind_unbacked,

        )



        try:

            if self.fake_module is not None:

                                                                             

                                           

                self.module = self.fake_module

            try:

                if self.fake_mode is not None:

                    with self.fake_mode, enable_python_dispatcher():

                        result = super().run_node(n)

                        rebind_unbacked(self.fake_mode.shape_env, n, result)

                else:

                    result = super().run_node(n)

            finally:

                self.module = self.real_module

        except Exception as e:

            traceback.print_exc()

            raise RuntimeError(

                f"ShapeProp error for: node={n.format_node()} with meta={n.meta}"

            ) from e



        found_tensor = False



        def extract_tensor_meta(obj):

            if isinstance(obj, torch.Tensor):

                nonlocal found_tensor

                found_tensor = True

                return _extract_tensor_metadata(obj)

            else:

                return obj



        meta = map_aggregate(result, extract_tensor_meta)

        if found_tensor:

            n.meta["tensor_meta"] = meta



        if self.fake_mode:

            if (shape_env := self.fake_mode.shape_env) and (

                symbol_to_path := compute_unbacked_bindings(shape_env, result)

            ):

                n.meta["unbacked_bindings"] = symbol_to_path



        n.meta["type"] = type(result)

        return result



    def propagate(self, *args):

        

        if self.fake_mode is not None:

            fake_args = [

                self.fake_mode.from_tensor(t) if isinstance(t, torch.Tensor) else t

                for t in args

            ]

        else:

            fake_args = args

        return super().run(*fake_args)

