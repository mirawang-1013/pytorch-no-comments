from __future__ import annotations



from typing import Any, Optional, TYPE_CHECKING



import torch

import torch._inductor.config

from torch._inductor import ir

from torch._inductor.virtualized import V





if TYPE_CHECKING:

    from collections.abc import Sequence



    import sympy





class KernelInputs:

    



    def __init__(self, input_nodes: list[Any]):

        

        self._input_nodes = input_nodes

        self._device_name: Optional[str] = None

        assert len(input_nodes) > 0, "Expected at least one input node"



    def nodes(self, reorder: Optional[Sequence[int]] = None) -> list[Any]:

        

        if reorder is None:

            return self._input_nodes

        assert len(self._input_nodes) == len(reorder), (

            f"Reorder length mismatch: {len(self._input_nodes)} vs {len(reorder)}"

        )

        return [self._input_nodes[i] for i in reorder]



    @property

    def device_type(self) -> Optional[str]:

        



        return ir.get_device_type(self._input_nodes[0])



    def device(self) -> torch.device:

        

        return self._input_nodes[0].get_device()



    def device_name(self) -> Optional[str]:

        

        if self._device_name is None:

            device = self.device()

            if self.device_type == "cuda":

                device_properties = torch.cuda.get_device_properties(device)

                self._device_name = device_properties.gcnArchName

        return self._device_name



    def shapes_symbolic(self) -> tuple[tuple[Any, ...], ...]:

        

        return tuple(node.get_size() for node in self._input_nodes)



    def shapes_hinted(self) -> tuple[tuple[int, ...], ...]:

        

        return tuple(

            V.graph.sizevars.size_hints(

                node.get_size(),

                fallback=torch._inductor.config.unbacked_symint_fallback,

            )

            for node in self._input_nodes

        )



    def strides_symbolic(self) -> tuple[tuple[sympy.Integer, ...], ...]:

        

        return tuple(node.get_stride() for node in self._input_nodes)



    def strides_hinted(self) -> tuple[tuple[int, ...], ...]:

        

        return tuple(

            V.graph.sizevars.size_hints(

                node.get_stride(),

                fallback=torch._inductor.config.unbacked_symint_fallback,

            )

            for node in self._input_nodes

        )



    def dtypes(self) -> tuple[torch.dtype, ...]:

        

        return tuple(node.get_dtype() for node in self._input_nodes)



    def dtype(self, idx: int = 0) -> torch.dtype:

        

        return self._input_nodes[idx].get_dtype()





class MMKernelInputs(KernelInputs):

    



    def __init__(self, input_nodes: list[Any], mat1_idx: int = -2, mat2_idx: int = -1):

        

        super().__init__(input_nodes)

                                                                           

                                                                               

                                            

        assert len(self._input_nodes) >= 2, "Expected at least 2 input nodes"



                                                      

        m1_idx, m2_idx = mat1_idx, mat2_idx

        if mat1_idx < 0:

            m1_idx += len(input_nodes)

        if mat2_idx < 0:

            m2_idx += len(input_nodes)



        assert 0 <= m1_idx < len(input_nodes), f"Invalid mat1_idx: {mat1_idx}"

        assert 0 <= m1_idx < len(input_nodes), f"Invalid mat2_idx: {mat2_idx}"



        self._mat1_idx = mat1_idx

        self._mat2_idx = mat2_idx



    def mnk_symbolic(

        self,

    ) -> tuple[sympy.Integer, sympy.Integer, sympy.Integer]:

        

        mat1 = self.nodes()[self._mat1_idx]

        mat2 = self.nodes()[self._mat2_idx]



        m = mat1.get_size()[-2]                                           

        k = mat1.get_size()[-1]                                 

        n = mat2.get_size()[-1]                                 



                                                    

        k0 = mat2.get_size()[-2]                                           

        V.graph.sizevars.check_equals(k, k0)

        return (m, n, k)



    def mnk_hinted(self) -> tuple[int, int, int]:

        

        hinted_shapes = self.shapes_hinted()

        mat1_shape = hinted_shapes[self._mat1_idx]

        mat2_shape = hinted_shapes[self._mat2_idx]



        m = mat1_shape[-2]                                           

        k = mat1_shape[-1]                                 

        n = mat2_shape[-1]                                 



                                                    

        k_check = mat2_shape[-2]                                           

        assert k == k_check, f"K dimensions don't match: {k} vs {k_check}"



        return (m, n, k)

