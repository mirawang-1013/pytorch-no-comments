import itertools

import logging

from typing import Any, Callable, Union



import torch

import torch._inductor.config as config

from torch._inductor import ir

from torch._inductor.codegen.common import KernelTemplate

from torch._inductor.ir import (

    Buffer,

    get_free_symbols,

    get_symbolic_inputs,

    gm_original_output_strides,

    ir_node_to_tensor,

    Layout,

)

from torch._inductor.runtime.benchmarking import benchmarker

from torch._inductor.utils import do_bench_using_profiling

from torch._inductor.virtualized import V





log = logging.getLogger(__name__)





class SubgraphChoiceCaller(ir.ChoiceCaller):

    



    def __init__(

        self,

        name: str,

        input_nodes: list[Buffer],

        layout: Layout,

        description: str,

        make_fx_graph: Callable[..., Any],

    ) -> None:

        super().__init__(name, input_nodes, layout, description)



        self.example_inputs = []

        with V.fake_mode:

            for inp in self.input_nodes:

                                                                                                 

                assert len(get_free_symbols(inp.get_size(), unbacked_only=True)) == 0

                assert len(get_free_symbols(inp.get_stride(), unbacked_only=True)) == 0



                inp.data.freeze_layout()                              

                self.example_inputs.append(ir_node_to_tensor(inp))



        self.gm = make_fx_graph(*self.example_inputs)

        gm_original_output_strides(self.gm)



        self.sym_inputs = get_symbolic_inputs(self.input_nodes)



    def __str__(self) -> str:

        return f"SubgraphCaller({self.name})"



    def benchmark(self, *args: list[Any], out: torch.Tensor) -> float:

                                           

                                                                    

                               

        import torch._inductor.config as inductor_config

        from torch._inductor.graph import GraphLowering



        bm_graph_lowering = GraphLowering(

            gm=self.gm,

            example_inputs=self.example_inputs,

            shape_env=V.graph._shape_env,

            cpp_wrapper=V.graph.cpp_wrapper,

            aot_mode=V.graph.aot_mode,

            extern_node_serializer=V.graph.extern_node_serializer,

            is_inference=V.graph.is_inference,

            is_backward=V.graph.is_backward,

            name=f"benchmark_{self.name}",

        )



        for sym_inp in self.sym_inputs:

            bm_graph_lowering.graph_inputs[sym_inp.name] = sym_inp

            bm_graph_lowering.graph_input_names.append(sym_inp.name)



        sym_inputs = [

            int(V.graph.sizevars.shape_env.size_hint(sym_var))

            for sym_var in self.sym_inputs

        ]



        if len(sym_inputs) == 0:

                                                                      

                                                                   

                                                                       

            for ar, example_inp in zip(args, self.example_inputs):

                                                                          

                if isinstance(ar, torch.Tensor):

                    assert isinstance(example_inp, torch.Tensor)

                    assert ar.shape == example_inp.shape

                    assert ar.stride() == example_inp.stride()



        if len(sym_inputs) == 0:

                                                                      

                                                                   

                                                                       

            for ar, example_inp in zip(args, self.example_inputs):

                                                                          

                if isinstance(ar, torch.Tensor):

                    assert isinstance(example_inp, torch.Tensor)

                    assert ar.shape == example_inp.shape

                    assert ar.stride() == example_inp.stride()



        with V.set_graph_handler(bm_graph_lowering):

                                                    

            with inductor_config.patch(

                max_autotune=False,

                max_autotune_gemm=False,

                max_autotune_gemm_backends="ATEN",

            ):

                bm_graph_lowering.run(*self.example_inputs)

                mod = bm_graph_lowering.compile_to_module()

                bm_func = mod.call



                bm_func([*sym_inputs, *args])

        if config.profile_bandwidth_with_do_bench_using_profiling:

            return do_bench_using_profiling(lambda: bm_func([*sym_inputs, *args]))

        return benchmarker.benchmark_gpu(lambda: bm_func([*sym_inputs, *args]))



    def hash_key(self) -> str:

        return "-".join(

            [

                self.name.rsplit("_", 1)[0],

                *[str(inp.get_size()) for inp in self.input_nodes],

                *[str(inp.get_stride()) for inp in self.input_nodes],

                str(self.gm.graph),

            ]

        )



    def output_node(self) -> Union[ir.TensorBox, ir.ShapeAsConstantBuffer]:

        return ir.TensorBox.create(

            ir.SubgraphBuffer(

                layout=self.layout,

                input_nodes=self.input_nodes,

                gm=self.gm,

                example_inputs=self.example_inputs,

                subgraph_name=self.name,

            )

        )



    def info_dict(self) -> dict[str, Any]:

        

        return {

            "backend": "subgraph",

            "kernel_name": self.name,

        }



    def autoheuristic_id(self) -> str:

        return f"subgraph_{self.name}"





class SubgraphTemplate(KernelTemplate):

    



    index_counter = itertools.count()



    def __init__(

        self,

        name: str,

    ):

        

        super().__init__(name=name)



    def generate(                          

        self,

        name: str,

        input_nodes: list[Buffer],

        layout: Layout,

        make_fx_graph: Callable[..., Any],

        description: str = "",

        **kwargs: Any,

    ) -> SubgraphChoiceCaller:

        



        return SubgraphChoiceCaller(

            name=f"{name}_{next(SubgraphTemplate.index_counter)}",

            input_nodes=input_nodes,

            layout=layout,

            description=description,

            make_fx_graph=make_fx_graph,

        )

