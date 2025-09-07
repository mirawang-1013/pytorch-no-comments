                          

import logging

from collections.abc import Sequence

from typing import Any, Callable, Optional, TYPE_CHECKING, Union



import torch._inductor.config as config

from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu

from torch._inductor.utils import do_bench_using_profiling



from ...ir import (

    Buffer,

    ChoiceCaller,

    IRNode,

    Layout,

    PrimitiveInfoType,

    ShapeAsConstantBuffer,

    TensorBox,

)

from ...virtualized import V

from ..common import Kernel, OpOverrides, WorkspaceArg, WorkspaceZeroMode

from ..cpp_utils import CppPrinter

from .rocm_benchmark_request import ROCmBenchmarkRequest

from .rocm_template_buffer import ROCmTemplateBuffer

from .rocm_utils import DTYPE_TO_ROCM_TYPE





if TYPE_CHECKING:

    from torch._inductor.codegen.rocm.rocm_template import ArgInfo, ROCmTemplate



log = logging.getLogger(__name__)



cexpr = CppPrinter().doprint





def _normalize_idx(index: int, total_length: int) -> int:

    return index if index >= 0 else index + total_length





class ROCmKernel(Kernel):

    



    overrides = OpOverrides                            





class ROCmTemplateKernel(ROCmKernel):

    



    _EXTRA_CPP_ARGS = "size_t* workspace_size, uint8_t* workspace, hipStream_t stream"



    def __init__(

        self,

        kernel_name: str,

        runtime_arg_info: list["ArgInfo"],

        runtime_arg_values: list[Any],

    ) -> None:

        

        super().__init__()

        self.kernel_name = kernel_name

                                          

        self.named_nodes: dict[str, IRNode] = {}

        self.runtime_arg_info = runtime_arg_info

        self.runtime_arg_values = runtime_arg_values



    def get_signature(self):

        return self.signature



    def def_kernel(

        self,

        inputs: list[IRNode],

        outputs: list[IRNode],

        size_args: list[str],

        names_str: str = "",

        input_reorder: Optional[list[int]] = None,

    ) -> str:

        

        names = [x.strip() for x in names_str.strip().split(",")]

        if len(inputs) + len(outputs) != len(names):

            raise RuntimeError(

                f"{len(inputs) + len(outputs)=} != {len(names)=}, {inputs=}, {outputs=}, {names=}"

            )



        if input_reorder == [2, 0, 1]:

            input_reorder = [4, 0, 1, 2, 3]



        if input_reorder is not None:

            assert len(inputs) == len(input_reorder)

        else:

            input_reorder = list(range(len(inputs)))



        for idx in input_reorder:

            name = names[idx]

            node = inputs[idx]

            if node is not None:

                self.named_nodes[name] = node

                self.args.input_buffers[node.get_name()] = name



        for name, node in zip(names[len(inputs) : len(inputs) + len(outputs)], outputs):

            if node is not None:

                self.named_nodes[name] = node

                self.args.output_buffers[node.get_name()] = name



        arg_defs, *_ = self.args.cpp_argdefs(DTYPE_TO_ROCM_TYPE)



        runtime_arg_defs = [f"{arg.ty} {arg.name}" for arg in self.runtime_arg_info]



        signature = f"int {self.kernel_name}({', '.join(arg_defs + size_args + runtime_arg_defs)},{self._EXTRA_CPP_ARGS})"

        self.signature = signature

        return signature



    def call_kernel(

        self,

        name: str,

        node: "ROCmTemplateBuffer",                              

    ) -> None:

        

        wrapper = V.graph.wrapper_code



        arg_types: list[Any]

        if V.graph.cpp_wrapper:

                                                                             

                                   

            assert isinstance(wrapper, CppWrapperCpu)

            wrapper.initialized_kernels[name] = self

                                                                                         

                                                                                         

            self.signature = self.signature.replace("KERNEL_NAME", name)

            _, call_args, arg_types = self.args.cpp_argdefs(DTYPE_TO_ROCM_TYPE)

        else:

            _, call_args, _, arg_types = self.args.python_argdefs()



        kernel_args = []

        for arg in call_args:

                                                                                   

            if V.graph.is_unspec_arg(arg):

                arg = arg + ".item()"

            else:

                if not V.graph.cpp_wrapper:

                    arg = f"c_void_p({arg}.data_ptr())"

            kernel_args.append(arg)



                       

        size_args = [

            f"{V.graph.sizevars.simplify(sarg)}" for sarg in node.template.size_args()

        ]



        if V.graph.cpp_wrapper:

            kernel_args.extend(size_args)

        else:

            kernel_args.extend(f"c_int({sarg})" for sarg in size_args)



        if V.graph.cpp_wrapper:

            arg_types.extend(["int"] * len(node.template.size_args()))



                                                         

        kernel_args.extend(self.runtime_arg_values)

        for arg in self.runtime_arg_info:

            arg_types.append(arg.ty)



                                                                                                     

                                                                               

        kernel_args.append("nullptr" if V.graph.cpp_wrapper else "None")

        if V.graph.cpp_wrapper:

            arg_types.append("size_t*")



        if node.get_workspace_size() > 0:

            ws = WorkspaceArg(

                count=node.get_workspace_size(),

                device=V.graph.get_current_device_or_throw(),

                zero_mode=WorkspaceZeroMode.UNINITIALIZED,

                outer_name=WorkspaceArg.unique_name(),

            )

            wrapper.generate_workspace_allocation(ws)

            data_ptr = f"{ws.outer_name}.data_ptr()"

            kernel_args.append(

                data_ptr if V.graph.cpp_wrapper else f"c_void_p({data_ptr})"

            )

        else:

            ws = None

            kernel_args.append("nullptr" if V.graph.cpp_wrapper else "None")

        if V.graph.cpp_wrapper:

            arg_types.append("uint8_t*")

        wrapper.generate_kernel_call(

            name,

            kernel_args,

            triton=False,

            arg_types=arg_types,

        )

        if ws:

            wrapper.generate_workspace_deallocation(ws)





class ROCmTemplateCaller(ChoiceCaller):

    



    def __init__(

        self,

        name: str,

        category: str,

        input_nodes: list[Buffer],

        layout: Layout,

        make_kernel_render: Callable[

            [ROCmTemplateBuffer, Optional[Sequence[IRNode]]], str

        ],

        bmreq: ROCmBenchmarkRequest,

        template: "ROCmTemplate",                              

        info_kwargs: Optional[

            dict[str, Union[PrimitiveInfoType, list[PrimitiveInfoType]]]

        ],                          

    ) -> None:

        super().__init__(name, input_nodes, layout, description="")

        self.category = category

        self.make_kernel_render = make_kernel_render

        self.bmreq = bmreq

        self.template = template

        self.info_kwargs = info_kwargs



    def precompile(self) -> None:

        assert self.bmreq is not None

        self.bmreq.precompile()



    def benchmark(self, *args, out) -> float:

        assert self.bmreq is not None

        if config.profile_bandwidth_with_do_bench_using_profiling:

            algo = self.bmreq.make_run_fn(*args, out=out)

            return do_bench_using_profiling(algo)

        return self.bmreq.benchmark(*args, out=out)



    def __str__(self) -> str:

        return f"ROCmTemplateCaller(source_file={self.bmreq.source_file}, {self.info_dict()})"



    def call_name(self) -> str:

        return f"rocm_template_kernels.{self.name}"



    def hash_key(self) -> str:

        return "-".join(

            [

                self.category,

                self.bmreq.hash_key,

            ]

        )



    def info_dict(self) -> dict[str, Union[PrimitiveInfoType, list[PrimitiveInfoType]]]:

        

        return {

            "backend": "ROCm",

            "name": self.name,

            **dict(self.info_kwargs["op"].dict_items()),                                   

        }



    def output_node(self) -> Union[TensorBox, ShapeAsConstantBuffer]:

        self.bmreq.update_workspace_size()

        return TensorBox.create(

            ROCmTemplateBuffer(

                layout=self.layout,

                inputs=self.input_nodes,

                make_kernel_render=self.make_kernel_render,

                workspace_size=self.bmreq.workspace_size,

                template=self.template,

            )

        )

