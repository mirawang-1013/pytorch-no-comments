                          

import functools

import logging

import os

import pathlib



from torch._inductor.ir import MultiTemplateBuffer

from torch._inductor.metrics import get_metric_table, is_metric_table_enabled

from torch.utils._ordered_set import OrderedSet



from .. import config

from ..codecache import code_hash, CodeCacheFuture, get_path, write_atomic

from ..runtime.benchmarking import benchmarker

from ..utils import cache_on_self, IndentedBuffer

from ..virtualized import V

from .common import TensorArg, WorkspaceArg





log = logging.getLogger(__name__)





class MultiKernelState:

    



    def __init__(self):

        self.subkernel_to_kernel_name = {}

        self.kernel_defs = IndentedBuffer()



    def define_kernel(self, kernels):

        

                                 

        from ..select_algorithm import TritonTemplateKernel



        kernel_names = tuple(k.kernel_name for k in kernels)

        if kernel_names in self.subkernel_to_kernel_name:

            return self.subkernel_to_kernel_name[kernel_names]



                                                         

        multi_kernel_name = f"multi_kernel_{len(self.subkernel_to_kernel_name)}"

        self.subkernel_to_kernel_name[kernel_names] = multi_kernel_name



        if V.graph.cpp_wrapper and not config.triton.autotune_at_compile_time:

                                                                            

                                             

            return multi_kernel_name



        arg_index: dict[int, list[slice]] = {}

        _, call_args, _, arg_types = kernels[0].args.python_argdefs()

        if isinstance(kernels[0], TritonTemplateKernel) and isinstance(

            kernels[0].output_node, MultiTemplateBuffer

        ):

            for i, kernel in enumerate(kernels):

                additional_call_args, additional_arg_types = (

                    kernel.additional_call_args_and_types()

                )

                if i not in arg_index:

                    arg_index[i] = []

                arg_index[i].append(slice(0, len(call_args)))

                arg_index[i].append(

                    slice(

                        len(call_args) + i * len(additional_call_args),

                        len(call_args) + (i + 1) * len(additional_call_args),

                    )

                )

        else:

            kernels[0].add_numel_to_call_args(multi_kernel_name, call_args, arg_types)

            for i in range(len(kernels)):

                arg_index[i] = [slice(0, len(call_args))]



        shape_specialize = isinstance(kernels[0], TritonTemplateKernel)

        buf = self.kernel_defs

        buf.writeline("")

        buf.writeline("arg_index = {")

        for key, slice_list in arg_index.items():

            slice_reprs = ", ".join(repr(s) for s in slice_list)

            buf.writeline(f"    {key}: [{slice_reprs}],")

        buf.writeline("}")

        buf.writeline(

            f"{multi_kernel_name} = async_compile.multi_kernel({multi_kernel_name!r}, ["

        )

        with buf.indent():

            for name in kernel_names:

                buf.writeline(f"{name},")

        buf.writeline(f"], arg_index=arg_index, shape_specialize={shape_specialize})")



        if config.triton.autotune_at_compile_time:

            V.graph.wrapper_code.src_to_kernel["\n".join(kernel_names)] = (

                multi_kernel_name

            )



        return multi_kernel_name





class MultiKernel:

    



    def __init__(self, kernels):

        assert len(kernels) >= 2



        self.kernels = kernels

        self.kernel_name = V.graph.wrapper_code.multi_kernel_state.define_kernel(

            kernels

        )



                                                                                      

                                                        

        self.args = object()



    @staticmethod

    def _merge_workspace_args(left: list[WorkspaceArg], right: list[WorkspaceArg]):

        if left == right:

            return left

        result = {x.inner_name: x for x in left}

        for arg in right:

            if arg.inner_name in result:

                result[arg.inner_name] = WorkspaceArg.maximum(

                    result[arg.inner_name], arg

                )

            else:

                result[arg.inner_name] = arg

        return [*result.values()]



    @staticmethod

    def merge_workspaces_inplace(kernels):

        if len(kernels) < 2:

            return

                                                   

        workspace_args = functools.reduce(

            MultiKernel._merge_workspace_args,

            [kernel.args.workspace_args for kernel in kernels],

        )

        for kernel in kernels:

            kernel.args.workspace_args = workspace_args

        return workspace_args



    def call_kernel(self, kernel_name):

        

                                 

        from ..select_algorithm import TritonTemplateKernel



        assert kernel_name == self.kernel_name

        V.graph.wrapper_code.write_triton_header_once()

        _, call_args, _, arg_types = self.kernels[0].args.python_argdefs()

        for kernel in self.kernels[1:]:

            _, other_call_args, _, other_arg_types = kernel.args.python_argdefs()

            assert call_args == other_call_args, (call_args, other_call_args)

            assert arg_types == other_arg_types



        if V.graph.cpp_wrapper and not config.triton.autotune_at_compile_time:

                                                                        

                                      

            kernel_name = MultiKernelCall.lookup_choice(self.kernel_name)



        if isinstance(self.kernels[0], TritonTemplateKernel) and isinstance(

            self.kernels[0].output_node, MultiTemplateBuffer

        ):

                                                                                  

                                                                               

                                                                                  

                                    

            multi_call_args = call_args

            multi_call_arg_types = arg_types

            for i, kernel in enumerate(self.kernels):

                additional_call_args, additional_arg_types = (

                    kernel.additional_call_args_and_types()

                )

                multi_call_args.extend(list(additional_call_args))

                multi_call_arg_types.extend(list(additional_arg_types))

        else:

                                                                               

            self.kernels[0].add_numel_to_call_args(kernel_name, call_args, arg_types)

            multi_call_args = call_args

            multi_call_arg_types = arg_types



        for ws in self.kernels[0].args.workspace_args:

            V.graph.wrapper_code.generate_workspace_allocation(ws)



        if V.graph.cpp_wrapper:

                                                                      

                                                                      

                                                                        

                                             

            V.graph.wrapper_code.generate_kernel_call(

                kernel_name, call_args, arg_types=arg_types

            )

        else:

            V.graph.wrapper_code.generate_kernel_call(

                kernel_name, multi_call_args, arg_types=multi_call_arg_types

            )



        for ws in reversed(self.kernels[0].args.workspace_args):

            V.graph.wrapper_code.generate_workspace_deallocation(ws)



    def codegen_nan_check(self):

        wrapper = V.graph.wrapper_code

        seen: OrderedSet[str] = OrderedSet()

        for k in self.kernels:

            _, call_args, precompile_args, _ = k.args.python_argdefs()

            for arg, precompile_arg in zip(call_args, precompile_args):

                if arg in seen:

                    continue

                seen.add(arg)

                if isinstance(precompile_arg, TensorArg):

                    line = f"assert not {arg}.isnan().any().item()"

                    wrapper.writeline(line)

                    line = f"assert not {arg}.isinf().any().item()"

                    wrapper.writeline(line)



    @property

    def removed_buffers(self):

        return OrderedSet.intersection(*[k.removed_buffers for k in self.kernels])



    @property

    def inplaced_to_remove(self):

        return OrderedSet.intersection(*[k.inplaced_to_remove for k in self.kernels])



    @property

    @cache_on_self

    def inplace_update_buffers(self):

        

        for k in self.kernels[1:]:

            assert k.inplace_update_buffers == self.kernels[0].inplace_update_buffers

        return self.kernels[0].inplace_update_buffers



    def warn_mix_layout(self, kernel_name: str):

        pass





class MultiKernelCall:

    



    def __init__(self, multi_kernel_name, kernels, arg_index, shape_specialize=False):

        assert len(kernels) >= 2

        self._kernels = kernels

        self.multi_kernel_name = multi_kernel_name



        self.disable_cache = os.environ.get(

            "TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE"

        ) == "1" or is_metric_table_enabled("persistent_red_perf")



        self.picked_kernel = None

        self.arg_index = arg_index

        if config.triton.multi_kernel > 1:

                                                             

            picked_by_config = config.triton.multi_kernel - 2

            assert picked_by_config < len(self._kernels)

            self.picked_kernel = picked_by_config

        elif not self.disable_cache:

            self.load_cache()



        self._recorded = False



                                                                           

                                                                              

                                                                                

                   

        self._shape_specialize = shape_specialize

        self._shape_cache = {}



    def cache_file_path(self):

        key = code_hash(

            ",".join(

                [

                    f"{k.fn.cache_key}{k.size_hints!r}{k.triton_meta!r}"

                    for k in self.kernels

                ]

            )

        )

        _, _, path = get_path(key, "picked_kernel")

        return pathlib.Path(path)



    def load_cache(self):

        assert self.picked_kernel is None

        path = self.cache_file_path()

        if path.exists():

            with path.open() as fd:

                self.picked_kernel = int(fd.read())

                assert self.picked_kernel >= 0 and self.picked_kernel < len(

                    self._kernels

                )

                log.debug(

                    "Load picked kernel %d from cache file %s", self.picked_kernel, path

                )



    def store_cache(self):

        assert self.picked_kernel is not None

        path = self.cache_file_path()

        path.parent.mkdir(parents=True, exist_ok=True)



        write_atomic(path, str(self.picked_kernel))

        log.debug("Store picked kernel %d to cache file %s", self.picked_kernel, path)



    @property

    def kernels(self):

        

        for i, kernel in enumerate(self._kernels):

            if isinstance(kernel, CodeCacheFuture):

                self._kernels[i] = kernel.result()



        return self._kernels



    def benchmark_sub_kernels(self, *args, **kwargs):

        



        def wrap_fn(kernel, index):

            def inner():

                filtered_args = self._get_filtered_args(args, index)

                args_clone, kwargs_clone = kernel.clone_args(*filtered_args, **kwargs)

                return kernel.run(*args_clone, **kwargs_clone)



            return inner



        return [

            benchmarker.benchmark_gpu(wrap_fn(kernel, index), rep=40)

            for index, kernel in enumerate(self.kernels)

        ]



    def _get_filtered_args(self, args, index):

        



                                                               

                       

        if hasattr(V.graph, "cpp_wrapper") and V.graph.cpp_wrapper:

                                                                  

                                                                 

            return args

        return [item for s in self.arg_index[index] for item in args[s]]



                                                                          

                                                                      

                                                         

     

                                                                          

                                                                         

                                                                          

                          

    @staticmethod

    def record_choice(multi_kernel_name: str, picked_kernel_name: str):

        

        from torch._inductor.graph import GraphLowering



        if not isinstance(V.graph, GraphLowering):

            return



        if not V.graph.record_multi_kernel_choice:

            return



        V.graph.multi_kernel_to_choice[multi_kernel_name] = picked_kernel_name



    @staticmethod

    def lookup_choice(multi_kernel_name: str) -> str:

                                                                 

        assert (

            V.graph.record_multi_kernel_choice

            and multi_kernel_name in V.graph.multi_kernel_to_choice

        )

                                 

        return V.graph.multi_kernel_to_choice[multi_kernel_name]



    def run(self, *args, **kwargs):

        if self._shape_specialize:

            cache_key = self._get_shape_cache_key(*args, **kwargs)

            cached_choice = self._get_cached_shape_choice(cache_key)

            if cached_choice is not None:

                self.picked_kernel = cached_choice

                log.debug(

                    "using cached shape-specialized choice %dth sub-kernel in %s. Cache key: %s",

                    self.picked_kernel,

                    [k.inductor_meta.get("kernel_name") for k in self.kernels],

                    cache_key,

                )

            else:

                self._select_kernel_by_shape(*args, **kwargs)



        if self.picked_kernel is None:

            timings = self.benchmark_sub_kernels(*args, **kwargs)

            self.picked_kernel = timings.index(min(timings))

            k0 = self.kernels[0]

            log.debug(

                "pick %dth sub-kernel in %s. Size hints %s. Reduction hint %s. Timings %s",

                self.picked_kernel,

                [k.inductor_meta.get("kernel_name") for k in self.kernels],

                k0.size_hints,

                k0.inductor_meta.get("reduction_hint"),

                timings,

            )

            get_metric_table("persistent_red_perf").add_row(

                functools.partial(self._metrics_table_row, timings)

            )



            if not self.disable_cache:

                self.store_cache()



        if not self._recorded:

            self._recorded = True

            picked_kernel_name = self.kernels[self.picked_kernel].inductor_meta.get(

                "kernel_name"

            )

            assert picked_kernel_name is not None

            self.record_choice(self.multi_kernel_name, picked_kernel_name)



        run = self.kernels[self.picked_kernel].run                               

        filtered_args = self._get_filtered_args(args, self.picked_kernel)

        run(*filtered_args, **kwargs)



    def _get_shape_cache_key(self, *args, **kwargs):

        

        shapes = []

        for arg in args:

            if hasattr(arg, "shape"):

                shapes.append(tuple(arg.shape))

        return tuple(shapes)



    def _get_cached_shape_choice(self, cache_key):

        

        return self._shape_cache.get(cache_key)



    def _cache_shape_choice(self, cache_key, kernel_idx):

        

        self._shape_cache[cache_key] = kernel_idx



    def _select_kernel_by_shape(self, *args, **kwargs):

        

        shape_key = self._get_shape_cache_key(*args, **kwargs)

        timings = self.benchmark_sub_kernels(*args, **kwargs)

        self.picked_kernel = timings.index(min(timings))

        self._cache_shape_choice(shape_key, self.picked_kernel)



    def _metrics_table_row(self, timings):

        def get_kernel_path(k):

            return k.fn.fn.__code__.co_filename



        k0 = self.kernels[0]

        row = {

            "size_hints": k0.size_hints,

            "reduction_hint": k0.inductor_meta.get("reduction_hint"),

        }

        max_kernels = 4

        assert len(timings) <= max_kernels

        for i in range(max_kernels):

            if i < len(self.kernels):

                row[f"kernel{i}_path"] = get_kernel_path(self.kernels[i])

                row[f"kernel{i}_latency"] = timings[i]

            else:

                row[f"kernel{i}_path"] = ""

                row[f"kernel{i}_latency"] = ""

        return row

