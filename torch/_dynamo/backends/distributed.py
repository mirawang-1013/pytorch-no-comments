



import logging

import traceback

from dataclasses import dataclass, field

from typing import Any, Callable, Optional

from unittest import mock



import torch

from torch import fx

from torch._dynamo.backends.registry import CompiledFn, CompilerFn

from torch._dynamo.output_graph import GraphCompileReason

from torch._dynamo.utils import deepcopy_to_fake_tensor, detect_fake_mode

from torch._logging import trace_structured

from torch.fx.node import Node





                                               

                                                                          

                                            

log = logging.getLogger(__name__)

ddp_graph_log = torch._logging.getArtifactLogger(__name__, "ddp_graphs")





def args_str(args: Any) -> str:

                    

    if torch.is_tensor(args):

        return f"T[{args.shape}]"

    elif isinstance(args, tuple):

        return f"tuple({', '.join([args_str(x) for x in args])})"

    elif isinstance(args, list):

        return f"list({', '.join([args_str(x) for x in args])})"

    else:

        return str(args)





@dataclass

class Bucket:

    size: int = 0

    params: list[str] = field(default_factory=list)

    nodes: list[fx.Node] = field(default_factory=list)



                                             

    param_ids: list[int] = field(default_factory=list)



                                                                       

    opcount_increased_to_capture_external_output: int = 0

    paramsize_before_opcount_increase: int = 0





def bucket_has_external_output(bucket: Bucket) -> bool:

    nodes_in_bucket = set()

                                                                                                                 

                                 

    for node in bucket.nodes:

                                                                                      

        nodes_in_bucket.add(node)

        for user in node.users:

            if user not in nodes_in_bucket:

                return True

    return False





def pretty_print_buckets(buckets: list[Bucket], bucket_bytes_cap: int) -> None:

    headers = ("Index", "Size (b)", "Param Names")

    rows: list[tuple[Optional[int], Optional[int], str]] = []

    extended_buckets = []

    for idx, bucket in enumerate(reversed(buckets)):

        if len(bucket.params) > 0:

            rows.append((idx, bucket.size, bucket.params[0]))

            rows.extend((None, None, param) for param in bucket.params[1:])

        if bucket.opcount_increased_to_capture_external_output > 0:

            extended_buckets.append(

                (

                    idx,

                    bucket.opcount_increased_to_capture_external_output,

                    bucket.size - bucket.paramsize_before_opcount_increase,

                )

            )



    if len(rows):

        log.info(

            "\nDDPOptimizer used bucket cap %s and created %d buckets. Enable debug logs for detailed bucket info.",

            bucket_bytes_cap,

            len(buckets),

        )



        if len(extended_buckets):

            log.warning(

                "Some buckets were extended beyond their requested parameter capacities"

                " in order to ensure each subgraph has an output node, required for fx graph partitioning."

                " This can be the case when a subgraph would have only contained nodes performing inplace mutation,"

                " and returning no logical outputs. This should not be a problem, unless it results in too few graph"

                " partitions for optimal DDP performance."

            )



        try:

            from tabulate import tabulate



            log.debug(

                "\nDDPOptimizer produced the following bucket assignments:\n%s",

                tabulate(rows, headers=headers, tablefmt="simple_grid"),

            )



            if len(extended_buckets):

                log.warning(

                    "DDPOptimizer extended these buckets to ensure per-subgraph output nodes:\n%s",

                    tabulate(

                        extended_buckets,

                        headers=("Index", "Extra Ops", "Extra Param Size (b)"),

                        tablefmt="simple_grid",

                    ),

                )

        except ImportError:

            log.debug(

                "Please `pip install tabulate` in order to display ddp bucket sizes and diagnostic information."

            )

    else:

        log.debug("DDPOptimizer captured no parameters and did not split this graph.")





def has_higher_order_op(gm: fx.GraphModule) -> bool:

                                                      

    for node in gm.graph.nodes:

        if node.op == "get_attr":

            maybe_param = getattr(gm, node.target)

            if isinstance(maybe_param, torch.fx.GraphModule):

                return True

    return False





def propagate_metadata(orig_gm: fx.GraphModule, split_gm: fx.GraphModule) -> None:

    for name, module in split_gm.named_modules():

        if "." not in name and len(name):

                                                                                                           

            module.meta = orig_gm.meta

            module._param_name_to_source = orig_gm._param_name_to_source





def propagate_dynamo_source(orig_gm: fx.GraphModule, split_gm: fx.GraphModule) -> None:

    name_to_dynamo_source = {}

    for node in orig_gm.graph.find_nodes(op="placeholder"):

        name_to_dynamo_source[node.name] = node._dynamo_source



    for name, module in split_gm.named_modules():

        if "." not in name and len(name):

            for node in module.graph.find_nodes(op="placeholder"):

                                                                                     

                node._dynamo_source = name_to_dynamo_source.get(node.name, None)





                                                                             

class SubmodCompiler(torch.fx.interpreter.Interpreter):

    def __init__(

        self,

        module: fx.GraphModule,

        compiler: CompilerFn,

        fake_mode: torch._subclasses.fake_tensor.FakeTensorMode,

    ) -> None:

        super().__init__(module)

        self.compiler = compiler

        self.fake_mode = fake_mode



    def compile_submod(

        self, input_mod: fx.GraphModule, args: list[torch.Tensor], kwargs: Any

    ) -> Any:

        

        assert len(kwargs) == 0, "We assume only args for these modules"



        class WrapperModule(torch.nn.Module):

            def __init__(

                self, submod: Callable[..., Any], unwrap_singleton_tuple: bool

            ) -> None:

                super().__init__()

                self.submod = submod

                self.unwrap_singleton_tuple = unwrap_singleton_tuple



            def forward(self, *args: Any) -> Any:

                x = self.submod(*args)

                           

                                                                                                  

                                                                                                   

                                                              

                if self.unwrap_singleton_tuple and isinstance(x, (tuple, list)):

                    return x[0]

                return x



        unwrap_singleton_tuple = False

        for sn in input_mod.graph.nodes:

            if sn.op == "output":

                if not isinstance(sn.args[0], tuple):

                    unwrap_singleton_tuple = True

                    sn.args = (sn.args,)



        input_mod.recompile()

        input_mod.compile_subgraph_reason = GraphCompileReason(                            

            "DDPOptimizer intentional graph-break (See Note [DDPOptimizer])."

            " Set `torch._dynamo.config.optimize_ddp = False` to disable.",

            [

                                                                                         

                traceback.FrameSummary(__file__, 0, "DDPOptimizer"),

            ],

        )



        wrapper = WrapperModule(

            self.compiler(input_mod, args),

            unwrap_singleton_tuple,

        )

        return wrapper



           

     

                                                                                    

                                                                                        

                                                                                   

     

                                   

     

                                                                                      

                                                                                   

     

                                                                                        

                                                                                                

     

                                                                  

     

                                                        

     

                                                                                        

                                                                                  

    def run_node(self, n: Node) -> Any:

        args, kwargs = self.fetch_args_kwargs_from_env(n)

        new_args = []

        assert self.fake_mode

        for arg in args:

            if isinstance(arg, torch.Tensor) and not isinstance(

                arg, torch._subclasses.FakeTensor

            ):

                new_args.append(torch._dynamo.utils.to_fake_tensor(arg, self.fake_mode))

            else:

                new_args.append(arg)



        log.debug("run_node %s, %s got args %s", n.op, n.target, args_str(args))

        assert isinstance(args, tuple)

        assert isinstance(kwargs, dict)



        if n.op == "call_module":

            real_mod = self.fetch_attr(str(n.target))

            if self.fake_mode:

                curr_submod = deepcopy_to_fake_tensor(real_mod, self.fake_mode)

            else:

                curr_submod = real_mod



            ddp_graph_log.debug("\n---%s graph---\n%s", n.target, curr_submod.graph)



                                                                                        

                                                                                         

                                                                                          

                                                            



                                                                     

             

                                                                                    

                                                                                     

                                                                                

                                                                                         

                                                                                      

                                                                                               

                                                                                               

                                                                                            

                                                                                         

                                                                                                      



            class FakeifyFirstAOTInvocationGuard:

                def __init__(self) -> None:

                    self.tc = torch._guards.TracingContext.try_get()

                    assert self.tc

                    self.tc.fakify_first_call = True



                def __del__(self) -> None:

                    self.tc.fakify_first_call = False                            



                                                                          

            has_tracing_context = torch._guards.TracingContext.try_get() is not None

            if has_tracing_context:

                g = FakeifyFirstAOTInvocationGuard()              



            from torch._dynamo.utils import counters



            init = counters["aot_autograd"]["total"]

            compiled_submod_real = self.compile_submod(real_mod, new_args, kwargs)



                                              

                                                            

            invoked_aot_autograd = init != counters["aot_autograd"]["total"]



                                                                                       

                                            

            self.module.delete_submodule(n.target)                          

            n.target = "compiled_" + n.target                          

            self.module.add_submodule(n.target, compiled_submod_real)                          



                                                                                      

                                                                                        

                                                                                                

            with (

                self.fake_mode,

                mock.patch.object(self.fake_mode, "allow_non_fake_inputs", True),

            ):

                if has_tracing_context and invoked_aot_autograd:

                    out = compiled_submod_real(*new_args, **kwargs)

                                                       

                    assert all(

                        (not isinstance(t, torch.Tensor) or type(t) is not torch.Tensor)

                        for t in (out if isinstance(out, (list, tuple)) else [out])

                    )

                    return out

                else:

                    return curr_submod(*new_args, **kwargs)

        else:

                                                                                   

            return getattr(self, n.op)(n.target, new_args, kwargs)





class DDPOptimizer:

    



    def __init__(

        self,

        bucket_bytes_cap: int,

        backend_compile_fn: CompilerFn,

        first_bucket_cap: Optional[int] = None,

    ) -> None:

        if first_bucket_cap is not None:

            self.first_bucket_cap = first_bucket_cap

        elif torch.distributed.is_available():

                                                                         

            self.first_bucket_cap = torch.distributed._DEFAULT_FIRST_BUCKET_BYTES

        else:

            self.first_bucket_cap = bucket_bytes_cap



        self.bucket_bytes_cap = bucket_bytes_cap

        assert self.first_bucket_cap <= self.bucket_bytes_cap, (

            "First bucket should be smaller/equal to other buckets to get comms warmed up ASAP"

        )



        self.backend_compile_fn = backend_compile_fn



    def _ignore_parameter(self, parameter: torch.nn.Parameter) -> bool:

        return hasattr(parameter, "_ddp_ignored") and parameter._ddp_ignored



    def add_param(self, bucket: Bucket, param: torch.nn.Parameter, name: str) -> None:

        bucket.size += param.untyped_storage().nbytes()

        bucket.params.append(name)

        bucket.param_ids.append(id(param))



    def add_module_params_to_bucket(

        self,

        mod: torch.nn.Module,

        bucket: Bucket,

        processed_modules: set[torch.nn.Module],

        prefix: str,

    ) -> None:

        processed_modules.add(mod)

        for name, param in mod.named_parameters():

            if param.requires_grad and not self._ignore_parameter(param):

                self.add_param(bucket, param, f"{prefix}_{name}")



    def add_param_args(self, bucket: Bucket, node: fx.Node) -> None:

        for arg in node.args:

            if not isinstance(arg, torch.fx.node.Node):

                continue

            if arg.op != "placeholder":

                continue

            param = arg.meta["example_value"]

            if (

                isinstance(param, torch.nn.Parameter)

                and param.requires_grad

                and not self._ignore_parameter(param)

            ):

                self.add_param(bucket, param, str(arg.target))



    def compile_fn(

        self, gm: fx.GraphModule, example_inputs: list[torch.Tensor]

    ) -> CompiledFn:

        

                                                                    

        buckets = [Bucket()]                       

        processed_modules: set[torch.nn.Module] = set()

        for node in reversed(gm.graph.nodes):

            if node.op in ("output", "placeholder"):

                continue



            if (

                buckets[0].size >= self.bucket_bytes_cap

                or len(buckets) == 1

                and buckets[0].size >= self.first_bucket_cap

            ):

                if bucket_has_external_output(buckets[0]):

                    buckets.insert(0, Bucket())

                else:

                                                                                                     

                                                                                                         

                                                           



                    if buckets[0].opcount_increased_to_capture_external_output == 0:

                        buckets[0].paramsize_before_opcount_increase = buckets[0].size

                    buckets[0].opcount_increased_to_capture_external_output += 1



            if node.op == "call_function":

                self.add_param_args(buckets[0], node)



            elif node.op == "call_module":

                target_mod = gm.get_submodule(node.target)

                if target_mod not in processed_modules:

                    self.add_module_params_to_bucket(

                        target_mod, buckets[0], processed_modules, node.target

                    )

            elif node.op == "call_method":

                if isinstance(node.args[0].target, str):

                    target_mod = None

                    try:

                        target_mod = gm.get_submodule(node.args[0].target)

                    except AttributeError:

                        pass

                    if target_mod is not None and target_mod not in processed_modules:

                        self.add_module_params_to_bucket(

                            target_mod, buckets[0], processed_modules, node.target

                        )

                                                                                      

                                                                                               

                                                                                      

                    self.add_param_args(buckets[0], node)



            elif node.op == "get_attr":

                maybe_param = getattr(gm, node.target)

                if (

                    isinstance(maybe_param, torch.nn.Parameter)

                    and maybe_param.requires_grad

                    and not self._ignore_parameter(maybe_param)

                ):

                    self.add_param(buckets[0], maybe_param, node.target)



                                                                                               

                                                                                                   

            buckets[0].nodes.append(node)



        if len(buckets) > 1 and buckets[0].size == 0:

                                                                                                      

            buckets[1].nodes.extend(buckets[0].nodes)

            assert len(buckets[0].params) == 0, "Params should be empty if size is 0"

            del buckets[0]



                                                      

        self.buckets = buckets

        pretty_print_buckets(buckets, self.bucket_bytes_cap)



        if len(buckets) == 1:

                                                                 

            return self.backend_compile_fn(gm, example_inputs)



                                                                   

        partition_map = {}

        for idx, b in enumerate(buckets):

            for node in b.nodes:

                partition_map[node] = idx



        split_gm = fx.passes.split_module.split_module(

            gm,

            None,                          

            lambda node: partition_map[node],

        )



                                                  

        propagate_dynamo_source(gm, split_gm)

        propagate_metadata(gm, split_gm)



        debug_str = (

            f"\n---orig graph---\n{gm.graph}\n"

            + f"\n---split graph---\n{split_gm.graph}\n"

        )

        for name, module in split_gm.named_modules():

            if "." not in name and len(name):

                                                                  

                debug_str += f"\n---{name} graph---\n{module.graph}\n"

        debug_str += "\n---------------\n"

        ddp_graph_log.debug(debug_str)



        trace_structured(

            "optimize_ddp_split_graph",

            payload_fn=lambda: split_gm.print_readable(print_output=False),

        )

        for name, module in split_gm.named_modules():

            if "." not in name and len(name):

                trace_structured(

                    "optimize_ddp_split_child",

                    lambda: {"name": name},

                    payload_fn=lambda: module.print_readable(print_output=False),

                )



        fake_mode = detect_fake_mode(example_inputs)

        if fake_mode is None:

            fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()



        submod_compiler = SubmodCompiler(split_gm, self.backend_compile_fn, fake_mode)

        with torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing():

            submod_compiler.run(*example_inputs)

        split_gm.recompile()



        ddp_graph_log.debug(

            "\n---final graph---\n%s\n---------------\n", split_gm.graph

        )

        return split_gm

