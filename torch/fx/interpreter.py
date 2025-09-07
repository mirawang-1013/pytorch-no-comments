                          

import inspect

from contextlib import contextmanager

from typing import Any, Optional, TYPE_CHECKING, Union



import torch

import torch.fx.traceback as fx_traceback

from torch._logging import trace_structured

from torch.hub import tqdm



from . import config

from ._compatibility import compatibility

from ._lazy_graph_module import _make_graph_module

from ._symbolic_trace import Tracer

from .graph import Graph

from .graph_module import GraphModule

from .node import Argument, map_aggregate, map_arg, Node, Target

from .proxy import Proxy





if TYPE_CHECKING:

    from collections.abc import Iterator





__all__ = ["Interpreter", "Transformer"]





@compatibility(is_backward_compatible=True)

class Interpreter:

    



    @compatibility(is_backward_compatible=True)

    def __init__(

        self,

        module: torch.nn.Module,

        garbage_collect_values: bool = True,

        graph: Optional[Graph] = None,

    ):

        self.module = module

        self.submodules = dict(self.module.named_modules())

        if graph is not None:

            self.graph = graph

        else:

            self.graph = self.module.graph                            

        self.env: dict[Node, Any] = {}

        self.name = "Interpreter"

        self.garbage_collect_values = garbage_collect_values

        self.extra_traceback = True



        if self.garbage_collect_values:

                                                                              

                                                                                

                                                                              

                    

            node_to_last_use: dict[Node, Node] = {}

            self.user_to_last_uses: dict[Node, list[Node]] = {}



            def register_last_uses(n: Node, user: Node):

                if n not in node_to_last_use:

                    node_to_last_use[n] = user

                    self.user_to_last_uses.setdefault(user, []).append(n)



            for node in reversed(self.graph.nodes):

                for n in node._input_nodes:

                    register_last_uses(n, node)



    @compatibility(is_backward_compatible=True)

    def run(

        self,

        *args,

        initial_env: Optional[dict[Node, Any]] = None,

        enable_io_processing: bool = True,

    ) -> Any:

        

        self.env = initial_env if initial_env is not None else {}



                                                                

                                                               

                                            

        if enable_io_processing:

            args = self.graph.process_inputs(*args)

        self.args_iter: Iterator[Any] = iter(args)

        pbar = tqdm(

            total=len(self.graph.nodes),

            desc=f"{self.name}: {str(list(self.graph.nodes)) if config.verbose_progress else ''}",

            initial=0,

            position=0,

            leave=True,

            disable=config.disable_progress,

            delay=0,

        )



        for node in self.graph.nodes:

            pbar.update(1)

            if node in self.env:

                                                                 

                                                              

                                                               

                                                     

                continue



            try:

                self.env[node] = self.run_node(node)

            except Exception as e:

                if self.extra_traceback:

                    msg = f"While executing {node.format_node()}"

                    msg = f"{e.args[0]}\n\n{msg}" if e.args else str(msg)

                    msg += f"\nOriginal traceback:\n{node.stack_trace}"

                    if (

                        isinstance(self.module, GraphModule)

                        and self.module.graph is not None

                        and isinstance(self.module.graph, torch.fx.Graph)

                    ):

                        trace_structured(

                            "artifact",

                            metadata_fn=lambda: {

                                "name": "fx_interpreter_error",

                                "encoding": "string",

                            },

                            payload_fn=lambda: (

                                f"{msg}\nGraphModule: "

                                f"{self.module.print_readable(print_output=False, include_stride=True)}"                          

                            ),

                        )



                    msg += "\nUse tlparse to see full graph. "

                    msg += "(https://github.com/pytorch/tlparse?tab=readme-ov-file#tlparse-parse-structured-pt2-logs)"

                    e.args = (msg,) + e.args[1:]

                    if isinstance(e, KeyError):

                        raise RuntimeError(*e.args) from e

                raise



            if self.garbage_collect_values:

                for to_delete in self.user_to_last_uses.get(node, []):

                    del self.env[to_delete]



            if node.op == "output":

                output_val = self.env[node]

                return (

                    self.graph.process_outputs(output_val)

                    if enable_io_processing

                    else output_val

                )



    @compatibility(is_backward_compatible=True)

    def boxed_run(self, args_list):

        

        args_iter = iter(args_list)

        env = {}

        for n in self.graph.nodes:

            if n.op == "placeholder":

                env[n] = next(args_iter)

        args_list.clear()

        return self.run(initial_env=env)



    @contextmanager

    def _set_current_node(self, node):

        with fx_traceback.set_current_meta(

            node, f"Interpreter_{self.__class__.__name__}"

        ):

            yield



    @compatibility(is_backward_compatible=True)

    def run_node(self, n: Node) -> Any:

        

        with self._set_current_node(n):

            args, kwargs = self.fetch_args_kwargs_from_env(n)

            assert isinstance(args, tuple)

            assert isinstance(kwargs, dict)

            return getattr(self, n.op)(n.target, args, kwargs)



                            

    @compatibility(is_backward_compatible=True)

    def placeholder(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

        

        assert isinstance(target, str)

        if target.startswith("*"):

                                                                

                                                  

            return list(self.args_iter)

        else:

            try:

                return next(self.args_iter)

            except StopIteration as si:

                if len(args) > 0:

                    return args[0]

                else:

                    raise RuntimeError(

                        f"Expected positional argument for parameter {target}, but one was not passed in!"

                    ) from si



    @compatibility(is_backward_compatible=True)

    def get_attr(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

        

        assert isinstance(target, str)

        return self.fetch_attr(target)



    @compatibility(is_backward_compatible=True)

    def call_function(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

        

        assert not isinstance(target, str)



                                                    

        return target(*args, **kwargs)



    @compatibility(is_backward_compatible=True)

    def call_method(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

        

                                                           

        self_obj, *args_tail = args



                                                  

        assert isinstance(target, str)

        return getattr(self_obj, target)(*args_tail, **kwargs)



    @compatibility(is_backward_compatible=True)

    def call_module(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

        

                                                                       



                                                  

        assert isinstance(target, str)

        submod = self.fetch_attr(target)



        return submod(*args, **kwargs)



    @compatibility(is_backward_compatible=True)

    def output(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

        

        return args[0]



                    

    @compatibility(is_backward_compatible=True)

    def fetch_attr(self, target: str):

        

        target_atoms = target.split(".")

        attr_itr = self.module

        for i, atom in enumerate(target_atoms):

            if not hasattr(attr_itr, atom):

                raise RuntimeError(

                    f"Node referenced nonexistent target {'.'.join(target_atoms[: i + 1])}"

                )

            attr_itr = getattr(attr_itr, atom)

        return attr_itr



    @compatibility(is_backward_compatible=True)

    def fetch_args_kwargs_from_env(self, n: Node) -> tuple[tuple, dict]:

        

        args = self.map_nodes_to_values(n.args, n)

        assert isinstance(args, tuple)

        kwargs = self.map_nodes_to_values(n.kwargs, n)

        assert isinstance(kwargs, dict)

        return args, kwargs



    @compatibility(is_backward_compatible=True)

    def map_nodes_to_values(self, args: Argument, n: Node) -> Argument:

        



        def load_arg(n_arg: Node) -> Any:

            if n_arg not in self.env:

                raise RuntimeError(

                    f"Node {n} referenced nonexistent value {n_arg}! Run Graph.lint() "

                    f"to diagnose such issues"

                )

            return self.env[n_arg]



        return map_arg(args, load_arg)





@compatibility(is_backward_compatible=True)

class Transformer(Interpreter):

    



    @compatibility(is_backward_compatible=True)

    def __init__(self, module):

        super().__init__(module)

        self.new_graph = Graph()

        self.new_graph.set_codegen(module.graph._codegen)



        class TransformerTracer(Tracer):

            def __init__(self, graph: Graph):

                super().__init__()

                self.graph = graph

                self.tensor_attrs: dict[torch.Tensor, str] = {}                            



            def is_leaf_module(self, _, __) -> bool:

                return True



        self.tracer = TransformerTracer(self.new_graph)

        self.tracer.root = module



    @compatibility(is_backward_compatible=True)

    def placeholder(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Proxy:

        

        assert isinstance(target, str)

        default_value = next(iter(args)) if args else inspect.Signature.empty

        return Proxy(

            self.new_graph.placeholder(target, default_value=default_value), self.tracer

        )



    @compatibility(is_backward_compatible=True)

    def get_attr(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Proxy:

        

        assert isinstance(target, str)

        return self.tracer.create_proxy("get_attr", target, args, kwargs)



    @compatibility(is_backward_compatible=True)

    def call_module(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

                                                                                  

        assert isinstance(target, str)

        submod = self.fetch_attr(target)

        return self.tracer.call_module(submod, submod.forward, args, kwargs)



    @compatibility(is_backward_compatible=True)

    def call_function(

        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]

    ) -> Any:

                                                                         

        return self.tracer.create_proxy("call_function", target, args, kwargs)



    @compatibility(is_backward_compatible=True)

    def transform(self) -> GraphModule:

        

        with fx_traceback.preserve_node_meta():

            result = super().run(enable_io_processing=False)

        if result is not None:



            def strip_proxy(a: Union[Argument, Proxy]) -> Any:

                return a.node if isinstance(a, Proxy) else a



            new_output_node = self.new_graph.output(map_aggregate(result, strip_proxy))

                                                                               

            old_output_node = list(self.graph.nodes)[-1]

            assert old_output_node.op == "output"

            for k, v in old_output_node.meta.items():

                new_output_node.meta[k] = v



        return _make_graph_module(self.module, self.new_graph)

