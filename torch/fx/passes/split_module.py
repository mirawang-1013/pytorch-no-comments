                          

import inspect

import logging

from collections import OrderedDict

from typing import Any, Callable, Optional



import torch

from torch.fx._compatibility import compatibility

from torch.fx._utils import lazy_format_graph_code

from torch.fx.graph_module import GraphModule

from torch.fx.node import Node





__all__ = ["Partition", "split_module"]

log = _LOGGER = logging.getLogger(__name__)





@compatibility(is_backward_compatible=True)

class Partition:

    def __init__(self, name: str):

        self.name: str = name

        self.submod_name = f"submod_{name}"

        self.node_names: list[str] = []

        self.inputs: dict[str, None] = {}

        self.outputs: dict[str, None] = {}

        self.dependencies: dict[str, None] = {}

        self.dependents: dict[str, None] = {}

        self.graph: torch.fx.graph.Graph = torch.fx.graph.Graph()

        self.environment: dict[Node, Node] = {}

        self.targets: dict[str, Any] = {}



    def __repr__(self) -> str:

        return (

            f"name: {self.name},\n"

            f" nodes: {self.node_names},\n"

            f" inputs: {self.inputs},\n"

            f" outputs: {self.outputs},\n"

            f" partitions depended on: {self.dependencies},\n"

            f" partition dependents: {self.dependents}"

        )





def _get_attr_from_qualname(mod: torch.nn.Module, qualname: str) -> Any:

    attr_val = mod

    for atom in qualname.split("."):                            

        if not hasattr(attr_val, atom):

            raise AttributeError(f"Node target {qualname} not found!")

        attr_val = getattr(attr_val, atom)

    return attr_val





                                     

@compatibility(is_backward_compatible=True)

def split_module(

    m: GraphModule,

    root_m: torch.nn.Module,

    split_callback: Callable[[Node], int],

    qualname_map: Optional[dict[str, str]] = None,

    keep_original_order: Optional[bool] = False,

    keep_original_node_name: Optional[bool] = False,

    keep_original_input_name: bool = True,

):

    



    log.debug(

        "%s",

        lazy_format_graph_code("pre split_module", m, colored=True),

    )



    def construct_graph(

        node: Node,

        base_mod_env: dict[str, Node],

        base_mod_attrs: dict[str, torch.fx.graph_module.GraphModule],

    ):

        if node.op == "placeholder":

            default_value = (

                node.args[0] if len(node.args) > 0 else inspect.Signature.empty

            )

            if keep_original_node_name:

                args = (

                    () if default_value is inspect.Signature.empty else (default_value,)

                )

                base_mod_env[node.name] = base_mod_graph.create_node(

                    "placeholder",

                    node.name,

                    args=args,                          

                    type_expr=node.type,

                )

            else:

                base_mod_env[node.name] = base_mod_graph.placeholder(

                    node.target,                          

                    type_expr=node.type,

                    default_value=default_value,

                )

            base_mod_env[node.name].meta = node.meta.copy()

        elif node.op == "get_attr":

            base_mod_env[node.name] = base_mod_graph.get_attr(node.target)                          

            base_mod_env[node.name].meta = node.meta.copy()

            assert isinstance(node.target, str)

            attr_val = _get_attr_from_qualname(m, node.target)

            base_mod_attrs[node.target] = attr_val                       

        return base_mod_env, base_mod_attrs



    import sympy



    partitions: dict[str, Partition] = {}

    orig_nodes: dict[str, Node] = {}

    symbol_to_node: dict[sympy.Symbol, Node] = {}



    def record_cross_partition_use(def_node: Node, use_node: Optional[Node]):

        from torch.fx.experimental.symbolic_shapes import free_symbols



        defined = getattr(def_node, "_fx_partition", None)

        used = getattr(use_node, "_fx_partition", None)



        log.debug(

            "record_cross_partition_use %s (%s) %s (%s)",

            def_node.name,

            defined,

            use_node.name if use_node is not None else "-",

            used,

        )



        if defined != used:

            if defined is not None:

                def_partition = partitions[defined]

                def_partition.outputs.setdefault(def_node.name)

                if used is not None:

                    def_partition.dependents.setdefault(used)



            if used is not None:

                use_partition = partitions[used]

                use_partition.inputs.setdefault(def_node.name)

                                                                          

                                                                              

                                                    

                if (def_val := def_node.meta.get("example_value")) is not None:

                    for s in sorted(free_symbols(def_val), key=str):

                        s_node = symbol_to_node[s]

                        use_partition.inputs.setdefault(s_node.name)

                        if symbol_to_node[s].op != "placeholder":

                                                                          

                                                                           

                                                                              

                                                                             

                                                                             

                                                                         

                                                                        

                                                           

                            s_defined = getattr(s_node, "_fx_partition", None)

                            if s_defined is not None:

                                s_def_partition = partitions[s_defined]

                                s_def_partition.outputs.setdefault(s_node.name)

                                s_def_partition.dependents.setdefault(used)

                                use_partition.dependencies.setdefault(s_defined)

                if defined is not None:

                    use_partition.dependencies.setdefault(defined)



    def instantiate_node_partition_mapping(node):

        partition_name = str(split_callback(node))

        log.debug(

            "instantiate_node_partition_mapping %s (%s)", node.name, partition_name

        )



                                

        partition = partitions.get(partition_name)

        if partition is None:

            partitions[partition_name] = partition = Partition(partition_name)



        partition.node_names.append(node.name)

        node._fx_partition = partition_name



                                                                       

                                                         

    GLOBAL_STATE_NODES = [

        torch.amp._enter_autocast,

        torch.amp._exit_autocast,

        torch._C._set_grad_enabled,

    ]



                       

                              

                                    

                                                                    

    grad_regions: OrderedDict[Node, set[int]] = OrderedDict()



                           

                              

                                                               

                                                      

                                                     

                                                                 

                                                                          

    autocast_regions: OrderedDict[Node, set[int]] = OrderedDict()

    autocast_exits: dict[Node, Optional[Node]] = {}



    active_grad = None

    active_autocasts = set()



    for node in m.graph.nodes:

                                                                          

                                                                            

                                                                          

                                                                           

                                                                           

                                                                          

                                                              

        if (

            (val := node.meta.get("example_value")) is not None

            and isinstance(val, (torch.SymInt, torch.SymFloat))

            and isinstance(s0 := val.node.expr, sympy.Symbol)

            and s0 not in symbol_to_node

        ):

            symbol_to_node[val.node.expr] = node



        if node.op in ["placeholder", "get_attr", "output"]:

            continue



        instantiate_node_partition_mapping(node)



        if node.op == "call_function" and node.target in GLOBAL_STATE_NODES:

            if node.target == torch._C._set_grad_enabled:

                assert len(node.args) == 1

                assert isinstance(node.args[0], bool)

                active_grad = node

                grad_regions[active_grad] = set({split_callback(node)})

            elif node.target == torch.amp._enter_autocast:

                                                

                assert all(not isinstance(arg, Node) for arg in node.args)

                active_autocasts.add(node)

                autocast_regions[node] = set({split_callback(node)})

                autocast_exits[node] = None

            elif node.target == torch.amp._exit_autocast:

                assert len(node.args) == 1

                autocast_regions[node.args[0]].add(split_callback(node))

                active_autocasts.remove(node.args[0])

                autocast_exits[node.args[0]] = node



        if active_grad is not None:

            grad_regions[active_grad].add(split_callback(node))



        for a in active_autocasts:

            autocast_regions[a].add(split_callback(node))



    assert all(v is not None for v in autocast_exits.values()), "autocast must exit"



    autocast_regions = {k: sorted(v) for k, v in autocast_regions.items()}

    grad_regions = {k: sorted(v) for k, v in grad_regions.items()}



    if _LOGGER.isEnabledFor(logging.DEBUG):

        _LOGGER.debug("autocast_regions: %s", autocast_regions)

        _LOGGER.debug("grad_regions: %s", grad_regions)



    assert_monotonically_increasing = bool(autocast_regions) or bool(grad_regions)



                                 

    highest_partition = -1

    for node in m.graph.nodes:

        orig_nodes[node.name] = node



                                                                                   

                                                                           

        if node.op in ["placeholder", "get_attr"]:

            continue

        if node.op == "output":

            torch.fx.graph.map_arg(

                node.args[0], lambda n: record_cross_partition_use(n, None)

            )

            continue



        if assert_monotonically_increasing:

            pid = split_callback(node)

            assert highest_partition <= pid, (

                "autocast or set_grad_enabled require monotonically increasing partitions:"

                f"highest: {highest_partition}, this node's: {pid}"

            )

            highest_partition = pid



                                                                                            

                                                                                               

        if node.target not in GLOBAL_STATE_NODES:

            torch.fx.graph.map_arg(

                node.args, lambda def_node: record_cross_partition_use(def_node, node)

            )

            torch.fx.graph.map_arg(

                node.kwargs, lambda def_node: record_cross_partition_use(def_node, node)

            )              



    original_partition_order = list(partitions.keys())

                                          

    root_partitions: list[str] = []

    for partition_name, partition in partitions.items():

        if not len(partition.dependencies):

            root_partitions.append(partition_name)



                                                                                          

    sorted_partitions: list[str] = []

    while root_partitions:

        root_partition = root_partitions.pop()

        sorted_partitions.append(root_partition)

        for dependent in partitions[root_partition].dependents:

            partitions[dependent].dependencies.pop(root_partition)              

            if not partitions[dependent].dependencies:

                root_partitions.append(dependent)

    if len(sorted_partitions) != len(partitions):

        raise RuntimeError("cycle exists between partitions!")



                   

    for regions_mapping in [autocast_regions, grad_regions]:

        for node, regions in regions_mapping.items():

            assert len(regions) > 0

            partitions[str(regions[0])].environment[node] = node

            for r in regions[1:]:

                partition = partitions[str(r)]

                new_node = partition.graph.create_node(

                    op=node.op,

                    target=node.target,

                    args=tuple(arg for arg in node.args),

                    kwargs={},

                    type_expr=node.type,

                )

                new_node.meta = (

                    node.meta.copy()

                )                                          

                partition.environment[node] = new_node



                                          

    for partition_name in sorted_partitions:

        partition = partitions[partition_name]

        new_inputs: dict[str, None] = {}



        counter = 0



        for inp in partition.inputs:

            orig_node = orig_nodes[inp]

                                                                             

                                                                           



            def add_placeholder():

                if keep_original_input_name:

                    name = inp

                else:

                    nonlocal counter

                    name = f"arg_{counter}"

                    counter += 1

                placeholder = partition.graph.placeholder(

                    name,

                    type_expr=orig_nodes[inp].type,

                )

                new_inputs[inp] = None

                return placeholder



            if orig_node.op == "get_attr":

                assert isinstance(orig_node.target, str)



                orig_attr = _get_attr_from_qualname(m, orig_node.target)

                if isinstance(orig_attr, torch.nn.Module):

                    placeholder = partition.graph.get_attr(orig_node.target)

                    partition.targets[orig_node.target] = orig_attr

                else:

                    placeholder = add_placeholder()

            else:

                placeholder = add_placeholder()

            placeholder.meta = orig_nodes[inp].meta.copy()

            partition.environment[orig_nodes[inp]] = placeholder

        partition.inputs = new_inputs



                                                                   

    for node in m.graph.nodes:

        if hasattr(node, "_fx_partition"):

            partition = partitions[node._fx_partition]



                                                                                                

            environment = partition.environment

            gathered_args = torch.fx.graph.map_arg(node.args, lambda n: environment[n])

            gathered_kwargs = torch.fx.graph.map_arg(

                node.kwargs, lambda n: environment[n]

            )



            if node.op not in ["call_module", "get_attr"]:

                target = node.target

            else:

                target_attr = _get_attr_from_qualname(m, node.target)

                target = node.target.replace(".", "_")

                partition.targets[target] = target_attr

                                                                                 

                if qualname_map is not None:

                                                                                    

                                                                                    

                    qualname = f"{partition.submod_name}.{target}"

                    qualname_map[qualname] = node.target



            assert isinstance(gathered_args, tuple)

            assert isinstance(gathered_kwargs, dict)

            name = node.name if keep_original_node_name else None

            new_node = partition.graph.create_node(

                op=node.op,

                target=target,

                args=gathered_args,

                kwargs=gathered_kwargs,

                type_expr=node.type,

                name=name,

            )

            new_node.meta = node.meta.copy()

            partition.environment[node] = new_node



                   

    for regions_mapping in [autocast_regions]:

        for node in reversed(regions_mapping):

            regions = regions_mapping[node]

            assert len(regions) > 0

            for r in regions[:-1]:

                partition = partitions[str(r)]

                exit_node = autocast_exits[node]

                assert exit_node is not None, "Missing exit node"

                new_node = partition.graph.create_node(

                    op=exit_node.op,

                    target=exit_node.target,

                    args=(partition.environment[node],),

                    kwargs={},

                    type_expr=exit_node.type,

                )

                new_node.meta = (

                    exit_node.meta.copy()

                )                                          



                                                                  

    orig_mod_env: dict[str, Node] = {}

                                            

    base_mod_env: dict[str, Node] = {}

    base_mod_graph: torch.fx.graph.Graph = torch.fx.graph.Graph()

    base_mod_attrs: dict[str, torch.fx.graph_module.GraphModule] = {}

    if not keep_original_order:

        for node in m.graph.nodes:

            base_mod_env, base_mod_attrs = construct_graph(

                node, base_mod_env, base_mod_attrs

            )



    else:

                                                            

        for node in m.graph.nodes:

            orig_mod_env[node.name] = node



                                                                              

                                                                     

                                                  

                                                                          

                                                                             



    construct_order_partitions = (

        sorted_partitions if not keep_original_order else original_partition_order

    )



    already_constructed_attr_nodes = set()



                                                                            

                                              

    original_order = [node for node in m.graph.nodes if node.op == "placeholder"]



    for partition_name in construct_order_partitions:

        partition = partitions[partition_name]



                                   

        output_vals = tuple(

            partition.environment[orig_nodes[name]] for name in partition.outputs

        )



                                                                   

        num_output_vals = len(output_vals)

        if num_output_vals == 1:

            partition.graph.output(output_vals[0])

        elif num_output_vals > 1:

            partition.graph.output(output_vals)

        else:

                                                                  

            partition.graph.output(())



        if keep_original_order:

                                                                 

            orig_mod_attr_nodes: list[Node] = [

                orig_mod_env[key]

                for key in partition.inputs

                if key not in original_order

            ]



            for node in original_order:

                if node in already_constructed_attr_nodes:

                    continue                                             

                base_mod_env, _based_mod_attrs = construct_graph(

                    node, base_mod_env, base_mod_attrs

                )

                already_constructed_attr_nodes.add(node)



                                                      

            for node in orig_mod_attr_nodes:                              

                if node in already_constructed_attr_nodes:

                    continue

                base_mod_env, base_mod_attrs = construct_graph(

                    node, base_mod_env, base_mod_attrs

                )

                already_constructed_attr_nodes.add(node)



        base_mod_attrs[partition.submod_name] = torch.fx.graph_module.GraphModule(

            partition.targets, partition.graph

        )              



                                                   

        output_val = base_mod_graph.call_module(

            partition.submod_name,

            tuple(base_mod_env[name] for name in partition.inputs),

        )



        num_outputs = len(partition.outputs)

        if num_outputs > 1:

                                                          

            output_val_proxy = torch.fx.proxy.Proxy(output_val)

            for i, output_name in enumerate(partition.outputs):

                base_mod_env[output_name] = output_val_proxy[i].node                       

        elif num_outputs == 1:

            base_mod_env[next(iter(partition.outputs))] = output_val



                                                                     

                                                                                     

                          

                                                                                      

    if keep_original_order and not base_mod_env:

        for node in m.graph.nodes:

            base_mod_env, base_mod_attrs = construct_graph(

                node, base_mod_env, base_mod_attrs

            )



                                                                                        

    for node in m.graph.nodes:

        if node.op == "output":

            base_mod_graph.output(

                torch.fx.graph.map_arg(node.args[0], lambda n: base_mod_env[n.name])

            )              



    ret = torch.fx.graph_module.GraphModule(base_mod_attrs, base_mod_graph)

    log.debug(

        "%s",

        lazy_format_graph_code("post split_module", ret, colored=True),

    )

    return ret

