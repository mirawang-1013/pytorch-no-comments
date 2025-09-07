import logging

import os

from dataclasses import dataclass, field

from typing import Any, Callable, Optional



from torch.fx._compatibility import compatibility

from torch.fx.graph import Graph

from torch.fx.node import Node





__all__ = ["get_source_partitions", "check_subgraphs_connected", "SourcePartition"]





                                                      

def _init_logger() -> logging.Logger:

    logger = logging.getLogger(__name__)



    level = os.environ.get("PYTORCH_MATCHER_LOGLEVEL", "WARNING").upper()

    logger.setLevel(level)

    console = logging.StreamHandler()

    formatter = logging.Formatter("%(filename)s > %(message)s")

    console.setFormatter(formatter)

    console.setLevel(level)

                                    

    logger.addHandler(console)

    logger.propagate = False

    return logger





logger = _init_logger()





@compatibility(is_backward_compatible=False)

@dataclass

class SourcePartition:

                                     

    nodes: list[Node]



                                            

    source: Any



                                                                   

                                                      

    input_nodes: list[Node] = field(default_factory=list)



                                                                        

               

    output_nodes: list[Node] = field(default_factory=list)



                                    

    params: list[Node] = field(default_factory=list)





@compatibility(is_backward_compatible=False)                      

def get_source_partitions(

    graph: Graph,

    wanted_sources: list[Any],

    filter_fn: Optional[Callable[[Node], bool]] = None,

) -> dict[Any, list[SourcePartition]]:

    

    modules: dict[type, dict[str, list[Node]]] = {}



    for node in graph.nodes:

                                                                                

                                                                          

                                                                               

                



                                                                                   

                                                                            

                                                                                     

                                             

        if (source_fn_st := node.meta.get("source_fn_stack", None)) is None and (

            torch_fn := node.meta.get("torch_fn", None)

        ) is not None:

            node_fqn, source_fn = torch_fn

            source_fn_name = source_fn.split(".")[1]

            if source_fn_name in wanted_sources:

                diff_modules = modules.setdefault(source_fn_name, {})

                partition = diff_modules.setdefault(node_fqn, [])

                partition.append(node)



        if (source_fn_st := node.meta.get("source_fn_stack", None)) is not None:

            source_fn = source_fn_st[-1]

            if source_fn[1] in wanted_sources:

                diff_modules = modules.setdefault(source_fn[1], {})

                partition = diff_modules.setdefault(source_fn[0], [])

                partition.append(node)



    def make_partition(nodes: list[Node], module_type: type) -> SourcePartition:

        input_nodes = set()

        output_nodes = set()

        params = set()

        for node in nodes:

            for arg in node.args:

                if isinstance(arg, Node) and arg not in nodes and arg.op != "get_attr":

                    input_nodes.add(arg)



            if node.op == "get_attr":

                params.add(node)

                                                      

                continue



            for user in node.users.keys():

                if user not in nodes:

                    output_nodes.add(node)



        return SourcePartition(

            nodes,

            module_type,

            list(input_nodes),

            list(output_nodes),

            list(params),                          

        )



    ret: dict[type[Any], list[SourcePartition]] = {}



    if filter_fn:

                                                                                                      

                          

        filtered_modules = {}

        for tp, name_to_partition in modules.items():

            filtered_name_to_partition = {

                name: partition

                for name, partition in name_to_partition.items()

                if all(map(filter_fn, partition))

            }

            filtered_modules[tp] = filtered_name_to_partition

        modules = filtered_modules



    for k, v in modules.items():

        ret[k] = [make_partition(partition, k) for partition in v.values()]



    return ret





@compatibility(is_backward_compatible=False)                      

def check_subgraphs_connected(

    subgraph1: SourcePartition, subgraph2: SourcePartition

) -> bool:

    



    for node in reversed(subgraph1.nodes):

        for user in node.users.keys():

            if user in subgraph2.nodes:

                return True

    return False

