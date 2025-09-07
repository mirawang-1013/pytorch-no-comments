import copy

from queue import SimpleQueue

from typing import Optional as _Optional



import torch.fx

from torch.fx._compatibility import compatibility

from torch.fx.graph import Graph

from torch.fx.graph_module import GraphModule

from torch.fx.node import Node

from torch.fx.passes.tools_common import legalize_graph, NodeList, NodeSet

from torch.fx.passes.utils import lift_subgraph_as_module                              





@compatibility(is_backward_compatible=False)

def topo_sort(nodes: NodeList) -> NodeList:

                                                   

    indegree_map = dict.fromkeys(nodes, 0)

    candidates: SimpleQueue[Node] = SimpleQueue()



    for node in nodes:

        for n in node.all_input_nodes:

            if n in indegree_map:

                indegree_map[node] += 1

        if indegree_map[node] == 0:

            candidates.put(node)



    sorted_nodes: NodeList = []

    while not candidates.empty():

        node = candidates.get()

        sorted_nodes.append(node)



        for n in node.users:

            if n in indegree_map:

                indegree_map[n] -= 1

                if indegree_map[n] == 0:

                    candidates.put(n)



    assert len(nodes) == len(sorted_nodes), (

        "topological sorted nodes doesn't have same length as input nodes"

    )



    return sorted_nodes





@compatibility(is_backward_compatible=False)

def validate_partition(partition: NodeList) -> bool:

                                                                                

                                                         



    partition_set = set(partition)



    outputs: NodeList = []

    for node in partition_set:

        for user_node in node.users:

            if user_node not in partition_set:

                                                                 

                outputs.append(user_node)



                                           

                                                                       

                                                                          

    def bfs_find_cycle(root_nodes: NodeList) -> bool:

                                                                   

                                                                         

                                  

        visited: NodeSet = set()



                                                                           

                                                                      

                           

        queue: NodeList = root_nodes

        while queue:

            current = queue.pop()

            visited.add(current)

            if current in partition_set:

                                                                      

                                                   

                return True

            for user_node in current.users:

                if user_node in visited:

                    continue

                queue.append(user_node)

                                         

        return False



                                               

                                

    if bfs_find_cycle(outputs):

        return False



    return True





@compatibility(is_backward_compatible=False)

def fuse_as_graphmodule(

    gm: GraphModule,

    nodes: NodeList,

    module_name: str,

    partition_lookup_table: _Optional[dict[Node, _Optional[int]]] = None,

    *,

    always_return_tuple: bool = False,

) -> tuple[GraphModule, tuple[Node, ...], tuple[Node, ...]]:

    



                                                        



    for node in nodes:

        assert node.graph.owning_module is gm, (

            f"{node} doesn't belong to passed in graph module {gm._get_name()}"

        )

        assert not node._erased, f"{node} has been removed from owning graph"

        assert node in gm.graph._find_nodes_lookup_table, (

            f"{node} is not found in graph module {gm._get_name()}"

        )



                                                                           

    assert validate_partition(nodes), "Invalid partition, found dependency cycles"



                                                                                                   

    if partition_lookup_table is None:

        partition_lookup_table = dict.fromkeys(nodes)



    subgraph = Graph()



    node_to_placeholder: dict[

        Node, Node

    ] = {}                                                               

    node_map: dict[Node, Node] = {}                                                



                                                                      

    def remap_inputs(x: Node) -> Node:

        if x.op == "get_attr":

                                                                            

                               

            pass



        if x in partition_lookup_table:

                                                          

                                                                                                        

            return node_map[x]



        if x not in node_to_placeholder:

                                                                         

            placeholder_node = subgraph.placeholder(x.name, type_expr=x.type)

                                                                                                    

            placeholder_node.meta = copy.copy(x.meta)

            node_to_placeholder[x] = placeholder_node



        return node_to_placeholder[x]



                                     

    for node in nodes:

        new_node = subgraph.node_copy(node, remap_inputs)

        node_map[node] = new_node



                     

    output_mapping: dict[Node, Node] = {}                                          



    for node in nodes:

        for user_node in node.users:

            if user_node not in partition_lookup_table:

                                                                 

                output_mapping[node] = node_map[node]



                                            

    outs = tuple(output_mapping.values())



    if always_return_tuple:

                                                                 

        subgraph.output(outs)

    else:

                                                                                       

        subgraph.output(outs[0] if len(outs) == 1 else outs)



                                

    subgraph.lint()                                 

    fused_gm: GraphModule

    fused_gm, _ = lift_subgraph_as_module(

        gm, subgraph, comp_name="", class_name=module_name

    )



                                                 

    original_inputs: tuple[Node, ...] = tuple(node_to_placeholder.keys())



                                                  

    original_outputs: tuple[Node, ...] = tuple(output_mapping.keys())



    return fused_gm, original_inputs, original_outputs





@compatibility(is_backward_compatible=False)

def insert_subgm(

    gm: GraphModule,

    sub_gm: GraphModule,

    orig_inputs: tuple[Node, ...],

    orig_outputs: tuple[Node, ...],

) -> GraphModule:

                        

    submodule_name = sub_gm.__class__.__name__

    gm.add_submodule(submodule_name, sub_gm)



                                              

    module_node = gm.graph.call_module(submodule_name, args=orig_inputs, kwargs=None)



    output_node = sub_gm.graph.output_node()

    if len(orig_outputs) == 1 and not isinstance(output_node.args[0], tuple):

                                                            

        orig_outputs[0].replace_all_uses_with(module_node, propagate_meta=True)

    else:

        for i, orig_output in enumerate(orig_outputs):

                                                 

            proxy_out = torch.fx.Proxy(module_node)[i].node                       

            orig_output.replace_all_uses_with(proxy_out, propagate_meta=True)



        module_node.meta["val"] = tuple(

            orig_output.meta.get("val", None) for orig_output in orig_outputs

        )

    return gm





@compatibility(is_backward_compatible=False)

def erase_nodes(gm: GraphModule, nodes: NodeList) -> None:

                                                        

    for node in reversed(nodes):

        gm.graph.erase_node(node)





@compatibility(is_backward_compatible=False)

def fuse_by_partitions(

    gm: GraphModule,

    partitions: list[dict[Node, _Optional[int]]],

    prefix: str = "fused_",

    always_return_tuple: bool = False,

) -> GraphModule:

    for partition_id, partition in enumerate(partitions):

        sorted_nodes = topo_sort(list(partition))



        submodule_name = prefix + str(partition_id)

        sub_gm, orig_inputs, orig_outputs = fuse_as_graphmodule(

            gm,

            sorted_nodes,

            submodule_name,

            partition,

            always_return_tuple=always_return_tuple,

        )



        insert_subgm(gm, sub_gm, orig_inputs, orig_outputs)



        erase_nodes(gm, sorted_nodes)



                                                            

    legalize_graph(gm)



    return gm

