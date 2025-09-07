import copy

from dataclasses import dataclass

from typing import Any, Callable, NamedTuple, Optional, TYPE_CHECKING, Union



import torch



from ._compatibility import compatibility

from ._symbolic_trace import symbolic_trace

from .graph import Graph

from .graph_module import GraphModule

from .node import Node





if TYPE_CHECKING:

    from .passes.utils.matcher_with_name_node_map_utils import InternalMatch



__all__ = [

    "Match",

    "replace_pattern",

    "replace_pattern_with_filters",

    "ReplacedPatterns",

]





@compatibility(is_backward_compatible=True)

class Match(NamedTuple):

                                         

    anchor: Node

                                                                     

    nodes_map: dict[Node, Node]





@compatibility(is_backward_compatible=False)

@dataclass

class ReplacedPatterns:

                                         

    anchor: Node

                                                                     

    nodes_map: dict[Node, Node]

                                                  

    replacements: list[Node]





def _replace_attributes(gm: GraphModule, replacement: torch.nn.Module) -> None:

    gm.delete_all_unused_submodules()



    if isinstance(replacement, GraphModule):

        replacement.graph.lint()



    def try_get_attr(gm: torch.nn.Module, target: str) -> Optional[Any]:

        module_path, _, attr_name = target.rpartition(".")

        try:

            mod: torch.nn.Module = gm.get_submodule(module_path)

        except AttributeError:

            return None

        attr = getattr(mod, attr_name, None)

        return attr



    for node in gm.graph.nodes:

        if node.op == "call_module" or node.op == "get_attr":

            gm_attr = try_get_attr(gm, node.target)

            replacement_attr = try_get_attr(replacement, node.target)



                                                                       

                                                             

                                                                     

            if gm_attr is not None:

                continue



                                                                        

                                               

            elif replacement_attr is not None:

                new_attr = copy.deepcopy(replacement_attr)

                if isinstance(replacement_attr, torch.nn.Module):

                    gm.add_submodule(node.target, new_attr)

                else:

                    setattr(gm, node.target, new_attr)



                                                                      

                              

            else:

                raise RuntimeError(

                    'Attempted to create a "',

                    node.op,

                    '" node during subgraph rewriting '

                    f"with target {node.target}, but "

                    "the referenced attribute does not "

                    "exist in the replacement GraphModule",

                )



    gm.graph.lint()





@compatibility(is_backward_compatible=True)

def replace_pattern(

    gm: GraphModule,

    pattern: Union[Callable, GraphModule],

    replacement: Union[Callable, GraphModule],

) -> list[Match]:

    

    match_and_replacements = _replace_pattern(gm, pattern, replacement)

    return [

        Match(anchor=m.anchor, nodes_map=m.nodes_map) for m in match_and_replacements

    ]





                                           

@compatibility(is_backward_compatible=False)

def replace_pattern_with_filters(

    gm: GraphModule,

    pattern: Union[Callable, Graph, GraphModule],

    replacement: Union[Callable, Graph, GraphModule, None] = None,

    match_filters: Optional[

        list[Callable[["InternalMatch", Graph, Graph], bool]]

    ] = None,

    ignore_literals: bool = False,

                                                                

    replacement_callback: Optional[

        Callable[["InternalMatch", Graph, Graph], Graph]

    ] = None,

    node_name_match: str = "",

) -> list[ReplacedPatterns]:

    



    return _replace_pattern(

        gm,

        pattern,

        replacement,

        match_filters,

        ignore_literals,

        replacement_callback,

        node_name_match,

    )





def _replace_pattern(

    gm: GraphModule,

    pattern: Union[Callable, Graph, GraphModule],

    replacement: Union[Callable, Graph, GraphModule, None] = None,

    match_filters: Optional[

        list[Callable[["InternalMatch", Graph, Graph], bool]]

    ] = None,

    ignore_literals: bool = False,

                                                                

    replacement_callback: Optional[

        Callable[["InternalMatch", Graph, Graph], Graph]

    ] = None,

    node_name_match: str = "",

) -> list[ReplacedPatterns]:

    from torch.fx.passes.utils.matcher_utils import InternalMatch, SubgraphMatcher



    if match_filters is None:

        match_filters = []



                                                       

    original_graph: Graph = gm.graph



    if isinstance(pattern, GraphModule):

        pattern_graph = pattern.graph

    elif isinstance(pattern, Graph):

        pattern_graph = pattern

    else:

        pattern_graph = symbolic_trace(pattern).graph



    matcher = SubgraphMatcher(

        pattern_graph,

        match_output=False,

        match_placeholder=False,

        remove_overlapping_matches=True,

        ignore_literals=ignore_literals,

    )

    _matches: list[InternalMatch] = matcher.match(

        original_graph, node_name_match=node_name_match

    )



                                                    

    _matches = [

        m

        for m in _matches

        if all(

            match_filter(m, original_graph, pattern_graph)

            for match_filter in match_filters

        )

    ]



    if isinstance(replacement, GraphModule):

        common_replacement_graph = replacement.graph

    elif isinstance(replacement, Graph):

        common_replacement_graph = replacement

    elif callable(replacement):

        common_replacement_graph = symbolic_trace(replacement).graph

    else:

        assert replacement_callback is not None, (

            "Must provide either a replacement GraphModule or a replacement callback"

        )

        common_replacement_graph = None



                                                                                                        

    match_changed_node: dict[Node, Node] = {}



    match_and_replacements = []

    for match in _matches:

        if replacement_callback is not None:

            replacement_graph = replacement_callback(

                match, original_graph, pattern_graph

            )

        else:

            assert common_replacement_graph is not None, (

                "Must provide either a replacement GraphModule or a replacement callback"

            )

            replacement_graph = common_replacement_graph

        replacement_placeholders = [

            n for n in replacement_graph.nodes if n.op == "placeholder"

        ]



                                                                                                   



                                                                      

                                                                       

        assert len(match.placeholder_nodes) == len(replacement_placeholders)

        val_map: dict[Node, Node] = {}

        for rn, gn in zip(replacement_placeholders, match.placeholder_nodes):

            if isinstance(gn, Node):

                val_map[rn] = match_changed_node.get(gn, gn)

                if gn != val_map[rn]:

                                                                                                       

                    gn_ind = match.placeholder_nodes.index(gn)

                    match.placeholder_nodes[gn_ind] = match_changed_node[gn]

                    map_key = list(match.nodes_map.keys())[

                        list(match.nodes_map.values()).index(gn)

                    ]

                    match.nodes_map[map_key] = match_changed_node[gn]

            else:

                val_map[rn] = gn



                                         

        user_nodes: set[Node] = set()

        for n in match.returning_nodes:

            user_nodes.update(n.users)



        first_user_node = None

        if len(user_nodes) == 0:

            first_user_node = None

        elif len(user_nodes) == 1:

            first_user_node = next(iter(user_nodes))

        else:

                                                                                   

                                                                    

            for n in original_graph.nodes:

                if n in user_nodes:

                    first_user_node = n

                    break



        first_next_node = None

        if first_user_node is None:

                                                                                

                                     

            next_node = None

            for n in reversed(original_graph.nodes):

                if n in match.returning_nodes:

                    first_next_node = next_node

                    break

                else:

                    next_node = n

        insert_point = (

            first_user_node if first_user_node is not None else first_next_node

        )

        assert insert_point is not None, "The insert point can't be None"

        with original_graph.inserting_before(insert_point):

            copied_returning_nodes = original_graph.graph_copy(

                replacement_graph, val_map

            )



        if isinstance(copied_returning_nodes, Node):

            copied_returning_nodes = (copied_returning_nodes,)



                                                                    

        replacement_nodes: list[Node] = [

            v for v in val_map.values() if v not in match.placeholder_nodes

        ]



                                                                    

                                                

        assert len(match.returning_nodes) == len(copied_returning_nodes)                          

        for gn, copied_node in zip(match.returning_nodes, copied_returning_nodes):                          

            gn.replace_all_uses_with(copied_node)

            match_changed_node[gn] = copied_node

                                   

        for node in reversed(pattern_graph.nodes):

            if node.op != "placeholder" and node.op != "output":

                gn = match.nodes_map[node]

                gm.graph.erase_node(gn)



        match_and_replacements.append(

            ReplacedPatterns(

                anchor=match.anchors[0],

                nodes_map=match.nodes_map,

                replacements=replacement_nodes,

            )

        )



                                                                  

                      

    gm.recompile()



                                                                     

                                                        

    if isinstance(replacement, torch.nn.Module):

        _replace_attributes(gm, replacement)



    return match_and_replacements

