                          



from torch.fx._compatibility import compatibility

from torch.fx.graph import Graph

from torch.fx.graph_module import GraphModule

from torch.fx.passes.utils.matcher_utils import SubgraphMatcher

from torch.nn import Module





__all__ = ["HolderModule", "lift_subgraph_as_module", "compare_graphs"]





@compatibility(is_backward_compatible=False)

class HolderModule(Module):

    



    def __init__(self, d):

        super().__init__()

        for k, v in d.items():

            self.add_module(k, v)





@compatibility(is_backward_compatible=False)

def lift_subgraph_as_module(

    gm: GraphModule,

    subgraph: Graph,

    comp_name: str = "",

    class_name: str = "GraphModule",

) -> tuple[GraphModule, dict[str, str]]:

    



                                                                              

                                                                               

                                                                                   

                                                                            

                                                                                  

                          

    submodule = HolderModule({})

    orig_to_split_fqn_mapping: dict[str, str] = {}

    for n in subgraph.nodes:

        if n.op not in ("call_module", "get_attr"):

            continue



        target = n.target

        assert isinstance(target, str)

        target_name_parts = target.split(".")

        curr = submodule

        orig_gm = gm



        for name in target_name_parts[:-1]:

            if not hasattr(curr, name):

                curr.add_module(name, HolderModule({}))



            curr = getattr(curr, name)

            orig_gm = getattr(orig_gm, name)



        leaf_node_name = target_name_parts[-1]

        leaf_node = getattr(orig_gm, leaf_node_name)



        orig_to_split_fqn_mapping[target] = f"{comp_name}.{target}"

                                             

        setattr(curr, leaf_node_name, leaf_node)



    return GraphModule(submodule, subgraph, class_name), orig_to_split_fqn_mapping





@compatibility(is_backward_compatible=False)

def compare_graphs(left: Graph, right: Graph) -> bool:

    



    matcher = SubgraphMatcher(left, match_output=True, match_placeholder=True)

    matches = matcher.match(right)



    return len(matches) > 0

