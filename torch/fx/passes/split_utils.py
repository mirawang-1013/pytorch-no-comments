                          

import copy

from dataclasses import dataclass, field

from typing import Optional, Union



import torch.fx

from torch.fx._compatibility import compatibility

from torch.fx.graph import map_arg

from torch.fx.passes.utils import HolderModule, lift_subgraph_as_module



from .tools_common import NodeList





__all__ = ["getattr_recursive", "setattr_recursive", "Component", "split_by_tags"]





@compatibility(is_backward_compatible=False)

def getattr_recursive(obj, name):

    for layer in name.split("."):

        if isinstance(obj, torch.nn.ModuleList):

            if hasattr(obj, "_modules") and layer in obj._modules:

                obj = obj._modules[layer]

            else:

                return None

        elif hasattr(obj, layer):

            obj = getattr(obj, layer)

        else:

            return None

    return obj





@compatibility(is_backward_compatible=False)

def setattr_recursive(obj, attr, value):

    if "." not in attr:

        setattr(obj, attr, value)

    else:

        layer = attr.split(".")

        setattr_recursive(getattr(obj, layer[0]), ".".join(layer[1:]), value)





@compatibility(is_backward_compatible=False)

@dataclass

class Component:

    



    graph: torch.fx.Graph

    order: int

    name: str



                                              

    input_placeholders: list = field(default_factory=list)



                                                                        

    orig_inputs: list = field(default_factory=list)



                                                                    

    orig_outputs: list = field(default_factory=list)



                                                                               

    getattr_maps: dict[torch.fx.Node, torch.fx.Node] = field(default_factory=dict)

    constructor_args: list[str] = field(default_factory=list)

    gm: Optional[torch.fx.GraphModule] = None





@compatibility(is_backward_compatible=False)

def split_by_tags(

    gm: torch.fx.GraphModule,

    tags: list[str],

    return_fqn_mapping: bool = False,

    return_tuple: bool = False,

    GraphModuleCls: type[torch.fx.GraphModule] = torch.fx.GraphModule,

) -> Union[torch.fx.GraphModule, tuple[torch.fx.GraphModule, dict[str, str]]]:

    



    def flatten(x: torch.fx.node.Argument) -> NodeList:

        

        r: NodeList = []

        map_arg(x, r.append)

        return r



                                                                        

    node_remapping: dict[torch.fx.Node, torch.fx.Node] = {}



                                                                   

                              

    node_to_component: dict[torch.fx.Node, Component] = {}



                                                      

    tag_to_component: dict[str, Component] = {}



                            

    all_components: list[Component] = []



                                                   

    used_in_main: dict[torch.fx.Node, None] = {}



                             

    main_g = torch.fx.Graph()



                                                                             

    main_remapping: dict[torch.fx.Node, torch.fx.Node] = {}



                                     

    output_node: Optional[torch.fx.Node] = None



                                                                                             

    for tag in tags:

        comp = Component(torch.fx.Graph(), len(all_components), f"{tag}")

        all_components.append(comp)

        tag_to_component[tag] = comp



                                                                 

    for node in gm.graph.nodes:

        if node.op == "output":

            if output_node is not None:

                raise RuntimeError("Multiple output nodes in graph!")

            output_node = node

            continue



                                                                      

        if node.op == "placeholder":

            main_remapping[node] = main_g.placeholder(node.name, type_expr=node.type)

            main_remapping[node].meta = copy.copy(node.meta)

            continue



                                                                     

                                                                               

        if node.op == "get_attr":

            continue



                                                                               

                                                                              

        assert hasattr(node, "tag"), f"Node does not have tag: {node.format_node()}"



        upstream_components = [

            node_to_component[x]

            for x in flatten(node.args) + flatten(node.kwargs)

            if x.op not in {"placeholder", "get_attr"}

        ]



        comp = tag_to_component[node.tag]

        node_to_component[node] = comp



                                              

        mx = max((c.order for c in upstream_components), default=0)



                                                                                        

        assert comp.order >= mx, (

            f"Component {comp.name} order must be >= max of its upstream components, order={comp.order} and max={mx}"

        )



                                                                  

        def remap_func(x):

                                                                                

                                                                     

            if x.op == "get_attr":

                if x not in comp.getattr_maps:

                    comp.getattr_maps[x] = comp.graph.get_attr(

                        x.target, type_expr=x.type

                    )

                    comp.getattr_maps[x].meta = copy.copy(x.meta)

                return comp.getattr_maps[x]



                                                                                     

                                                                                     

                                    

            if x.op != "placeholder" and node_to_component[x] == comp:

                return node_remapping[x]



                                                                                       

                                                            

            if x not in comp.orig_inputs:

                comp.orig_inputs.append(x)

                placeholder = comp.graph.placeholder(x.name, type_expr=x.type)

                placeholder.meta = copy.copy(x.meta)

                comp.input_placeholders.append(placeholder)

                used_in_main[x] = None



            return comp.input_placeholders[comp.orig_inputs.index(x)]



        n = comp.graph.node_copy(node, remap_func)

        n.tag = node.tag                              

        node_remapping[node] = n

        node_to_component[n] = comp



    if output_node is None:

        raise RuntimeError("Graph had no output node!")



    for x in flatten(output_node.args[0]):

        if x.op == "get_attr":

                                                                           

                                                                               

                                                                

            main_remapping[x] = main_g.get_attr(x.name, type_expr=x.type)

        else:

                                                                         

                                       

            used_in_main[x] = None



                                                                                   

                    

    for n in used_in_main:

        if n.op != "placeholder":

            node_to_component[n].orig_outputs.append(n)



                                                     

    orig_to_split_fqn_mapping: dict[str, str] = {}

    for comp in all_components:

        outs = tuple(map(node_remapping.__getitem__, comp.orig_outputs))



        if return_tuple:

            comp.graph.output(outs)

        else:

                                                                          

                                                                            

                                                                            

                                          

            comp.graph.output(outs[0] if len(outs) == 1 else outs)



        comp.gm, comp_orig_to_split_fqn_mapping = lift_subgraph_as_module(

            gm, subgraph=comp.graph, comp_name=comp.name

        )

        orig_to_split_fqn_mapping.update(comp_orig_to_split_fqn_mapping)



                                                  

        main_node = main_g.call_module(

            comp.name,

            args=tuple(map(main_remapping.__getitem__, comp.orig_inputs)),

            kwargs=None,

        )



        if len(outs) == 1 and not return_tuple:

            main_remapping[comp.orig_outputs[0]] = main_node

        else:

            for i, o in enumerate(comp.orig_outputs):

                                                     

                main_remapping[o] = torch.fx.Proxy(main_node)[i].node                       



    main_g.output(map_arg(output_node.args[0], main_remapping.__getitem__))

    main_root = HolderModule({comp.name: comp.gm for comp in all_components})

    main_g._codegen = gm.graph._codegen



                                                                           

                                                                    

    for x in flatten(output_node.args[0]):

        if x.op == "get_attr":

            setattr(main_root, x.name, getattr_recursive(gm, x.target))                          



    result_gm = GraphModuleCls(main_root, main_g)

    if return_fqn_mapping:

        return result_gm, orig_to_split_fqn_mapping



    return result_gm

