                          

from typing import Any, Optional, Union



import torch

from torch._subclasses import FakeTensor

from torch.ao.quantization import (

    CUSTOM_KEY,

    NUMERIC_DEBUG_HANDLE_KEY,

    ObserverOrFakeQuantize,

    QConfigMapping,

)

from torch.ao.quantization.fx.custom_config import PrepareCustomConfig

from torch.ao.quantization.fx.prepare import (

    _create_obs_or_fq_from_qspec,

    _insert_obs_or_fq,

    _is_activation_post_process_node,

    _save_state,

)

from torch.ao.quantization.qconfig import QConfigAny

from torch.ao.quantization.quantizer import (

    EdgeOrNode,

    QuantizationSpecBase,

    SharedQuantizationSpec,

)

from torch.fx import Graph, GraphModule, Node

from torch.fx.node import Argument





                                 

__all__ = [

    "prepare",

]





def _find_root_edge_or_node(

    edge_or_node: EdgeOrNode, shared_with_map: dict[EdgeOrNode, EdgeOrNode]

) -> EdgeOrNode:

    

    parent = shared_with_map[edge_or_node]

    if parent == edge_or_node:

        return edge_or_node

    root = _find_root_edge_or_node(parent, shared_with_map)

                      

    shared_with_map[edge_or_node] = root

    return root





def _union(

    parent: EdgeOrNode,

    child: EdgeOrNode,

    shared_with_map: dict[EdgeOrNode, EdgeOrNode],

) -> None:

    

    root_parent = _find_root_edge_or_node(parent, shared_with_map)

    root_child = _find_root_edge_or_node(child, shared_with_map)

                                                                         

    shared_with_map[root_child] = root_parent





def _update_shared_with(

    child: EdgeOrNode,

    qspec: QuantizationSpecBase,

    shared_with_map: dict[EdgeOrNode, EdgeOrNode],

):

    

    if isinstance(qspec, SharedQuantizationSpec):

        parent = qspec.edge_or_node

                                                                              

                                                                         

        _union(parent, child, shared_with_map)





def _unwrap_shared_qspec(

    qspec: QuantizationSpecBase,

    edge_or_node_to_qspec: dict[EdgeOrNode, QuantizationSpecBase],

    shared_with_map: dict[EdgeOrNode, EdgeOrNode],

) -> QuantizationSpecBase:

    

    if isinstance(qspec, SharedQuantizationSpec):

        sharing_with = qspec.edge_or_node

        root = _find_root_edge_or_node(sharing_with, shared_with_map)

        qspec = edge_or_node_to_qspec[root]

        return _unwrap_shared_qspec(qspec, edge_or_node_to_qspec, shared_with_map)

    return qspec





def _has_same_attr(

    qspec_a: QuantizationSpecBase, qspec_b: QuantizationSpecBase, attr_name: str

):

    return (

        hasattr(qspec_a, attr_name)

        and hasattr(qspec_b, attr_name)

        and getattr(qspec_a, attr_name) == getattr(qspec_b, attr_name)

    ) or (not hasattr(qspec_a, attr_name) and not hasattr(qspec_b, attr_name))





def _get_edge_or_node_to_qspec(

    model: torch.fx.GraphModule,

) -> dict[EdgeOrNode, QuantizationSpecBase]:

    

    edge_or_node_to_qspec: dict[EdgeOrNode, QuantizationSpecBase] = {}

    for n in model.graph.nodes:

        if hasattr(n, "meta") and "quantization_annotation" in n.meta:

            qa = n.meta["quantization_annotation"]

            for input_to_n, qspec in qa.input_qspec_map.items():

                input_edge = (input_to_n, n)

                edge_or_node_to_qspec[input_edge] = qspec

            if qa.output_qspec is not None:

                output_node = n

                qspec = qa.output_qspec

                edge_or_node_to_qspec[output_node] = qspec

    return edge_or_node_to_qspec





def _union_input_edge_with(

    input_edge,

    input_edge_root_qspec,

    edge_or_node,

    edge_or_node_to_qspec,

    shared_with_map,

):

    

    root_qspec = None

    if edge_or_node in edge_or_node_to_qspec:

        qspec = edge_or_node_to_qspec[edge_or_node]

        root_qspec = _unwrap_shared_qspec(qspec, edge_or_node_to_qspec, shared_with_map)

                                                   

    if root_qspec is not None and all(

        _has_same_attr(root_qspec, input_edge_root_qspec, attr)

        for attr in [

            "dtype",

            "is_dynamic",

            "quant_min",

            "quant_max",

            "qscheme",

            "ch_axis",

            "scale",

            "zero_point",

        ]

    ):

                                                                                     

                                                                                       

                        

                                                                         

        _union(edge_or_node, input_edge, shared_with_map)





def _get_edge_or_node_to_group_id(

    edge_or_node_to_qspec: dict[EdgeOrNode, QuantizationSpecBase],

) -> dict[EdgeOrNode, int]:

    

                                                                                             

                           

    shared_with_map: dict[EdgeOrNode, EdgeOrNode] = {

        k: k for k in edge_or_node_to_qspec.keys()

    }

    for edge_or_node, qspec in edge_or_node_to_qspec.items():

        if isinstance(edge_or_node, torch.fx.Node):

            output_node = edge_or_node

            _update_shared_with(output_node, qspec, shared_with_map)

        else:

            input_edge = edge_or_node

            input_edge_root_qspec = _unwrap_shared_qspec(

                qspec, edge_or_node_to_qspec, shared_with_map

            )



            assert isinstance(input_edge, tuple)

            arg, n = input_edge

            if n.meta["quantization_annotation"].allow_implicit_sharing:

                                                                                                                 

                                                                                  

                                    

                                     

                                                                                           

                                                              

                                                                                                    

                                                                                         

                                                                                                                     

                                                                                                              

                                            

                                                                                                              

                                                                                                

                                                                              



                                                               

                             

                if not isinstance(arg, Node) or not isinstance(n, Node):

                    raise Exception(                

                        f"Expected input_edge to have type Tuple[Node, Node], but got: {arg, n}"

                    )

                for user in arg.users:

                    if user is n:

                        continue

                    arg_to_user_edge = (arg, user)

                    _union_input_edge_with(

                        input_edge,

                        input_edge_root_qspec,

                        arg_to_user_edge,

                        edge_or_node_to_qspec,

                        shared_with_map,

                    )



                                                      

                _union_input_edge_with(

                    input_edge,

                    input_edge_root_qspec,

                    arg,

                    edge_or_node_to_qspec,

                    shared_with_map,

                )



            _update_shared_with(input_edge, qspec, shared_with_map)



                                                                                                

    cur_group_id = 0

    edge_or_node_to_group_id: dict[EdgeOrNode, int] = {}

    for edge_or_node in shared_with_map.keys():

        root = _find_root_edge_or_node(edge_or_node, shared_with_map)

        if root not in edge_or_node_to_group_id:

            edge_or_node_to_group_id[root] = cur_group_id

            cur_group_id += 1

        edge_or_node_to_group_id[edge_or_node] = edge_or_node_to_group_id[root]



    return edge_or_node_to_group_id





def _get_obs_or_fq_map(

    edge_or_node_to_group_id: dict[EdgeOrNode, int],

    edge_or_node_to_qspec: dict[EdgeOrNode, QuantizationSpecBase],

    is_qat: bool,

) -> dict[EdgeOrNode, ObserverOrFakeQuantize]:

    

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize] = {}

    group_id_to_obs_or_fq: dict[int, ObserverOrFakeQuantize] = {}

    for edge_or_node, qspec in edge_or_node_to_qspec.items():

        group_id = edge_or_node_to_group_id[edge_or_node]

        if group_id not in group_id_to_obs_or_fq:

                                                                                                        

                                                                 

            group_id_to_obs_or_fq[group_id] = _create_obs_or_fq_from_qspec(

                qspec, obs_or_fq_map, is_qat

            )

        obs_or_fq_map[edge_or_node] = group_id_to_obs_or_fq[group_id]

    return obs_or_fq_map





def _maybe_insert_input_observer_for_arg_or_kwarg(

    node: Union[Node, Any],

    arg: Argument,

    qconfig: QConfigAny,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> Argument:

    

                                          

                               

    if isinstance(arg, (list, tuple)):

        new_arg_to_return = []

        for inner_arg in arg:

            new_inner_arg = _maybe_insert_input_observer_for_arg_or_kwarg(

                node,

                inner_arg,

                qconfig,

                model,

                named_modules,

                obs_or_fq_map,

                is_qat,

            )

            new_arg_to_return.append(new_inner_arg)

        return type(arg)(new_arg_to_return)



    if not isinstance(arg, Node):

        return arg

    assert isinstance(arg, Node)

                           

    new_arg = arg



                                                                                                   

    original_arg = arg

    while _is_activation_post_process_node(original_arg, named_modules):

        original_arg = original_arg.args[0]                            

    assert isinstance(original_arg, Node), (

        f"expect original argument to be a Node, but got: {type(original_arg)}"

    )



    input_edge = (original_arg, node)

    if input_edge not in obs_or_fq_map:

        return new_arg

                                     

    input_edge_obs_or_fq = obs_or_fq_map[input_edge]

    if input_edge_obs_or_fq is None:

        return new_arg



    arg_as_output_obs_or_fq = obs_or_fq_map.get(original_arg, None)

                                                                                        

                                                  

    if arg_as_output_obs_or_fq is not None and id(arg_as_output_obs_or_fq) == id(

        input_edge_obs_or_fq

    ):

        return new_arg



                                                            



                                                                                                    

              

                                            

                            

     

                                                      

                                            

                                           

    for maybe_obs_node in arg.users.keys():

        if not _is_activation_post_process_node(maybe_obs_node, named_modules):

            continue

        maybe_obs_mod = named_modules[maybe_obs_node.target]                       

        if id(maybe_obs_mod) == id(input_edge_obs_or_fq):

            return maybe_obs_node



    assert isinstance(model.graph, Graph)

    new_arg = _insert_obs_or_fq(

        arg, input_edge_obs_or_fq, model, named_modules, model.graph

    )

    return new_arg





def _maybe_insert_input_observers_for_node(

    node: Node,

    qconfig: QConfigAny,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> None:

    

                                                                        

                                                                

    new_args = []

    for arg in node.args:

        new_arg = _maybe_insert_input_observer_for_arg_or_kwarg(

            node,

            arg,

            qconfig,

            model,

            named_modules,

            obs_or_fq_map,

            is_qat,

        )

        new_args.append(new_arg)



                                                                             

                                                                         

                                           

    assert (

        node.target == torch.ops.aten.clone.default

        or node.target == torch.ops.aten.zeros_like.default

        or node.target == torch.ops.aten.gelu.default

        or len(node.kwargs) == 0

    ), " expecting kwargs for aten op IR to be empty"



                                              

    node.args = tuple(new_args)





def _maybe_insert_output_observer_for_node(

    node: Node,

    model: torch.nn.Module,

    named_modules: dict[str, torch.nn.Module],

    graph: Graph,

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

) -> Optional[Node]:

    if node in obs_or_fq_map:

        output_act_obs_or_fq = obs_or_fq_map[node]

        new_output = _insert_obs_or_fq(

            node, output_act_obs_or_fq, model, named_modules, graph

        )

                                                                                       

        if (

            isinstance(node, Node)

            and isinstance(new_output, Node)

            and CUSTOM_KEY in node.meta

            and NUMERIC_DEBUG_HANDLE_KEY in node.meta[CUSTOM_KEY]

        ):

            if CUSTOM_KEY not in new_output.meta:

                new_output.meta[CUSTOM_KEY] = {}

            new_output.meta[CUSTOM_KEY][NUMERIC_DEBUG_HANDLE_KEY] = node.meta[

                CUSTOM_KEY

            ][NUMERIC_DEBUG_HANDLE_KEY]

        return new_output

    return None





def _maybe_insert_input_and_output_observers_for_node(

    node: Node,

    model: torch.fx.GraphModule,

    obs_or_fq_map: dict[EdgeOrNode, ObserverOrFakeQuantize],

    is_qat: bool,

):

    this_node_quantization_annotation = (

        node.meta["quantization_annotation"]

        if "quantization_annotation" in node.meta

        else None

    )

    if this_node_quantization_annotation is None:

        return



    named_modules = dict(model.named_modules(remove_duplicate=False))

    _maybe_insert_input_observers_for_node(

        node,

        None,           

        model,

        named_modules,

        obs_or_fq_map,

        is_qat,

    )



    output_is_a_tensor = "val" in node.meta and isinstance(node.meta["val"], FakeTensor)

    if not output_is_a_tensor:

        return



                                                         

    maybe_output_obs_node = _maybe_insert_output_observer_for_node(

        node, model, named_modules, model.graph, obs_or_fq_map, is_qat

    )



    if maybe_output_obs_node is None:

        return

                                                              

                                  

     

                         

                

                       

     

        

     

                               

                       

                       

     

                                                             

                                                     

    orig_users = list(node.users.keys())

    for user_node in orig_users:

        if user_node is maybe_output_obs_node:

            continue

        user_node.replace_input_with(node, maybe_output_obs_node)





def prepare(

    model: GraphModule,

    node_name_to_scope: dict[str, tuple[str, type]],

    is_qat: bool,

    obs_or_fq_callback=None,

) -> GraphModule:

                                                                            

                                                                    

    nodes_before_observation = list(model.graph.nodes)



                                                                                               

                                                                              

                                                                                                      

              

    edge_or_node_to_qspec = _get_edge_or_node_to_qspec(model)

    edge_or_node_to_group_id = _get_edge_or_node_to_group_id(edge_or_node_to_qspec)

    obs_or_fq_map = _get_obs_or_fq_map(

        edge_or_node_to_group_id, edge_or_node_to_qspec, is_qat

    )

    if obs_or_fq_callback:

        obs_or_fq_callback(model, obs_or_fq_map)



    for node in nodes_before_observation:

                                                      

        _maybe_insert_input_and_output_observers_for_node(

            node, model, obs_or_fq_map, is_qat

        )



    model = GraphModule(model, model.graph)



    _save_state(

        model,

        {},                        

        node_name_to_scope,

        PrepareCustomConfig(),

        {},                                     

        QConfigMapping(),

        is_qat,

        set(),                       

    )

    return model

