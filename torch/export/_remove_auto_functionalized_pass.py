                                                    

                      

 

                                                                       

                                                         





import torch

from torch._higher_order_ops.auto_functionalize import (

    auto_functionalized,

    auto_functionalized_v2,

)

from torch._inductor.fx_passes.post_grad import decompose_auto_functionalized

from torch.export import ExportedProgram

from torch.fx import Graph





def remove_self_clone(graph: Graph) -> None:

    for node in graph.nodes:

        if node.target == torch.ops.aten.copy_.default and node.args[0] == node.args[1]:

            node.replace_all_uses_with(node.args[0])

            graph.erase_node(node)





def unsafe_remove_auto_functionalized_pass(

    ep: ExportedProgram,

) -> ExportedProgram:

    



    with ep.graph_module._set_replace_hook(ep.graph_signature.get_replace_hook()):

        for module in ep.graph_module.modules():

            if not isinstance(module, torch.fx.GraphModule):

                continue

            for node in ep.graph.nodes:

                if (

                    node.op == "call_function" and node.target is auto_functionalized

                ) or (

                    node.op == "call_function" and node.target is auto_functionalized_v2

                ):

                    func = node.args[0]

                    assert isinstance(func, torch._ops.OpOverload)

                                           

                    node.meta["only_clone_these_tensors"] = []

            decompose_auto_functionalized(ep.graph)

            remove_self_clone(ep.graph)

            ep.graph.eliminate_dead_code()



    return ep

