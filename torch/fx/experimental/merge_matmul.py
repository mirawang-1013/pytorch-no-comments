                          

import itertools

import operator



import torch

from torch.fx._symbolic_trace import symbolic_trace

from torch.fx.node import Node

from torch.fx.passes.tools_common import legalize_graph





def split_result_tensors(

    result: torch.Tensor, inputs: list[torch.Tensor]

) -> tuple[torch.Tensor, ...]:

    

                                                                             

                                   

    if isinstance(result, torch.fx.Proxy):

        splits = [0] * len(inputs)

    else:

        splits = [x.shape[0] for x in inputs]



    return torch.split(result, splits)





def may_depend_on(a: Node, b: Node, search_depth: int = 6):

    

                                           

    if a == b:

        return True



                                                

    if len(a.all_input_nodes) == 0:

        return False



                                                                       

                                                      

    if search_depth == 0:

        return True



                                        

    for inp in a.all_input_nodes:

        if may_depend_on(inp, b, search_depth - 1):

            return True



    return False





def are_nodes_independent(nodes: list[Node]):

    

                             

    for i, j in itertools.combinations(nodes, 2):

        if may_depend_on(i, j) or may_depend_on(j, i):

            return False



    return True





def merge_matmul(in_mod: torch.nn.Module):

    

    gm = symbolic_trace(in_mod)



    rhs_users: dict[Node, list[Node]] = {}

    lhs_users: dict[Node, list[Node]] = {}



                                                                                      

                                               

    for node in gm.graph.nodes:

        if node.op != "call_function" or node.target is not torch.matmul:

            continue



        lhs, rhs = node.args



                                                                     

                                                                

                   

        lhs = lhs.target if lhs.op == "get_attr" else lhs

        rhs = rhs.target if rhs.op == "get_attr" else rhs



        lhs_users.setdefault(lhs, []).append(node)

        rhs_users.setdefault(rhs, []).append(node)



    for rhs, mms in rhs_users.items():

                                                                   

        if len(mms) < 2:

            continue



                                                                          

                                                

        if not are_nodes_independent(mms):

            continue



        lhs_vals = [mm.args[0] for mm in mms]



                           

                                                                    

        lhs = [gm.graph.get_attr(l) if isinstance(l, str) else l for l in lhs_vals]

        rhs = gm.graph.get_attr(rhs) if isinstance(rhs, str) else rhs



                                           

        merge_mm_cat = gm.graph.call_function(torch.cat, (lhs,), {})



                                                                                    

                                                                                             

                                                     

        merge_mm = gm.graph.call_function(

            torch.matmul,

            (

                merge_mm_cat,

                rhs,

            ),

            {},

        )



                                                                                    

                                                      

        merge_mm_split = gm.graph.call_function(

            split_result_tensors, (merge_mm, lhs), {}

        )

        merge_mm_res = [

            gm.graph.call_function(operator.getitem, (merge_mm_split, out), {})

            for out in range(len(lhs))

        ]



                                                                                                                    

        for old, new in zip(mms, merge_mm_res):

            old.replace_all_uses_with(new)

            gm.graph.erase_node(old)



                                                                                         

                                                                            

        legalize_graph(gm)



    gm.recompile()

    gm.graph.lint()

    return gm

