import torch

from torch.fx.passes.infra.pass_base import PassBase, PassResult





class _RemoveRuntimeAssertionsPass(PassBase):

    



    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:

        modified = False

        for module in graph_module.modules():

            if not isinstance(module, torch.fx.GraphModule):

                continue

            for node in module.graph.nodes:

                if node.target in [

                    torch.ops.aten._assert_async.msg,

                    torch.ops.aten._assert_scalar.default,

                    torch.ops.aten.sym_constrain_range_for_size.default,

                    torch.ops.aten.sym_constrain_range.default,

                    torch.ops.aten._assert_tensor_metadata.default,

                ]:

                    assert_async_node = node

                    if len(assert_async_node.users) > 0:

                        continue

                    module.graph.erase_node(assert_async_node)

                                                                        

                                                                      

                                                      

                    modified = True



                                                                           

                                                                           

                                                                   

        return PassResult(graph_module, modified)

