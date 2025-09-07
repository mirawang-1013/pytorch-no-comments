                          



from torch.ao.quantization.pt2e.utils import _is_sym_size_node

from torch.ao.quantization.quantizer.quantizer import QuantizationAnnotation

from torch.fx import Node





def _annotate_input_qspec_map(node: Node, input_node: Node, qspec):

    quantization_annotation = node.meta.get(

        "quantization_annotation", QuantizationAnnotation()

    )

    if quantization_annotation.input_qspec_map is None:

        quantization_annotation.input_qspec_map = {}

    quantization_annotation.input_qspec_map[input_node] = qspec

    node.meta["quantization_annotation"] = quantization_annotation





def _annotate_output_qspec(node: Node, qspec):

    quantization_annotation = node.meta.get(

        "quantization_annotation", QuantizationAnnotation()

    )

    quantization_annotation.output_qspec = qspec

    node.meta["quantization_annotation"] = quantization_annotation





def _node_only_used_for_sym_size(node: Node, partition_nodes: list[Node]):

    

    if _is_sym_size_node(node):

        return True



    return all(

        ((user not in partition_nodes) or _is_sym_size_node(user))

        for user in node.users

    )





def _get_module_name_filter(module_name: str):

    



    def module_name_filter(n: Node) -> bool:

                    

                                                                   

                                                                                                       

           

                                                      

        nn_module_stack = n.meta.get("nn_module_stack", {})



        def _normalize_path(n):

            prefix = 0

                                                                                                                      

            if n.startswith("L['self']."):

                prefix = len("L['self'].")

            return n[prefix:]



        names = [_normalize_path(n) for n, _ in nn_module_stack.values()]

        return module_name in names



    return module_name_filter

