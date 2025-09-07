



from typing import NoReturn, Optional, Union



import torch.fx as fx



from .descriptors import (

    AOTInput,

    AOTOutput,

    BufferAOTInput,

    DifferentiableAOTInput,

    DifferentiableAOTOutput,

    GradAOTOutput,

    ParamAOTInput,

    PlainAOTInput,

    PlainAOTOutput,

    SubclassGetAttrAOTInput,

    SubclassGetAttrAOTOutput,

    TangentAOTInput,

)





def _raise_autograd_subclass_not_implemented(

    n: fx.Node, desc: Union[AOTInput, AOTOutput]

) -> NoReturn:

    raise RuntimeError(

        "Subclasses are currently not supported by this function, but a desugared subclass input "

        f"was found at {n} ({desc}).  The problem is "

        "that there may not necessarily be a 1-1 correspondence between primals/tangents/outputs/grads "

        "when subclasses are involved: for example, the primal might be a plain tensor "

        "but the tangent a tensor subclass that desugared into multiple plain tensors. "

        "It is not clear what exactly you would like this function to do in this case "

        "(Collect all nodes for the subclass together?  Match up the inner nodes if "

        "subclasses match exactly?)  If you have a concrete use case, please file an "

        "issue so we can understand it and design an API that works for your case."

    )





def get_all_input_and_grad_nodes(

    g: fx.Graph,

) -> dict[DifferentiableAOTInput, tuple[fx.Node, Optional[fx.Node]]]:

    

    input_index: dict[DifferentiableAOTInput, tuple[fx.Node, Optional[fx.Node]]] = {}

    for n in g.nodes:

        if n.op == "placeholder":

            desc = n.meta["desc"]

                                                                

            if not isinstance(desc, DifferentiableAOTInput):

                continue

            if isinstance(desc, SubclassGetAttrAOTInput):

                _raise_autograd_subclass_not_implemented(n, desc)

            input_index[desc] = (n, None)

        elif n.op == "output":

            assert "desc" in n.meta, (n, n.meta)

            desc = n.meta["desc"]

            for sub_n, sub_desc in zip(n.args[0], desc):

                if isinstance(sub_desc, SubclassGetAttrAOTOutput):

                    _raise_autograd_subclass_not_implemented(sub_n, sub_desc)

                if isinstance(sub_desc, GradAOTOutput):

                    inp, grad = input_index[sub_desc.grad_of]

                    assert grad is None, (sub_n, sub_desc, input_index)

                    input_index[sub_desc.grad_of] = (inp, sub_n)

    return input_index





def get_all_output_and_tangent_nodes(

    g: fx.Graph,

) -> dict[DifferentiableAOTOutput, tuple[fx.Node, Optional[fx.Node]]]:

    

    output_index: dict[DifferentiableAOTOutput, tuple[fx.Node, Optional[fx.Node]]] = {}

    for n in g.nodes:

        if n.op == "output":

            desc = n.meta["desc"]

            for sub_n, sub_d in zip(n.args[0], desc):

                                                                     

                if not isinstance(sub_d, DifferentiableAOTOutput):

                    continue

                if isinstance(sub_d, SubclassGetAttrAOTOutput):

                    _raise_autograd_subclass_not_implemented(sub_n, sub_d)

                output_index[sub_d] = (sub_n, None)

    for n in g.nodes:

        if n.op == "placeholder":

            desc = n.meta["desc"]

            if isinstance(desc, SubclassGetAttrAOTInput):

                _raise_autograd_subclass_not_implemented(n, desc)

            if isinstance(desc, TangentAOTInput):

                out, tangent = output_index[desc.output]

                assert tangent is None, (n, desc, output_index)

                output_index[desc.output] = (out, n)

    return output_index





def get_param_and_grad_nodes(

    graph: fx.Graph,

) -> dict[ParamAOTInput, tuple[fx.Node, Optional[fx.Node]]]:

    

    return {

        desc: (n, g)

        for desc, (n, g) in get_all_input_and_grad_nodes(graph).items()

        if isinstance(desc, ParamAOTInput)

    }





def get_plain_input_and_grad_nodes(

    graph: fx.Graph,

) -> dict[PlainAOTInput, tuple[fx.Node, Optional[fx.Node]]]:

    

    return {

        desc: (n, g)

        for desc, (n, g) in get_all_input_and_grad_nodes(graph).items()

        if isinstance(desc, PlainAOTInput)

    }





def get_plain_output_and_tangent_nodes(

    graph: fx.Graph,

) -> dict[PlainAOTOutput, tuple[fx.Node, Optional[fx.Node]]]:

    

    return {

        desc: (n, g)

        for desc, (n, g) in get_all_output_and_tangent_nodes(graph).items()

        if isinstance(desc, PlainAOTOutput)

    }





def _raise_fqn_subclass_not_implemented(

    n: fx.Node, desc: Union[AOTInput, AOTOutput]

) -> NoReturn:

    raise RuntimeError(

        "Subclasses are currently not supported by this function, but a desugared subclass input "

        f"was found at {n} ({desc}).  The problem is "

        "that there may not necessarily be a 1-1 correspondence between a FQN and a plain tensor "

        "when subclasses are involved: for example, a parameter that is a subclass "

        "would desugar into multiple plain tensors, which we can't uniquely assign the "

        "FQN to.  It's not clear what you want the API to do in this case: do you want to "

        "instead return a struct of nodes showing how to assemble the subclass?  But you "

        "don't (directly) have the metadata for the subclass?  If you have a concrete use "

        "case, please file an issue so we can understand it and design an API that works for your case."

    )





def get_named_param_nodes(graph: fx.Graph) -> dict[str, fx.Node]:

    

    r = {}

    for n in graph.nodes:

        if n.op == "placeholder":

            desc = n.meta["desc"]

            if isinstance(desc, SubclassGetAttrAOTInput):

                _raise_fqn_subclass_not_implemented(n, desc)

            elif isinstance(desc, ParamAOTInput):

                r[desc.target] = n

    return r





def get_named_buffer_nodes(graph: fx.Graph) -> dict[str, fx.Node]:

    

    r = {}

    for n in graph.nodes:

        if n.op == "placeholder":

            desc = n.meta["desc"]

            if isinstance(desc, SubclassGetAttrAOTInput):

                _raise_fqn_subclass_not_implemented(n, desc)

            elif isinstance(desc, BufferAOTInput):

                r[desc.target] = n

    return r





def get_param_nodes(graph: fx.Graph) -> list[fx.Node]:

    

    return list(get_named_param_nodes(graph).values())





def get_buffer_nodes(graph: fx.Graph) -> list[fx.Node]:

    

    return list(get_named_buffer_nodes(graph).values())

