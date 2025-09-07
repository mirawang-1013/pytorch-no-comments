                          

"""Common utilities and functions for flex attention kernels"""



import math

from collections.abc import Sequence

from pathlib import Path

from typing import Any, Optional, Union



import sympy



import torch

from torch._inductor.virtualized import V

from torch.utils._ordered_set import OrderedSet

from torch.utils._pytree import tree_map



from ...ir import (

    ComputedBuffer,

    ExternKernel,

    FixedLayout,

    FlexibleLayout,

    get_fill_order,

    InputBuffer,

    IRNode,

    MutationLayoutSHOULDREMOVE,

    Scatter,

    ShapeAsConstantBuffer,

    StorageBox,

    Subgraph,

    TensorBox,

)

from ...lowering import (

    _full,

    check_and_broadcast_indices,

    expand,

    index_output_size_and_inner_fn,

    to_dtype,

)

from ...select_algorithm import realize_inputs





SubgraphResults = Union[list[Optional[ComputedBuffer]], Optional[ComputedBuffer]]





def zeros_and_scatter_lowering(shape: list[int], indices, values):

    

                                           

    grad = _full(0, values.get_device(), torch.float32, shape)

    assert isinstance(grad, TensorBox)

    grad.realize()

    x_size = grad.get_size()

    values = to_dtype(values, grad.get_dtype())

    indices_loaders = [i.make_loader() if i is not None else None for i in indices]

    indices, tensor_indices = check_and_broadcast_indices(indices, grad.get_device())

                                                                              

    tensor_size = list(indices[tensor_indices[0]].get_size())

    indexed_size = [x_size[i] for i in range(len(indices))]



    expected_vals_size, inner_fn = index_output_size_and_inner_fn(

        x_size,

        indices,

        tensor_indices,

        tensor_size,

        indices_loaders,

        indexed_size,

        None,

        check=True,

    )



    values = expand(values, expected_vals_size)

    device = grad.get_device()

    assert device is not None

    scatter = Scatter(

        device=device,

        dtype=grad.get_dtype(),

        inner_fn=values.make_loader(),

        ranges=expected_vals_size,                

        output_indexer=inner_fn,

        scatter_mode="atomic_add",

    )



    buffer = ComputedBuffer(

        name=grad.data.data.name,                              

        layout=MutationLayoutSHOULDREMOVE(grad),

        data=scatter,

    )

    return buffer





def get_fwd_subgraph_outputs(

    subgraph_buffer: SubgraphResults, mask_graph_buffer: SubgraphResults

) -> list[Optional[ComputedBuffer]]:

    subgraph_buffer = (

        subgraph_buffer if isinstance(subgraph_buffer, Sequence) else [subgraph_buffer]

    )

    mask_graph_buffer = (

        mask_graph_buffer

        if isinstance(mask_graph_buffer, Sequence)

        else [mask_graph_buffer]

    )

    return [*subgraph_buffer, *mask_graph_buffer]





def build_subgraph_module_buffer(

    args: list[Union[TensorBox, ShapeAsConstantBuffer]],

    graph_module: torch.fx.GraphModule,

) -> SubgraphResults:

    

                                 

    from ...subgraph_lowering import PointwiseSubgraphLowering



    pw_subgraph = PointwiseSubgraphLowering(

        graph_module,

        root_graph_lowering=V.graph,

        allowed_mutations=OrderedSet([torch.ops.flex_lib.zeros_and_scatter.default]),

        additional_lowerings={

            torch.ops.flex_lib.zeros_and_scatter.default: zeros_and_scatter_lowering

        },

    )

    with V.set_graph_handler(pw_subgraph):                          

        pw_subgraph.run(*args)



    def convert_output_node_to_buffer(output_buffer) -> Optional[ComputedBuffer]:

        if output_buffer is None:

            return None

        if isinstance(output_buffer, ComputedBuffer):

                                                                         

            return output_buffer

        assert isinstance(output_buffer, TensorBox), (

            "The output node for flex attention's subgraph must be a TensorBox, but got: ",

            type(output_buffer),

        )

        assert isinstance(output_buffer.data, StorageBox), (

            "The output node for the flex attention subgraph must be a StorageBox, but got: ",

            type(output_buffer),

        )

        device = output_buffer.data.get_device()

        assert device is not None

        subgraph_buffer = ComputedBuffer(

            name=None,

            layout=FlexibleLayout(

                device=device,

                dtype=output_buffer.data.get_dtype(),

                size=output_buffer.data.get_size(),

            ),

            data=output_buffer.data.data,                          

        )

        return subgraph_buffer



    return tree_map(convert_output_node_to_buffer, pw_subgraph.graph_outputs)





def build_subgraph_buffer(

    args: list[Union[TensorBox, ShapeAsConstantBuffer]], subgraph: Subgraph

) -> SubgraphResults:

    return build_subgraph_module_buffer(args, subgraph.graph_module)





def maybe_realize(args: list[Optional[IRNode]]):

    

    return tree_map(

        lambda x: (

            realize_inputs(x)

            if x is not None and not isinstance(x, sympy.Symbol)

            else x

        ),

        args,

    )





def create_placeholder(

    name: str,

    dtype: torch.dtype,

    device: torch.device,

    size: Optional[list[int]] = None,

) -> Union[TensorBox, ShapeAsConstantBuffer]:

    

    input_buffer = InputBuffer(

        name=name,

        layout=FixedLayout(

            device,

            dtype,

            size if size else [],

            FlexibleLayout.contiguous_strides(size) if size else [],

        ),

    )

    return TensorBox.create(input_buffer)





def construct_strides(

    sizes: Sequence[int],

    fill_order: Sequence[int],

) -> Sequence[int]:

    

                        

    assert len(sizes) == len(fill_order), (

        "Length of sizes must match the length of the fill order"

    )

    strides = [0] * len(sizes)



                                                     

    current_stride = 1



                                                       

    for dim in fill_order:

        strides[dim] = current_stride

        current_stride *= sizes[dim]



    return strides





def infer_dense_strides(size: Sequence[int], orig_strides: Sequence[int]):

    

    fill_order = get_fill_order(orig_strides, V.graph.sizevars.shape_env)

    return construct_strides(size, fill_order)





def create_indices_fake(x) -> torch.Tensor:

    

    size = [V.graph.sizevars.size_hint(i) for i in x.get_size()]

    indices = torch.arange(0, size[-1], dtype=x.get_dtype(), device=x.get_device())

    indices = indices.expand(size).contiguous()

    return indices





def create_num_blocks_fake_generator(sparse_indices):

    



    def create_num_blocks_fake(x) -> torch.Tensor:

        num_blocks_for_autotuning = V.graph.sizevars.size_hint(sparse_indices.shape[-1])

        size = [V.graph.sizevars.size_hint(i) for i in x.get_size()]

        return torch.full(

            size,

            num_blocks_for_autotuning,

            dtype=x.get_dtype(),

            device=x.get_device(),

        )



    return create_num_blocks_fake





def contiguous_last_dim(x):

    

    strides = x.maybe_get_stride()

    if strides and strides[-1] != 1:

        contiguous_stride_order = list(reversed(range(len(x.get_size()))))

        return ExternKernel.require_stride_order(x, contiguous_stride_order)

    return x





def set_head_dim_values(

    kernel_options: dict[str, Any], qk_head_dim, v_head_dim, graph_sizevars

):

    

                   

    qk_head_dim_static = graph_sizevars.guard_int(qk_head_dim)

    kernel_options.setdefault("QK_HEAD_DIM", qk_head_dim_static)

    kernel_options.setdefault(

        "QK_HEAD_DIM_ROUNDED", next_power_of_two(qk_head_dim_static)

    )



                  

    v_head_dim_static = graph_sizevars.guard_int(v_head_dim)

    kernel_options.setdefault("V_HEAD_DIM", v_head_dim_static)

    kernel_options.setdefault(

        "V_HEAD_DIM_ROUNDED", next_power_of_two(v_head_dim_static)

    )



                 

    kernel_options.setdefault(

        "SAFE_HEAD_DIM",

        is_power_of_2(qk_head_dim_static) and is_power_of_2(v_head_dim_static),

    )





def is_power_of_2(n):

    return n != 0 and ((n & (n - 1)) == 0)





def next_power_of_two(n):

    if n <= 0:

        return 1

    return 2 ** math.ceil(math.log2(n))





_TEMPLATE_DIR = Path(__file__).parent / "templates"





def load_template(name: str) -> str:

    

    with open(_TEMPLATE_DIR / f"{name}.py.jinja") as f:

        return f.read()





                                                               

