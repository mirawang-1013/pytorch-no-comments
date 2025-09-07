                          

                                                   

from collections.abc import Iterable, Sequence

from dataclasses import dataclass

from typing import Callable, cast, Optional, Union



import torch

from torch import Tensor

from torch._prims_common import DimsType

from torch.distributed.tensor._dtensor_spec import DTensorSpec

from torch.distributed.tensor._op_schema import (

    OpSchema,

    OpSpec,

    OpStrategy,

    RuntimeSchemaInfo,

    StrategyType,

)

from torch.distributed.tensor._ops.utils import (

    generate_redistribute_costs,

    normalize_dim,

    normalize_dims,

    prod,

    register_op_strategy,

)

from torch.distributed.tensor.placement_types import (

    _StridedShard,

    Placement,

    Replicate,

    Shard,

)





aten = torch.ops.aten



Shape = tuple[int, ...]





@dataclass

class DimSpec:

    



    def inputs(self) -> Iterable["DimSpec"]:

        return ()





                                                                               

DimMap = tuple[DimSpec, ...]





@dataclass

class Singleton(DimSpec):

    





@dataclass

class InputDim(DimSpec):

    



    input_dim: int





@dataclass

class Broadcast(DimSpec):

    



    dim: DimSpec

    dim_size: int



    @classmethod

    def new(cls, dim: DimSpec, dim_size: int) -> DimSpec:

        return Broadcast(dim, dim_size)



    def inputs(self) -> Iterable[DimSpec]:

        return (self.dim,)





@dataclass

class NewDim(DimSpec):

    



    size: int



    @classmethod

    def new(cls, size: int) -> DimSpec:

        return Singleton() if size == 1 else NewDim(size)





@dataclass

class Repeat(DimSpec):

    



    input_dim: DimSpec

    times: int



    @classmethod

    def new(cls, dim: DimSpec, times: int) -> DimSpec:

        if times == 1:

            return dim

        elif isinstance(dim, Singleton):

                                                                  

            return Broadcast(dim, times)

        else:

            return Repeat(dim, times)



    def inputs(self) -> Iterable[DimSpec]:

        return (self.input_dim,)





@dataclass

class Flatten(DimSpec):

    



    input_dims: Sequence[DimSpec]



    @classmethod

    def new(cls, dims: Sequence[DimSpec]) -> DimSpec:

        if len(dims) == 0:

                                                      

            return Singleton()

        elif len(dims) == 1:

                                                    

            return dims[0]

        else:

            return Flatten(dims)



    def inputs(self) -> Iterable[DimSpec]:

        return self.input_dims





@dataclass

class Split(DimSpec):

    



    input_dim: DimSpec

    group_shape: Shape

    split_id: int



    @classmethod

    def new(cls, dim: DimSpec, group_shape: tuple[int, ...], idx: int) -> DimSpec:

        assert len(group_shape) > 0

        if len(group_shape) == 1:

                                                                

            assert idx == 0

            return dim

        elif group_shape[idx] == 1:

            return Singleton()

        else:

                                          

                                                                   

            group_mapping = list(

                enumerate((s, i) for i, s in enumerate(group_shape) if s != 1)

            )

            new_group_shape = tuple(m[1][0] for m in group_mapping)

            new_idx = next(filter(lambda x: x[1][1] == idx, group_mapping))[0]

            return Split(dim, new_group_shape, new_idx)



    def inputs(self) -> Iterable[DimSpec]:

        return (self.input_dim,)





def dim_pad_left(ndim: int, min_dims: int) -> DimMap:

    return (Singleton(),) * max(0, min_dims - ndim) + tuple(

        InputDim(i) for i in range(ndim)

    )





def dim_atleast_3d(ndim: int) -> DimMap:

    if ndim == 0:

        return (Singleton(), Singleton(), Singleton())

    elif ndim == 1:

        return (Singleton(), InputDim(0), Singleton())

    elif ndim == 2:

        return (InputDim(0), InputDim(1), Singleton())

    else:

        return tuple(InputDim(i) for i in range(ndim))





def expand(input_shape: Shape, shape: Shape) -> DimMap:

    

    assert len(shape) >= len(input_shape)



                                       

    padded_input = dim_pad_left(len(input_shape), len(shape))

                                               

    mapping = []

    for p, desired_s in zip(padded_input, shape):

        if isinstance(p, Singleton):

            actual_s = 1

            assert desired_s >= 0

        else:

            assert isinstance(p, InputDim), f"DimSpec not supported in expand: {p}"

            actual_s = input_shape[p.input_dim]

            assert actual_s == 1 or desired_s == -1 or desired_s == actual_s

        mapping.append(

            p

            if desired_s in (1, -1) or desired_s == actual_s

            else Broadcast.new(p, desired_s)

        )

    return tuple(mapping)





def normalize_sizes(sizes: Union[Shape, tuple[Shape]]) -> Shape:

    if isinstance(sizes[0], int):

        return cast(Shape, sizes)

    elif len(sizes) == 1:

        return sizes[0]

    else:

        raise RuntimeError("Size must be int... or tuple")





def dim_flatten(ndim: int, start_dim=0, end_dim=-1) -> DimMap:

    if ndim == 0:

        return (Singleton(),)

    elif ndim == 1:

        return (InputDim(0),)

    else:

                                                                    

                                       

        if end_dim < 0:

            end_dim += ndim

        results: list[DimSpec] = [InputDim(i) for i in range(start_dim)]

        results.append(

            Flatten.new(tuple(InputDim(i) for i in range(start_dim, end_dim + 1)))

        )

        results.extend([InputDim(i) for i in range(end_dim + 1, ndim)])

        return tuple(results)





def dim_movedim(

    ndim: int,

    input: DimsType,

    destination: DimsType,

) -> DimMap:

    input = normalize_dims(input, ndim)

    destination = normalize_dims(destination, ndim)



    assert len(input) == len(destination)

    input_set = set(input)

    assert len(input_set) == len(input), "Found repeated input dims"

    assert len(set(destination)) == len(destination), "Found repeated output dims"

    assert max(input) < ndim

    assert max(destination) < ndim



    dest = [-1] * ndim

    for i, d in zip(input, destination):

        dest[d] = i



    unused_inputs_iter = iter(i for i in range(ndim) if i not in input_set)

    for i in range(ndim):

        if dest[i] == -1:

            dest[i] = next(unused_inputs_iter)



    return tuple(InputDim(i) for i in dest)





def dim_repeat(ndim: int, sizes: Shape) -> DimMap:

    sizes = normalize_sizes(sizes)

    assert len(sizes) >= ndim, (

        f"Number of dimensions of repeat dims {sizes} can not be smaller than number of dimensions of tensor {ndim}."

    )

    pad = len(sizes) - ndim

    return tuple(Repeat.new(Singleton(), s) for s in sizes[:pad]) + tuple(

        Repeat.new(InputDim(i), s) for i, s in enumerate(sizes[pad:])

    )





def infer_size(total_size: int, sizes: Shape) -> Shape:

    

    infers = [i for i, s in enumerate(sizes) if s == -1]

    size = prod(sizes)

    assert len(infers) <= 1, "can only infer one size"

    if infers:

        size = -size

        missing_size = total_size // size

        assert total_size % size == 0, (

            f"size inferred for -1 is not integral {sizes} should have {total_size} elements."

        )

        return tuple(s if s != -1 else missing_size for s in sizes)

    assert size == total_size, f"sizes do not match {total_size} vs {size}"

    return sizes





def view_groups(from_size: Shape, to_size: Shape) -> DimMap:

    

    from_nelem = prod(from_size)

    to_size = infer_size(from_nelem, normalize_sizes(to_size))



    assert from_nelem == prod(to_size), "Total view shape does not add up"



    from_idx = 0

    to_idx = 0

    from_len = len(from_size)

    to_len = len(to_size)



    result_pp = []



    while from_idx < from_len or to_idx < to_len:

        from_group_dim, to_group_shape = [], []



        if from_idx >= from_len:

            f = 1

        else:

            f = from_size[from_idx]

            from_group_dim.append(from_idx)

            from_idx += 1



        if to_idx >= to_len:

            t = 1

        else:

            t = to_size[to_idx]

            to_group_shape.append(t)

            to_idx += 1



                                                                               

        if f == 1 and t != 1:

                                

            to_idx -= 1

            to_group_shape = []

        elif f != 1 and t == 1:

                                

            from_idx -= 1

            from_group_dim = []

        else:

                                                            

            while f != t:

                if f < t:

                    nf = from_size[from_idx]

                    from_group_dim.append(from_idx)

                    from_idx += 1

                    f *= nf

                else:

                    nt = to_size[to_idx]

                    to_group_shape.append(nt)

                    to_idx += 1

                    t *= nt



        if len(to_group_shape) > 0:

            flattened = Flatten.new(

                tuple(InputDim(fi) for fi in from_group_dim if from_size[fi] >= 1)

            )

            result_pp += [

                Split.new(flattened, tuple(to_group_shape), i)

                for i in range(len(to_group_shape))

            ]



    return tuple(result_pp)





def dim_tile(ndim: int, dims: tuple[int, ...]) -> DimMap:

    if len(dims) < ndim:

        dims = (1,) * (ndim - len(dims)) + dims

    return dim_repeat(ndim, dims)





def dim_transpose(ndim: int, dim1: int, dim2: int) -> DimMap:

    dim1 = normalize_dim(dim1, ndim)

    dim2 = normalize_dim(dim2, ndim)

    assert dim1 < ndim

    assert dim2 < ndim

    dimmap = [InputDim(i) for i in range(ndim)]

    swapdim = dimmap[dim1]

    dimmap[dim1] = dimmap[dim2]

    dimmap[dim2] = swapdim

    return tuple(dimmap)





def dim_squeeze(shape: Shape, dim: Optional[int] = None) -> DimMap:

                                                                  

                                                                                      

                                                                           

                                                              

    return tuple(

        InputDim(i)

        for i, s in enumerate(shape)

        if s > 1 or (dim is not None and i != normalize_dim(dim, len(shape)))

    )





def dim_unsqueeze(ndim: int, dim: int) -> DimMap:

    dims = tuple(InputDim(i) for i in range(ndim))

    if dim < 0:

        dim += ndim + 1

    return dims[:dim] + (Singleton(),) + dims[dim:]





def dim_view_as_real(shape: Shape) -> DimMap:

    ndim = len(shape)

    results: list[DimSpec] = [InputDim(i) for i in range(ndim - 1)]

                                                         

                                               

    results.append(Split(InputDim(ndim - 1), (shape[-1], 2), 0))

    results.append(Split(InputDim(ndim - 1), (shape[-1], 2), 1))

    return tuple(results)





def dim_reduction(ndim: int, dim_or_dims: Optional[DimsType], keepdim: bool) -> DimMap:

    

    if dim_or_dims is None:

        dim_or_dims = tuple(range(ndim))

    if isinstance(dim_or_dims, int):

        dim_or_dims = (dim_or_dims,)

    dim_or_dims = tuple(d if d >= 0 else d + ndim for d in dim_or_dims)

    return tuple(

        InputDim(i) if i not in dim_or_dims else Singleton()

        for i in range(ndim)

        if i not in dim_or_dims or keepdim

    )





dim_maps: dict[Callable[..., torch.Tensor], Callable[..., DimMap]] = {

    torch.atleast_1d: lambda x: dim_pad_left(x.ndim, 1),

    torch.atleast_2d: lambda x: dim_pad_left(x.ndim, 2),

    torch.atleast_3d: lambda x: dim_atleast_3d(x.ndim),

    torch.broadcast_to: lambda input, shape: expand(input.shape, shape),

    Tensor.expand: lambda self, *sizes: expand(self.shape, normalize_sizes(sizes)),

    torch.flatten: lambda tensor: dim_flatten(tensor.ndim),

    torch.movedim: lambda input, source, destination: dim_movedim(

        input.ndim, source, destination

    ),

    torch.permute: lambda input, dims: tuple(

        InputDim(i) for i in normalize_dims(dims, input.ndim)

    ),

    torch.ravel: lambda tensor: dim_flatten(tensor.ndim),

    Tensor.repeat: lambda self, *sizes: dim_repeat(self.ndim, sizes),

    torch.reshape: lambda input, shape: view_groups(input.shape, shape),

    torch.squeeze: lambda input, dim=None: dim_squeeze(input.shape, dim),

    torch.tile: lambda input, dims: dim_tile(input.ndim, dims),

    torch.transpose: lambda input, dim0, dim1: dim_transpose(input.ndim, dim0, dim1),

    torch.unsqueeze: lambda input, dim: dim_unsqueeze(input.ndim, dim),

    Tensor.view: lambda input, *shape: view_groups(input.shape, shape),

    torch.view_as_complex: lambda input: dim_flatten(input.ndim, input.ndim - 2),

    torch.view_as_real: lambda input: dim_view_as_real(input.shape),

}





def propagate_shape_and_sharding(

    input_src_placements: Sequence[Placement],

    global_input_shape: Shape,

    rule: DimMap,

    mesh_sizes: Shape,

    strict_view: bool = False,

) -> tuple[Sequence[Placement], Sequence[Placement]]:

    

    assert len(input_src_placements) == len(mesh_sizes)

                                                                                             

    mesh_ndim = len(mesh_sizes)

    shardable_dims: dict[int, list[bool]] = {}



                                                                        

                                                                              

    seen_input_dims: set[int] = set()



    def collect_used_inputs(cmd: DimSpec) -> None:

        if isinstance(cmd, InputDim):

            seen_input_dims.add(cmd.input_dim)

        for inp in cmd.inputs():

            collect_used_inputs(inp)



    for cmd in rule:

        collect_used_inputs(cmd)

    for dim in range(len(global_input_shape)):

        shardable_dims[dim] = [dim in seen_input_dims] * mesh_ndim



    def maybe_get_shard_mesh_dim_and_placement(

        input_dim: InputDim,

    ) -> tuple[Optional[int], Optional[Shard]]:

                                                                          

        for i, placement in enumerate(input_src_placements):

            if isinstance(placement, Shard) and placement.dim == input_dim.input_dim:

                return i, placement

        return None, None



    def get_in_dim_to_shard(cmd: DimSpec) -> Optional[InputDim]:

                                                                                                                       

        if isinstance(cmd, InputDim):

            return cmd

        elif isinstance(cmd, Flatten):

            for i, dim in enumerate(cmd.input_dims):

                if isinstance(dim, InputDim):

                    can_shard_dim = True

                    shard_mesh_dim, shard_placement = (

                        maybe_get_shard_mesh_dim_and_placement(dim)

                    )

                    input_sharded = shard_mesh_dim is not None

                    if i > 0:

                        can_shard_dim = False

                        if strict_view and input_sharded:

                            raise RuntimeError(

                                f"Attempted to flatten sharded dimension {i}, ",

                                "but only the leftmost dim of a Flatten can be sharded.",

                            )

                    elif input_sharded:

                        assert (

                            shard_placement is not None and shard_mesh_dim is not None

                        )

                        tensor_dim_size = global_input_shape[shard_placement.dim]

                        mesh_dim_size = mesh_sizes[shard_mesh_dim]

                        if tensor_dim_size % mesh_dim_size != 0:

                            can_shard_dim = False

                            if strict_view:

                                raise RuntimeError(

                                    f"Attempted to flatten unevenly sharded dimension {i}, "

                                    "which would require resharding the input. "

                                    "Please explicitly redistribute the tensor instead."

                                )



                    shardable_dims[dim.input_dim] = [can_shard_dim] * mesh_ndim

            dim0 = cmd.input_dims[0]

                                                                     

                                                                       

            return dim0 if isinstance(dim0, InputDim) else None

        elif isinstance(cmd, Split):

            in_dim = get_in_dim_to_shard(cmd.input_dim)

            out_size = cmd.group_shape[cmd.split_id]

            if cmd.split_id == 0 and in_dim is not None:

                                                                        

                                                                 

                                                                              

                                                                              

                                                                     

                                                                                   

                                                                                

                                                                              



                                                                             

                shardable_dims[in_dim.input_dim] = [

                    out_size % mesh_dim_size == 0 for mesh_dim_size in mesh_sizes

                ]



                                                                          

                submesh_size = 1

                for size, shard in zip(mesh_sizes, input_src_placements):

                    if isinstance(shard, Shard) and shard.dim == in_dim:

                        submesh_size *= size

                assert out_size % submesh_size == 0, (

                    f"Resulting dimension size {out_size} is not divisible by its mesh dimension {submesh_size}."

                )



                                                                 

            return in_dim if cmd.split_id == 0 else None

        elif isinstance(cmd, Repeat):

            in_dim = get_in_dim_to_shard(cmd.input_dim)

            if in_dim is not None:

                shardable_dims[in_dim.input_dim] = [False] * mesh_ndim

            return None

        else:

            return None



                                                                                     

    shard_dim_map = {}

    for dim, cmd in enumerate(rule):

        in_dim = get_in_dim_to_shard(cmd)

        if in_dim is not None:

            shard_dim_map[in_dim.input_dim] = dim



    input_tgt_placements = [

        (

            Replicate()

            if isinstance(p, Shard) and not shardable_dims[p.dim][mesh_dim]

            else p

        )

        for mesh_dim, p in enumerate(input_src_placements)

    ]



    def _rewrite_shard_dim(p: Shard):

        

        if isinstance(p, _StridedShard):

            return _StridedShard(shard_dim_map[p.dim], split_factor=p.split_factor)

        else:

            return Shard(shard_dim_map[p.dim])



    output_placements = [

        _rewrite_shard_dim(p) if isinstance(p, Shard) else p

        for p in input_tgt_placements

    ]



    return input_tgt_placements, output_placements





def register_op_strategy_map(

    aten_op_overload: torch._ops.OpOverload,

    local_op_name: Callable[..., torch.Tensor],

    schema_info: Optional[RuntimeSchemaInfo] = None,

    strict_view: bool = False,

) -> None:

    

    dim_map: Callable[..., DimMap] = dim_maps[local_op_name]



    @register_op_strategy(aten_op_overload, schema_info=schema_info)

    def reshape_strategy(op_schema: OpSchema) -> StrategyType:

        rules = dim_map(*op_schema.args_schema, **op_schema.kwargs_schema)

        input_strategy = cast(OpStrategy, op_schema.args_schema[0])

        mesh = op_schema.get_mesh_from_args(validate=False)



        global_in_shape = input_strategy.shape

        assert global_in_shape is not None, "Shape required."



        output_strategy = OpStrategy([])

        for input_placement_strategy in input_strategy.strategies:

            input_src_spec = input_placement_strategy.output_spec



            input_tgt_placements, output_placements = propagate_shape_and_sharding(

                input_src_spec.placements,

                tuple(global_in_shape),

                rules,

                mesh.shape,

                strict_view,

            )



                                                                        

                                        

                                                                   

                                         

            input_tgt_spec = DTensorSpec(

                placements=tuple(input_tgt_placements),

                mesh=mesh,

                tensor_meta=input_src_spec.tensor_meta,

            )

            redistribute_costs: list[list[float]] = [

                generate_redistribute_costs(input_strategy, input_tgt_spec)

            ]



            output_spec = DTensorSpec(mesh=mesh, placements=tuple(output_placements))

            output_strategy.strategies.append(

                OpSpec(

                    output_specs=output_spec,

                    input_specs=(input_tgt_spec,),

                    redistribute_cost=redistribute_costs,

                )

            )



        return output_strategy





register_op_strategy_map(aten.squeeze.default, torch.squeeze)

register_op_strategy_map(

    aten.squeeze_.dim, torch.squeeze, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten.squeeze.dim, torch.squeeze, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten.view.default,

    Tensor.view,

    schema_info=RuntimeSchemaInfo(1),

    strict_view=True,

)

register_op_strategy_map(

    aten.reshape.default, torch.reshape, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten._unsafe_view.default,

    Tensor.view,

    schema_info=RuntimeSchemaInfo(1),

    strict_view=True,

)

register_op_strategy_map(

    aten.unsqueeze.default, torch.unsqueeze, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten.expand.default, Tensor.expand, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten.permute.default, torch.permute, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten.repeat.default, Tensor.repeat, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(

    aten.transpose.int, torch.transpose, schema_info=RuntimeSchemaInfo(1)

)

register_op_strategy_map(aten.view_as_complex.default, torch.view_as_complex)

register_op_strategy_map(aten.view_as_real.default, torch.view_as_real)

