                          

                                                   

import functools

import itertools

import operator

from collections.abc import Iterable, Sequence

from typing import Callable, cast, Optional, TypeVar, Union

from typing_extensions import ParamSpec



import torch

from torch._prims_common import DimsSequenceType, DimsType

from torch.distributed.tensor._api import DTensor

from torch.distributed.tensor._collective_utils import redistribute_cost

from torch.distributed.tensor._dtensor_spec import DTensorSpec

from torch.distributed.tensor._op_schema import (

    OpSchema,

    OpSpec,

    OpStrategy,

    OutputSharding,

    PlacementList,

    RuntimeSchemaInfo,

    StrategyType,

)

from torch.distributed.tensor.device_mesh import DeviceMesh

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





_T = TypeVar("_T")

_P = ParamSpec("_P")





                                                           

def register_prop_rule(

    op: Union[torch._ops.OpOverload, list[torch._ops.OpOverload]],

    schema_info: Optional[RuntimeSchemaInfo] = None,

) -> Callable[

    [Callable[[OpSchema], OutputSharding]], Callable[[OpSchema], OutputSharding]

]:

    def wrapper(

        impl: Callable[[OpSchema], OutputSharding],

    ) -> Callable[[OpSchema], OutputSharding]:

        overloads = op if isinstance(op, list) else [op]

        for overload in overloads:

            DTensor._op_dispatcher.sharding_propagator.register_sharding_prop_rule(

                overload, impl, schema_info

            )

        return impl



    return wrapper





def register_op_strategy(

    op, schema_info=None

) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:

                                                 



                                                           

                                                                                   

                           

                                                                         

                                     

    arg_names_that_require_specializing_cache_strategy = [

        "memory_format",

    ]



    def wrapper(impl):

        if isinstance(op, list):

            overloads = op

        else:

            overloads = [op]



        for overload in overloads:

            curr_schema_info = None

            if schema_info is None:

                specialized_args = [

                    a.name

                    for a in overload._schema.arguments

                    if a.name in arg_names_that_require_specializing_cache_strategy

                ]

                if any(specialized_args):

                    curr_schema_info = RuntimeSchemaInfo(

                        static_kwargkey=specialized_args

                    )

            else:

                curr_schema_info = schema_info

            DTensor._op_dispatcher.sharding_propagator.register_op_strategy(

                overload, impl, curr_schema_info

            )

        return impl



    return wrapper





def replicate_op_strategy(op_schema: OpSchema) -> StrategyType:

    

    inputs_strategy = op_schema.args_strategy

                                                

                                                     

    output_type = [str(ret.type) for ret in op_schema.op._schema.returns]

    output_len = output_type.count("Tensor")

                                                                             

                                        

    if op_schema.op.is_view:

        raise RuntimeError(

            "fallback strategy is unable to handle view ops until confirmed"

        )

    if "List[Tensor]" in output_type:

        raise RuntimeError(

            "fallback strategy is unable to handle ops with List[Tensor] output "

            "because size of the list may depend on the op's input value"

        )



    mesh = inputs_strategy[0].mesh



    dim_sharding: PlacementList = [Replicate()] * (output_len + len(inputs_strategy))

    single_dim_placement = [dim_sharding]

    return expand_to_full_mesh_op_strategy(

        mesh, op_schema, single_dim_placement, input_index=output_len

    )





def as_list(

    x: Union[list[object], object],

                                                                           

) -> Union[list[object], torch.fx.immutable_collections.immutable_list]:                            

                                                                                

                                                                             

                                           

    if type(x) is list or isinstance(x, torch.fx.immutable_collections.immutable_list):

        return x

    else:

        return [x]





def normalize_dim(dim: int, ndim: int) -> int:

    return dim if dim >= 0 else dim + ndim





def normalize_dims(dims: DimsType, ndim: int) -> DimsSequenceType:

    

    if isinstance(dims, int):

        dims = (normalize_dim(dims, ndim),)

    elif isinstance(dims, list):

        dims = [normalize_dim(dim, ndim) for dim in dims]

    elif isinstance(dims, tuple):

        dims = tuple([normalize_dim(dim, ndim) for dim in dims])

    return dims





def prod(xs: Iterable[int]) -> int:

    return functools.reduce(operator.mul, xs, 1)





def is_tensor_shardable(shape: Sequence[int], spec: DTensorSpec) -> bool:

    

                                               

    shards_map = [1] * len(shape)

    for i, placement in enumerate(spec.placements):

        if placement.is_shard():

            shard_dim = cast(Shard, placement).dim

            if shard_dim >= len(shape):

                return False

            shards_map[shard_dim] *= spec.mesh.size(i)



    for i, dim_size in enumerate(shape):

                                                               

                                                  

        if shards_map[i] > 1 and dim_size < shards_map[i]:

            return False



    return True





def is_tensor_evenly_shardable(shape: Sequence[int], spec: DTensorSpec) -> bool:

    

                                               

    shards_map = [1] * len(shape)

    for i, placement in enumerate(spec.placements):

        if placement.is_shard():

            shard_dim = cast(Shard, placement).dim

            shards_map[shard_dim] *= spec.mesh.size(i)



    for i, dim_size in enumerate(shape):

        if shards_map[i] > 1 and (dim_size % shards_map[i] != 0):

            return False



    return True





def is_tensor_dim_sharded(spec: DTensorSpec, dim: int) -> bool:

    

    return any(p.is_shard(dim) for p in spec.placements)





def is_tensor_partial(spec: DTensorSpec) -> bool:

    

    return any(p.is_partial() for p in spec.placements)





def infer_broadcast_dims_map(

    common_shape: torch.Size, input_shape: torch.Size

) -> list[int]:

                                                                                                  

                                                  

    common_ndim = len(common_shape)

    input_ndim = len(input_shape)

    broadcast_dims_map = [-1] * common_ndim

    for idx in range(-1, -1 - input_ndim, -1):

        if input_shape[idx] == common_shape[idx]:

            broadcast_dims_map[common_ndim + idx] = input_ndim + idx

    return broadcast_dims_map





def map_placements_after_broadcast(

    placements: tuple[Placement, ...],

    shape: torch.Size,

    broadcast_dims_map: list[int],

    partial_to_replicate: bool = False,

) -> tuple[Placement, ...]:

    

    new_placements: list[Placement] = []

    for placement in placements:

        if isinstance(placement, Partial):

            if partial_to_replicate:

                                                        

                new_placements.append(Replicate())

            else:

                new_placements.append(placement)

        elif isinstance(placement, Replicate):

            new_placements.append(placement)

        else:

            assert isinstance(placement, Shard)

            shard_dim = normalize_dim(placement.dim, len(shape))

            new_shard_dim = broadcast_dims_map[shard_dim]

            if new_shard_dim != -1:

                                                                  

                                                                

                                  

                new_placements.append(Shard(new_shard_dim))

            else:

                                                                   

                                                                

                                                                    

                                                                  

                                                                     

                                      

                new_placements.append(Replicate())



    return tuple(new_placements)





def generate_redistribute_costs(

    src_strategy: OpStrategy, dst_spec: DTensorSpec

) -> list[float]:

    

    redistribute_costs: list[float] = [

        redistribute_cost(strat.output_spec, dst_spec)

        for strat in src_strategy.strategies

    ]



    return redistribute_costs





def expand_to_full_mesh_op_strategy(

    mesh: DeviceMesh,

    op_schema: OpSchema,

    single_mesh_dim_strategies: list[PlacementList],

    *,

    input_index: int = 1,

    inplace_op: bool = False,

    is_valid_strategy_cb: Optional[

        Callable[[list[DTensorSpec], tuple[Optional[DTensorSpec], ...]], bool]

    ] = None,

) -> OpStrategy:

    

                                                                        

    all_mesh_dim_strategies = [single_mesh_dim_strategies] * mesh.ndim



    strategy_combs = itertools.product(*all_mesh_dim_strategies)



    all_strategies = []

    for strategy_comb in strategy_combs:

        spec_list: list[Optional[DTensorSpec]] = []

        for specs in zip(*strategy_comb):

            if specs[0] is not None:

                                                                                                                   

                spec_list.append(DTensorSpec(mesh, specs))

            else:

                spec_list.append(None)



        input_specs: list[DTensorSpec] = [

            s for s in spec_list[input_index:] if isinstance(s, DTensorSpec)

        ]



        input_args_strategy = op_schema.args_strategy

        assert len(input_specs) == len(input_args_strategy)

        self_spec = input_args_strategy[0].strategies[0].output_spec



        if inplace_op and self_spec.placements != input_specs[0].placements:

                                                                                     

                                                                                         

            continue



        output_specs: tuple[Optional[DTensorSpec], ...]

        if input_index > 1:

            output_specs = tuple(spec_list[:input_index])

        else:

            if spec_list[0] is not None:

                output_specs = spec_list[0]                            

            else:

                raise RuntimeError("output spec is None")



                                        

        if not all(

            is_tensor_shardable(inp.shape, s)

            for inp, s in zip(input_args_strategy, input_specs)

        ):

            continue



                                                  

        if is_valid_strategy_cb is not None:

            if not is_valid_strategy_cb(input_specs, output_specs):

                continue



        redistribute_cost = [

            generate_redistribute_costs(input_strategy, input_spec)

            for input_strategy, input_spec in zip(input_args_strategy, input_specs)

        ]



        strategy = OpSpec(

            output_specs=output_specs,

            input_specs=input_specs,

            redistribute_cost=redistribute_cost,

        )

        all_strategies.append(strategy)

    return OpStrategy(all_strategies)

