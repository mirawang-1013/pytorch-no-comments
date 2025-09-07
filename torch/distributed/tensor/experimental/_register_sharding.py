                          

                                                   

from collections.abc import Sequence

from functools import partial

from typing import Callable, Union



import torch

from torch._ops import OpOverload

from torch.distributed.tensor import DTensor

from torch.distributed.tensor._op_schema import (

    OpSchema,

    OpStrategy,

    PlacementList,

    RuntimeSchemaInfo,

    StrategyType,

    TupleStrategy,

)

from torch.distributed.tensor._ops.utils import expand_to_full_mesh_op_strategy





__all__ = ["register_sharding"]





def register_sharding(op: Union[OpOverload, list[OpOverload]]):

    



    def custom_strategy(

        custom_sharding_fn: Callable[

            ..., Sequence[tuple[PlacementList, PlacementList]]

        ],

        op_schema: OpSchema,

    ) -> StrategyType:

        def strategy_to_spec(strategy: object) -> object:

            if isinstance(strategy, OpStrategy):

                                                              

                return strategy.strategies[0].output_spec

            elif isinstance(strategy, TupleStrategy):

                return tuple(strategy_to_spec(s) for s in strategy.children)

            else:

                return strategy



        mesh = op_schema.get_mesh_from_args()



        args_schema = tuple(strategy_to_spec(i) for i in op_schema.args_schema)

        kwargs_schema = {

            k: strategy_to_spec(v) for k, v in op_schema.kwargs_schema.items()

        }



        acceptable_shardings = custom_sharding_fn(*args_schema, **kwargs_schema)



        single_mesh_dim_strategies: list[PlacementList] = []

        for output_specs, input_specs in acceptable_shardings:

            single_mesh_dim_strategies.append(output_specs + input_specs)



                                      

        return expand_to_full_mesh_op_strategy(

            mesh,

            op_schema,

            single_mesh_dim_strategies,

            input_index=len(op_schema.op._schema.returns),

            inplace_op=op_schema.is_inplace_op(),

        )



    def wrapper(custom_sharding_fn):

        def derive_schema_info(op):

                                                                              

                                                                      

                                                                  

                                                                          

                                                   

            static_argnum = 100

            static_kwargkey: list[str] = []

            for i, arg in enumerate(op._schema.arguments):

                if isinstance(arg.type, torch.IntType) or (

                    isinstance(arg.type, torch.OptionalType)

                    and isinstance(arg.type.getElementType(), torch.IntType)

                ):

                    static_argnum = min(i, static_argnum)

                    if arg.kwarg_only:

                        static_kwargkey.append(arg.name)

            return RuntimeSchemaInfo(

                static_argnum, static_kwargkey or None, needs_pytree=True

            )



        overloads = op if isinstance(op, list) else [op]

        for overload in overloads:

            DTensor._op_dispatcher.sharding_propagator.register_op_strategy(

                overload,

                partial(custom_strategy, custom_sharding_fn),

                derive_schema_info(overload),

            )



        return custom_sharding_fn



    return wrapper

