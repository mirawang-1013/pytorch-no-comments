                          

"""
DTensor operator schema definitions and utilities.

This module defines the core data structures and utilities for describing and managing
distributed tensor operations in PyTorch's DTensor system. It provides the foundational
schema types used for sharding propagation, operator strategy selection, and distributed
execution planning.

Key components:
- OpSpec: Describes acceptable sharding placements for operations
- OpStrategy: Represents the possible sharding strategies for an operator
- TupleStrategy: Container for multiple strategies when ops have tuple/list of tensors input
- OpSchema: Describes operator input/output schemas with DTensorSpecs
- OutputSharding: Manages output sharding specifications and redistribution
- RuntimeSchemaInfo: Runtime execution metadata for operators
- OpInfo: Complete runtime operator execution information

These schema definitions enable the DTensor system to:
1. Propagate tensor sharding information to the operator outputs
2. Greedily select sharding strategies for distributed operations
3. Plan and execute tensor redistributions when needed
4. Cache sharding decisions for performance optimization
"""



from collections.abc import Sequence

from dataclasses import dataclass

from functools import cached_property

from typing import Any, Optional, Union

from typing_extensions import deprecated



import torch

from torch._ops import OpOverload

from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor._dtensor_spec import DTensorSpec

from torch.distributed.tensor.placement_types import Placement





try:

    from torch.utils._cxx_pytree import (

        register_pytree_node,

        tree_leaves,

        tree_map_only,

        TreeSpec,

    )

except ImportError:

    from torch.utils._pytree import (                                      

        register_pytree_node,

        tree_leaves,

        tree_map_only,

        TreeSpec,

    )





                     

ArgsType = tuple[object, ...]

KwargsType = dict[str, object]



PlacementList = list[Optional[Placement]]



                                                                                          

                                   

OutputSpecType = Optional[Union[DTensorSpec, Sequence[Optional[DTensorSpec]]]]





def _rebuild_tensor_from_dtensor_meta(arg) -> object:

    

    assert arg.tensor_meta is not None, "DTensorSpec does not contain tensor_meta."

    return torch.empty_strided(

        arg.tensor_meta.shape,

        arg.tensor_meta.stride,

        dtype=arg.tensor_meta.dtype,

    )





def _pretty_print_spec(spec: object) -> str:

    if spec is None:

        return "None"

    elif isinstance(spec, DTensorSpec):

        return "".join([str(p) for p in spec.placements])

    elif isinstance(spec, Sequence):

        return "(" + ", ".join([_pretty_print_spec(s) for s in spec]) + ")"

    else:

        raise RuntimeError(f"Unknown spec type to print: spec={spec}")





@dataclass

class OpSpec:

    



                                                                                     

                                           

    output_specs: Union[DTensorSpec, tuple[Optional[DTensorSpec], ...]]

    input_specs: Optional[Sequence[DTensorSpec]] = None



    """
    redistribute_cost tells how expensive it is to redistribute a given input into the
    placement specified in this OpSpec.

    outer list: one entry (list) per (tensor) input in the op's arg schema
    inner list: one entry (cost value) per possible sharding spec for that input

    Example:
    -------
    another_op() -> tensor_a   # another_op produces the output that becomes our first input
    my_op(tensor_a)

    Let's assume this OpSpec's input_specs are [Replicate()],
    but another_op() supports 2 strategies (OpSpecs) which produce outputs of
       Replicate()
       Shard(0)

    In this example, redistribute_costs would look like this
    [
        # one row representing "my_op's first input" (tensor_a)
        [
            # two entries, one for each strategies supported by another_op
            0.0,  # cost of redistributing tensor_a from 'Replicate()'
            K,    # cost of redistributing tensor_a from 'Shard(0)'
        ],
    """

    redistribute_cost: Optional[list[list[float]]] = None



    @cached_property

    def output_spec(self) -> DTensorSpec:

        

        if isinstance(self.output_specs, DTensorSpec):

            return self.output_specs

        else:

            raise ValueError(

                f"function output_spec expects a single DTensorSpec but got: {self.output_specs}"

            )



    @cached_property

    def mesh(self):

        if isinstance(self.output_specs, DTensorSpec):

            return self.output_specs.mesh

        elif isinstance(self.output_specs, tuple):

            out_spec = self.output_specs[0]

            assert isinstance(out_spec, DTensorSpec)

            return out_spec.mesh

        else:

            raise ValueError(

                f"function output_spec expects a single DTensorSpec or a tuple of DTensorSpec but got: {self.output_specs}"

            )



    def input_spec(self, index: int = 0) -> DTensorSpec:

        assert self.input_specs is not None, "input_specs of OpSpec is None!"

        assert len(self.input_specs) > index, (

            f"Invalid index {index} for input_specs of length "

            f"{len(self.input_specs)}: {self.input_specs}"

        )

        return self.input_specs[index]



    def __str__(self) -> str:

        if self.input_specs is not None:

            input_specs_str = f"{_pretty_print_spec(self.input_specs)} -> "

        else:

            input_specs_str = ""

        output_spec_str = _pretty_print_spec(self.output_specs)

        return f"{input_specs_str}{output_spec_str}"





class StrategyType:

    





class OpStrategy(StrategyType):

    



    def __init__(self, strategies: list[OpSpec]) -> None:

        super().__init__()

        self.strategies: list[OpSpec] = strategies



    def __str__(self) -> str:

        strategy_list_str = ", ".join([str(strategy) for strategy in self.strategies])

        mesh_shape = self.mesh_shape

        return f"[{strategy_list_str}] @ mesh: {mesh_shape}"



    def max_num_shards(self) -> int:

        

        return max(strategy.output_spec.num_shards for strategy in self.strategies)



    @property

    def mesh(self):

        return self.strategies[0].mesh



    @property

    def mesh_shape(self):

        return self.strategies[0].mesh.shape



    @property

    def ndim(self):

        return self.strategies[0].output_spec.ndim



    @property

    def shape(self):

        return self.strategies[0].output_spec.shape





class TupleStrategy(StrategyType):

    



    def __init__(

        self,

        children: Sequence[StrategyType],

    ) -> None:

        super().__init__()

        self.children: Sequence[StrategyType] = children



    @property

    @deprecated(

        "TupleStrategy.childs is deprecated, use TupleStrategy.children instead.",                           

        category=FutureWarning,

    )

    def childs(self) -> Sequence[StrategyType]:                           

        

        return self.children



    def child_mesh(self, index: int) -> DeviceMesh:

        op_strategy = self.children[index]

        assert isinstance(op_strategy, OpStrategy)

        return op_strategy.mesh



    def __str__(self) -> str:

        child_strategies_str = ", ".join(

            [f"{str(strat)}" for idx, strat in enumerate(self.children)]

        )

        return f"TupleStrategy({child_strategies_str})"





try:

    register_pytree_node(

        TupleStrategy,

        lambda node: (node.children, None),

        lambda children, _: TupleStrategy(tuple(children)),

    )

except ValueError:

                                            

    pass





@dataclass

class RuntimeSchemaInfo:

    



                                                                                         

                                                                                         

                                                       

                                                                                         

    static_argnum: int = 100

                                                                                      

    static_kwargkey: Optional[list[str]] = None

                                                                                    

                                                                                    

                                                                       

    needs_pytree: bool = False





@dataclass

class OpSchema:

    



    op: OpOverload

    args_schema: ArgsType

    kwargs_schema: KwargsType



    schema_info: Optional[RuntimeSchemaInfo] = None



    _comparison_key: Optional[tuple[object, ...]] = None



    @property

    def args_spec(self) -> tuple[DTensorSpec, ...]:

        

        args = (

            tree_leaves(self.args_schema)

            if self.schema_info is not None and self.schema_info.needs_pytree

            else self.args_schema

        )

        return tuple(item for item in args if isinstance(item, DTensorSpec))



    @property

    def args_strategy(self) -> tuple[OpStrategy, ...]:

                                                                                        

                                                                 

                                                          

        args = (

            tree_leaves(self.args_schema)

            if self.schema_info is not None and self.schema_info.needs_pytree

            else self.args_schema

        )

        return tuple(item for item in args if isinstance(item, OpStrategy))



    def __repr__(self) -> str:

        args_schema = ", ".join([str(arg_schema) for arg_schema in self.args_schema])

        return (

            f"OpSchema(op={self.op},"

            f" args_schema=({args_schema}),"

            f" kwargs_schema={self.kwargs_schema})"

        )



    def __str__(self) -> str:

        args_schema: list[str] = []

        mesh_shape = None

        for arg in self.args_schema:

            if isinstance(arg, DTensorSpec):

                args_schema.append(str(arg))

                mesh_shape = arg.mesh.shape

            elif isinstance(arg, OpStrategy):

                assert len(arg.strategies) == 1

                args_schema.append(_pretty_print_spec(arg.strategies[0].output_specs))

                mesh_shape = arg.mesh_shape

            elif isinstance(arg, TupleStrategy):

                first_op_strategy = arg.children[0]

                assert isinstance(first_op_strategy, OpStrategy)

                mesh_shape = first_op_strategy.mesh_shape

                args_schema.append(str(arg))

            else:

                args_schema.append(str(arg))

        return f"Op(op={self.op}, args_schema={', '.join(args_schema)} @ mesh: {mesh_shape})"



    def __post_init__(self) -> None:

        has_symints = False

        for a in self.args_schema:

            if isinstance(a, DTensorSpec) and a.tensor_meta is not None:

                if any(isinstance(s, torch.SymInt) for s in a.tensor_meta.shape):

                    has_symints = True

                    break

        self.has_symints = has_symints

        self._recompute_comparison_key()



    def arg_type_tensor_or_tensor_list_like(self, arg: object) -> bool:

        is_tensor = isinstance(arg, DTensorSpec)

        if is_tensor:

            return True



        if not isinstance(arg, list):

            return False



        return all(isinstance(e, DTensorSpec) or e is None for e in arg)



    def return_type_tuple_tensor_like(self) -> bool:

                                                                                   

                                                                                       

        return_types = self.op._schema.returns

        return len(return_types) > 1 and isinstance(

            return_types[0].type, torch.TensorType

        )



    def return_type_list_tensor_like(self) -> bool:

                                                   

        return_types = self.op._schema.returns

        return len(return_types) == 1 and isinstance(

            return_types[0].type, torch.ListType

        )



    def return_type_tensor(self) -> bool:

        return_types = self.op._schema.returns

                                                                              

                                                                     

        return isinstance(return_types[0].type, torch.TensorType)



    def get_mesh_from_args(self, validate: bool = True) -> DeviceMesh:

        

        first_arg = self.args_schema[0]

        if isinstance(first_arg, (DTensorSpec, OpStrategy)):

            mesh = first_arg.mesh

        elif isinstance(first_arg, (list, tuple, TupleStrategy)):

            first_elem = (

                first_arg.children[0]

                if isinstance(first_arg, TupleStrategy)

                else first_arg[0]

            )

            assert isinstance(first_elem, (DTensorSpec, OpStrategy))

            mesh = first_elem.mesh

        else:

            raise ValueError(f"Cannot find device mesh from args for op : {self.op}.")



        if validate:

            for arg in self.args_schema[1:]:

                if isinstance(arg, (DTensorSpec, OpStrategy)) and arg.mesh != mesh:

                    raise RuntimeError(

                        f"DTensor does not support cross-mesh operation on {self.op}! "

                        f"Got meshes: {mesh} {arg.mesh}. "

                        f"Please make sure all the arguments have the same DeviceMesh."

                    )



        return mesh



    def is_inplace_op(self) -> bool:

                                                         

                                                     

                                                            

        return self.op._schema.name[-1] == "_"



    def is_out_variant_op(self) -> bool:

                                                         

                                                 

                                                            

        return "out" in self.op._schema.overload_name



    def is_view_op(self) -> bool:

        return any(

            a.alias_info is not None and not a.alias_info.is_write

            for a in self.op._schema.arguments

        )



    def _recompute_comparison_key(self):

        if not self.schema_info:

            static_argnum = len(self.args_schema)

            static_kwargkey = None

        else:

            static_argnum = self.schema_info.static_argnum

            static_kwargkey = self.schema_info.static_kwargkey



        args_to_hash = tuple(

            tuple(e) if isinstance(e, list) else e

            for i, e in enumerate(self.args_schema)

            if self.arg_type_tensor_or_tensor_list_like(e) or i >= static_argnum

        )

        if static_kwargkey is not None:

            kwargs_to_hash = tuple(

                self.kwargs_schema.get(k, None) for k in static_kwargkey

            )

            self._comparison_key = (self.op, args_to_hash, kwargs_to_hash)

        else:

            self._comparison_key = (self.op, args_to_hash)



    def __hash__(self) -> int:

        return hash(self._comparison_key)



    def __eq__(self, other: object) -> bool:

                             

        if not isinstance(other, OpSchema):

            return False



        if self.op != other.op:

            return False



        if len(self.args_schema) != len(other.args_schema):

            return False



        return self._comparison_key == other._comparison_key



    def gen_fake_args(self) -> ArgsType:

        

        return tree_map_only(

            DTensorSpec,

            _rebuild_tensor_from_dtensor_meta,

            self.args_schema,

            is_leaf=lambda x: isinstance(x, DTensorSpec),

        )



    def gen_fake_kwargs(self) -> KwargsType:

        

        return tree_map_only(

            DTensorSpec,

            _rebuild_tensor_from_dtensor_meta,

            self.kwargs_schema,

            is_leaf=lambda x: isinstance(x, DTensorSpec),

        )



    def _inplace_rewrap_schema_suggestion(self, origin_schema: "OpSchema") -> None:

        suggestion_args_spec = self.args_spec

        new_arg_schema: list[object] = []

        idx_of_args_spec = 0

        if (

            origin_schema.schema_info is not None

            and origin_schema.schema_info.needs_pytree

        ):

            args_schema: Sequence[Any] = tree_leaves(origin_schema.args_schema)

        else:

            args_schema = origin_schema.args_schema

        for arg in args_schema:

            if isinstance(arg, DTensorSpec):

                new_arg_schema.append(suggestion_args_spec[idx_of_args_spec])

                idx_of_args_spec += 1

            else:

                new_arg_schema.append(arg)

        self.args_schema = tuple(new_arg_schema)

        self.kwargs_schema = origin_schema.kwargs_schema

        self._recompute_comparison_key()





@dataclass

class OutputSharding:

    



                                           

    output_spec: OutputSpecType

                                         

    redistribute_schema: Optional[OpSchema] = None

                                                   

    needs_redistribute: bool = False

                                                   

    use_val_from_redistribute_schema: bool = False



    @cached_property

    def mesh(self):

        if isinstance(self.output_spec, DTensorSpec):

            return self.output_spec.mesh

        elif isinstance(self.output_spec, tuple):

            out_spec = self.output_spec[0]

            if isinstance(out_spec, DTensorSpec):

                return out_spec.mesh

            else:

                raise ValueError(f"Unknown output spec type: {type(out_spec)}")

        else:

            raise ValueError(f"Unknown output spec type: {type(self.output_spec)}")





@dataclass

class OpInfo:

    



                                                      

                                                                                     

                                                                                  

    compute_mesh: DeviceMesh



                                    

    schema: OpSchema

    flat_args_schema: list[object]

    local_args: Sequence[object]

    local_kwargs: dict[str, object]

    args_tree_spec: Optional[TreeSpec] = None



                              

    output_sharding: Optional[OutputSharding] = None

