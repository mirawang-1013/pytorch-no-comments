import itertools

from dataclasses import dataclass



from torch.distributed.device_mesh import DeviceMesh

from torch.distributed.tensor._dtensor_spec import DTensorSpec

from torch.distributed.tensor._op_schema import OpSpec, OpStrategy

from torch.distributed.tensor.placement_types import (

    Partial,

    Placement,

    Replicate,

    Shard,

)





@dataclass

class EinsumDims:

    contracting_dims: list[str]

    batch_dims: list[str]

    lhs_out_only_dims: list[str]

    rhs_out_only_dims: list[str]



    @classmethod

    def parse_equation(cls, equation: str) -> tuple[list[str], str]:

                                                    

        

        inputs, outputs = equation.split("->")

        input_dims, output_dims = inputs.split(","), outputs.split(",")



                                                                  

                                                           

        assert len(input_dims) <= 2, "Only support at most two inputs"

        assert len(output_dims) == 1, "Only support single output"

        output_dim = output_dims[0]

        return input_dims, output_dim



    @classmethod

    def parse_dims(cls, input_dims: list[str], output_dim: str) -> "EinsumDims":

        

        dim_char_set: set[str] = set()

        for input_dim in input_dims:

            dim_char_set.update(input_dim)



                                                    

        all_dim_chars = sorted(dim_char_set)



                                           

        lhs_out_only_dims, rhs_out_only_dims = [], []

        batch_dims, contracting_dims = [], []



        for dim_char in all_dim_chars:

            if dim_char not in output_dim:

                contracting_dims.append(dim_char)

            else:

                is_batch_dim = True

                for input_dim in input_dims:

                    is_batch_dim = is_batch_dim and dim_char in input_dim



                if is_batch_dim:

                    batch_dims.append(dim_char)

                else:

                    assert len(input_dims) == 2, (

                        "free dimension only supported for two inputs!"

                    )

                    lhs, rhs = input_dims

                    if dim_char in lhs:

                        lhs_out_only_dims.append(dim_char)

                    elif dim_char in rhs:

                        rhs_out_only_dims.append(dim_char)

                    else:

                        raise RuntimeError("Invalid dimension character")



        return cls(

            contracting_dims=contracting_dims,

            batch_dims=batch_dims,

            lhs_out_only_dims=lhs_out_only_dims,

            rhs_out_only_dims=rhs_out_only_dims,

        )





def gen_einsum_strategies(

    equation: str,

    mesh: DeviceMesh,

    *,

    linearity: bool = False,

) -> OpStrategy:

    

                                           

    input_dims, output_dim = EinsumDims.parse_equation(equation)

    edims = EinsumDims.parse_dims(input_dims, output_dim)

    all_mesh_dim_strategies = []



                                                                                                                                   

    strategies_over_one_mesh_dim = []



                                                                       

                                                              

    placement_list: list[Placement] = [Replicate()] * (len(input_dims) + 1)

    strategies_over_one_mesh_dim.append(placement_list)



                     

    for batch_dim in edims.batch_dims:

        output_batch_dim = output_dim.index(batch_dim)

        placement_list = [Shard(output_batch_dim)]

        for input_dim in input_dims:

            input_batch_dim = input_dim.index(batch_dim)

            placement_list.append(Shard(input_batch_dim))



        strategies_over_one_mesh_dim.append(placement_list)



                           

    for contracting_dim in edims.contracting_dims:

                                                                             

                                                                               

                                                                        

        placement_list = [Partial()]

        for input_dim in input_dims:

            input_contracting_dim = input_dim.index(contracting_dim)

            placement_list.append(Shard(input_contracting_dim))



        strategies_over_one_mesh_dim.append(placement_list)



                        

    for lhs_dim in edims.lhs_out_only_dims:

        lhs_free_dim_output = output_dim.index(lhs_dim)

        lhs_free_dim_input = input_dims[0].index(lhs_dim)

                                                   

                              

        lhs_placement_list: list[Placement] = [

            Shard(lhs_free_dim_output),

            Shard(lhs_free_dim_input),

            Replicate(),

        ]

        strategies_over_one_mesh_dim.append(lhs_placement_list)



                        

    for rhs_dim in edims.rhs_out_only_dims:

        rhs_free_dim_output = output_dim.index(rhs_dim)

        rhs_free_dim_input = input_dims[1].index(rhs_dim)

        rhs_placement_list: list[Placement] = [

            Shard(rhs_free_dim_output),

            Replicate(),

            Shard(rhs_free_dim_input),

        ]

        strategies_over_one_mesh_dim.append(rhs_placement_list)



                        

    if linearity:

        linearity_placement_list: list[Placement] = [Partial()]

        for input_dim in input_dims:

            linearity_placement_list.append(Partial())

        strategies_over_one_mesh_dim.append(linearity_placement_list)



                                         

    all_mesh_dim_strategies = [strategies_over_one_mesh_dim] * mesh.ndim

    strategy_combs = itertools.product(*all_mesh_dim_strategies)

    all_strategies = []

    for strategy_comb in strategy_combs:

        spec_list = [DTensorSpec(mesh, tuple(specs)) for specs in zip(*strategy_comb)]

        strat = OpSpec(output_specs=spec_list[0], input_specs=spec_list[1:])

        all_strategies.append(strat)



    return OpStrategy(all_strategies)

