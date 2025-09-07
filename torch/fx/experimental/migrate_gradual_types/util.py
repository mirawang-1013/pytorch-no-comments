from torch.fx.experimental.migrate_gradual_types.constraint import (

    BinConstraintD,

    BVar,

    DVar,

    TVar,

)

from torch.fx.experimental.migrate_gradual_types.operation import op_leq





def gen_tvar(curr: int) -> tuple[TVar, int]:

    

    curr += 1

    return TVar(curr), curr





def gen_dvar(curr: int) -> tuple[DVar, int]:

    

    curr += 1

    return DVar(curr), curr





def gen_bvar(curr: int) -> tuple[BVar, int]:

    

    curr += 1

    return BVar(curr), curr





def gen_tensor_dims(n: int, curr: int) -> tuple[list[DVar], int]:

    

    dims = []

    for _ in range(n):

        dvar, curr = gen_dvar(curr)

        dims.append(dvar)

    return dims, curr





def gen_nat_constraints(list_of_dims: list[DVar]) -> list[BinConstraintD]:

    

    return [BinConstraintD(0, d, op_leq) for d in list_of_dims]

