                          

from dataclasses import dataclass

from typing import Callable



import torch

import torch.fx.node

import torch.utils._pytree as pytree

from torch._ops import HigherOrderOperator





def is_graphable(val) -> bool:

    

    return isinstance(val, torch.fx.node.base_types)





def is_graphable_type(typ) -> bool:

    

    return issubclass(typ, torch.fx.node.base_types)





def to_graphable(stuff):

    

                                                                 

                                                                

    flat_args, spec = pytree.tree_flatten(stuff)

    for arg in flat_args:

        if not is_graphable(arg):

            raise RuntimeError(

                f"Expected all pytree.tree_leaves of (args, kwargs) to be graphable types, but found "

                f"non-fx-graphable type {type(arg)}. If this type is meant to be constant, mark it as "

                f"via pytree.register_constant; otherwise, register it as a pytree."

            )

    return flat_args, spec





def from_graphable(flat_args, spec):

    

    stuff = pytree.tree_unflatten(flat_args, spec)

    return stuff





def func_to_graphable(func):

    

    return pytree.tree_flatten(_ConstantFunction(func))





@dataclass(frozen=True)

class _ConstantFunction:

    func: Callable



    def __call__(self, *args, **kwargs):

        return self.func(*args, **kwargs)





pytree.register_constant(_ConstantFunction)



_op_types = (

    torch._ops.OpOverload,

    torch._ops.OpOverloadPacket,

    torch._ops.HigherOrderOperator,

)





class FlatApply(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("flat_apply")



    def __call__(self, func, in_spec, *flat_args, **_unused):

        

        assert isinstance(func, _op_types) or pytree._is_constant_holder(func)

        assert len(_unused) == 0

        return impl(func, in_spec, *flat_args)





def impl(func, in_spec, *flat_args):

    if not isinstance(func, _op_types):

                                  

        func = pytree._retrieve_constant(func)

        assert isinstance(func, _ConstantFunction)



    args, kwargs = from_graphable(flat_args, in_spec)

    out = func(*args, **kwargs)



                                                                                    

     

                                                                                      

                                                                                        

                                                           

                         

                                                                                   

                                                                       

                                                                                  

    def is_valid_output(x):

        if isinstance(x, (tuple, list)):

            return all(map(is_valid_output, x))

        return is_graphable(x)



    assert is_valid_output(out)

    return out





flat_apply = FlatApply()

