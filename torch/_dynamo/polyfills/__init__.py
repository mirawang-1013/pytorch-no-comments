



                                                                                              

                                                                                                   

                                                           



                          



import types

from collections import OrderedDict

from collections.abc import Hashable, Iterable, MutableMapping, Sequence

from itertools import repeat as _repeat

from typing import Any, Callable, TYPE_CHECKING



import torch



from ..utils import dict_keys





if TYPE_CHECKING:

                                            

                                                                               

                                                       

    from . import (

        _collections as _collections,

        builtins as builtins,

        functools as functools,

        itertools as itertools,

        operator as operator,

        os as os,

        pytree as pytree,

        struct as struct,

        sys as sys,

    )



from torch.overrides import BaseTorchFunctionMode





                                                            

              

                                                                

                                                                

                                                                    

                                                                           

                                                                                       

                                                         

                                                                     

                                     

                                                                                   

                                                                                  

                             

class NoEnterTorchFunctionMode(BaseTorchFunctionMode):

    def __enter__(self):

        pass





def index(iterator, item, start=0, end=None):

    from itertools import islice



    for i, elem in islice(enumerate(iterator), start, end):

        if item == elem:

            return i

                                 

    raise ValueError(f"{item} is not in {type(iterator)}")





def repeat(item, count):

    for _ in range(count):

        yield item





def radians(x):

    import math



    return math.pi / 180.0 * x





def impl_CONTAINS_OP_fallback(a, b):

                                

    if hasattr(b, "__iter__"):

                                                       

        for x in b:

            if x == a:

                return True

        return False

    raise TypeError(f"argument of type {type(b)} is not iterable")





def accumulate_grad(x, new_grad):

                                                         

    if new_grad is None:

        return

    new_grad_strided = torch.empty_like(x)

    new_grad_strided.copy_(new_grad)

    if x.grad is None:

        x.grad = new_grad_strided

    elif torch.is_grad_enabled():

        x.grad = x.grad + new_grad_strided

    else:

        x.grad.add_(new_grad_strided)





              

                                                                                                                  

def list_cmp(op: Callable[[Any, Any], bool], left: Sequence[Any], right: Sequence[Any]):

    

                                              

    for a, b in zip(left, right):

        if a != b:

            return op(a, b)



                                                 

    return op(len(left), len(right))





def dict___eq__(d, other):

    if (len(d) != len(other)) or (d.keys() != other.keys()):

        return False



    if all(isinstance(a, OrderedDict) for a in (d, other)):

        return list(d.items()) == list(other.items())



    for k, v in d.items():

        if v != other[k]:

            return False



    return True





def set_symmetric_difference(set1, set2):

    symmetric_difference_set = set()

    for x in set1:

        if x not in set2:

            symmetric_difference_set.add(x)

    for x in set2:

        if x not in set1:

            symmetric_difference_set.add(x)

    return symmetric_difference_set





def set_symmetric_difference_update(set1, set2):

    result = set1.symmetric_difference(set2)

    set1.clear()

    set1.update(result)





def set_isdisjoint(set1, set2):

    if not isinstance(set2, Iterable):

        raise TypeError(f"'{type(set2)}' object is not iterable")



    for x in set1:

        for y in set2:

            if not isinstance(y, Hashable):

                raise TypeError(f"unhashable type: '{type(y)}'")

            if x == y:

                return False

    return True





def set_intersection(set1, *others):

    if len(others) == 0:

        return set1.copy()



    if not all(isinstance(s, Iterable) for s in others):

        raise TypeError(f"set.difference expected an iterable, got {type(others)}")



    for s in others:

        if any(not isinstance(x, Hashable) for x in s):

            raise TypeError("unhashable type")



                                                       

    intersection_set = set()

    for x in set1:

        for set2 in others:

            if not any(x == y for y in set2):

                break

        else:

            intersection_set.add(x)

    return intersection_set





def set_intersection_update(set1, *others):

    result = set1.intersection(*others)

    set1.clear()

    set1.update(result)





def set_union(set1, *others):

                                       

    if len(others) == 0:

        return set1.copy()



    if not all(isinstance(s, Iterable) for s in others):

        raise TypeError(f"set.union expected an iterable, got {type(others)}")



    for s in others:

        if any(not isinstance(x, Hashable) for x in s):

            raise TypeError("unhashable type")



    union_set = set(set1.copy())

    for set2 in others:

        set_update(union_set, set2)



                                       

    return type(set1)(union_set)





def set_update(set1, *others):

    if len(others) == 0:

        return set1



    for set2 in others:

        for x in set2:

            if x not in set1:

                set1.add(x)





def set_difference(set1, *others):

    if len(others) == 0:

        return set1.copy()



    if not all(isinstance(s, Iterable) for s in others):

        raise TypeError(f"set.difference expected an iterable, got {type(others)}")



    for s in others:

        if any(not isinstance(x, Hashable) for x in s):

            raise TypeError("unhashable type")



    difference_set = set()

    for x in set1:

        for set2 in others:

            if x in set2:

                break

        else:

            difference_set.add(x)

    return difference_set





def set_difference_update(set1, *others):

    result = set1.difference(*others)

    set1.clear()

    set1.update(result)





def assert_dict_equal(self_, d1, d2, msg=None):

    self_.assertTrue(d1 == d2, msg)





def assert_multi_line_equal(self_, first, second, msg=None):

    return self_.assertTrue(first == second, msg)





                                 

def assert_sequence_equal(self_, seq1, seq2, msg=None, seq_type=None):

    return self_.assertTrue(seq1 == seq2, msg)





def getattr_and_trace(*args, **kwargs):

    wrapper_obj = args[0]

    attr_name = args[1]

    fn = getattr(wrapper_obj, attr_name)

    return fn(*args[2:], **kwargs)





def mapping_get(obj, key, value=None):

    try:

        return obj.__getitem__(key)

    except KeyError:

        return value





def instantiate_user_defined_class_object(cls, /, *args, **kwargs):

    obj = cls.__new__(cls, *args, **kwargs)



                                                                  

                                                                                             

    if isinstance(obj, cls):

        obj.__init__(*args, **kwargs)

    return obj





                                    

def construct_dict(cls, /, *args, **kwargs):

    dst = cls.__new__(cls)



    if args:

        src = args[0]



        if not isinstance(src, Iterable):

            raise TypeError(f"{type(src)} object is not iterable")



                                                               

        if isinstance(src, (dict, MutableMapping, types.MappingProxyType)):

            for key in src:

                                                                    

                dst[key] = src[key]

        else:

                                                   

            for key, value in src:

                dst[key] = value



    if kwargs:

        for key in kwargs:

            dst[key] = kwargs[key]



    return dst





def foreach_map_fn(*args):

    op = args[0]

    new_args: list[Any] = []

    at_least_one_list = False

    for arg in args[1:]:

        if not isinstance(arg, (list, tuple)):

            new_args.append(_repeat(arg))

        else:

            at_least_one_list = True

            new_args.append(arg)



                                                      

    if not at_least_one_list:

        return op(*args[1:])



    out = []

    for unpacked in zip(*new_args):

        out.append(op(*unpacked))



    return out





def foreach_lerp_inplace(self, end, weight):

                                                                                

                                                                   

    result = torch._foreach_sub(end, self)

    result = torch._foreach_mul(result, weight)

    return torch._foreach_add_(self, result)





def foreach_pow_scalar(scalar, exps):

    return torch._foreach_pow([scalar for _ in exps], exps)





def addcmul_inplace(self, tensor1, tensor2, value):

    return self.add_(tensor1 * tensor2 * value)





def predicate(obj: Any) -> bool:

                                                                                                                   

                                                                              

    if obj:

        return True

    return False





def cmp_eq(a, b):

                                                                             

                                                                           

                                                                     

                                                                          

                                                                             

                                

                

                     

    result = a.__eq__(b)

    if result is NotImplemented:

        result = b.__eq__(a)

    return result is not NotImplemented and result





def cmp_ne(a, b):

                                   

    if isinstance(type(a).__ne__, types.FunctionType):

        return a.__ne__(b)

    return not cmp_eq(a, b)





def cmp_lt(a, b):

    result = a.__lt__(b)

    if result is NotImplemented:

        raise TypeError(f"{type(a)} does not support the < operator")

    return result





def cmp_le(a, b):

                                   

    if isinstance(type(a).__le__, types.FunctionType):

        return a.__le__(b)

    return cmp_eq(a, b) or cmp_lt(a, b)





def cmp_gt(a, b):

                                   

    if isinstance(type(a).__gt__, types.FunctionType):

        return a.__gt__(b)

                                  

    return cmp_lt(b, a)





def cmp_ge(a, b):

                                   

    if isinstance(type(a).__ge__, types.FunctionType):

        return a.__ge__(b)

    return cmp_eq(a, b) or cmp_gt(a, b)

