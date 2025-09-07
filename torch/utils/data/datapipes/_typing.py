                          

                                              

                                                             



import collections

import functools

import numbers

import sys



                                             

                                                               

                                                        

from abc import ABCMeta

from collections.abc import Iterator



                                                   

from typing import (                              

    _eval_type,

    _GenericAlias,

    _tp_cache,

    _type_check,

    _type_repr,

    Any,

    ForwardRef,

    Generic,

    get_type_hints,

    TypeVar,

    Union,

)



from torch.utils.data.datapipes._hook_iterator import _SnapshotState, hook_iterator





class GenericMeta(ABCMeta):                          

    pass





class Integer(numbers.Integral):

    pass





class Boolean(numbers.Integral):

    pass





                                           

                                 

                                   

                                          

TYPE2ABC = {

    bool: Boolean,

    int: Integer,

    float: numbers.Real,

    complex: numbers.Complex,

    dict: dict,

    list: list,

    set: set,

    tuple: tuple,

    None: type(None),

}





def issubtype(left, right, recursive=True):

    

    left = TYPE2ABC.get(left, left)

    right = TYPE2ABC.get(right, right)



    if right is Any or left == right:

        return True



    if isinstance(right, _GenericAlias):

        if getattr(right, "__origin__", None) is Generic:

            return True



    if right == type(None):

        return False



                     

    constraints = _decompose_type(right)



    if len(constraints) == 0 or Any in constraints:

        return True



    if left is Any:

        return False



                    

    variants = _decompose_type(left)



                                               

    if len(variants) == 0:

        return False



    return all(

        _issubtype_with_constraints(variant, constraints, recursive)

        for variant in variants

    )





def _decompose_type(t, to_list=True):

    if isinstance(t, TypeVar):

        if t.__bound__ is not None:

            ts = [t.__bound__]

        else:

                                             

            ts = list(t.__constraints__)

    elif hasattr(t, "__origin__") and t.__origin__ == Union:

        ts = t.__args__

    else:

        if not to_list:

            return None

        ts = [t]

                                                                                  

    ts = [TYPE2ABC.get(_t, _t) for _t in ts]                      

    return ts





def _issubtype_with_constraints(variant, constraints, recursive=True):

    

    if variant in constraints:

        return True



                                           

                                                                           

                                                      

                                         

                               

                                                                  

                                                                            

                                                                        

                                                                    

                                                                          

                  



             

    vs = _decompose_type(variant, to_list=False)



                                 

    if vs is not None:

        return all(_issubtype_with_constraints(v, constraints, recursive) for v in vs)



                                     

    if hasattr(variant, "__origin__") and variant.__origin__ is not None:

        v_origin = variant.__origin__

                                                                        

        v_args = getattr(variant, "__args__", None)

    else:

        v_origin = variant

        v_args = None



                 

    for constraint in constraints:

        cs = _decompose_type(constraint, to_list=False)



                                        

        if cs is not None:

            if _issubtype_with_constraints(variant, cs, recursive):

                return True

                                            

        else:

                                                                             

            if hasattr(constraint, "__origin__") and constraint.__origin__ is not None:

                c_origin = constraint.__origin__

                if v_origin == c_origin:

                    if not recursive:

                        return True

                                                                                    

                    c_args = getattr(constraint, "__args__", None)

                    if c_args is None or len(c_args) == 0:

                        return True

                    if (

                        v_args is not None

                        and len(v_args) == len(c_args)

                        and all(

                            issubtype(v_arg, c_arg)

                            for v_arg, c_arg in zip(v_args, c_args)

                        )

                    ):

                        return True

                                 

            else:

                if v_origin == constraint:

                    return True



    return False





def issubinstance(data, data_type):

    if not issubtype(type(data), data_type, recursive=False):

        return False



                                                                                         

    dt_args = getattr(data_type, "__args__", None)

    if isinstance(data, tuple):

        if dt_args is None or len(dt_args) == 0:

            return True

        if len(dt_args) != len(data):

            return False

        return all(issubinstance(d, t) for d, t in zip(data, dt_args))

    elif isinstance(data, (list, set)):

        if dt_args is None or len(dt_args) == 0:

            return True

        t = dt_args[0]

        return all(issubinstance(d, t) for d in data)

    elif isinstance(data, dict):

        if dt_args is None or len(dt_args) == 0:

            return True

        kt, vt = dt_args

        return all(

            issubinstance(k, kt) and issubinstance(v, vt) for k, v in data.items()

        )



    return True





                                

                                                                         

                                                                          

                                                                       

                                                                        

                                                                      





class _DataPipeType:

    



    def __init__(self, param):

        self.param = param



    def __repr__(self):

        return _type_repr(self.param)



    def __eq__(self, other):

        if isinstance(other, _DataPipeType):

            return self.param == other.param

        return NotImplemented



    def __hash__(self):

        return hash(self.param)



    def issubtype(self, other):

        if isinstance(other.param, _GenericAlias):

            if getattr(other.param, "__origin__", None) is Generic:

                return True

        if isinstance(other, _DataPipeType):

            return issubtype(self.param, other.param)

        if isinstance(other, type):

            return issubtype(self.param, other)

        raise TypeError(f"Expected '_DataPipeType' or 'type', but found {type(other)}")



    def issubtype_of_instance(self, other):

        return issubinstance(other, self.param)





                                              

_T_co = TypeVar("_T_co", covariant=True)

_DEFAULT_TYPE = _DataPipeType(Generic[_T_co])





class _DataPipeMeta(GenericMeta):

    



    type: _DataPipeType



    def __new__(cls, name, bases, namespace, **kwargs):

        return super().__new__(cls, name, bases, namespace, **kwargs)                               



                                                                                                                      

        cls.__origin__ = None

        if "type" in namespace:

            return super().__new__(cls, name, bases, namespace, **kwargs)                               



        namespace["__type_class__"] = False

                                                     

        for base in bases:

            if isinstance(base, _DataPipeMeta):

                return super().__new__(cls, name, bases, namespace, **kwargs)                               



        namespace.update(

            {"type": _DEFAULT_TYPE, "__init_subclass__": _dp_init_subclass}

        )

        return super().__new__(cls, name, bases, namespace, **kwargs)                               



    def __init__(self, name, bases, namespace, **kwargs):

        super().__init__(name, bases, namespace, **kwargs)                               



                              

    @_tp_cache

    def _getitem_(self, params):

        if params is None:

            raise TypeError(f"{self.__name__}[t]: t can not be None")

        if isinstance(params, str):

            params = ForwardRef(params)

        if not isinstance(params, tuple):

            params = (params,)



        msg = f"{self.__name__}[t]: t must be a type"

        params = tuple(_type_check(p, msg) for p in params)



        if isinstance(self.type.param, _GenericAlias):

            orig = getattr(self.type.param, "__origin__", None)

            if isinstance(orig, type) and orig is not Generic:

                p = self.type.param[params]                       

                t = _DataPipeType(p)

                l = len(str(self.type)) + 2

                name = self.__name__[:-l]

                name = name + "[" + str(t) + "]"

                bases = (self,) + self.__bases__

                return self.__class__(

                    name,

                    bases,

                    {

                        "__init_subclass__": _dp_init_subclass,

                        "type": t,

                        "__type_class__": True,

                    },

                )



        if len(params) > 1:

            raise TypeError(

                f"Too many parameters for {self} actual {len(params)}, expected 1"

            )



        t = _DataPipeType(params[0])



        if not t.issubtype(self.type):

            raise TypeError(

                f"Can not subclass a DataPipe[{t}] from DataPipe[{self.type}]"

            )



                                                    

        if self.type == t:

            return self



        name = self.__name__ + "[" + str(t) + "]"

        bases = (self,) + self.__bases__



        return self.__class__(

            name,

            bases,

            {"__init_subclass__": _dp_init_subclass, "__type_class__": True, "type": t},

        )



                              

    def _eq_(self, other):

        if not isinstance(other, _DataPipeMeta):

            return NotImplemented

        if self.__origin__ is None or other.__origin__ is None:                          

            return self is other

        return (

            self.__origin__ == other.__origin__                          

            and self.type == other.type

        )



                              

    def _hash_(self):

        return hash((self.__name__, self.type))





class _IterDataPipeMeta(_DataPipeMeta):

    



    def __new__(cls, name, bases, namespace, **kwargs):

        if "reset" in namespace:

            reset_func = namespace["reset"]



            @functools.wraps(reset_func)

            def conditional_reset(*args, **kwargs):

                

                datapipe = args[0]

                if datapipe._snapshot_state in (

                    _SnapshotState.Iterating,

                    _SnapshotState.NotStarted,

                ):

                                                                                                            

                                              

                    datapipe._number_of_samples_yielded = 0

                    datapipe._fast_forward_iterator = None

                    reset_func(*args, **kwargs)

                datapipe._snapshot_state = _SnapshotState.Iterating



            namespace["reset"] = conditional_reset



        if "__iter__" in namespace:

            hook_iterator(namespace)

        return super().__new__(cls, name, bases, namespace, **kwargs)                               





def _dp_init_subclass(sub_cls, *args, **kwargs):

                                                              

    sub_cls.reinforce_type = reinforce_type



           

                                                           



                                

    if getattr(sub_cls, "__type_class__", False):

        return



                                       

    if isinstance(sub_cls.type.param, ForwardRef):

        base_globals = sys.modules[sub_cls.__module__].__dict__

        try:

            param = _eval_type(sub_cls.type.param, base_globals, locals())

            sub_cls.type.param = param

        except TypeError as e:

            raise TypeError(

                f"{sub_cls.type.param.__forward_arg__} is not supported by Python typing"

            ) from e



    if "__iter__" in sub_cls.__dict__:

        iter_fn = sub_cls.__dict__["__iter__"]

        hints = get_type_hints(iter_fn)

        if "return" in hints:

            return_hint = hints["return"]

                                              

            if return_hint == Iterator:

                return

            if not (

                hasattr(return_hint, "__origin__")

                and (

                    return_hint.__origin__ == Iterator

                    or return_hint.__origin__ == collections.abc.Iterator

                )

            ):

                raise TypeError(

                    "Expected 'Iterator' as the return annotation for `__iter__` of {}"

                    ", but found {}".format(

                        sub_cls.__name__, _type_repr(hints["return"])

                    )

                )

            data_type = return_hint.__args__[0]

            if not issubtype(data_type, sub_cls.type.param):

                raise TypeError(

                    f"Expected return type of '__iter__' as a subtype of {sub_cls.type},"

                    f" but found {_type_repr(data_type)} for {sub_cls.__name__}"

                )





def reinforce_type(self, expected_type):

    

    if isinstance(expected_type, tuple):

        expected_type = tuple[expected_type]                            

    _type_check(expected_type, msg="'expected_type' must be a type")



    if not issubtype(expected_type, self.type.param):

        raise TypeError(

            f"Expected 'expected_type' as subtype of {self.type}, but found {_type_repr(expected_type)}"

        )



    self.type = _DataPipeType(expected_type)

    return self

