                     



"""
Core variable tracking functionality for Dynamo. This module defines the fundamental
classes and systems used to track and manage variables during Dynamo's operation.

The module provides:
1. VariableTracker - The base class for tracking variables during compilation
2. MutationType system - Classes for tracking and managing mutations to variables
3. Source type management - Utilities for tracking variable origins and scope
4. Variable state management - Tools for managing variable state and transformations

These components form the foundation of Dynamo's variable handling system,
enabling accurate tracking and transformation of Python code into optimized
computations.
"""



import collections

from collections.abc import ItemsView, KeysView, Sequence, ValuesView

from enum import Enum

from typing import Any, Callable, Optional, TYPE_CHECKING



from .. import graph_break_hints, variables

from ..current_scope_id import current_scope_id

from ..exc import raise_observed_exception, unimplemented_v2

from ..guards import GuardBuilder, install_guard

from ..source import AttrSource, Source

from ..utils import cmp_name_to_op_mapping, istype





if TYPE_CHECKING:

    from ..codegen import PyCodegen

    from ..symbolic_convert import InstructionTranslator, InstructionTranslatorBase





class SourceType(Enum):

    



    Existing = 0

    New = 1





class MutationType:

    



    def __init__(self, typ: SourceType) -> None:

                                                                

                                                                  

                                                                

                                                                 

                               

         

                   

                   

                       

                            

                       

                          

                                   

         

                                                

                                                         

                                                         

                                                  

                                                           

                                                    

                                                              

                                                               

                                               

        if typ is SourceType.Existing:

            self.scope = 0

        elif typ is SourceType.New:

            self.scope = current_scope_id()

        else:

            unimplemented_v2(

                gb_type="Unsupported SourceType",

                context=f"MutationType.__init__ {self} {typ}",

                explanation=f"Dynamo does not support the type `{typ}`",

                hints=[

                    "This branch is not supposed to be reachable.",

                    *graph_break_hints.DYNAMO_BUG,

                ],

            )





class ValueMutationNew(MutationType):

    



    def __init__(self) -> None:

        super().__init__(SourceType.New)



    def __hash__(self):

        return id(self)



    def __eq__(self, other):

        return self is other





class ValueMutationExisting(MutationType):

    



                                                                    

                                                                           

                                                                             

    is_modified: bool



    def __init__(self, is_modified: bool = False):

        super().__init__(SourceType.Existing)

        self.is_modified = is_modified





class AttributeMutation(MutationType):

    



    def __init__(self, typ: SourceType):

        super().__init__(typ)





class AttributeMutationExisting(AttributeMutation):

    



    def __init__(self):

        super().__init__(SourceType.Existing)





class AttributeMutationNew(AttributeMutation):

    



    def __init__(self, cls_source: Optional[Source] = None):

        super().__init__(SourceType.New)

        self.cls_source = cls_source





def _is_top_level_scope(scope_id):

    return scope_id == 1





def is_side_effect_safe(m: MutationType):

    scope_id = current_scope_id()



                                                                       

                                                                      

                            

    if _is_top_level_scope(scope_id):

        return True

                                                                                    

    return m.scope == scope_id





                                                                            

                                                                  

                        

class AsPythonConstantNotImplementedError(NotImplementedError):

    vt: "VariableTracker"



    def __init__(self, vt: "VariableTracker"):

        super().__init__(f"{vt} is not a constant")

        self.vt = vt





class VariableTrackerMeta(type):

    all_subclasses = []



    def __instancecheck__(cls, instance) -> bool:

        

                                                                           

               

        if (type(instance) is variables.LazyVariableTracker) and (

            cls not in (VariableTracker, variables.LazyVariableTracker)

        ):

            instance = instance.realize()

        return type.__instancecheck__(cls, instance)



    def __init__(cls, name, bases, attrs) -> None:

        super().__init__(name, bases, attrs)

        VariableTrackerMeta.all_subclasses.append(cls)





class VariableTracker(metaclass=VariableTrackerMeta):

    



                                           

    _nonvar_fields = {

        "value",

        "guards",

        "source",

        "mutation_type",

        "parents_tracker",

        "user_code_variable_name",

    }



    def clone(self, **kwargs):

        

        args = dict(self.__dict__)

        args.update(kwargs)

        return self.__class__(**args)



    @classmethod

    def visit(

        cls,

        fn: Callable[["VariableTracker"], None],

        value: Any,

        cache: Optional[dict[int, Any]] = None,

    ) -> None:

        

        if cache is None:

            cache = {}



        idx = id(value)

        if idx in cache:

            return

                                                                    

        cache[idx] = value



        if isinstance(value, VariableTracker):

            value = value.unwrap()

            fn(value)

            value = value.unwrap()                                       

            nonvars = value._nonvar_fields

            for key, subvalue in value.__dict__.items():

                if key not in nonvars:

                    cls.visit(fn, subvalue, cache)

        elif istype(value, (list, tuple)):

            for subvalue in value:

                cls.visit(fn, subvalue, cache)

        elif istype(value, (dict, collections.OrderedDict)):

            for subvalue in value.values():

                cls.visit(fn, subvalue, cache)



    def __repr__(self) -> str:

        return f"{self.__class__.__name__}()"



    def debug_repr(self):

                                                        

        try:

            return repr(self.as_python_constant())

        except NotImplementedError:

            return repr(self)



    def python_type(self):

        

        try:

            return type(self.as_python_constant())

        except NotImplementedError:

            raise NotImplementedError(f"{self} has no type") from None



    def python_type_name(self):

        try:

            return self.python_type().__name__

        except NotImplementedError:

            return "<unknown type>"



    def as_python_constant(self):

        

        raise AsPythonConstantNotImplementedError(self)



    def guard_as_python_constant(self):

        

        try:

            return self.as_python_constant()

        except NotImplementedError:

            unimplemented_v2(

                gb_type="Not a Python constant",

                context=f"guard_as_python_constant {self}",

                explanation=f"Failed to convert {self} into a Python constant.",

                hints=[],

            )



    def is_python_constant(self):

        try:

            self.as_python_constant()

            return True

        except NotImplementedError:

            return False



    def make_guard(self, fn):

        if self.source:

            return self.source.make_guard(fn)

        raise NotImplementedError



    def const_getattr(self, tx: "InstructionTranslator", name: str) -> Any:

        

        raise NotImplementedError



    def var_getattr(self, tx: "InstructionTranslator", name: str) -> "VariableTracker":

        

        value = self.const_getattr(tx, name)

        if not variables.ConstantVariable.is_literal(value):

            raise NotImplementedError

        source = self.source and AttrSource(self.source, name)

        if source and not isinstance(self, variables.ConstantVariable):

                                                                              

                                       

            install_guard(source.make_guard(GuardBuilder.CONSTANT_MATCH))

        return variables.ConstantVariable.create(value, source=source)



    def is_proxy(self):

        try:

            self.as_proxy()

            return True

        except NotImplementedError:

            return False



    def as_proxy(self):

        raise NotImplementedError(str(self))



    def maybe_fx_node(self):

        try:

            proxy = self.as_proxy()

            import torch.fx



            if isinstance(proxy, torch.fx.Proxy):

                return proxy.node

            return None

        except NotImplementedError:

            return None



    def reconstruct(self, codegen: "PyCodegen"):

        raise NotImplementedError



    def unpack_var_sequence(self, tx) -> list["VariableTracker"]:

        raise NotImplementedError



    def force_unpack_var_sequence(self, tx) -> list["VariableTracker"]:

                                                                      

                                                            

                                                                   

                                                                           

                                                                        

                                        

        return self.unpack_var_sequence(tx)



    def has_unpack_var_sequence(self, tx) -> bool:

        try:

            self.unpack_var_sequence(tx)

            return True

        except NotImplementedError:

            return False



                                                                         

    def has_force_unpack_var_sequence(self, tx) -> bool:

        return self.has_unpack_var_sequence(tx)



                                                                                       

                                                                                                

                                                                               

    def force_apply_to_var_sequence(self, tx, fn) -> None:

        assert self.has_force_unpack_var_sequence(tx)

        for v in self.unpack_var_sequence(tx):

            fn(v)



    def inspect_parameter_names(self) -> list[str]:

        unimplemented_v2(

            gb_type="Unsupported inspect call",

            context=f"inspect_parameter_names {self}",

            explanation=f"Dynamo does not know how to trace the function `{self.debug_repr()}`",

            hints=[],

        )



    def call_obj_hasattr(

        self, tx: "InstructionTranslator", name: str

    ) -> "VariableTracker":

        unimplemented_v2(

            gb_type="Unsupported hasattr call",

            context=f"call_obj_hasattr {self} {name}",

            explanation=f"Dynamo does not know how to trace the function `{self.debug_repr()}`",

            hints=[

                f"Avoid calling `hasattr({self.__class__.__name__}, {name})` in your code.",

                *graph_break_hints.SUPPORTABLE,

            ],

        )



    def call_function(

        self,

        tx: "InstructionTranslator",

        args: Sequence["VariableTracker"],

        kwargs: "dict[str, VariableTracker]",

    ) -> "VariableTracker":

        unimplemented_v2(

            gb_type="Unsupported function call",

            context=f"call_function {self} {args} {kwargs}",

            explanation=f"Dynamo does not know how to trace the function `{self.debug_repr()}`",

            hints=[

                f"Avoid calling `{self.debug_repr()}` in your code.",

                "Please report an issue to PyTorch.",

            ],

        )



    def call_method(

        self,

        tx,

        name,

        args: "list[VariableTracker]",

        kwargs: "dict[str, VariableTracker]",

    ) -> "VariableTracker":

        if name == "__len__" and self.has_unpack_var_sequence(tx):

            assert not (args or kwargs)

            return variables.ConstantVariable.create(len(self.unpack_var_sequence(tx)))

        elif (

            name == "__getattr__"

            and len(args) == 1

            and args[0].is_python_constant()

            and not kwargs

        ):

            return self.var_getattr(tx, args[0].as_python_constant())

        elif name in cmp_name_to_op_mapping and len(args) == 1 and not kwargs:

            other = args[0]

            if not isinstance(self, type(other)) and not (

                isinstance(self, variables.GetAttrVariable)

                or isinstance(other, variables.GetAttrVariable)

            ):

                                                                            

                                                                     

                                                                        

                                                

                return variables.ConstantVariable.create(NotImplemented)

                                                                        

                             

            if (

                not self.is_python_constant()

                or not other.is_python_constant()

                or tx.output.side_effects.has_pending_mutation(self)

                or tx.output.side_effects.has_pending_mutation(other)

            ):

                unimplemented_v2(

                    gb_type="Builtin `operator.*` comparison with constant `self` failed",

                    context=f"call_method {self} {name} {args} {kwargs}",

                    explanation=f"Failed to compare {self} with {other}, "

                    + f"because {other} is not a Python constant or its mutation check fails.",

                    hints=[],

                )



            try:

                return variables.ConstantVariable.create(

                    cmp_name_to_op_mapping[name](

                        self.as_python_constant(), other.as_python_constant()

                    )

                )

            except Exception as e:

                raise_observed_exception(

                    type(e),

                    tx,

                    args=[list(map(variables.ConstantVariable.create, e.args))],

                )

        hints = [

            f"Avoid calling `{self.python_type_name()}.{name}` in your code.",

            "Please report an issue to PyTorch.",

        ]

                                                                              

        if isinstance(self, variables.UserDefinedObjectVariable) and name in (

            "__iter__",

            "__next__",

        ):

            if isinstance(self.value, (KeysView, ItemsView, ValuesView)):

                hints.append(

                    "Consider moving the creation of dict view object (e.g. `dict.keys()`, `dict.items()`,) "

                    "to the compiled region, instead of passing it as an input to the compiled region."

                )

            hints.append(

                "Dynamo does not fully support tracing builtin iterators (e.g. `map`, `zip`, `enumerate`) "

                "passed in from uncompiled to compiled regions (e.g. `torch.compile(fn)(enumerate(...))`). "

                "This can happen unintentionally if a previous graph break happens with a builtin iterator "

                "in the local scope."

            )

            hints.append(

                "List/dict comprehensions in Python <= 3.11 result in implicit function calls, which Dynamo "

                "cannot trace as a top level frame. Possible workarounds are (1) use a loop instead of a comprehension, "

                "(2) fix any graph breaks in the function above the comprehension, (3) wrap the comprehension in a "

                "function, or (4) use Python 3.12+."

            )

        unimplemented_v2(

            gb_type="Unsupported method call",

            context=f"call_method {self} {name} {args} {kwargs}",

            explanation=f"Dynamo does not know how to trace method `{name}` of class `{self.python_type_name()}`",

            hints=hints,

        )



    def set_name_hint(self, name):

        pass



    def realize(self) -> "VariableTracker":

        

        return self



    def unwrap(self) -> "VariableTracker":

        

        return self



    def is_realized(self):

        

        return True



    def next_variable(self, tx):

        unimplemented_v2(

            gb_type="Unsupported next() call",

            context=f"next({self})",

            explanation=f"Dynamo does not know how to trace calling `next()` on variable `{self}`.",

            hints=[*graph_break_hints.USER_ERROR],

        )



    def is_strict_mode(self, tx):

        return tx.strict_checks_fn and tx.strict_checks_fn(self)



    def is_mutable(self):

        

        return not self.is_immutable()



    def is_immutable(self):

        

        return self.mutation_type is None



    @staticmethod

    def build(

        tx: "InstructionTranslatorBase",

        value: Any,

        source: Optional[Source] = None,

    ) -> Any:

        

        if source is None:

            return builder.SourcelessBuilder.create(tx, value)

        else:

            return variables.LazyVariableTracker.create(value, source)



    def __init__(

        self,

        *,

        source: Source = None,

        mutation_type: MutationType = None,

    ) -> None:

        super().__init__()

        self.source = source

        self.mutation_type = mutation_type



                                                                           

                                                                   

        if mutation_type is not None:

            if isinstance(mutation_type, (ValueMutationNew, AttributeMutationNew)):

                                            

                                                      

                                                 

                assert source is None

            else:

                assert isinstance(

                    mutation_type, (ValueMutationExisting, AttributeMutationExisting)

                )

                                            

                                                   

                                                 

                assert source is not None





def typestr(*objs):

    if len(objs) == 1:

        (obj,) = objs

        if isinstance(obj, VariableTracker):

            return str(obj)

        else:

            return type(obj).__name__

    else:

        return " ".join(map(typestr, objs))





from . import builder

