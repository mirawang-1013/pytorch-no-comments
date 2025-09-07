                          

import dataclasses

import inspect

import logging

import sys

from collections import defaultdict

from enum import auto, Enum

from typing import Any, Callable, Optional, TYPE_CHECKING, Union



import torch

from torch.utils._pytree import (

    _get_node_type,

    BUILTIN_TYPES,

    keystr,

    LeafSpec,

    MappingKey,

    SequenceKey,

    SUPPORTED_NODES,

    tree_flatten,

    tree_map,

    tree_map_with_path,

)



from .exported_program import ExportedProgram





if TYPE_CHECKING:

    from sympy import Symbol



    from torch._guards import Source

    from torch.fx.experimental.symbolic_shapes import ShapeEnv, StrictMinMaxConstraint



__all__ = [

    "Constraint",

    "Dim",

    "dims",

    "refine_dynamic_shapes_from_suggested_fixes",

    "AdditionalInputs",

]





log = logging.getLogger(__name__)





class _DimHintType(Enum):

    



    AUTO = auto()

    STATIC = auto()

    DYNAMIC = auto()





@dataclasses.dataclass

class _DimHint:

    type: _DimHintType

    min: Optional[int] = None

    max: Optional[int] = None

    _factory: Optional[bool] = True



    @staticmethod

    def AUTO():

        return _DimHint(_DimHintType.AUTO)



    @staticmethod

    def DYNAMIC():

        return _DimHint(_DimHintType.DYNAMIC)



    @staticmethod

    def STATIC():

        return _DimHint(_DimHintType.STATIC)



    def __call__(self, min=None, max=None) -> "_DimHint":

        if not self._factory:

            raise TypeError(f"'{type(self)}' object is not callable")

        assert min is None or min >= 0, "min must be non-negative"

        assert max is None or max >= 0, "max must be non-negative"

        assert min is None or max is None or min <= max, "min must be <= max"

        return _DimHint(self.type, min=min, max=max, _factory=False)





class Dim:

    



    AUTO = _DimHint.AUTO()

    DYNAMIC = _DimHint.DYNAMIC()

    STATIC = _DimHint.STATIC()



    def __init__(

        self, name: str, *, min: Optional[int] = None, max: Optional[int] = None

    ):

        from torch.utils._sympy.numbers import int_oo



        _min = 0 if min is None else min

        _max = int_oo if max is None else max

        assert _max > _min, f"Cannot create Dim with inconsistent min={min}, max={max}"

        assert name.isidentifier(), f"Dim name must be a valid identifier, got {name}"

        self.__name__ = name

        self.min = _min

        self.max = _max



    def __add__(self, other) -> "Dim":

                       

        if type(other) is not int:

            raise NotImplementedError(

                f"Attempted to add {other} to {self.__name__}, where an integer was expected. "

                "(Only increasing linear operations with integer coefficients are supported.)"

            )

        return self._derive(lambda x: x + other)



    def __radd__(self, other) -> "Dim":

        return self + other



    def __sub__(self, other) -> "Dim":

                       

        if type(other) is not int:

            raise NotImplementedError(

                f"Attempted to subtract {other} from {self.__name__}, where an integer was expected. "

                "(Only increasing linear operations with integer coefficients are supported.)"

            )

        return self._derive(lambda x: x - other)



    def __rsub__(self, other) -> "Dim":

        raise NotImplementedError(

            f"Attempted to negate {self.__name__}. "

            "(Only increasing linear operations with integer coefficients are supported.)"

        )



    def __mul__(self, other) -> "Dim":

                       

        if type(other) is not int or other <= 0:

            raise NotImplementedError(

                f"Attempted to multiply {other} with {self.__name__}, where a positive integer was expected. "

                "(Only increasing linear operations with integer coefficients are supported.)"

            )

        return self._derive(lambda x: x * other)



    def __rmul__(self, other) -> "Dim":

        return self * other



    def _derived_name(self, fn) -> str:

        from sympy import sympify



        return str(fn(sympify(self.__name__)))



    def _derive(self, fn) -> "Dim":

        return _DerivedDim(self._derived_name(fn), self, fn)



    @staticmethod

    def _readable(name: str, min_: int, max_: int) -> str:

        from torch.utils._sympy.numbers import int_oo



        if min_ == 2:

            min_ = None                            

        if max_ == int_oo:

            max_ = None                            

        if min_ is None and max_ is None:

            return f"Dim('{name}')"

        if min_ is None:

            return f"Dim('{name}', max={max_})"

        if max_ is None:

            return f"Dim('{name}', min={min_})"

        return f"Dim('{name}', min={min_}, max={max_})"



    def __repr__(self):

        return Dim._readable(self.__name__, self.min, self.max)





_Dim = Dim                                                                  





class _StaticDim(Dim):

    



    def __init__(self, value: int):

        self.__name__ = str(value)

        self.value = value



    @property

    def min(self):                          

        return self.value                              



    @property

    def max(self):                          

        return self.value                              





class _DerivedDim(Dim):

    



    def __init__(self, name: str, root: Dim, fn: Callable):

        self.__name__ = name

        self.root = root

        self.fn = fn



    @property

    def min(self):                          

                                                       

                                                             

        from sympy import Integer



        from torch.utils._sympy.numbers import int_oo



        if self.root.min is -int_oo:                              

            return -int_oo                                



        _min_symint = self.fn(Integer(self.root.min))                              

        root = self.root                              

        assert _min_symint >= 0, (

            f"Expected derived min value of {self.__name__} to be >= 0. "

            f"Please specify an appropriate min value for {root.__name__} "

            f"(currently {root.min})."

        )

        return int(_min_symint)



    @property

    def max(self):                          

                                                       

                                                             

        from sympy import Integer



        from torch.utils._sympy.numbers import int_oo



        if self.root.max is int_oo:                              

            return int_oo                                



        _max_symint = self.fn(Integer(self.root.max))                              

        root = self.root                              

        assert _max_symint <= sys.maxsize - 1, (

            f"Expected derived max value of {self.__name__} to be <= {sys.maxsize - 1}. "

            f"Please specify an appropriate max value for {root.__name__} "

            f"(currently {root.max})."

        )

        return int(_max_symint)



    def _derive(self, fn):

                                              

                                                                       

                                                                                   

        return _DerivedDim(

            self._derived_name(fn),

            self.root,

            lambda x: fn(self.fn(x)),

        )



    def __repr__(self):

        return self.__name__





def dims(

    *names: str, min: Optional[int] = None, max: Optional[int] = None

) -> tuple[Dim, ...]:

    

    return tuple(Dim(name, min=min, max=max) for name in names)                      





@dataclasses.dataclass

class _ConstraintTarget:

    



    t_id: int

    dim: int





@dataclasses.dataclass

class _Constraint(_ConstraintTarget):

    



    name: str

    constraint_range: "StrictMinMaxConstraint"



    def _clone_with_range(self, lower=0, upper=None):

                              

        from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint

        from torch.utils._sympy.numbers import int_oo

        from torch.utils._sympy.value_ranges import ValueRanges



        if upper is None:

            upper = int_oo



        constraint_range = StrictMinMaxConstraint(

            vr=self.constraint_range.vr & ValueRanges(lower=lower, upper=upper),

            warn_only=False,

        )

        return _Constraint(

            self.t_id,

            self.dim,

            self.name,

            constraint_range,

        )



    def __ge__(self, lower):

        return self._clone_with_range(lower=lower)



    def __gt__(self, lower):

        return self._clone_with_range(lower=lower + 1)



    def __le__(self, upper):

        return self._clone_with_range(upper=upper)



    def __lt__(self, upper):

        return self._clone_with_range(upper=upper - 1)



    def __bool__(self):

                                                                              

                                                                                             

                                                                                         

                                                         

        raise TypeError(

            "Cannot determine truth value of _Constraint. "

            "If you are trying to combine _Constraint's with logical connectives, "

            "you can specify them separately instead."

        )



    @property

    def serializable_spec(self):

                                                                                

                                                                                

                                                                                 

                                                                               

                                                     

                                                                                      

                               

        return {

            "t_id": self.t_id,

            "dim": self.dim,

            "min": self.constraint_range.vr.lower,

            "max": self.constraint_range.vr.upper,

        }





@dataclasses.dataclass

class _PhantomRoot:

    



    name: str

    constraint_range: "StrictMinMaxConstraint"

    val: int





@dataclasses.dataclass

class _DerivedConstraint(_ConstraintTarget):

    



    name: str

    constraint_range: "StrictMinMaxConstraint"

    root: Union[_ConstraintTarget, _PhantomRoot]

    fn: Callable



    @property

    def serializable_spec(self):

                                               

        return {

            "t_id": self.t_id,

            "dim": self.dim,

            "min": self.constraint_range.vr.lower,

            "max": self.constraint_range.vr.upper,

        }





@dataclasses.dataclass

class _RelaxedConstraint(_ConstraintTarget):

    



    @property

    def serializable_spec(self):

        return {

            "t_id": self.t_id,

            "dim": self.dim,

        }





Constraint = Union[_Constraint, _DerivedConstraint, _RelaxedConstraint]





@dataclasses.dataclass

class _IntWrapper:

    



    val: int

                                  

    dynamism: Optional[Union[_DimHint, int]] = dataclasses.field(

        init=False, default=None

    )





def _process_equalities(

    constraint: Constraint,

    get_sources: Callable[[int, int], list["Source"]],

    shape_env: "ShapeEnv",

    names: dict[str, tuple[int, int]],

    source_pairs: list[tuple["Source", "Source"]],

    derived_equalities: list[tuple["Source", Union["Source", "Symbol"], Callable]],

    phantom_symbols: dict[str, "Symbol"],

    relaxed_sources: set["Source"],

):

    



    sources = get_sources(constraint.t_id, constraint.dim)

    if not sources:                                      

        return



    source, *other_sources = sources

                                                              

                                                            

    source_pairs.extend((source, other_source) for other_source in other_sources)

    if isinstance(constraint, _Constraint):

        if constraint.name in names:

            shared_t_id, shared_dim = names[constraint.name]

            other_sources = get_sources(shared_t_id, shared_dim)

            source_pairs.extend(

                (source, other_source) for other_source in other_sources

            )

        else:

            names[constraint.name] = (constraint.t_id, constraint.dim)

    elif isinstance(constraint, _DerivedConstraint):

                                                            

        if not isinstance(constraint.root, _PhantomRoot):

                                                   

            root = get_sources(constraint.root.t_id, constraint.root.dim)[0]

        else:

                                                

            if constraint.root.name in phantom_symbols:

                root = phantom_symbols[constraint.root.name]

            else:

                                                                                    

                root = shape_env.create_symbol(

                    val=constraint.root.val,

                    source=torch._dynamo.source.ConstantSource(constraint.root.name),

                    dynamic_dim=torch.fx.experimental.symbolic_shapes.DimDynamic.DYNAMIC,

                    constraint_dim=constraint.root.constraint_range,

                )

                phantom_symbols[constraint.root.name] = root



        fn = constraint.fn

                                                                                            

                                                                                                   

        derived_equalities.append((source, root, fn))

    elif isinstance(constraint, _RelaxedConstraint):

        relaxed_sources.add(source)





def _tree_map_with_path(

    func: Callable[..., Any],

    tree: Any,

    *dynamic_shapes: Any,

    tree_name: Optional[str] = None,

) -> Any:

    



    def is_leaf(t):

                                                                                  

                                                                                      

                                                                                        

                                                                            

        return _get_node_type(t) not in BUILTIN_TYPES



    def f(path, t, *dynamic_shapes):

        typ = _get_node_type(t)

                                     

        if typ in SUPPORTED_NODES:

                                                                      

                                               

            return tree_map_with_path(

                f,

                SUPPORTED_NODES[typ].flatten_fn(t)[0],

                *dynamic_shapes,

                is_leaf=is_leaf,

            )

        else:

            return func(path, t, *dynamic_shapes)



    try:

        return tree_map_with_path(f, tree, *dynamic_shapes, is_leaf=is_leaf)

    except ValueError as e:

        if "mismatch" in e.args[0]:

                                                                                      

                                                                                

            assert dynamic_shapes, "Cannot be a mismatch if there is no dynamic_shapes"

            assert tree_name, "Must provide a tree_name when there might be a mismatch"



            def _key(type_, context, i):

                                                                                        

                if type_ is dict:

                    return MappingKey(context[i])

                if type_ in (list, tuple):

                    assert context is None

                    return SequenceKey(i)

                raise AssertionError(f"Did not expect type {type_}")



            def raise_mismatch_error(msg):

                from torch._dynamo.exc import UserError, UserErrorType



                raise UserError(

                    UserErrorType.INVALID_INPUT,

                    f"Detected mismatch between the structure of `{tree_name}` and `dynamic_shapes`: {msg}",

                    case_name="dynamic_shapes_validation",

                )



            def _compare(tree, dynamic_shapes, path):

                                                                                   

                                                                                    

                rendered_path = keystr(path)

                if isinstance(tree, LeafSpec):

                    return

                if isinstance(dynamic_shapes, LeafSpec):

                    raise_mismatch_error(

                        f"`{tree_name}{rendered_path}` is a {tree.type}, "

                        f"but `dynamic_shapes{rendered_path}` is not"

                    )

                if tree.type != dynamic_shapes.type:

                    raise_mismatch_error(

                        f"`{tree_name}{rendered_path}` is a {tree.type}, "

                        f"but `dynamic_shapes{rendered_path}` is a {dynamic_shapes.type}"

                    )

                if len(tree.children_specs) != len(dynamic_shapes.children_specs):

                    raise_mismatch_error(

                        f"`{tree_name}{rendered_path}` has {len(tree.children_specs)} elements, "

                        f"but `dynamic_shapes{rendered_path}` has {len(dynamic_shapes.children_specs)} elements"

                    )

                if tree.type is dict:

                                                             

                    if sorted(tree.context) != sorted(dynamic_shapes.context):

                        raise_mismatch_error(

                            f"`{tree_name}{rendered_path}` has keys {tree.context}, "

                            f"but `dynamic_shapes{rendered_path}` has keys {dynamic_shapes.context}"

                        )

                    _remap = dict(

                        zip(dynamic_shapes.context, dynamic_shapes.children_specs)

                    )

                    dynamic_shapes_children_specs = [_remap[k] for k in tree.context]

                else:

                    dynamic_shapes_children_specs = dynamic_shapes.children_specs

                for i, (tree_, dynamic_shapes_) in enumerate(

                    zip(tree.children_specs, dynamic_shapes_children_specs)

                ):

                    _compare(

                        tree_,

                        dynamic_shapes_,

                        path + [_key(tree.type, tree.context, i)],

                    )



            _, tree_spec = tree_flatten(tree, is_leaf=is_leaf)

            for other_tree in dynamic_shapes:

                _, other_tree_spec = tree_flatten(other_tree, is_leaf)

                _compare(tree_spec, other_tree_spec, [])

        raise





def _combine_args(f, args, kwargs) -> dict[str, Any]:

                                                                         

                                                       

    if isinstance(f, ExportedProgram):

        f = f.module()



    signature = (

        inspect.signature(f.forward)

        if isinstance(f, torch.nn.Module)

        else inspect.signature(f)

    )

    kwargs = kwargs if kwargs is not None else {}

    return signature.bind(*args, **kwargs).arguments





class ShapesCollection:

    



    def __init__(self):

        self._shapes = {}



    def __setitem__(self, t, shape):

        assert isinstance(t, (torch.Tensor, _IntWrapper)), (

            f"Cannot assign shape to non-tensor or non-_IntWrapper type {type(t)}"

        )



                                                        



        t_id = id(t)

        if t_id in self._shapes:

            _shape = self._shapes[t_id]

            assert shape == _shape, (

                f"Shapes assigned to input do not match: expected {_shape}, got {shape}"

            )

        else:

            self._shapes[id(t)] = shape



    def __getitem__(self, t):

        t_id = id(t)

        if t_id not in self._shapes:

            self._shapes[t_id] = {}

        return self._shapes[t_id]



    def __len__(self):

        return len(self._shapes)



    def dynamic_shapes(self, m, args, kwargs=None):

        



        t_ids = set()



        def find_shape(path, t):

            t_id = id(t)

            if t_id in self._shapes:

                t_ids.add(t_id)

                return self._shapes[t_id]

            else:

                return None



        combined_args = _combine_args(m, args, kwargs)

        dynamic_shapes = _tree_map_with_path(find_shape, combined_args)

        if any(t_id not in t_ids for t_id in self._shapes):

            raise ValueError(

                "Some tensors that were assigned shapes were not found in args. "

                "Maybe such tensors were copied when passing them as args? "

                "Maybe such tensors are contained in classes that were not registered with pytree?"

            )

        return dynamic_shapes





class AdditionalInputs:

    



    def __init__(self):

        self._examples = []



    def add(self, args, kwargs=None):

        



        assert type(args) is tuple, f"Representative args {args} must be a tuple"

        assert kwargs is None or type(kwargs) is dict, (

            f"Representative kwargs {kwargs} must be None or a dict"

        )

        self._examples.append((args, kwargs))



    def dynamic_shapes(self, m, args, kwargs=None):

        



        dynamic_shapes, *other_dynamic_shapes = [

            _tree_map_with_path(

                lambda path, t: tuple(t.shape) if isinstance(t, torch.Tensor) else t,

                _combine_args(m, args, kwargs),

            )

            for args, kwargs in [(args, kwargs), *self._examples]

        ]



        def _mark_dynamism(v, *other_vs):

            if not all(type(v) == type(other) for other in other_vs):

                raise ValueError(

                    "The following inputs were found to have differing types, "

                    f"so they cannot be marked as dynamic: {(v,) + other_vs}."

                )



            if isinstance(v, int) and not isinstance(v, bool):

                if all(other_v == v for other_v in other_vs):

                    return None

                else:

                    return Dim.DYNAMIC

            else:

                if not all(other_v == v for other_v in other_vs):

                    raise ValueError(

                        "The following inputs were found to have differing values, "

                        f"but they cannot be marked as dynamic: {(v,) + other_vs}."

                    )

                return None



        return tree_map(

            _mark_dynamism,

            dynamic_shapes,

            *other_dynamic_shapes,

            is_leaf=lambda i: type(i) is int,

        )



    def verify(self, ep):

        



        epm = ep.module()

        for args, kwargs in self._examples:

            torch.export._unlift._check_input_constraints_pre_hook(

                epm, args, kwargs or {}

            )





def _warn_on_None_dynamic_shape_dimension():

    msg = (

        "Using None as a dynamic shape dimension is deprecated. "

        "Please use Dim.STATIC instead"

    )

                                              

    log.warning(msg)





def _check_dynamic_shapes(

    combined_args: dict[str, Any],

    dynamic_shapes: Union[dict[str, Any], tuple[Any], list[Any], None],

):

    

    from torch._dynamo.exc import UserError, UserErrorType



    if dynamic_shapes is None or len(dynamic_shapes) == 0:

        return

    if isinstance(dynamic_shapes, (tuple, list)):

        combined_args = type(dynamic_shapes)(combined_args.values())                                  



    bounds: dict[str, tuple[int, int]] = {}



    def check_same_bounds(dim):

        if dim.__name__ in bounds:

            min_, max_ = bounds[dim.__name__]

            if dim.min != min_ or dim.max != max_:

                this_ = Dim._readable(dim.__name__, min_, max_)

                that_ = Dim._readable(dim.__name__, dim.min, dim.max)

                raise UserError(

                    UserErrorType.INVALID_INPUT,

                    f"Found different definitions {this_} and {that_} "

                    f"for the same symbolic dimension {dim}!",

                )

        else:

            bounds[dim.__name__] = (dim.min, dim.max)



    def check_symbols(path, tensor, shape):

        if isinstance(shape, dict):

            for i, dim in shape.items():

                if isinstance(dim, Dim):

                    check_same_bounds(dim)

                elif dim is None:

                    _warn_on_None_dynamic_shape_dimension()

                elif not (isinstance(dim, (int, _DimHint))):

                    raise UserError(

                        UserErrorType.INVALID_INPUT,

                        f"Unexpected dimension mapped to index {i} in input tensor shape {shape} "

                        f"specified at `dynamic_shapes{keystr(path)}` "

                        f"(expected None, an int, a Dim, Dim.AUTO, Dim.STATIC, or Dim.DYNAMIC, "

                        f" but got {dim!r} instead)",

                        case_name="dynamic_shapes_validation",

                    )

        elif isinstance(shape, (tuple, list)):

            if len(shape) != len(tensor.shape):

                raise UserError(

                    UserErrorType.INVALID_INPUT,

                    f"Expected dynamic shape spec {shape} specified at `dynamic_shapes{keystr(path)}` "

                    f"to have the same length as the actual tensor shape {tensor.shape} "

                    f"(expected {len(tensor.shape)}, but got {len(shape)} instead)",

                    case_name="dynamic_shapes_validation",

                )

            for i, dim in enumerate(shape):

                if isinstance(dim, Dim):

                    check_same_bounds(dim)

                elif dim is None:

                    _warn_on_None_dynamic_shape_dimension()

                elif not (isinstance(dim, (int, _DimHint))):

                    raise UserError(

                        UserErrorType.INVALID_INPUT,

                        f"Unexpected dimension #{i} in input tensor shape {shape} "

                        f"specified at `dynamic_shapes{keystr(path)}` "

                        f"(expected None, an int, a Dim, Dim.AUTO, Dim.STATIC, or Dim.DYNAMIC, "

                        f"but got {dim!r} instead)",

                        case_name="dynamic_shapes_validation",

                    )

        elif shape is not None:

            raise UserError(

                UserErrorType.INVALID_INPUT,

                f"Unexpected input tensor shape {shape} specified at `dynamic_shapes{keystr(path)}` "

                f"(expected either a list/tuple of dimensions, or a dict mapping indices to dimensions,"

                f" where each dimension is an int, a Dim, Dim.AUTO, Dim.STATIC, or Dim.DYNAMIC)",

                case_name="dynamic_shapes_validation",

            )



    assert isinstance(dynamic_shapes, (dict, tuple, list))

    if isinstance(dynamic_shapes, dict):

        got_keys = list(dynamic_shapes.keys())

        expected_arg_names = list(combined_args.keys())

        if sorted(got_keys) != sorted(expected_arg_names):

            msg = (

                f"When `dynamic_shapes` is specified as a dict, its top-level keys "

                f"must be the arg names {expected_arg_names} of `inputs`, but "

                f"here they are {got_keys}. "

            )

            if (

                len(combined_args) == 1

                and expected_arg_names[0] not in got_keys

                and isinstance(combined_args[expected_arg_names[0]], dict)

            ):

                msg += (

                    "Since here `inputs` is a list/tuple enclosing a single dict, "

                    "maybe you just forgot to enclose `dynamic_shapes` in a list/tuple?"

                )

            else:

                msg += (

                    "Alternatively, you could also ignore arg names entirely "

                    "and specify `dynamic_shapes` as a list/tuple matching `inputs`."

                )

            raise UserError(

                UserErrorType.INVALID_INPUT, msg, case_name="dynamic_shapes_validation"

            )



    def check_shape(path, t, dynamic_shape):

        if isinstance(t, torch.Tensor):

            check_symbols(path, t, dynamic_shape)

        elif isinstance(t, _IntWrapper):

            if isinstance(dynamic_shape, _Dim):

                raise ValueError(

                    "Unable to specify input integers as dynamic through named "

                    "Dims. Please use Dim.AUTO/DYNAMIC instead."

                )

            assert dynamic_shape is None or isinstance(dynamic_shape, (int, _DimHint))

        else:

            if dynamic_shape is not None:

                rendered_path = keystr(path)

                raise UserError(

                    UserErrorType.INVALID_INPUT,

                    f"Cannot associate shape {dynamic_shape} specified at `dynamic_shapes{rendered_path}` "

                    f"to non-tensor type {type(t)} at `inputs{rendered_path}` (expected None)",

                    case_name="dynamic_shapes_validation",

                )



    _tree_map_with_path(check_shape, combined_args, dynamic_shapes, tree_name="inputs")





def _process_dynamic_shapes(

    combined_args: dict[str, Any],

    dynamic_shapes: Union[dict[str, Any], tuple[Any], list[Any], None],

) -> list[Constraint]:

    

    from torch._dynamo.exc import UserError, UserErrorType



    if dynamic_shapes is None or len(dynamic_shapes) == 0:

                                                                           

        return []

    if isinstance(dynamic_shapes, (tuple, list)):

        combined_args = type(dynamic_shapes)(combined_args.values())                                  



                                                                                 

    symbols: dict[str, list[Constraint]] = defaultdict(list)

                                                                       

    phantom_roots: dict[str, _PhantomRoot] = {}

    derived_constraints_with_phantom_root: list[_DerivedConstraint] = []

                                   

    constraints: list[Constraint] = []



    def to_constraint(dim, tensor, i):

        import sympy



        from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint

        from torch.utils._sympy.solve import try_solve

        from torch.utils._sympy.value_ranges import ValueRanges



        def root_value():

                                                                   

                                    

            symbol = sympy.Symbol(dim.root.__name__, integer=True)

            expr = dim.fn(symbol)

            solution = try_solve(sympy.Eq(expr, tensor.shape[i]), symbol)

            if solution is not None:

                return int(solution[1])

            else:

                raise UserError(              

                    UserErrorType.CONSTRAINT_VIOLATION,

                    f"Expected shape[{i}] = {tensor.shape[i]} of input Tensor to be "

                    f"of the form {expr}, where {symbol} is an integer",

                )



        if isinstance(dim, _DerivedDim):

                                                              

                                                                                          

                                             

            dim_root = dim.root                              

            if dim_root.__name__ in symbols:

                                                          

                root_constraint = symbols[dim_root.__name__][0]

                root = _ConstraintTarget(

                    root_constraint.t_id,

                    root_constraint.dim,

                )

            elif dim_root.__name__ not in phantom_roots:

                                       

                root = _PhantomRoot(                            

                    name=dim_root.__name__,

                    constraint_range=StrictMinMaxConstraint(

                        vr=ValueRanges(lower=dim_root.min, upper=dim_root.max),

                        warn_only=False,

                    ),

                    val=root_value(),

                )

                phantom_roots[dim_root.__name__] = root                            

            else:

                root = phantom_roots[dim_root.__name__]                            

            constraint = _DerivedConstraint(

                id(tensor),

                i,

                dim.__name__,

                StrictMinMaxConstraint(

                    vr=ValueRanges(lower=dim.min, upper=dim.max),

                    warn_only=False,

                ),

                root,

                dim.fn,                              

            )

            if isinstance(root, _PhantomRoot):

                                                                                             

                                                                                            

                derived_constraints_with_phantom_root.append(constraint)

        elif isinstance(dim, _StaticDim):

            constraint = _Constraint(                            

                id(tensor),

                i,

                dim.__name__,

                StrictMinMaxConstraint(

                    vr=ValueRanges(lower=dim.value, upper=dim.value),                              

                    warn_only=False,

                ),

            )

        else:

            assert isinstance(dim, Dim)

            constraint = _Constraint(                            

                id(tensor),

                i,

                dim.__name__,

                StrictMinMaxConstraint(

                    vr=ValueRanges(lower=dim.min, upper=dim.max),                              

                    warn_only=False,

                ),

            )

        return constraint



    def _parse_tensor_dim(tensor, idx, dim) -> None:

        def _create_static_dim(tensor, i, value):

            return _StaticDim(value)



        if isinstance(dim, (int, Dim)):

            if isinstance(dim, int):

                dim = _create_static_dim(tensor, idx, dim)

            constraint = to_constraint(dim, tensor, idx)

            symbols[dim.__name__].append(constraint)

        elif isinstance(dim, _DimHint):

            if dim.type == _DimHintType.AUTO:

                torch._dynamo.maybe_mark_dynamic(tensor, idx)

            elif dim.type == _DimHintType.STATIC:

                torch._dynamo.mark_static(tensor, idx)

            elif dim.type == _DimHintType.DYNAMIC:

                torch._dynamo.mark_dynamic(tensor, idx)

            constraints.append(_RelaxedConstraint(id(tensor), idx))

        elif dim is None:

            torch._dynamo.mark_static(tensor, idx)



    def update_symbols(path, tensor, shape):

                                                                      

                                                                                   

        tensor._dynamo_weak_dynamic_indices = set()

        tensor._dynamo_dynamic_indices = set()

        tensor._dynamo_dynamic_range = set()

        tensor._dynamo_static_indices = set()

        tensor._dynamo_unbacked_indices = set()



        if isinstance(shape, dict):

            for i, dim in shape.items():

                _parse_tensor_dim(tensor, i, dim)

        elif isinstance(shape, (tuple, list)):

            for i, dim in enumerate(shape):

                _parse_tensor_dim(tensor, i, dim)

        elif shape is None:

            for i in range(tensor.dim()):

                _parse_tensor_dim(tensor, i, None)



    def assoc_shape(path, t, dynamic_shape):

        if isinstance(t, torch.Tensor):

            update_symbols(path, t, dynamic_shape)

        elif isinstance(t, _IntWrapper):

                                                                                

                                                                        

                                                                            

                                                                               

                                             

            t.dynamism = dynamic_shape



    _tree_map_with_path(assoc_shape, combined_args, dynamic_shapes, tree_name="inputs")



    for derived_constraint_with_phantom_root in derived_constraints_with_phantom_root:

        phantom_root_name = derived_constraint_with_phantom_root.root.name                            

        if phantom_root_name in symbols:

                                                                                 

                                                            

                                                                                   

                                                                                        

                                                                                             

                                                                                     

                                                                                       

            derived_constraint_with_phantom_root.root = symbols[phantom_root_name][0]



    for dynamic_dims in symbols.values():

        constraints.extend(dynamic_dims)



    return constraints





def _get_dim_name_mapping(

    dynamic_shapes: Union[dict[str, Any], tuple[Any], list[Any], None],

):

    name_to_dim = {}

    for dim in tree_flatten(

        dynamic_shapes,

        is_leaf=lambda x: isinstance(x, Dim),

    )[0]:

        if dim is None:

                                                                             

            continue

        if isinstance(dim, int):

            continue

        elif isinstance(dim, Dim):

            name_to_dim[dim.__name__] = dim

            if isinstance(dim, _DerivedDim):

                name_to_dim[dim.root.__name__] = dim.root                              

        else:

            assert isinstance(dim, _DimHint)

    return name_to_dim





def refine_dynamic_shapes_from_suggested_fixes(

    msg: str,

    dynamic_shapes: Union[dict[str, Any], tuple[Any], list[Any]],

) -> Union[dict[str, Any], tuple[Any], list[Any]]:

    



    import re



    import sympy



    from torch._dynamo.exc import UserError, UserErrorType

    from torch.fx.experimental.symbolic_shapes import _is_supported_equivalence



    try:

        shape_fixes_msg = msg.split("Suggested fixes:")[1].strip()

    except Exception as exc:

        raise UserError(

            UserErrorType.INVALID_INPUT,

            "Suggested fixes not found in error message given to refine_dynamic_shapes_from_suggested_fixes()",

        ) from exc



                                  

    shape_fixes = {}

    for fix in shape_fixes_msg.split("\n"):

        fix = fix.strip()

        if match := re.match(r"(.*) = Dim\('(.*)'.*\)", fix):

            name = match.group(1)

            _min, _max = None, None

            if match_min := re.match(r".* = Dim\('.*', min\=([0-9]+).*\)", fix):

                _min = int(match_min.group(1))

            if match_max := re.match(r".* = Dim\('.*'.*max\=([0-9]+)\)", fix):

                _max = int(match_max.group(1))

            shape_fixes[name] = Dim(name, min=_min, max=_max)

        else:

            name, expr = fix.split(" = ")

            expr = sympy.sympify(expr)

            if isinstance(expr, sympy.Number):

                                 

                shape_fixes[name] = int(expr)                            

            else:

                                         

                shape_fixes[name] = expr



    name_to_dim = _get_dim_name_mapping(dynamic_shapes)



                             

    roots: set[str] = set()

    for k, c in shape_fixes.items():

        assert isinstance(c, (int, Dim, _DerivedDim, sympy.Expr))

        if isinstance(c, sympy.Expr):                                    

            assert _is_supported_equivalence(c)

            shape_fixes[k] = c

            roots.add(str(next(iter(c.free_symbols))))

        if isinstance(c, _DerivedDim):

            roots.add(c.root.__name__)                              



                                               

    for k, c in shape_fixes.items():

        assert k in name_to_dim or k in roots



                                                            

    derived_dim_cache: dict[str, _DerivedDim] = {}



    def apply_fixes(path, dim, dummy):

        if dim is None or isinstance(dim, int):               

            return dim

        elif dim.__name__ in shape_fixes:                

            fix = shape_fixes[dim.__name__]

            if isinstance(fix, sympy.Expr):                          

                if str(fix) in derived_dim_cache:

                    return derived_dim_cache[str(fix)]

                else:

                    symbol = next(iter(fix.free_symbols))

                                          

                    if symbol.name in shape_fixes:

                        root = shape_fixes[symbol.name]

                    else:

                        assert symbol.name in name_to_dim

                        root = name_to_dim[symbol.name]

                                             

                    modulus, remainder = sympy.polys.polytools.div(fix, symbol)

                    dim = root

                    if modulus != 1:

                        dim = int(modulus) * dim

                    if remainder != 0:

                        dim = dim + int(remainder)

                    derived_dim_cache[str(fix)] = dim

                    return dim

            else:

                return fix

        elif isinstance(dim, _DerivedDim) and dim.root.__name__ in shape_fixes:                              

            if dim.__name__ in derived_dim_cache:

                return derived_dim_cache[dim.__name__]

            else:                                            

                _dim = dim.fn(shape_fixes[dim.root.__name__])                              

                derived_dim_cache[dim.__name__] = _dim

                return _dim

        return dim                 



    return _tree_map_with_path(apply_fixes, dynamic_shapes, dynamic_shapes)

