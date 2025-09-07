                          

"""
The weak_script annotation needs to be here instead of inside torch/jit/ so it
can be used in other places in torch/ (namely torch.nn) without running into
circular dependency problems
"""



import ast

import builtins

import collections

import contextlib

import enum

import inspect

import io

import pickle

import sys

import textwrap

import threading

import types

import typing

import warnings

import weakref

from typing import (                                                                              

    Any,

    Callable,

    Dict,

    Final,

    ForwardRef,

    get_args,

    get_origin,

    List,

    Optional,

    Tuple,

    TypeVar,

    Union,

)

from typing_extensions import ParamSpec



import torch



                                                                                        

                                                              

                                                                                       

import torch.distributed.rpc

import torch.package._mangling as package_mangling

from torch._awaits import _Await

from torch._C import _Await as CAwait, Future as CFuture

from torch._sources import fake_range, get_source_lines_and_file, parse_def

from torch.futures import Future





_P = ParamSpec("_P")

_R = TypeVar("_R")



IS_PY310_PLUS: Final[bool] = sys.version_info >= (3, 10)



BuiltinUnionType: Union[type, tuple[type, ...]]

if sys.version_info >= (3, 10):

                                                 

                                                                                                            

    BuiltinUnionType = types.UnionType

else:

    BuiltinUnionType = ()                                               



LockType: type

try:

    import _thread



    LockType = _thread.LockType

except ImportError:

    import _dummy_thread                                  



    LockType = _dummy_thread.LockType



                                                                              

          

boolean_dispatched: "weakref.WeakKeyDictionary[Callable, dict[str, Callable]]" = (

    weakref.WeakKeyDictionary()

)              





FAKE_FILENAME_PREFIX = "__torch_jit_dataclass"





def is_final(ann) -> bool:

    return (

        hasattr(ann, "__module__")

        and ann.__module__ in {"typing", "typing_extensions"}

        and (get_origin(ann) is Final or isinstance(ann, type(Final)))

    )





                                                      

class BroadcastingListCls:

    def __getitem__(self, types):

        return





                                                                              

           

BroadcastingList1 = BroadcastingListCls()

for i in range(2, 7):

    globals()[f"BroadcastingList{i}"] = BroadcastingList1





def is_scripting() -> bool:

    

    return False





                                                                                  

def _qualified_name(obj, mangle_name=True) -> str:

                                                                           

                                                                        

                                                                          

                                                                           

                                                                           

                                                                       

                                             

    if hasattr(obj, "_jit_override_qualname"):

        return obj._jit_override_qualname

                                                                                

    if isinstance(obj, torch._C.ScriptFunction):

        return obj.qualified_name



    if getattr(obj, "__name__", None):

        name = obj.__name__

                                                                         

    elif isinstance(obj, enum.Enum):

        name = obj.name

    else:

        raise RuntimeError("Could not get name of python class object")



    if name == "<lambda>":

        name = "_lambda"                                



    module_name = obj.__module__



                                                                                

    if module_name == "torch._classes":

        return obj.qualified_name



                                                                               

                                           

    if module_name is None:

        raise RuntimeError(

            f"Could not get qualified name for class '{name}': "

            "__module__ can't be None."

        )



                                                            

                                                                                 

                                                                                         



                                                                           

                                                                            

                                                      

    if package_mangling.is_mangled(module_name):

        module_name = module_name.replace("<", "_")

        module_name = module_name.replace(">", "_")



                                                                                        

                                                 

    if mangle_name:

                                                                     

        if module_name == "__main__":

            module_name = "__torch__"

        else:

                                                                                

                                            

            module_name = "__torch__." + module_name



    if "." in name:

        raise RuntimeError(

            f"Could not get qualified name for class '{name}': "

            f"'{name}' is not a valid identifier"

        )



    return module_name + "." + name





class SourceLoader:

    def __init__(self):

        self.content = {}



    def cache(self, fn, source):

        self.content[fn] = source



    def get_source(self, fn):

        return self.content.get(fn)





loader = SourceLoader()





def createResolutionCallbackFromEnv(lookup_base):

    



    def lookupInModule(qualified_name, module):

        if "." in qualified_name:

            base, remaining_pieces = qualified_name.split(".", maxsplit=1)

            module_value = getattr(module, base)

            return lookupInModule(remaining_pieces, module_value)

        else:

            return getattr(module, qualified_name)



    def parseNestedExpr(expr, module) -> tuple[Any, int]:

        i = 0

        while i < len(expr) and expr[i] not in (",", "[", "]"):

            i += 1



                                                                     

                                             

        if expr[:i] == "()":

            return (), i



        base = lookupInModule(expr[:i].strip(), module)

        assert base is not None, f"Unresolvable type {expr[:i]}"

        if i == len(expr) or expr[i] != "[":

            return base, i



        assert expr[i] == "["

        parts = []

        while expr[i] != "]":

            part_len = 0

            i += 1

            part, part_len = parseNestedExpr(expr[i:], module)

            parts.append(part)

            i += part_len

        if len(parts) > 1:

            return base[tuple(parts)], i + 1

        else:

            return base[parts[0]], i + 1



    def parseExpr(expr, module):

        try:

            value, len_parsed = parseNestedExpr(expr, module)

            assert len_parsed == len(expr), (

                "whole expression was not parsed, falling back to c++ parser"

            )

            return value

        except Exception:

            """
            The python resolver fails in several cases in known unit tests, and is intended
            to fall back gracefully to the c++ resolver in general.  For example, python 2 style
            annotations which are frequent in our unit tests often fail with types e.g. int not
            resolvable from the calling frame.
            """

            return None



    return lambda expr: parseExpr(expr, lookup_base)





def createResolutionCallbackFromFrame(frames_up: int = 0):

    

    frame = inspect.currentframe()

    i = 0

    while i < frames_up + 1:

        assert frame is not None

        frame = frame.f_back

        i += 1



    assert frame is not None

    f_locals = frame.f_locals

    f_globals = frame.f_globals



    class env:

        def __getattr__(self, key):

            if key in f_locals:

                return f_locals[key]

            elif key in f_globals:

                return f_globals[key]

            elif key in dir(builtins):

                return getattr(builtins, key)



    return createResolutionCallbackFromEnv(env())





def get_closure(fn):

    

    captures = {}

    captures.update(fn.__globals__)



    for index, captured_name in enumerate(fn.__code__.co_freevars):

        captures[captured_name] = fn.__closure__[index].cell_contents



    return captures





                              

                                                                        

                                                                      

                                                                        

                                                                    

                                                                             

                                                                     

                                                                     

                                                 

 

                              

             

                               

                               

                            

                     

                               

                                     

                     

                                                   

                                       

                                            

 

                                                                    

                                                                          

                                                                          

                                                                   

                                                                          

                                                                         

                                                                 

                                                                         

                                                                            

                                                                         

                                                                          

                                                                          

                                                                            

                                                                        

                                                                          

                                                                           

                                

                                                                   

                                                               

                                                                             





def createResolutionCallbackFromClosure(fn):

    

    closure = get_closure(fn)



    class closure_lookup:

                                                                      

                                                                    

        def __getattr__(self, key):

            if key in closure:

                return closure[key]

            elif hasattr(typing, key):

                return getattr(typing, key)

            elif hasattr(builtins, key):

                return getattr(builtins, key)

            return None



    return createResolutionCallbackFromEnv(closure_lookup())





def can_compile_class(cls) -> bool:

                                                                                 

                                                          

    if is_ignored_fn(cls):

        return False



                                                    

    ignored_builtin_classes = (torch.nn.Module, tuple, list, Exception)

    if issubclass(cls, ignored_builtin_classes):

        return False



    names = cls.__dict__

    fns = [

        getattr(cls, name)

        for name in names

        if inspect.isroutine(getattr(cls, name, None))

    ]

    has_code = [hasattr(fn, "__code__") for fn in fns]

    return all(has_code)





def get_callable_argument_names(fn) -> list[str]:

    

                                                       

    try:

        callable_signature = inspect.signature(fn)

    except Exception:

        return []



    argument_names = []

    for name, param in callable_signature.parameters.items():

                                                                           

                                 

        if not param.kind == param.POSITIONAL_OR_KEYWORD:

            continue



        argument_names.append(name)



    return argument_names





def get_annotation_str(annotation):

    

    if isinstance(annotation, ast.Name):

        return annotation.id

    elif isinstance(annotation, ast.Attribute):

        return ".".join([get_annotation_str(annotation.value), annotation.attr])

    elif isinstance(annotation, ast.Subscript):

                                                                      

        subscript_slice = annotation.slice

        return f"{get_annotation_str(annotation.value)}[{get_annotation_str(subscript_slice)}]"

    elif isinstance(annotation, ast.Tuple):

        return ",".join([get_annotation_str(elt) for elt in annotation.elts])

    elif isinstance(annotation, ast.Constant):

        return f"{annotation.value}"



                                                                                    

    return None





def get_type_hint_captures(fn):

    

                                                                                                          

                                                                                                            

                                                                                                             

                                                                                        

    src = loader.get_source(fn)

    if src is None:

        try:

            src = inspect.getsource(fn)

        except OSError as e:

            raise OSError(

                f"Failed to get source for {fn} using inspect.getsource"

            ) from e



                                                                                            

                                                                                                     

                                                                                                          

                                                                                            

                                                                     

    signature = inspect.signature(fn)

    name_to_type = {

        name: parameter.annotation

        for name, parameter in signature.parameters.items()

        if parameter.annotation is not inspect.Parameter.empty

        and not isinstance(parameter.annotation, str)

    }



                                                                          

                                                                                

                                                                                    

                                                                                            

    a = ast.parse(textwrap.dedent(src))

    if len(a.body) != 1 or not isinstance(a.body[0], ast.FunctionDef):

        raise RuntimeError(f"Expected {fn} to be a function")

    f = a.body[0]



                                                                                                         

                                                                                                             

                                                                                                        

    annotation_to_type = {}



    for arg in f.args.args:

                                                                              

        arg_annotation_str = (

            get_annotation_str(arg.annotation) if arg.annotation else None

        )



                                                                                                

                                                                                               

                                  

        if arg_annotation_str is None:

            continue



                                                                                                            

                                                                                                    

                                                                                                           

        arg_name = arg.arg

        if arg_name in name_to_type:

            annotation_to_type[arg_annotation_str] = name_to_type[arg_name]



                                                                                                            

                                                                                                         

                                           

    literal_return_annotation = get_annotation_str(f.returns)

    valid_literal_annotation = literal_return_annotation is not None

    return_annotation = signature.return_annotation

    valid_return_annotation_type = (

        return_annotation is not inspect.Parameter.empty

        and not isinstance(return_annotation, str)

    )

    if valid_literal_annotation and valid_return_annotation_type:

        annotation_to_type[literal_return_annotation] = return_annotation



    return annotation_to_type





def createResolutionCallbackForClassMethods(cls):

    

                                                                              

                                                                          

    fns = [

        getattr(cls, name)

        for name in cls.__dict__

        if inspect.isroutine(getattr(cls, name))

    ]

                                                                     

                                                                  

                                                                      

    fns = [fn for fn in fns if not inspect.isbuiltin(fn) and hasattr(fn, "__globals__")]

    captures = {}



    for fn in fns:

        captures.update(get_closure(fn))

        captures.update(get_type_hint_captures(fn))



    def lookup_in_class(key):

        if key in captures:

            return captures[key]

        else:

            return getattr(builtins, key, None)



    return lookup_in_class





def boolean_dispatch(

    arg_name,

    arg_index,

    default,

    if_true,

    if_false,

    module_name,

    func_name,

):

    



    def fn(*args, **kwargs):

        dispatch_flag = default

        if arg_name in kwargs:

            dispatch_flag = kwargs[arg_name]

        elif arg_index < len(args):

            dispatch_flag = args[arg_index]



        if dispatch_flag:

            return if_true(*args, **kwargs)

        else:

            return if_false(*args, **kwargs)



    if if_true.__doc__ is None and if_false.__doc__ is not None:

        doc = if_false.__doc__

        if_true.__doc__ = doc

    elif if_false.__doc__ is None and if_true.__doc__ is not None:

        doc = if_true.__doc__

        if_false.__doc__ = doc

    elif if_false.__doc__ is None and if_true.__doc__ is None:

                                          

        doc = None

    else:

        raise RuntimeError("only one function can have a docstring")

    fn.__doc__ = doc



    if module_name is not None:

        fn.__module__ = module_name

    if func_name is not None:

        fn.__name__ = func_name



    boolean_dispatched[fn] = {

        "if_true": if_true,

        "if_false": if_false,

        "index": arg_index,

        "default": default,

        "arg_name": arg_name,

    }

    return fn





class FunctionModifiers:

    



    UNUSED = "unused (ignored and replaced with raising of an exception)"

    IGNORE = "ignore (leave as a call to Python, cannot be torch.jit.save'd)"

    EXPORT = "export (compile this function even if nothing calls it)"

    DEFAULT = "default (compile if called from a exported function / forward)"

    COPY_TO_SCRIPT_WRAPPER = (

        "if this method is not scripted, copy the python method onto the scripted model"

    )

    _DROP = "_drop (function is fully ignored, declaration can be unscriptable)"





def export(fn: Callable[_P, _R]) -> Callable[_P, _R]:

    

    fn._torchscript_modifier = FunctionModifiers.EXPORT                             

    return fn





def unused(fn: Callable[_P, _R]) -> Callable[_P, _R]:

    

    if isinstance(fn, property):

        prop = fn

        setattr(              

            prop.fget, "_torchscript_modifier", FunctionModifiers.UNUSED

        )



        if prop.fset:

            setattr(              

                prop.fset, "_torchscript_modifier", FunctionModifiers.UNUSED

            )



        return prop



    fn._torchscript_modifier = FunctionModifiers.UNUSED                              

    return fn





                                        

class _IgnoreContextManager(contextlib.AbstractContextManager):

    def __init__(self, **kwargs):

        pass



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        pass





def ignore(drop=False, **kwargs):

    



    if callable(drop):

                                                               

                             

                        

        fn = drop

        fn._torchscript_modifier = FunctionModifiers.IGNORE

        return fn



    if not isinstance(drop, bool):

        raise RuntimeError(

            f"Argument to @torch.jit.ignore must be a bool or a function but got {drop}"

        )



                          

    drop_on_export = kwargs.pop("drop_on_export", None)

    if drop_on_export:

        warnings.warn(

            "ignore(drop_on_export=True) has been deprecated. TorchScript will now drop the function "

            "call on compilation. Use torch.jit.unused now. {}",

            category=FutureWarning,

        )



        drop = drop_on_export

    elif drop:

        warnings.warn(

            "ignore(True) has been deprecated. TorchScript will now drop the function "

            "call on compilation. Use torch.jit.unused now. {}",

            category=FutureWarning,

        )



    def decorator(fn):

        if drop:

            fn._torchscript_modifier = FunctionModifiers.UNUSED

        else:

            fn._torchscript_modifier = FunctionModifiers.IGNORE

        return fn



    return decorator





def _drop(fn: Callable[_P, _R]) -> Callable[_P, _R]:

    fn._torchscript_modifier = FunctionModifiers._DROP                              

    return fn





def _copy_to_script_wrapper(fn: Callable[_P, _R]) -> Callable[_P, _R]:

    fn._torchscript_modifier = FunctionModifiers.COPY_TO_SCRIPT_WRAPPER                              

    return fn





def module_has_exports(mod):

    for name in dir(mod):

        if hasattr(mod, name):

            item = getattr(mod, name)

            if callable(item):

                if get_torchscript_modifier(item) is FunctionModifiers.EXPORT:

                    return True

    return False





                                                                                                                     

                                                                                                                        

                                       

def should_drop(fn) -> bool:

    attr = get_torchscript_modifier(fn)

    if attr is None:

        return False

    return attr is FunctionModifiers.UNUSED or attr is FunctionModifiers._DROP





def is_ignored_fn(fn) -> bool:

    mod = get_torchscript_modifier(fn)

    return (

        mod is FunctionModifiers.UNUSED

        or mod is FunctionModifiers.IGNORE

        or mod is FunctionModifiers._DROP

    )





def _is_drop_fn(fn) -> bool:

    mod = get_torchscript_modifier(fn)

    return mod is FunctionModifiers._DROP





def is_static_fn(cls, fn) -> bool:

    return isinstance(inspect.getattr_static(cls, fn, default=None), staticmethod)





def get_static_fn(cls, fn):

    return inspect.getattr_static(cls, fn).__func__





def get_torchscript_modifier(fn):

    if not callable(fn):

        return None

    if hasattr(fn, "__func__"):

        fn = fn.__func__

    return getattr(fn, "_torchscript_modifier", FunctionModifiers.DEFAULT)





def copy_torchscript_modifier(orig, new) -> None:

    attr = get_torchscript_modifier(orig)

    if attr is None:

        return

    new._torchscript_modifier = attr





                          

                                                                              

                                                                          



                                            

_overloaded_fns: dict[str, list[Callable]] = {}              





_OVERLOAD_EXAMPLE = """
Example usage of overload function:
@torch.jit._overload
def my_function(x: type0) -> type0: # decl 1
    pass

@torch.jit._overload
def my_function(x: type1) -> type1: # decl 2
    pass

def my_function(x):                 # implementation
    if isinstance(x, type0):
        return x
    elif isinstance(x, type1):
        return x
"""





def get_overload_no_implementation_error_message(kind, obj):

    sourcelines, file_lineno, filename = get_source_lines_and_file(obj)

    return (

        f'Implementation for the {kind} "{_qualified_name(obj)}" is missing. Please make '

        f"sure a definition is provided and defined after all overload declarations.\n"

        f'File "{filename}", line {file_lineno}:\n'

        + "".join(sourcelines)

        + "\n"

        + _OVERLOAD_EXAMPLE

    )





def _check_overload_body(func):

    try:

        parsed_def = parse_def(func)

    except OSError:

                                                                                        

                                                                                        

        warnings.warn(

            f"Unable to retrieve source for @torch.jit._overload function: {func}."

        )

        return



    body = parsed_def.ast.body[0].body



    def is_pass(x):

        return isinstance(x, ast.Pass)



    def is_ellipsis(x):

        return (

            isinstance(x, ast.Expr)

            and isinstance(x.value, ast.Constant)

            and x.value.value is Ellipsis

        )



    if len(body) != 1 or not (is_pass(body[0]) or is_ellipsis(body[0])):

        msg = (

            "Only `pass` statement or `...` can be the body of overload declaration:\n"

        )

        msg += "\n".join(parsed_def.source.split("\n")[:3])

        msg += " <- Expecting `pass` or `...` here!\n" + _OVERLOAD_EXAMPLE

        raise RuntimeError(msg)





def _overload(func):

    _check_overload_body(func)

    qual_name = _qualified_name(func)

    global _overloaded_fns

    fn_overload_list = _overloaded_fns.get(qual_name)

    if fn_overload_list is None:

        fn_overload_list = []

        _overloaded_fns[qual_name] = fn_overload_list

    fn_overload_list.append(func)

    return func





def _get_fn_overloads(qual_name):

    return _overloaded_fns.get(qual_name)





def _clear_fn_overloads(qual_name) -> None:

    del _overloaded_fns[qual_name]





def get_class_name_lineno(method) -> tuple[str, int]:

    current_frame = inspect.currentframe()



                                                                    

    for _ in range(2):

        assert (

            current_frame is not None

        )                                                      

        current_frame = current_frame.f_back



    assert current_frame is not None             

    class_name = current_frame.f_code.co_name

    line_no = current_frame.f_code.co_firstlineno

    return class_name, line_no





                                                                   

                                                                         

                                                                                

                                                                             

                                                

                                                                          

                                                                   

                                                    



                                                          

_overloaded_methods: dict[str, dict[str, list[Callable]]] = {}              





                                              

_overloaded_method_class_fileno: dict[tuple[str, str], int] = {}





def _overload_method(func):

    _check_overload_body(func)

    qual_name = _qualified_name(func)

    global _overloaded_methods

    class_name_map = _overloaded_methods.get(qual_name, None)

    if class_name_map is None:

        class_name_map = {}

        _overloaded_methods[qual_name] = class_name_map



    class_name, line_no = get_class_name_lineno(func)

    method_overloads = class_name_map.get(class_name, None)

    if method_overloads is None:

        method_overloads = []

        class_name_map[class_name] = method_overloads

        _overloaded_method_class_fileno[(qual_name, class_name)] = line_no

    else:

        existing_lineno = _overloaded_method_class_fileno[(qual_name, class_name)]

        if existing_lineno != line_no:

            raise RuntimeError(

                "Cannot currently overload the same method name in two different"

                " classes with the same name in the same module"

            )



    method_overloads.append(func)

    return func





def _get_overloaded_methods(method, mod_class):

                                                               

    if not hasattr(method, "__name__"):

        return None

    qual_name = _qualified_name(method)

    class_name_map = _overloaded_methods.get(qual_name, None)

    if class_name_map is None:

        return None

    overloads = class_name_map.get(mod_class.__name__, None)

    if overloads is None:

        return None



    method_line_no = get_source_lines_and_file(method)[1]

    mod_class_fileno = get_source_lines_and_file(mod_class)[1]

    mod_end_fileno = mod_class_fileno + len(get_source_lines_and_file(mod_class)[0])

    if not (method_line_no >= mod_class_fileno and method_line_no <= mod_end_fileno):

        raise AssertionError(

            "Overloads are not usable when a module is redeclared within the same file: "

            + str(method)

        )

    return overloads





def is_tuple(ann) -> bool:

                                                               

    if ann is typing.Tuple:               

        raise_error_container_parameter_missing("Tuple")



                                                                                

    if not hasattr(ann, "__module__"):

        return False



    ann_origin = get_origin(ann)

    return ann.__module__ in ("builtins", "typing") and ann_origin is tuple





def is_list(ann) -> bool:

                                                             

    if ann is typing.List:               

        raise_error_container_parameter_missing("List")



    if not hasattr(ann, "__module__"):

        return False



    ann_origin = get_origin(ann)

    return ann.__module__ in ("builtins", "typing") and ann_origin is list





def is_dict(ann) -> bool:

                                                             

    if ann is typing.Dict:               

        raise_error_container_parameter_missing("Dict")



    if not hasattr(ann, "__module__"):

        return False



    ann_origin = get_origin(ann)

    return ann.__module__ in ("builtins", "typing") and ann_origin is dict





def is_union(ann):

    if ann is Union:

        raise_error_container_parameter_missing("Union")



    return isinstance(ann, BuiltinUnionType) or (

        hasattr(ann, "__module__")

        and ann.__module__ == "typing"

        and (get_origin(ann) is Union)

    )





def is_optional(ann):

    if ann is Optional:

        raise_error_container_parameter_missing("Optional")



    def is_optional_as_optional(ann):

        return (

            hasattr(ann, "__module__")

            and ann.__module__ == "typing"

            and (get_origin(ann) is Optional)

        )



    def is_union_as_optional(ann):

        ann_args = get_args(ann)

        return len(ann_args) == 2 and (None in ann_args or type(None) in ann_args)



    return is_optional_as_optional(ann) or (is_union(ann) and is_union_as_optional(ann))





def is_future(ann) -> bool:

    if ann is Future:

        raise RuntimeError(

            "Attempted to use Future without a "

            "contained type. Please add a contained type, e.g. "

            "Future[int]"

        )

    return get_origin(ann) is Future





def is_await(ann) -> bool:

    if ann is _Await:

        return True

    return get_origin(ann) is _Await





if torch.distributed.rpc.is_available():

    from torch._C._distributed_rpc import PyRRef

    from torch.distributed.rpc import RRef



    def is_rref(ann) -> bool:

        if ann is RRef:

            raise RuntimeError(

                "Attempted to use RRef without a "

                "contained type. Please add a contained type, e.g. "

                "RRef[int]"

            )

        return get_origin(ann) is RRef



    def is_rref_instance(obj) -> bool:

        return isinstance(obj, PyRRef)



else:



    def is_rref_instance(obj) -> bool:

                                                                        

        return False





def _try_get_dispatched_fn(fn):

    if not callable(fn):

        return None

    return boolean_dispatched.get(fn)





def _get_named_tuple_properties(

    obj,

    loc: Optional[torch._C._jit_tree_views.SourceRange] = None,

    rcb=None,

):

    if loc is None:

        loc = fake_range()



    assert issubclass(obj, tuple) and hasattr(obj, "_fields")

    if hasattr(obj, "_field_defaults"):

        defaults = [

            obj._field_defaults[field]

            for field in obj._fields

            if field in obj._field_defaults

        ]

    else:

        defaults = []

                                                                                              

                                                                                               

    if sys.version_info[:2] < (3, 10):

        obj_annotations = getattr(obj, "__annotations__", {})

    else:

        obj_annotations = inspect.get_annotations(obj)

        if len(obj_annotations) == 0 and hasattr(obj, "__base__"):

            obj_annotations = inspect.get_annotations(obj.__base__)



    annotations = []

    for field in obj._fields:

        if field in obj_annotations:

            field_type = obj_annotations[field]

                                                                     

                                                                        

             

                                                                                

                                                                

                                           

                                                                              

                                                

                                                                              

                                                                      

             

                                                                         

                                                                        

                                                                       

                                           

             

                                                                           

                         

                                                                                 

             

                                                                                   

             

                                                                            

                                                                                 

                                                                                

                                                                    

             

                  

                                                                              

                                                                              

                                                                      

                                                                             

                                                                                    

                                                                                  

                                 

            if isinstance(field_type, ForwardRef) and rcb is not None:

                rcb_type = rcb(field_type.__forward_arg__)

                                                             

                if rcb_type is None:

                    raise ValueError(

                        f"Unknown type annotation: '{field_type}' in NamedTuple {obj.__name__}."

                        f" Likely due to partial support for ForwardRef parameters in NamedTuples, see #95858."

                        f" Issue occurred at {loc.highlight()}"

                    )

                field_type = rcb_type

            the_type = torch.jit.annotations.ann_to_type(field_type, loc, rcb)

            annotations.append(the_type)

        else:

            annotations.append(torch._C.TensorType.getInferred())

    return type(obj).__name__, obj._fields, annotations, defaults





def _create_named_tuple(

    t,

    unqual_name: str,

    field_names: list[str],

    defaults: tuple[Any, ...],

):

    TupleType = collections.namedtuple(unqual_name, field_names, defaults=defaults)                                          

    return TupleType(*t)





@contextlib.contextmanager

def _disable_emit_hooks():

    hooks = torch._C._jit_get_emit_hooks()

    torch._C._jit_set_emit_hooks(None, None)

    try:

        yield

    finally:

        torch._C._jit_set_emit_hooks(hooks[0], hooks[1])





def _disable_emit_hooks_decorator(_DecoratorContextManager) -> None:              

                

    def __enter__(self) -> None:

        self.hooks = torch._C._jit_get_emit_hooks()

        torch._C._jit_set_emit_hooks(None, None)



    def __exit__(self, *args) -> None:

        torch._C._jit_set_emit_hooks(self.hooks[0], self.hooks[1])





def _is_exception(obj) -> bool:

    if not inspect.isclass(obj):

        return False

    return issubclass(obj, Exception)





def raise_error_container_parameter_missing(target_type) -> None:

    if target_type.endswith("ict"):

        raise RuntimeError(

            f"Attempted to use {target_type} without "

            "contained types. Please add contained type, e.g. "

            f"{target_type}[int, int]"

        )

    raise RuntimeError(

        f"Attempted to use {target_type} without a "

        "contained type. Please add a contained type, e.g. "

        f"{target_type}[int]"

    )





_RAW_TYPE_NAME_MAPPING = {

    dict: "dict",

    list: "list",

    tuple: "tuple",

    typing.Dict: "Dict",               

    typing.List: "List",               

    typing.Optional: "Optional",

    typing.Tuple: "Tuple",               

}





def check_args_exist(target_type) -> None:

    if name := _RAW_TYPE_NAME_MAPPING.get(target_type):

        raise_error_container_parameter_missing(name)





def check_empty_containers(obj) -> None:

    if obj == [] or obj == {} or obj == ():

        warnings.warn(

            "The inner type of a container is lost when "

            "calling torch.jit.isinstance in eager mode. For "

            "example, List[int] would become list and "

            "therefore falsely return True for List[float] or"

            " List[str]."

        )





                                             

                     

def container_checker(obj, target_type) -> bool:

    origin_type = get_origin(target_type)

    check_args_exist(target_type)

    if origin_type is None:

        return False

    elif origin_type is list or origin_type is typing.List:               

        check_empty_containers(obj)

        if not isinstance(obj, list):

            return False

        arg_type = get_args(target_type)[0]

        arg_origin = get_origin(arg_type)

        for el in obj:

                                                            

            if arg_origin:                                                   

                if not container_checker(el, arg_type):

                    return False

            elif not isinstance(el, arg_type):

                return False

        return True

    elif origin_type is typing.Dict or origin_type is dict:               

        check_empty_containers(obj)

        if not isinstance(obj, dict):

            return False

        key_type = get_args(target_type)[0]

        val_type = get_args(target_type)[1]

        for key, val in obj.items():

                                             

            if not isinstance(key, key_type):

                return False

            val_origin = get_origin(val_type)

            if val_origin:

                if not container_checker(val, val_type):

                    return False

            elif not isinstance(val, val_type):

                return False

        return True

    elif origin_type is typing.Tuple or origin_type is tuple:               

        check_empty_containers(obj)

        if not isinstance(obj, tuple):

            return False

        arg_types = get_args(target_type)

        if len(obj) != len(arg_types):

            return False

        for el, el_type in zip(obj, arg_types):

            el_origin = get_origin(el_type)

            if el_origin:

                if not container_checker(el, el_type):

                    return False

            elif not isinstance(el, el_type):

                return False

        return True

    elif origin_type is Union or issubclass(

        origin_type, BuiltinUnionType

    ):                         

        if obj is None:                                                      

            return True

        inner_types = get_args(target_type)

        for t in inner_types:

            t_origin = get_origin(t)

            if t_origin:

                return container_checker(obj, t)

            elif isinstance(obj, t):

                return True

    return False





def _isinstance(obj, target_type) -> bool:

    if isinstance(target_type, collections.abc.Container):

        if not isinstance(target_type, tuple):

            raise RuntimeError(

                "The second argument to "

                "`torch.jit.isinstance` must be a type "

                "or a tuple of types"

            )

        for t_type in target_type:

            if _isinstance(obj, t_type):

                return True

        return False



    origin_type = get_origin(target_type)

    if origin_type:

        return container_checker(obj, target_type)



                                                                       

                                  

    check_args_exist(target_type)



                           

    return isinstance(obj, target_type)





class _TensorExtractor(pickle.Pickler):

    def __init__(self, *args, tensors: list[torch.Tensor], **kwargs):

        super().__init__(*args, **kwargs)

        self.tensors = tensors



    def persistent_id(self, obj):

        if isinstance(obj, torch.Tensor):

            self.tensors.append(obj)

            return ""

                                                                              

                                                                               

                                                                               

                                                                                

                                                                             

                                                                          

        if isinstance(obj, LockType):

            return ""

                                                                              

                                      

        if isinstance(obj, CFuture) or is_rref_instance(obj):

            return ""

        if isinstance(obj, CAwait):

            return ""

        if isinstance(obj, torch.cuda.Event):

            return ""

        if isinstance(obj, threading.Thread):

            return ""

        return None





def _extract_tensors(obj):

    

    tensors: list[torch.Tensor] = []

    extractor = _TensorExtractor(io.BytesIO(), protocol=-1, tensors=tensors)

    extractor.dump(obj)

    return tensors





def _get_model_id(obj) -> Optional[str]:

    if isinstance(obj, torch.jit.ScriptModule):

        return str(obj._c._type())

    elif isinstance(obj, torch.jit.ScriptFunction):

        return obj.qualified_name

    else:

        return None





                                                                                                        

                                                                                    



if sys.version_info >= (3, 11):

    _drop(enum.Enum.__new__)

    _drop(enum.Enum.__format__)

    _drop(enum.Enum.__repr__)

    _drop(enum.Enum.__str__)

