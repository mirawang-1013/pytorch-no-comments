                          

import builtins

import collections

import contextlib

import copy

import functools

import inspect

import logging

import math

import os

import warnings

from itertools import chain

from types import CodeType, FunctionType, ModuleType

from typing import Any, Callable, get_args, NamedTuple, Optional, Union

from typing_extensions import TypeAlias



import torch

import torch.utils._pytree as pytree

from torch._C import ScriptObject                              

from torch._library.fake_class_registry import FakeScriptObject



from ._compatibility import compatibility

from ._lazy_graph_module import _make_graph_module

from .graph import _PyTreeCodeGen, _PyTreeInfo, Graph

from .graph_module import GraphModule

from .node import Argument, base_types, map_aggregate

from .proxy import ParameterProxy, Proxy, Scope, ScopeContextManager, TracerBase





log = logging.getLogger(__name__)



HAS_VARSTUFF = inspect.CO_VARARGS | inspect.CO_VARKEYWORDS



                                                                    

_orig_module_call: Callable = torch.nn.Module.__call__

_orig_module_getattr: Callable = torch.nn.Module.__getattr__



_proxyable_classes: dict[type, None] = {}



_is_fx_tracing_flag = False



_ConstantAttributeType: TypeAlias = Union[

    torch.Tensor, torch.ScriptObject, FakeScriptObject, pytree.TreeSpec

]



_constant_attribute_types = get_args(_ConstantAttributeType)





                                                        

@functools.lru_cache

def is_fx_tracing_warning():

    log.warning(

        "is_fx_tracing will return true for both fx.symbolic_trace and "

        "torch.export. Please use "

        "is_fx_tracing_symbolic_tracing() for specifically fx.symbolic_trace "

        "or torch.compiler.is_compiling() for specifically torch.export/compile."

    )





def is_fx_tracing():

    is_fx_tracing_warning()

    return _is_fx_tracing_flag





def is_fx_symbolic_tracing():

    return _is_fx_tracing_flag and not torch.compiler.is_compiling()





@compatibility(is_backward_compatible=True)

class ProxyableClassMeta(type):

    



    def __init__(cls, name, bases, attrs):

        _proxyable_classes.setdefault(cls)

        super().__init__(name, bases, attrs)



    def __call__(cls, *args, **kwargs):

        instance = cls.__new__(cls)                               



        if not is_fx_tracing():

            cls.__init__(instance, *args, **kwargs)                      

            return instance



        found_proxies = []



        def check_proxy(a):

            if isinstance(a, Proxy):

                found_proxies.append(a)



        map_aggregate(args, check_proxy)

        map_aggregate(kwargs, check_proxy)



        if len(found_proxies) != 0:

            tracer = found_proxies[0].tracer

            return tracer.create_proxy("call_function", cls, args, kwargs)

        else:

            cls.__init__(instance, *args, **kwargs)                      

            return instance





def _patch_function(fn: FunctionType, nargs: int) -> FunctionType:

    co = fn.__code__

    co_flags = co.co_flags & ~HAS_VARSTUFF

    co_args: tuple

    if hasattr(co, "co_qualname"):

                                     

        co_args = (

            nargs,

            0,

            0,

            co.co_nlocals,

            co.co_stacksize,

            co_flags,

            co.co_code,

            co.co_consts,

            co.co_names,

            co.co_varnames,

            co.co_filename,

            co.co_name,

            co.co_qualname,                              

            co.co_firstlineno,

            co.co_linetable,

            co.co_exceptiontable,                              

            co.co_freevars,

            co.co_cellvars,

        )

    elif hasattr(co, "co_posonlyargcount"):

        co_args = (

            nargs,

            0,

            0,

            co.co_nlocals,

            co.co_stacksize,

            co_flags,

            co.co_code,

            co.co_consts,

            co.co_names,

            co.co_varnames,

            co.co_filename,

            co.co_name,

            co.co_firstlineno,

            co.co_lnotab,

            co.co_freevars,

            co.co_cellvars,

        )

    else:

        co_args = (

            nargs,

            0,

            co.co_nlocals,

            co.co_stacksize,

            co_flags,

            co.co_code,

            co.co_consts,

            co.co_names,

            co.co_varnames,

            co.co_filename,

            co.co_name,

            co.co_firstlineno,

            co.co_lnotab,

            co.co_freevars,

            co.co_cellvars,

        )

    new_code = CodeType(*co_args)                          

    return FunctionType(

        new_code, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__

    )



                                                                

                                                                                 

                                                                                





@compatibility(is_backward_compatible=False)

class PHBase:

    



    def __repr__(self):

        return "PH"





PH = PHBase()





@compatibility(is_backward_compatible=False)

class PHWithMeta(PHBase):

    



    def __init__(self, ph_key: Optional[str] = None):

        super().__init__()



                                                                             

        self.ph_key = ph_key





def _transfer_attrs(fr, to):

    for attr_name in dir(fr):

        attr_val = getattr(fr, attr_name)

        if (

            not callable(attr_val)

            and not attr_name.startswith("__")

            and not hasattr(to, attr_name)

        ):

            setattr(to, attr_name, attr_val)





@compatibility(is_backward_compatible=True)

class Tracer(TracerBase):

                                                                

                                                                                 

                                                                                 

                                                                   



    



                                                                                  

                                                                          

                      

    @compatibility(is_backward_compatible=True)

    def __init__(

        self,

        autowrap_modules: tuple[ModuleType] = (math,),

        autowrap_functions: tuple[Callable, ...] = (),

        param_shapes_constant: bool = False,

    ) -> None:

                                                                                

                                                                               

                                                           



        



        super().__init__()



                                                                       

                                                                                    

        self._autowrap_function_ids: set[int] = {

            id(value)

            for name, value in chain.from_iterable(

                m.__dict__.items() for m in autowrap_modules

            )

            if not name.startswith("_") and callable(value)

        }

        self._autowrap_function_ids.update({id(f) for f in autowrap_functions})



                                                                          

                                      

        self._autowrap_search: list[ModuleType] = list(autowrap_modules)

        self.param_shapes_constant = param_shapes_constant



        self.submodule_paths: Optional[dict[torch.nn.Module, str]] = None

        self.root_module_name: str = ""

                                                                

        self.scope = Scope("", None)

                                       

        self.module_stack = collections.OrderedDict()

        self.num_calls: dict[str, int] = {}

                                              

        self.node_name_to_scope: dict[str, tuple[str, type]] = {}



    _qualname_counter: dict[str, int] = collections.defaultdict(int)



    @compatibility(is_backward_compatible=True)

    def get_fresh_qualname(self, prefix: str) -> str:

        

                                                                                

                                                              

                                                                               

                                                                           

               

        qualname = f"{prefix}0"

        if not hasattr(self.root, qualname):

            self._qualname_counter[prefix] = 0

            return qualname



        i = self._qualname_counter[prefix]

        while True:

            qualname = f"{prefix}{i}"

            i += 1

            if not hasattr(self.root, qualname):

                break

        self._qualname_counter[prefix] = i



        return qualname



    @compatibility(is_backward_compatible=True)

    def create_arg(self, a: Any) -> "Argument":

        

                                                                                 

                                                                        

                                                                         

                          

        if isinstance(a, torch.nn.Parameter):

            for n, p in self.root.named_parameters():

                if a is p:

                    return self.create_node("get_attr", n, (), {})

            raise NameError("parameter is not a member of this module")

        elif isinstance(a, torch.Tensor):

            for n_, p_ in self.root.named_buffers():

                if a is p_:

                    return self.create_node("get_attr", n_, (), {})

        elif isinstance(a, torch.nn.Module):

            for n_, p_ in self.root.named_modules():

                if a is p_:

                    return self.create_node("get_attr", n_, (), {})

                                                                         

                                                                               

        if isinstance(a, tuple) and hasattr(a, "_fields"):

            args = tuple(self.create_arg(elem) for elem in a)

            return self.create_node("call_function", a.__class__, args, {})



                                                                             

                                                                              

                                                                               

                                                                              

                                                                             

                                                                         

                                      

        if isinstance(a, _constant_attribute_types):

            qualname: Optional[str] = self.tensor_attrs.get(a)



                                                                             

                                                                     

            if not qualname:

                if isinstance(a, torch.Tensor):

                    base_name = "_tensor_constant"

                elif isinstance(a, (FakeScriptObject, ScriptObject)):

                    base_name = "_torchbind_obj"

                elif isinstance(a, pytree.TreeSpec):

                    base_name = "_tree_spec_constant"

                else:

                    raise RuntimeError(

                        f"cannot create constant arg for {a} of type {type(a)}."

                    )

                qualname = self.get_fresh_qualname(base_name)

                assert isinstance(qualname, str)

                self.tensor_attrs[a] = qualname

                setattr(self.root, qualname, a)



            return self.create_node("get_attr", qualname, (), {})



        if type(a) in _proxyable_classes:

                                                                           

                                                                           



                                 

            qualname = self.get_fresh_qualname(f"_{a.__class__.__name__}_constant_")

            assert isinstance(qualname, str)

            setattr(self.root, qualname, a)



            return self.create_node("get_attr", qualname, (), {})

        return super().create_arg(a)



    @compatibility(is_backward_compatible=True)

    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:

        

        return (

            m.__module__.startswith("torch.nn")

            or m.__module__.startswith("torch.ao.nn")

        ) and not isinstance(m, torch.nn.Sequential)



    @compatibility(is_backward_compatible=True)

    def path_of_module(self, mod: torch.nn.Module) -> str:

        

                                   

        if self.submodule_paths:

            path = self.submodule_paths.get(mod)

            if path is None:

                raise NameError("module is not installed as a submodule")

            assert isinstance(path, str)

            return path

                                                                        

                

        else:

            for n, p in self.root.named_modules():

                if mod is p:

                    return n

            raise NameError("module is not installed as a submodule")



    @compatibility(is_backward_compatible=True)

    def call_module(

        self,

        m: torch.nn.Module,

        forward: Callable[..., Any],

        args: tuple[Any, ...],

        kwargs: dict[str, Any],

    ) -> Any:

        

        module_qualified_name = self.path_of_module(m)

        with ScopeContextManager(

            self.scope, Scope(module_qualified_name, type(m))

        ) as _scope:

                                                                          

                                                       

            num_calls = self.num_calls.get(module_qualified_name, 0)

            module_key = (

                f"{_scope.module_path}@{num_calls}"

                if num_calls > 0

                else _scope.module_path

            )

            self.module_stack[module_key] = (module_qualified_name, _scope.module_type)

            self.num_calls[module_qualified_name] = num_calls + 1

            if not self.is_leaf_module(m, module_qualified_name):

                ret_val = forward(*args, **kwargs)

            else:

                ret_val = self.create_proxy(

                    "call_module", module_qualified_name, args, kwargs

                )

            key, _ = self.module_stack.popitem(last=True)

            assert key == module_key, f" Unexpected key {key}"



        return ret_val



    @compatibility(is_backward_compatible=False)

    def getattr(self, attr: str, attr_val: Any, parameter_proxy_cache: dict[str, Any]):

        



        def maybe_get_proxy_for_attr(

            attr_val, collection_to_search, parameter_proxy_cache

        ):

            for n, p in collection_to_search:

                if attr_val is p:

                    if n not in parameter_proxy_cache:

                        kwargs = {}

                        if (

                            "proxy_factory_fn"

                            in inspect.signature(self.create_proxy).parameters

                        ):

                            kwargs["proxy_factory_fn"] = (

                                None

                                if not self.param_shapes_constant

                                else lambda node: ParameterProxy(

                                    self, node, n, attr_val

                                )

                            )

                        val_proxy = self.create_proxy("get_attr", n, (), {}, **kwargs)                          

                        parameter_proxy_cache[n] = val_proxy

                    return parameter_proxy_cache[n]

            return None



        if isinstance(attr_val, torch.nn.Parameter):

            maybe_parameter_proxy = maybe_get_proxy_for_attr(

                attr_val, self.root.named_parameters(), parameter_proxy_cache

            )

            if maybe_parameter_proxy is not None:

                return maybe_parameter_proxy



        if self.proxy_buffer_attributes and isinstance(attr_val, torch.Tensor):

            maybe_buffer_proxy = maybe_get_proxy_for_attr(

                attr_val, self.root.named_buffers(), parameter_proxy_cache

            )

            if maybe_buffer_proxy is not None:

                return maybe_buffer_proxy



        return attr_val



                                    

    @compatibility(is_backward_compatible=False)

    def create_args_for_root(self, root_fn, is_module, concrete_args=None):

        

                                                                               

                                                                              

                                                                                

                                                        

        fn_for_analysis = inspect.unwrap(root_fn)

        co = fn_for_analysis.__code__

        total_args = co.co_argcount + co.co_kwonlyargcount

        orig_args = list(co.co_varnames)

        names_iter = iter(co.co_varnames)

        args: list[Any] = []

        skip_arg_idx = 0

        if is_module:

            if total_args == 0:

                raise RuntimeError(

                    "``self`` argument cannot be part of *args expansion!"

                )

            skip_arg_idx = 1

            next(names_iter)             

            args.append(self.root)



        sig = inspect.signature(fn_for_analysis)



                                                                         

                                                                              

                                                                          

        name_idx = 0

        if (

            isinstance(concrete_args, tuple)

            and len(concrete_args) > 0

            and (co.co_flags & HAS_VARSTUFF)

            and total_args == 1

        ):

            for concrete_arg in concrete_args:

                out = self.create_proxy("placeholder", f"input_{name_idx}", (), {})

                if isinstance(concrete_arg, PHBase):

                    if concrete_arg != PH:

                                                                                           

                                                                                   

                                                                       

                                                                                       

                                                                                 

                                                                                   

                                                    

                        _transfer_attrs(fr=concrete_arg, to=out.node)

                args.append(out)

                name_idx += 1

            return root_fn, args



        arg_names = [next(names_iter) for idx in range(skip_arg_idx, total_args)]

        if isinstance(concrete_args, tuple):

            if len(arg_names) != len(concrete_args):

                raise RuntimeError(

                    f"Tracing expected {len(arg_names)} arguments but got {len(concrete_args)} concrete arguments"

                )

            concrete_args = dict(zip(arg_names, concrete_args))



        def proxy_placeholder(name):

            return self._proxy_placeholder(name, concrete_args, sig, fn_for_analysis)



        args.extend(proxy_placeholder(names) for names in arg_names)



        if co.co_kwonlyargcount > 0 or co.co_flags & HAS_VARSTUFF:

                                                           

            if co.co_flags & inspect.CO_VARARGS:

                args.append(proxy_placeholder("*" + next(names_iter)))

            if co.co_flags & inspect.CO_VARKEYWORDS:

                args.append(proxy_placeholder("**" + next(names_iter)))

            root_fn = _patch_function(root_fn, len(args))



        flat_args, in_spec = pytree.tree_flatten(tuple(args))

        if not all(child.is_leaf() for child in in_spec.children_specs):

                                                                 

                                                                       

                                                     

            self.graph._codegen = _PyTreeCodeGen(                          

                _PyTreeInfo(orig_args[:total_args], in_spec, None)

            )



            def flatten_fn(*args):

                tree_args = pytree.tree_unflatten(list(args), in_spec)

                tree_out = root_fn(*tree_args)

                out_args, out_spec = pytree.tree_flatten(tree_out)

                assert isinstance(self.graph._codegen, _PyTreeCodeGen)                          

                self.graph._codegen.pytree_info = (

                    self.graph._codegen.pytree_info._replace(out_spec=out_spec)

                )

                return out_args



            return flatten_fn, flat_args

        return root_fn, args



    @compatibility(is_backward_compatible=True)

    def trace(

        self,

        root: Union[torch.nn.Module, Callable[..., Any]],

        concrete_args: Optional[dict[str, Any]] = None,

    ) -> Graph:

        

        global _is_fx_tracing_flag

        old_is_fx_tracing_flag = _is_fx_tracing_flag

        _is_fx_tracing_flag = True

        try:

            if isinstance(root, torch.nn.Module):

                                                                                             

                                                                           

                                                                                        

                               

                from torch.fx._lazy_graph_module import _LazyGraphModule



                _LazyGraphModule.force_recompile(root)



                self.root = root



                assert hasattr(type(root), self.traced_func_name), (

                    f"traced_func_name={self.traced_func_name} doesn't exist in {type(root).__name__}"

                )



                fn = getattr(type(root), self.traced_func_name)

                self.root_module_name = root._get_name()

                self.submodule_paths = {mod: name for name, mod in root.named_modules()}

            else:

                self.root = torch.nn.Module()

                fn = root



            tracer_cls: Optional[type[Tracer]] = getattr(self, "__class__", None)

            self.graph = Graph(tracer_cls=tracer_cls)

            if hasattr(fn, "__code__"):

                code = fn.__code__

                self.graph._co_fields = {

                    "co_name": code.co_name,

                    "co_filename": code.co_filename,

                    "co_firstlineno": code.co_firstlineno,

                }



                                                                                    

                                                                                   

                                                                                       

                           

            self.tensor_attrs: dict[

                _ConstantAttributeType,

                str,

            ] = {}



            def collect_tensor_attrs(m: torch.nn.Module, prefix_atoms: list[str]):

                for k, v in m.__dict__.items():

                    if isinstance(v, _constant_attribute_types):

                        self.tensor_attrs[v] = ".".join(prefix_atoms + [k])

                for k, v in m.named_children():

                    collect_tensor_attrs(v, prefix_atoms + [k])



            collect_tensor_attrs(self.root, [])



            assert isinstance(fn, FunctionType)



            fn_globals = fn.__globals__                              

            fn, args = self.create_args_for_root(

                fn, isinstance(root, torch.nn.Module), concrete_args

            )



            parameter_proxy_cache: dict[

                str, Proxy

            ] = {}                                   



                                                                                      

                                                                                    

            @functools.wraps(_orig_module_getattr)

            def module_getattr_wrapper(mod, attr):

                attr_val = _orig_module_getattr(mod, attr)

                return self.getattr(attr, attr_val, parameter_proxy_cache)



            @functools.wraps(_orig_module_call)

            def module_call_wrapper(mod, *args, **kwargs):

                def forward(*args, **kwargs):

                    return _orig_module_call(mod, *args, **kwargs)



                _autowrap_check(

                    patcher,                          

                    getattr(getattr(mod, "forward", mod), "__globals__", {}),

                    self._autowrap_function_ids,

                )

                return self.call_module(mod, forward, args, kwargs)



            with _new_patcher() as patcher:

                                                                             

                patcher.patch_method(

                    torch.nn.Module,

                    "__getattr__",

                    module_getattr_wrapper,

                    deduplicate=False,

                )

                patcher.patch_method(

                    torch.nn.Module,

                    "__call__",

                    module_call_wrapper,

                    deduplicate=False,

                )

                _patch_wrapped_functions(patcher)

                _autowrap_check(patcher, fn_globals, self._autowrap_function_ids)

                for module in self._autowrap_search:

                    _autowrap_check(

                        patcher, module.__dict__, self._autowrap_function_ids

                    )

                self.create_node(

                    "output",

                    "output",

                    (self.create_arg(fn(*args)),),

                    {},

                    type_expr=fn.__annotations__.get("return", None),

                )



            self.submodule_paths = None

        except RuntimeError as e:

            if isinstance(e.args[0], str) and "data-dependent" in e.args[0]:

                partial_fx_graph = self.graph.python_code(

                    root_module="self",

                    verbose=True,

                ).src

                e.partial_fx_graph = partial_fx_graph                              

                raise



            raise

        finally:

            _is_fx_tracing_flag = old_is_fx_tracing_flag

        return self.graph



    def __deepcopy__(self, memo):

                                                                        

        new_tracer = Tracer.__new__(Tracer)



        for k, v in self.__dict__.items():

            if k in {"_autowrap_search"}:

                new_obj = copy.copy(v)

            else:

                new_obj = copy.deepcopy(v, memo)



            new_tracer.__dict__[k] = new_obj



        return new_tracer



    def _proxy_placeholder(self, name, concrete_args, sig, fn_for_analysis):

        if concrete_args is not None and name in concrete_args:

            cnt = 0



            def replace_ph(x):

                nonlocal cnt

                cnt += 1

                param = sig.parameters[name]

                default: tuple[Any, ...] = (

                    () if param.default is inspect.Parameter.empty else (param.default,)

                )

                out = self.create_proxy(

                    "placeholder", f"{name}_{str(cnt)}", default, {}

                )

                if isinstance(x, PHBase):

                    if x != PH:

                                                                                           

                                                                                   

                                                                       

                                                                                       

                                                                                 

                                                                                   

                                                    

                        _transfer_attrs(fr=x, to=out.node)



                    return out

                                                           

                if type(x) == bool or type(x) in base_types and type(x) != torch.Tensor:

                    torch._assert(

                        out == x,

                        f"{name} has been specialized to have value {x} but got another value",

                    )

                elif x is None:

                    args = (

                        out,

                        f"{name} has been specialized to have value None but got another value",

                    )

                    self.create_proxy("call_function", _assert_is_none, args, {})

                else:

                    warnings.warn(

                        f"Was not able to add assertion to guarantee correct input {name} to "

                        f"specialized function. It is up to the user to make sure that your inputs match the "

                        f"inputs you specialized the function with."

                    )



                return x



            return pytree.tree_map(replace_ph, concrete_args[name])

        if name[0] == "*":

            default: tuple[Any, ...] = ()

        else:

            param = sig.parameters[name]

            default = (                            

                () if param.default is inspect.Parameter.empty else (param.default,)

            )

        return self.create_proxy(

            "placeholder",

            name,

            default,

            {},

            type_expr=fn_for_analysis.__annotations__.get(name, None),

        )





                                                                              

                                 

                                                                                  

                     

_wrapped_fns_to_patch: dict[tuple[int, str], dict] = {}



                                                                

                                                                            

_wrapped_methods_to_patch: list[tuple[type, str]] = []



if os.environ.get("FX_PATCH_GETITEM") == "1":

                                                                               

                                                                                                                                  

                                                        

                                                     

                                                               

    _wrapped_methods_to_patch.append((torch.Tensor, "__getitem__"))





def _find_proxy(*objects_to_search):

    

    proxy = None



    def find_proxy(x):

        nonlocal proxy

        if isinstance(x, Proxy):

            proxy = x



    map_aggregate(objects_to_search, find_proxy)

    return proxy





def _create_wrapped_func(orig_fn):

    @functools.wraps(orig_fn)

    def wrapped(*args, **kwargs):

        

        proxy = _find_proxy(args, kwargs)

        if proxy is not None:

            return_proxy = proxy.tracer.create_proxy(

                "call_function", orig_fn, args, kwargs

            )

            return_proxy.node.meta["is_wrapped"] = True

            return return_proxy

        return orig_fn(*args, **kwargs)



    return wrapped





def _create_wrapped_method(cls, name):

    orig_fn = getattr(cls, name)



    @functools.wraps(orig_fn)

    def wrapped(*args, **kwargs):

        

        proxy = _find_proxy(args, kwargs)

        if proxy is not None:

            return proxy.tracer.create_proxy("call_method", name, args, kwargs)

        return orig_fn(*args, **kwargs)



    return wrapped





class _PatchedFn(NamedTuple):

    frame_dict: Any

    fn_name: str

    orig_fn: Any

    new_fn: Any



    def revert(self):

        raise NotImplementedError



    def patch(self):

        raise NotImplementedError





class _PatchedFnSetItem(_PatchedFn):

    def revert(self):

        self.frame_dict[self.fn_name] = self.orig_fn



    def patch(self):

        self.frame_dict[self.fn_name] = self.new_fn





class _PatchedFnDel(_PatchedFn):

    def revert(self):

        del self.frame_dict[self.fn_name]



    def patch(self):

        self.frame_dict[self.fn_name] = self.new_fn





class _PatchedFnSetAttr(_PatchedFn):

    def revert(self):

        setattr(self.frame_dict, self.fn_name, self.orig_fn)



    def patch(self):

        setattr(self.frame_dict, self.fn_name, self.new_fn)





class _Patcher:

    def __init__(self) -> None:

        super().__init__()

        self.patches_made: list[_PatchedFn] = []

        self.visited: set[int] = set()



    def patch(

        self,

        frame_dict: dict[str, Any],

        name: str,

        new_fn: Callable,

        deduplicate: bool = True,

    ):

        

        new_fn.__fx_already_patched = deduplicate                              

        if name not in frame_dict and hasattr(builtins, name):

            self.patches_made.append(_PatchedFnDel(frame_dict, name, None, new_fn))

            self.patches_made[-1].patch()

        elif getattr(frame_dict[name], "__fx_already_patched", False):

            return                                           

        else:

            self.patches_made.append(

                _PatchedFnSetItem(frame_dict, name, frame_dict[name], new_fn)

            )

            self.patches_made[-1].patch()



    def patch_method(

        self, cls: type, name: str, new_fn: Callable, deduplicate: bool = True

    ):

        

        new_fn.__fx_already_patched = deduplicate                              

        orig_fn = getattr(cls, name)

        if getattr(orig_fn, "__fx_already_patched", False):

            return                                           

        self.patches_made.append(_PatchedFnSetAttr(cls, name, orig_fn, new_fn))

        self.patches_made[-1].patch()



    def visit_once(self, thing: Any):

        

        idx = id(thing)

        if idx in self.visited:

            return False

        self.visited.add(idx)

        return True



    def revert_all_patches(self):

        

        for patch in self.patches_made:

            patch.revert()

        return self.patches_made



    def reapply_all_patches(self):

        

        for patch in self.patches_made:

            patch.patch()

        return self.patches_made



    def __enter__(self):

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        

        while self.patches_made:

                                                                     

            self.patches_made.pop().revert()

        self.visited.clear()





CURRENT_PATCHER: Optional[_Patcher] = None





@contextlib.contextmanager

def _new_patcher():

    global CURRENT_PATCHER

    prior_patcher = CURRENT_PATCHER

    try:

        CURRENT_PATCHER = _Patcher()

        yield CURRENT_PATCHER

    finally:

                                                                   

        assert CURRENT_PATCHER is not None

        CURRENT_PATCHER.revert_all_patches()

        CURRENT_PATCHER = prior_patcher





@contextlib.contextmanager

def _maybe_revert_all_patches():

    current_patcher = CURRENT_PATCHER

    patches_made = None

    patches_removed = None

    try:

        if current_patcher is not None:

            patches_removed = current_patcher.revert_all_patches()

        yield

    finally:

        if current_patcher is not None:

            patches_made = current_patcher.reapply_all_patches()

        assert patches_made == patches_removed, (

            "CURRENT_PATCHER was changed during a revert_all_patches"

        )





def _patch_wrapped_functions(patcher: _Patcher):

    

    for (_, name), frame_dict in _wrapped_fns_to_patch.copy().items():

        if name not in frame_dict and hasattr(builtins, name):

            orig_fn = getattr(builtins, name)

        else:

            orig_fn = frame_dict[name]

        patcher.patch(frame_dict, name, _create_wrapped_func(orig_fn))



    for cls, name in _wrapped_methods_to_patch:

        patcher.patch_method(cls, name, _create_wrapped_method(cls, name))





def _autowrap_check(

    patcher: _Patcher, frame_dict: dict[str, Any], function_ids: set[int]

):

    

    if patcher.visit_once(frame_dict):

        for name, value in frame_dict.items():

            if (

                not name.startswith("_")

                and callable(value)

                and id(value) in function_ids

            ):

                patcher.patch(frame_dict, name, _create_wrapped_func(value))





@compatibility(is_backward_compatible=True)

def wrap(fn_or_name: Union[str, Callable]):

    

    if not callable(fn_or_name) and not isinstance(fn_or_name, str):

        raise RuntimeError(

            "Unsupported type for global function! Must be either a callable or "

            "string name"

        )



    if callable(fn_or_name):

        assert not isinstance(fn_or_name, str)                      

        fn_name = fn_or_name.__name__

    else:

        assert isinstance(fn_or_name, str), (

            "fn_or_name must be a global function or string name"

        )

        fn_name = fn_or_name



    currentframe = inspect.currentframe()

    assert currentframe is not None

    f = currentframe.f_back

    assert f is not None

    if f.f_code.co_name != "<module>":

        raise NotImplementedError("wrap must be called at the top level of a module")



                                                                                                  

                                                                                                   

    _wrapped_fns_to_patch[(id(f.f_globals), fn_name)] = f.f_globals

    return fn_or_name





@compatibility(is_backward_compatible=True)

def symbolic_trace(

    root: Union[torch.nn.Module, Callable[..., Any]],

    concrete_args: Optional[dict[str, Any]] = None,

) -> GraphModule:

    

    tracer = Tracer()

    graph = tracer.trace(root, concrete_args)

    name = (

        root.__class__.__name__ if isinstance(root, torch.nn.Module) else root.__name__

    )

    return _make_graph_module(tracer.root, graph, name)





@wrap

def _assert_is_none(value, msg):

    assert value is None, msg

