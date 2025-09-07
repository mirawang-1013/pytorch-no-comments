                          

import contextlib

import copy

import itertools

import linecache

import os

import sys

import traceback

import warnings

from pathlib import Path

from typing import Any, Callable, Optional, Union



import torch

import torch.nn as nn

import torch.overrides

from torch.nn.modules.module import _addindent

from torch.package import Importer, PackageExporter, PackageImporter, sys_importer



from ._compatibility import compatibility

from .graph import (

    _custom_builtins,

    _is_from_torch,

    _override_sym_repr,

    _PyTreeCodeGen,

    Graph,

    PythonCode,

)





__all__ = [

    "reduce_graph_module",

    "reduce_package_graph_module",

    "GraphModule",

]



_USER_PRESERVED_ATTRIBUTES_KEY = "_user_preserved_attributes"





                                                             

                                     

                                                        

                                                                  

class _EvalCacheLoader:

    def __init__(self):

        self.eval_cache = {}

        self.next_id = 0



    def cache(self, src: str, globals: dict[str, Any], co_fields=None):

        



        key = self._get_key()

        if co_fields:

            key += f" from {co_fields['co_filename']}:{co_fields['co_firstlineno']} in {co_fields['co_name']}"

        self.eval_cache[key] = src



                                                               

                                                                        

                                       

        globals_copy = globals.copy()

        globals_copy["__file__"] = key

        globals_copy["__name__"] = key

        globals_copy["__loader__"] = self

        linecache.lazycache(key, globals_copy)



        return key



                                           

                                                                    

    def get_source(self, module_name) -> Optional[str]:

        if module_name in self.eval_cache:

            return self.eval_cache[module_name]

        return None



    def _get_key(self):

        key = f"<eval_with_key>.{self.next_id}"

        self.next_id += 1

        return key





_loader = _EvalCacheLoader()





def _exec_with_source(src: str, globals: dict[str, Any], co_fields=None):

    key = _loader.cache(src, globals, co_fields)

    exec(compile(src, key, "exec"), globals)





def _forward_from_src(src: str, globals: dict[str, Any], co_fields=None):

    return _method_from_src(

        method_name="forward", src=src, globals=globals, co_fields=co_fields

    )





def _method_from_src(

    method_name: str, src: str, globals: dict[str, Any], co_fields=None

) -> Callable:

                                       

    globals_copy = globals.copy()

    _exec_with_source(src, globals_copy, co_fields)

    fn = globals_copy[method_name]

    del globals_copy[method_name]

    return fn





def _format_import_statement(name: str, obj: Any, importer: Importer) -> str:

    if name in _custom_builtins:

        return _custom_builtins[name].import_str

    if _is_from_torch(name):

        return "import torch"

    module_name, attr_name = importer.get_name(obj)

    return f"from {module_name} import {attr_name} as {name}"





def _format_import_block(globals: dict[str, Any], importer: Importer):

    import_strs: set[str] = {

        _format_import_statement(name, obj, importer) for name, obj in globals.items()

    }

                                                                         

                                                                        

    return "\n".join(sorted(import_strs))





@compatibility(is_backward_compatible=True)

def reduce_graph_module(body: dict[Any, Any], import_block: str) -> torch.nn.Module:

                                                                         

                                                                

    fn_src = body.get("_code") or body["code"]

    forward = _forward_from_src(import_block + fn_src, {})

    return _deserialize_graph_module(forward, body)





@compatibility(is_backward_compatible=True)

def reduce_package_graph_module(

    importer: PackageImporter, body: dict[Any, Any], generated_module_name: str

) -> torch.nn.Module:

    forward = importer.import_module(generated_module_name).forward

    return _deserialize_graph_module(forward, body)





                                                                         

                                                                         

                                       

class _CodeOnlyModule(torch.nn.Module):

    def __init__(self, body):

        super().__init__()

        self.__dict__ = body





def _deserialize_graph_module(

    forward, body: dict[Any, Any], graph_module_cls=None

) -> torch.nn.Module:

    



                                                                     

    _CodeOnlyModule.forward = forward



    tracer_cls = body.get("_tracer_cls")

    if tracer_cls is None:

        from ._symbolic_trace import Tracer



        tracer_cls = Tracer



    graphmodule_cls_name = body.get("_graphmodule_cls_name", "GraphModule")



                                                             

                                                                                     

    cls_tracer: Any = tracer_cls



    class KeepModules(cls_tracer):

                                                        

                                                                  

        def is_leaf_module(self, _: torch.nn.Module, __: str) -> bool:

            return True



    com = _CodeOnlyModule(body)



    tracer_extras = body.get("_tracer_extras", {})

    graph = KeepModules().trace(com, **tracer_extras)



                                                       

    node_meta_stack_trace = body.get("_graphmodule_graph_node_meta_stack_trace", None)

    if node_meta_stack_trace is not None:

        del body["_graphmodule_graph_node_meta_stack_trace"]

        for node in graph.nodes:

            if node_meta_stack_trace.get(node.name, None) is not None:

                node.meta["stack_trace"] = node_meta_stack_trace[node.name]



                                                                    

                                                         

    graph._tracer_cls = tracer_cls

    from ._lazy_graph_module import _make_graph_module



    gm = _make_graph_module(

        com, graph, class_name=graphmodule_cls_name, graph_module_cls=graph_module_cls

    )



                                                                                  

                                                                                     

                                                                              

                          

    for k, v in body.items():

        if not hasattr(gm, k):

            setattr(gm, k, v)

    return gm





                                                                                        

                                                                                 

def _copy_attr(from_module: torch.nn.Module, to_module: torch.nn.Module, target: str):

    *prefix, field = target.split(".")

    for item in prefix:

        f = getattr(from_module, item)

        t = getattr(to_module, item, None)

        if f is t:

                                                          

                                                                                           

                                                                              

                                                                     

            return



        if t is None:

            t = torch.nn.Module()

            setattr(to_module, item, t)

        from_module, to_module = f, t



    orig = getattr(from_module, field)

                                                                                               

                                                                

    if isinstance(orig, torch.Tensor) and not isinstance(orig, torch.nn.Parameter):

        to_module.register_buffer(field, orig)

    else:

        setattr(to_module, field, orig)





                                                                          

                                                                                 

def _assign_attr(from_obj: Any, to_module: torch.nn.Module, target: str):

    *prefix, field = target.split(".")

    for item in prefix:

        t = getattr(to_module, item, None)



        if t is None:

            t = torch.nn.Module()

            setattr(to_module, item, t)

        to_module = t



                                                                                               

                                                                

    if isinstance(from_obj, torch.Tensor) and not isinstance(

        from_obj, torch.nn.Parameter

    ):

        to_module.register_buffer(field, from_obj)

    else:

        setattr(to_module, field, from_obj)





                                                 

def _get_attr(model: torch.nn.Module, attr_name: str):

    return _get_attr_via_attr_list(model, attr_name.split("."))





def _del_attr(model: torch.nn.Module, attr_name: str):

    attr_names = attr_name.split(".")

    t = _get_attr_via_attr_list(model, attr_names[:-1])

    return delattr(t, attr_names[-1])





def _get_attr_via_attr_list(model: torch.nn.Module, attr_list: list[str]):

    if len(attr_list) == 0:

        return model

    *prefix, field = attr_list

    t = model

    for item in prefix:

        t = getattr(t, item, None)                            

        assert t is not None



    return getattr(t, field)





def _has_attr(model: torch.nn.Module, attr_name: str):

    *prefix, field = attr_name.split(".")

    t = model

    for item in prefix:

        t = hasattr(t, item)                            

        if t is False:

            return False



    return hasattr(t, field)





def _print_readable(

    module,

    module_name,

    print_output=True,

    include_stride=False,

    include_device=False,

    colored=False,

    expanded_def=False,

):

    graph = module.graph

    assert graph is not None and isinstance(graph, torch.fx.Graph), (

        "print_readable must be used on a module with a graph"

    )



    verbose_python_code = graph.python_code(

        root_module="self",

        verbose=True,

        include_stride=include_stride,

        include_device=include_device,

        colored=colored,

        expanded_def=expanded_def,

    )

    module_code = verbose_python_code.src

    module_code = module_code.lstrip("\n")

    module_code = f"class {module_name}(torch.nn.Module):\n" + module_code

    module_code = _addindent(module_code, 4)



    submodule_code_list = [""]

    for submodule_name, submodule in module.named_children():

        if hasattr(submodule, "graph"):

            submodule_code_list.append(

                _print_readable(

                    submodule,

                    submodule_name,

                    print_output=False,

                    include_stride=include_stride,

                    include_device=include_device,

                    colored=colored,

                )

            )

    submodule_code = "\n".join(submodule_code_list)

    submodule_code = _addindent(submodule_code, 4)



    output = module_code + submodule_code

    if print_output:

        print(module_code + submodule_code)

    return output





class _WrappedCall:

    def __init__(self, cls, cls_call):

        self.cls = cls

        self.cls_call = cls_call



                                                 

                                                                 

                                                           

                                                                

                                                                    

                                                                

                                                           

                                                                

          

    @staticmethod

    def _generate_error_message(frame_summary: traceback.FrameSummary) -> str:

                                               

        err_lineno = frame_summary.lineno

        assert err_lineno is not None

        line = frame_summary.line

        assert line is not None

        err_line_len = len(line)

        all_src_lines = linecache.getlines(frame_summary.filename)



                                                     

        tb_repr = torch._dynamo.disable(

            traceback.format_exc,

            reason="do not trace into traceback.format_exc when generating error message",

        )()

        custom_msg = (

            "Call using an FX-traced Module, "

            f"line {err_lineno} of the traced Module's "

            "generated forward function:"

        )

        before_err = "".join(all_src_lines[err_lineno - 2 : err_lineno])

        marker = "~" * err_line_len + "~~~ <--- HERE"

        err_and_after_err = "\n".join(all_src_lines[err_lineno : err_lineno + 2])



                        

        return "\n".join([tb_repr, custom_msg, before_err, marker, err_and_after_err])



    def __call__(self, obj, *args, **kwargs):

        try:

            if self.cls_call is not None:

                return self.cls_call(obj, *args, **kwargs)

            else:

                return super(self.cls, obj).__call__(*args, **kwargs)                      

        except Exception as e:

            assert e.__traceback__

            topmost_framesummary: traceback.FrameSummary = (

                traceback.StackSummary.extract(traceback.walk_tb(e.__traceback__))[-1]

            )

            if "eval_with_key" in topmost_framesummary.filename:

                print(

                    _WrappedCall._generate_error_message(topmost_framesummary),

                    file=sys.stderr,

                )

                raise e.with_traceback(None)              

            else:

                raise e





@compatibility(is_backward_compatible=True)

class GraphModule(torch.nn.Module):

    



    def __new__(cls: "type[GraphModule]", *args, **kwargs):

                                                                      

                                                            

                                                                         

                                                         



                                                                                    

                                                                                                

        for t in cls.__mro__:

            c = t.__qualname__.split(".")[-1]

            if c != "GraphModuleImpl":

                cls = t

                break



        class GraphModuleImpl(cls):                                  

            pass



        return super().__new__(GraphModuleImpl)



    @compatibility(is_backward_compatible=True)

    def __init__(

        self,

        root: Union[torch.nn.Module, dict[str, Any]],

        graph: Graph,

        class_name: str = "GraphModule",

    ):

        

        super().__init__()

        self.__class__.__name__ = class_name

        if isinstance(root, torch.nn.Module):

            if hasattr(root, "training"):

                self.training = root.training



                                                                                                   

            if isinstance(root, _CodeOnlyModule):

                for k, _ in root.named_children():

                    _copy_attr(root, self, k)



                for k, _ in root.named_buffers():

                    _copy_attr(root, self, k)



                for k, _ in root.named_parameters():

                    _copy_attr(root, self, k)



            for node in graph.nodes:

                if node.op in ["get_attr", "call_module"]:

                    assert isinstance(node.target, str)

                    _copy_attr(root, self, node.target)

        elif isinstance(root, dict):

            targets_to_copy = []

            for node in graph.nodes:

                if node.op in ["get_attr", "call_module"]:

                    assert isinstance(node.target, str)

                    if node.target not in root:

                        raise RuntimeError(

                            "Node "

                            + str(node)

                            + " referenced target "

                            + node.target

                            + " but that target was not provided in ``root``!"

                        )

                    targets_to_copy.append(node.target)

                                                                

                                                                              

                                                                        

                                                                             

                                                                                

                             

            targets_to_copy.sort(key=lambda t: t.count("."))

            for target_to_copy in targets_to_copy:

                _assign_attr(root[target_to_copy], self, target_to_copy)

        else:

            raise RuntimeError("Unsupported type " + str(root) + " passed for root!")



        self.graph = graph



                                                                                           

                                                                                    

                                                                                               

                                                                                                  

                                                        

        self._tracer_cls = None

        if (

            self.graph._tracer_cls

            and "<locals>" not in self.graph._tracer_cls.__qualname__

        ):

            self._tracer_cls = self.graph._tracer_cls



        self._tracer_extras = {}

        if self.graph._tracer_extras:

            self._tracer_extras = self.graph._tracer_extras



                                      

        self.meta: dict[str, Any] = {}

        self._replace_hooks: list[Callable] = []

        self._create_node_hooks: list[Callable] = []

        self._erase_node_hooks: list[Callable] = []

                                                                                      

        self._deepcopy_hooks: list[Callable] = []



                                                                          

                                                                                           

     

                                                                                       

    __jit_unused_properties__ = ["graph"]



    @property

    def graph(self) -> Graph:

        

        return self._graph



    @graph.setter

    def graph(self, g: Graph) -> None:

        

        assert isinstance(g, Graph), f"Expected a Graph instance, but got {type(g)}"

        self._graph = g

        g.owning_module = self

        self.recompile()



    @compatibility(is_backward_compatible=False)

    def to_folder(self, folder: Union[str, os.PathLike], module_name: str = "FxModule"):

        

        folder = Path(folder)

        Path(folder).mkdir(exist_ok=True)

        torch.save(self.state_dict(), folder / "state_dict.pt")

        tab = " " * 4

        custom_builtins = "\n".join([v.import_str for v in _custom_builtins.values()])

        model_str = f"""
import torch
{custom_builtins}

from torch.nn import *
class {module_name}(torch.nn.Module):
    def __init__(self):
        super().__init__()
"""



        def _gen_model_repr(module_name: str, module: torch.nn.Module) -> Optional[str]:

            safe_reprs = [

                nn.Linear,

                nn.Conv1d,

                nn.Conv2d,

                nn.Conv3d,

                nn.BatchNorm1d,

                nn.BatchNorm2d,

                nn.BatchNorm3d,

            ]

            if type(module) in safe_reprs:

                return f"{module.__repr__()}"

            else:

                return None



        blobified_modules = []

        for module_name, module in self.named_children():

            module_str = _gen_model_repr(module_name, module)

            if module_str is None:

                module_file = folder / f"{module_name}.pt"

                torch.save(module, module_file)

                blobified_modules.append(module_name)

                module_repr = module.__repr__().replace("\r", " ").replace("\n", " ")

                                                                                

                module_str = (

                    f"torch.load(r'{module_file}', weights_only=False) # {module_repr}"

                )

            model_str += f"{tab * 2}self.{module_name} = {module_str}\n"



        for buffer_name, buffer in self._buffers.items():

            if buffer is None:

                continue

            model_str += f"{tab * 2}self.register_buffer('{buffer_name}', torch.empty({list(buffer.shape)}, dtype={buffer.dtype}))\n"              



        for param_name, param in self._parameters.items():

            if param is None:

                continue

            model_str += f"{tab * 2}self.{param_name} = torch.nn.Parameter(torch.empty({list(param.shape)}, dtype={param.dtype}))\n"              



        model_str += (

            f"{tab * 2}self.load_state_dict(torch.load(r'{folder}/state_dict.pt'))\n"

        )

        model_str += f"{_addindent(self.code, 4)}\n"



        module_file = folder / "module.py"

        module_file.write_text(model_str)



        init_file = folder / "__init__.py"

        init_file.write_text("from .module import *")



        if len(blobified_modules) > 0:

            warnings.warn(

                "Was not able to save the following children modules as reprs -"

                f"saved as pickled files instead: {blobified_modules}"

            )



    @compatibility(is_backward_compatible=True)

    def add_submodule(self, target: str, m: torch.nn.Module) -> bool:

        

        *prefix, field = target.split(".")

        mod: torch.nn.Module = self



        for item in prefix:

            submod = getattr(mod, item, None)



            if submod is None:

                submod = torch.nn.Module()

                setattr(mod, item, submod)



            if not isinstance(submod, torch.nn.Module):

                return False



            mod = submod



        mod.add_module(field, m)

        return True



    @compatibility(is_backward_compatible=True)

    def delete_submodule(self, target: str) -> bool:

        

        atoms = target.split(".")

        path, target_submod = atoms[:-1], atoms[-1]

        mod: torch.nn.Module = self



                               

        for item in path:

            if not hasattr(mod, item):

                return False



            mod = getattr(mod, item)



            if not isinstance(mod, torch.nn.Module):

                return False



        if not hasattr(mod, target_submod):

            return False



        if not isinstance(getattr(mod, target_submod), torch.nn.Module):

            return False



        delattr(mod, target_submod)

        return True



    @compatibility(is_backward_compatible=True)

    def delete_all_unused_submodules(self) -> None:

        

        used: list[str] = []



        for node in self.graph.nodes:

            if node.op == "call_module" or node.op == "get_attr":

                                                                    

                                                                  

                                       

                fullpath = node.target.split(".")



                                                                    

                                                                     

                                                       

                def join_fn(x: str, y: str) -> str:

                    return ".".join([x, y] if y else [x])



                                                                     

                                                             

                                                                

                                            

                used.extend(itertools.accumulate(fullpath, join_fn))



                                                                                  

                         

                if node.op == "call_module":

                    try:

                        submod = self.get_submodule(node.target)



                        for submod_name, _ in submod.named_modules():

                            if submod_name != "":

                                used.append(".".join([node.target, submod_name]))

                    except AttributeError:

                                                                              

                                                    

                        pass



        to_delete = [name for name, _ in self.named_modules() if name not in used]



        for name in to_delete:

            self.delete_submodule(name)



    @property

    def code(self) -> str:

        

        if not hasattr(self, "_code"):

            raise RuntimeError(

                "Code has not been generated! Please report a bug to PyTorch"

            )

        return self._code



    @compatibility(is_backward_compatible=True)

    def recompile(self) -> PythonCode:

        

        if isinstance(self._graph._codegen, _PyTreeCodeGen):

            self._in_spec = self._graph._codegen.pytree_info.in_spec

            self._out_spec = self._graph._codegen.pytree_info.out_spec

        python_code = self._graph.python_code(root_module="self")

        self._code = python_code.src

        self._lineno_map = python_code._lineno_map



        cls = type(self)

        co_fields = self._graph._co_fields if hasattr(self._graph, "_co_fields") else {}

        cls.forward = _forward_from_src(self._code, python_code.globals, co_fields)



                                                                                   

                                                                               

                                                                                 

                                                                             

                                                                                   

                                                                                  

        cls_call = cls.__call__ if "__call__" in vars(cls) else None



        if "_wrapped_call" not in vars(cls):

            cls._wrapped_call = _WrappedCall(cls, cls_call)                              



        def call_wrapped(self, *args, **kwargs):

            return self._wrapped_call(self, *args, **kwargs)



        cls.__call__ = call_wrapped                               



        return python_code



                                                                           

                                                    



    def __reduce_package__(self, exporter: PackageExporter):

        dict_without_graph = self.__dict__.copy()

        dict_without_graph["_graphmodule_cls_name"] = self.__class__.__name__

        del dict_without_graph["_graph"]



                                                                                                       

        node_meta_stack_trace = {

            node.name: node.meta["stack_trace"]

            for node in self.graph.nodes

            if "stack_trace" in node.meta

        }

        dict_without_graph["_graphmodule_graph_node_meta_stack_trace"] = (

            node_meta_stack_trace

        )



        generated_module_name = f"fx-generated._{exporter.get_unique_id()}"

        python_code = self.recompile()

        import_block = _format_import_block(python_code.globals, exporter.importer)

        module_code = import_block + self.code

        exporter.save_source_string(generated_module_name, module_code)

        return (

            reduce_package_graph_module,

            (dict_without_graph, generated_module_name),

        )



    def __reduce__(self):

        

        dict_without_graph = self.__dict__.copy()



        python_code = self.recompile()

        import_block = _format_import_block(python_code.globals, sys_importer)

        del dict_without_graph["_graph"]

        return (reduce_graph_module, (dict_without_graph, import_block))



    def _deepcopy_init(self):

        return GraphModule.__init__



                                                      

                                                                  

                                                                              

    def __deepcopy__(self, memo):

        res = type(self).__new__(type(self))

        memo[id(self)] = res

        fake_mod = _CodeOnlyModule(copy.deepcopy(self.__dict__, memo))

        self._deepcopy_init()(res, fake_mod, fake_mod.__dict__["_graph"])

                                                                               

                                                                                

                                                                                  

                                               

        extra_preserved_attrs = [

            "_state_dict_hooks",

            "_load_state_dict_pre_hooks",

            "_load_state_dict_post_hooks",

            "_replace_hooks",

            "_create_node_hooks",

            "_erase_node_hooks",

            "_deepcopy_hooks",

        ]

        for attr in extra_preserved_attrs:

            if attr in self.__dict__:

                setattr(res, attr, copy.deepcopy(self.__dict__[attr], memo))

        res.meta = copy.deepcopy(getattr(self, "meta", {}), memo)

        if _USER_PRESERVED_ATTRIBUTES_KEY in res.meta:

            for attr_name, attr in res.meta[_USER_PRESERVED_ATTRIBUTES_KEY].items():

                setattr(res, attr_name, attr)

        if hasattr(self, "_deepcopy_hooks"):

            for hook in self._deepcopy_hooks:

                hook(res)

        return res



    def __copy__(self):

        from ._lazy_graph_module import _make_graph_module



        res = _make_graph_module(self, self.graph)

        res.meta = getattr(self, "meta", {})

        return res



    @compatibility(is_backward_compatible=False)

    def print_readable(

        self,

        print_output=True,

        include_stride=False,

        include_device=False,

        colored=False,

        *,

                                                                                   

                                                 

        fast_sympy_print: bool = False,

        expanded_def: bool = False,

    ):

        

        ctx_mgr = contextlib.ExitStack()

        with ctx_mgr:

            if fast_sympy_print:

                from torch._inductor.utils import sympy_str



                def fast_repr(expr: torch.types.PySymType) -> str:

                    return sympy_str(expr.node.expr)



                ctx_mgr.enter_context(_override_sym_repr(fast_repr))



            r = _print_readable(

                self,

                self._get_name(),

                print_output,

                include_stride,

                include_device,

                colored,

                expanded_def,

            )

            return r



    def __str__(self) -> str:

        orig_str = super().__str__()

        print_readable_reminder = (

            "# To see more debug info, please use `graph_module.print_readable()`"

        )

        return "\n".join([orig_str, self._code, print_readable_reminder])



    def _replicate_for_data_parallel(self):

        new_gm = self.__copy__()

        new_gm._is_replica = True

        return new_gm



    @contextlib.contextmanager

    def _set_replace_hook(self, f):

        

        assert callable(f), "Replace hook must be a callable."

        self._register_replace_node_hook(f)

        try:

            yield

        finally:

            self._unregister_replace_node_hook(f)



    def _register_replace_node_hook(self, f):

        

        assert callable(f), "create_node hook must be a callable."

        self._replace_hooks.append(f)



    def _unregister_replace_node_hook(self, f):

        

        assert callable(f), "create_node hook must be a callable."

        self._replace_hooks.remove(f)



    def _register_create_node_hook(self, f):

        

        assert callable(f), "create_node hook must be a callable."

        self._create_node_hooks.append(f)



    def _unregister_create_node_hook(self, f):

        

        assert callable(f), "create_node hook must be a callable."

        self._create_node_hooks.remove(f)



    def _register_erase_node_hook(self, f):

        

        assert callable(f), "erase_node hook must be a callable."

        self._erase_node_hooks.append(f)



    def _unregister_erase_node_hook(self, f):

        

        assert callable(f), "erase_node hook must be a callable."

        self._erase_node_hooks.remove(f)



    def _register_deepcopy_hook(self, f):

        

        assert callable(f), "deepcopy hook must be a callable."

        self._deepcopy_hooks.append(f)



    def _unregister_deepcopy_hook(self, f):

        

        assert callable(f), "deepcopy hook must be a callable."

        self._deepcopy_hooks.remove(f)





                                              



                                                       

                                                         

                      

                                   

                       

                       

                                  

                                                                        

                                      

                                  

                              

                         

