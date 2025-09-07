                          

import warnings

from collections.abc import Iterator

from contextlib import contextmanager

from typing import Any



import torch._C



                                                                         

from torch._jit_internal import (

    _Await,

    _drop,

    _IgnoreContextManager,

    _isinstance,

    _overload,

    _overload_method,

    export,

    Final,

    Future,

    ignore,

    is_scripting,

    unused,

)

from torch.jit._async import fork, wait

from torch.jit._await import _awaitable, _awaitable_nowait, _awaitable_wait

from torch.jit._decomposition_utils import _register_decomposition

from torch.jit._freeze import freeze, optimize_for_inference, run_frozen_optimizations

from torch.jit._fuser import (

    fuser,

    last_executed_optimized_graph,

    optimized_execution,

    set_fusion_strategy,

)

from torch.jit._ir_utils import _InsertPoint

from torch.jit._script import (

    _ScriptProfile,

    _unwrap_optional,

    Attribute,

    CompilationUnit,

    interface,

    RecursiveScriptClass,

    RecursiveScriptModule,

    script,

    script_method,

    ScriptFunction,

    ScriptModule,

    ScriptWarning,

)

from torch.jit._serialization import (

    jit_module_from_flatbuffer,

    load,

    save,

    save_jit_module_to_flatbuffer,

)

from torch.jit._trace import (

    _flatten,

    _get_trace_graph,

    _script_if_tracing,

    _unique_state_dict,

    is_tracing,

    ONNXTracedModule,

    TopLevelTracedModule,

    trace,

    trace_module,

    TracedModule,

    TracerWarning,

    TracingCheckError,

)

from torch.utils import set_module





__all__ = [

    "Attribute",

    "CompilationUnit",

    "Error",

    "Future",

    "ScriptFunction",

    "ScriptModule",

    "annotate",

    "enable_onednn_fusion",

    "export",

    "export_opnames",

    "fork",

    "freeze",

    "interface",

    "ignore",

    "isinstance",

    "load",

    "onednn_fusion_enabled",

    "optimize_for_inference",

    "save",

    "script",

    "script_if_tracing",

    "set_fusion_strategy",

    "strict_fusion",

    "trace",

    "trace_module",

    "unused",

    "wait",

]



                             

_fork = fork

_wait = wait

_set_fusion_strategy = set_fusion_strategy





def export_opnames(m):

    

    return torch._C._export_opnames(m._c)





                 

Error = torch._C.JITException

set_module(Error, "torch.jit")

                                               

Error.__name__ = "Error"

Error.__qualname__ = "Error"





                                     

def annotate(the_type, the_value):

    

    return the_value





def script_if_tracing(fn):

    

    return _script_if_tracing(fn)





                          

def isinstance(obj, target_type):

    

    return _isinstance(obj, target_type)





class strict_fusion:

    



    def __init__(self) -> None:

        if not torch._jit_internal.is_scripting():

            warnings.warn("Only works in script mode")



    def __enter__(self):

        pass



    def __exit__(self, type: Any, value: Any, tb: Any) -> None:

        pass





                                                                         

                                                                          

                                                 

@contextmanager

def _hide_source_ranges() -> Iterator[None]:

    old_enable_source_ranges = torch._C.Graph.global_print_source_ranges                              

    try:

        torch._C.Graph.set_global_print_source_ranges(False)                              

        yield

    finally:

        torch._C.Graph.set_global_print_source_ranges(old_enable_source_ranges)                              





def enable_onednn_fusion(enabled: bool):

    

    torch._C._jit_set_llga_enabled(enabled)





def onednn_fusion_enabled():

    

    return torch._C._jit_llga_enabled()





del Any



if not torch._C._jit_init():

    raise RuntimeError("JIT initialization failed")

