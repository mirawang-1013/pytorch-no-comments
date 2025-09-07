                          

import io

from typing import Any, Callable, Optional, TYPE_CHECKING, TypeVar, Union

from typing_extensions import ParamSpec



import torch



from . import config





if TYPE_CHECKING:

    from ._cache import CacheInfo





__all__ = [

    "compile",

    "config",

    "assume_constant_result",

    "reset",

    "allow_in_graph",

    "substitute_in_graph",

    "list_backends",

    "disable",

    "set_stance",

    "set_enable_guard_collectives",

    "cudagraph_mark_step_begin",

    "load_compiled_function",

    "wrap_numpy",

    "is_compiling",

    "is_dynamo_compiling",

    "is_exporting",

    "save_cache_artifacts",

    "load_cache_artifacts",

    "skip_guard_on_inbuilt_nn_modules_unsafe",

    "skip_guard_on_all_nn_modules_unsafe",

    "keep_tensor_guards_unsafe",

    "skip_guard_on_globals_unsafe",

    "nested_compile_region",

]





_P = ParamSpec("_P")

_R = TypeVar("_R")

FuncType = Callable[..., Any]

F = TypeVar("F", bound=FuncType)





def compile(*args, **kwargs):

    

    return torch.compile(*args, **kwargs)





def reset() -> None:

    

    import torch._dynamo



    torch._dynamo.reset()





def allow_in_graph(fn):

    

    import torch._dynamo



    return torch._dynamo.allow_in_graph(fn)





def substitute_in_graph(

    original_fn: Callable[_P, _R],

    *,

    can_constant_fold_through: bool = False,

    skip_signature_check: bool = False,

) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:

    

    import torch._dynamo



    return torch._dynamo.substitute_in_graph(

        original_fn,

        can_constant_fold_through=can_constant_fold_through,

        skip_signature_check=skip_signature_check,

    )





def list_backends(exclude_tags=("debug", "experimental")) -> list[str]:

    

    import torch._dynamo



    return torch._dynamo.list_backends(exclude_tags)





def assume_constant_result(fn):

    

    import torch._dynamo



    return torch._dynamo.assume_constant_result(fn)





def disable(fn=None, recursive=True, *, reason=None):

    

    import torch._dynamo



    return torch._dynamo.disable(fn, recursive, reason=reason)





def set_stance(

    stance: str = "default",

    *,

    skip_guard_eval_unsafe: bool = False,

    force_backend: Union[str, Callable[..., Any], None] = None,

):

    

    import torch._dynamo



    return torch._dynamo.set_stance(

        stance,

        skip_guard_eval_unsafe=skip_guard_eval_unsafe,

        force_backend=force_backend,

    )





                 

set_stance._dynamo_forbidden = True                              





def set_enable_guard_collectives(enabled: bool):

    

    from torch._C._dynamo.eval_frame import set_guard_complete_hook              

    from torch._dynamo.eval_frame import guard_collectives_hook



    if enabled:

        return set_guard_complete_hook(guard_collectives_hook) is not None                          

    else:

        return set_guard_complete_hook(None) is not None





set_enable_guard_collectives._dynamo_forbidden = True                              





def cudagraph_mark_step_begin():

    

    from torch._inductor import cudagraph_trees



    cudagraph_trees.mark_step_begin()





def wrap_numpy(fn):

    

    from torch._dynamo.external_utils import wrap_numpy as wrap



    return wrap(fn)





_is_compiling_flag: bool = False

_is_exporting_flag: bool = False





def is_compiling() -> bool:

    

    if torch.jit.is_scripting():

        return False

    else:

        return _is_compiling_flag





def is_dynamo_compiling() -> bool:

    

    return False





def is_exporting() -> bool:

    

    return _is_exporting_flag





def save_cache_artifacts() -> Optional[tuple[bytes, "CacheInfo"]]:

    

    from ._cache import CacheArtifactManager, CacheInfo



    return CacheArtifactManager.serialize()





def load_cache_artifacts(serialized_artifacts: bytes) -> Optional["CacheInfo"]:

    

    from ._cache import CacheArtifactManager, CacheInfo



    artifacts = CacheArtifactManager.deserialize(serialized_artifacts)

    if artifacts is not None:

        return CacheArtifactManager.populate_caches(artifacts)

    return None





def skip_guard_on_inbuilt_nn_modules_unsafe(guard_entries):

    

    return [

        not entry.orig_guard.source.is_unspecialized_builtin_nn_module()

        for entry in guard_entries

    ]





def skip_guard_on_all_nn_modules_unsafe(guard_entries):

    



    return [

        not entry.orig_guard.source.is_unspecialized_nn_module()

        for entry in guard_entries

    ]





def keep_tensor_guards_unsafe(guard_entries, keep_parameters=False):

    



    keep_flags = []

    for entry in guard_entries:

        if entry.guard_type == "TENSOR_MATCH":

            if not isinstance(entry.value, torch.nn.Parameter):

                keep_flags.append(True)

            elif keep_parameters:

                keep_flags.append(True)

            else:

                keep_flags.append(False)

        else:

            keep_flags.append(False)

    return keep_flags





def skip_guard_on_globals_unsafe(guard_entries):

    



    return [not entry.is_global for entry in guard_entries]





def nested_compile_region(fn=None):

    



    from torch._higher_order_ops.invoke_subgraph import (

        mark_compile_region as _mark_compile_region,

    )



    return _mark_compile_region(fn)





def load_compiled_function(file: io.IOBase):

    

    from torch._dynamo.aot_compile import CompileArtifacts



    data = file.read()

    return CompileArtifacts.deserialize(data).compiled_function()

