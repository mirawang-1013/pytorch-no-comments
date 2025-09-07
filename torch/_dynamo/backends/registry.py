



import functools

import logging

import sys

from collections.abc import Sequence

from importlib.metadata import EntryPoint

from typing import Any, Callable, Optional, Protocol, Union



import torch

from torch import fx





log = logging.getLogger(__name__)





class CompiledFn(Protocol):

    def __call__(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]: ...





CompilerFn = Callable[[fx.GraphModule, list[torch.Tensor]], CompiledFn]



_BACKENDS: dict[str, Optional[EntryPoint]] = {}

_COMPILER_FNS: dict[str, CompilerFn] = {}





def register_backend(

    compiler_fn: Optional[CompilerFn] = None,

    name: Optional[str] = None,

    tags: Sequence[str] = (),

) -> Callable[..., Any]:

    

    if compiler_fn is None:

                                           

        return functools.partial(register_backend, name=name, tags=tags)                              

    assert callable(compiler_fn)

    name = name or compiler_fn.__name__

    assert name not in _COMPILER_FNS, f"duplicate name: {name}"

    if compiler_fn not in _BACKENDS:

        _BACKENDS[name] = None

    _COMPILER_FNS[name] = compiler_fn

    compiler_fn._tags = tuple(tags)                              

    return compiler_fn





register_debug_backend = functools.partial(register_backend, tags=("debug",))

register_experimental_backend = functools.partial(

    register_backend, tags=("experimental",)

)





def lookup_backend(compiler_fn: Union[str, CompilerFn]) -> CompilerFn:

    

    if isinstance(compiler_fn, str):

        if compiler_fn not in _BACKENDS:

            _lazy_import()

        if compiler_fn not in _BACKENDS:

            from ..exc import InvalidBackend



            raise InvalidBackend(name=compiler_fn)



        if compiler_fn not in _COMPILER_FNS:

            entry_point = _BACKENDS[compiler_fn]

            if entry_point is not None:

                register_backend(compiler_fn=entry_point.load(), name=compiler_fn)

        compiler_fn = _COMPILER_FNS[compiler_fn]

    return compiler_fn





                                                                           

def list_backends(exclude_tags=("debug", "experimental")) -> list[str]:                                

    

    _lazy_import()

    exclude_tags_set = set(exclude_tags or ())



    backends = [

        name

        for name in _BACKENDS.keys()

        if name not in _COMPILER_FNS

        or not exclude_tags_set.intersection(_COMPILER_FNS[name]._tags)                              

    ]

    return sorted(backends)





@functools.cache

def _lazy_import() -> None:

    from .. import backends

    from ..utils import import_submodule



    import_submodule(backends)



    from ..repro.after_dynamo import dynamo_minifier_backend



    assert dynamo_minifier_backend is not None



    _discover_entrypoint_backends()





@functools.cache

def _discover_entrypoint_backends() -> None:

                                                                              

    from importlib.metadata import entry_points



    group_name = "torch_dynamo_backends"

    if sys.version_info < (3, 10):

        eps = entry_points()

        eps = eps[group_name] if group_name in eps else []

        eps_dict = {ep.name: ep for ep in eps}

    else:

        eps = entry_points(group=group_name)

        eps_dict = {name: eps[name] for name in eps.names}

    for backend_name in eps_dict:

        _BACKENDS[backend_name] = eps_dict[backend_name]

