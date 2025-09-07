                          

import copy

import dataclasses

import functools

import io

import json

import logging

import os

import re

import sys

import types

import warnings

import weakref

import zipfile

from collections import OrderedDict

from contextlib import contextmanager

from functools import lru_cache



from typing import Any, Callable, Optional, TYPE_CHECKING, Union

from unittest.mock import patch



import torch

import torch.fx

import torch.utils._pytree as pytree



from torch._dispatch.python import enable_python_dispatcher

from torch._guards import compile_context

from torch._utils_internal import log_export_usage

from torch.export._tree_utils import reorder_kwargs

from torch.export.graph_signature import (

    ArgumentSpec,

    ConstantArgument,

    ExportGraphSignature,

    InputKind,

    InputSpec,

    OutputKind,

    OutputSpec,

    SymIntArgument,

    SymBoolArgument,

    SymFloatArgument,

    TensorArgument,

)

from torch.fx import traceback as fx_traceback

from torch.fx._compatibility import compatibility

from torch.fx.experimental.proxy_tensor import make_fx

from torch.fx.graph import _PyTreeCodeGen, _PyTreeInfo



from .wrappers import _wrap_submodules

from .utils import _materialize_cpp_cia_ops



if TYPE_CHECKING:

    from torch._C._aoti import AOTIModelContainerRunner



log = logging.getLogger(__name__)



@dataclasses.dataclass

class ExportDynamoConfig:

    

    allow_rnn: bool = True





                                                                                               

                           

@lru_cache

def aot_compile_warning():

    from torch._inductor import config



    log.warning("+============================+")

    log.warning("|     !!!   WARNING   !!!    |")

    log.warning("+============================+")

    log.warning(

        "torch._export.aot_compile()/torch._export.aot_load() is being deprecated, please switch to "

        "directly calling torch._inductor.aoti_compile_and_package(torch.export.export())/"

        "torch._inductor.aoti_load_package() instead.")





def aot_compile(

    f: Callable,

    args: tuple[Any],

    kwargs: Optional[dict[str, Any]] = None,

    *,

    dynamic_shapes: Optional[dict[str, Any]] = None,

    options: Optional[dict[str, Any]] = None,

    remove_runtime_assertions: bool = False,

    disable_constraint_solver: bool = False,

    same_signature: bool = True,

) -> Union[list[Any], str]:

    

    from torch.export._trace import _export_to_torch_ir

    from torch._inductor.decomposition import select_decomp_table

    from torch._inductor import config



    aot_compile_warning()



    if config.is_predispatch:

        gm = torch.export._trace._export(f, args, kwargs, dynamic_shapes, pre_dispatch=True).module()

    else:

                                                                              

                                          

        gm = _export_to_torch_ir(

            f,

            args,

            kwargs,

            dynamic_shapes,

            disable_constraint_solver=disable_constraint_solver,

            same_signature=same_signature,

                                                                             

                                                                           

            restore_fqn=False,

        )



    with torch.no_grad():

        so_path = torch._inductor.aot_compile(gm, args, kwargs, options=options)                          



    assert isinstance(so_path, (str, list))

    return so_path



def aot_load(so_path: str, device: str) -> Callable:

    

    aot_compile_warning()



    if device == "cpu":

        runner: AOTIModelContainerRunner = torch._C._aoti.AOTIModelContainerRunnerCpu(so_path, 1)

    elif device == "cuda" or device.startswith("cuda:"):

        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 1, device)

    elif device == "xpu" or device.startswith("xpu:"):

        runner = torch._C._aoti.AOTIModelContainerRunnerXpu(so_path, 1, device)

    elif device == "mps" or device.startswith("mps:"):

        runner = torch._C._aoti.AOTIModelContainerRunnerMps(so_path, 1)

    else:

        raise RuntimeError("Unsupported device " + device)



    def optimized(*args, **kwargs):

        call_spec = runner.get_call_spec()

        in_spec = pytree.treespec_loads(call_spec[0])

        out_spec = pytree.treespec_loads(call_spec[1])

        flat_inputs = pytree.tree_flatten((args, reorder_kwargs(kwargs, in_spec)))[0]

        flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]

        flat_outputs = runner.run(flat_inputs)

        return pytree.tree_unflatten(flat_outputs, out_spec)



    return optimized

