                          

from __future__ import annotations



import abc

import contextlib

import dataclasses

import difflib

import io

import sys

from typing import Any, Callable, TYPE_CHECKING



import torch

import torch.fx

from torch._subclasses.fake_tensor import unset_fake_temporarily





if TYPE_CHECKING:

    from torch._subclasses import fake_tensor





@dataclasses.dataclass

class PackageInfo:

    package_name: str

    version: str | None

    commit_hash: str | None



    def to_onnx_domain_string(self) -> str:

        return ".".join(

            filter(None, ("pkg", self.package_name, self.version, self.commit_hash))

        )



    @classmethod

    def from_python_class(cls, python_class_name: type | str) -> PackageInfo:

        if isinstance(python_class_name, type):

            python_class_name = python_class_name.__module__

        package_name = python_class_name.split(".")[0]

        package = __import__(package_name)

        version = getattr(package, "__version__", None)

                                                       

        commit_hash = None

        return cls(package_name, version, commit_hash)





@dataclasses.dataclass

class GraphModuleOnnxMeta:

    package_info: PackageInfo





@contextlib.contextmanager

def _patch_difflib_sequence_matcher_init():

    

    original_init = difflib.SequenceMatcher.__init__



    def patched_init(self, isjunk=None, a="", b="", autojunk=True):

        original_init(self, isjunk, a, b, autojunk=False)



    difflib.SequenceMatcher.__init__ = patched_init                            

    try:

        yield

    finally:

        difflib.SequenceMatcher.__init__ = original_init                            





def _unified_diff(a: str, b: str) -> str:

    



    a_list = a.splitlines(keepends=True)

    b_list = b.splitlines(keepends=True)



    with _patch_difflib_sequence_matcher_init():

                                                                             

        diff = "".join(difflib.unified_diff(a_list, b_list, n=sys.maxsize))



    if not diff:

        return "<no diff>"

    return diff





def _transform_diagnose_call_message_formatter(

    run: Callable,

    self: Transform,

    *args: Any,

    **kwargs: Any,

) -> str:

    return f"Running {self.__class__.__name__} pass. "





def maybe_fx_graph_tabular(graph: torch.fx.Graph) -> str | None:

    

    f = io.StringIO()

    with contextlib.redirect_stdout(f):

        try:

            graph.print_tabular()

        except ImportError:

            return None

    return f.getvalue()





class Transform(abc.ABC):

    



    module: torch.fx.GraphModule

    """The module to be transformed."""



    fake_mode: fake_tensor.FakeTensorMode | None

    """The existing fake mode detected from `self.module`."""



    def __init__(

        self,

        module: torch.fx.GraphModule,

    ):

        

        self.module = module

        self.fake_mode = self._detect_fake_mode()



    def _detect_fake_mode(self) -> fake_tensor.FakeTensorMode | None:

        

        fake_tensors = [node.meta.get("val") for node in self.module.graph.nodes]

        with unset_fake_temporarily():

            return torch._dynamo.utils.detect_fake_mode(fake_tensors)



    def _maybe_fakefy_args(

        self, fake_mode: fake_tensor.FakeTensorMode | None, *args: Any

    ) -> tuple[Any, ...]:

        if fake_mode is None:

            return args

                                                                        

                                                        

        return tuple(

            fake_mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args

        )



    @abc.abstractmethod

    def _run(self, *args, **kwargs) -> torch.fx.GraphModule: ...



    def run(self, *args, **kwargs) -> torch.fx.GraphModule:

        

        return self._run(*args, **kwargs)

