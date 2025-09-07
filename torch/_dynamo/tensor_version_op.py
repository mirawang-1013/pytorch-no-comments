



from contextlib import AbstractContextManager

from typing import Any



import torch

from torch import SymInt

from torch._prims import _make_prim, RETURN_TYPE

from torch._subclasses import FakeTensorMode

from torch._subclasses.functional_tensor import FunctionalTensorMode





_tensor_version = _make_prim(

    schema="_tensor_version(Tensor self) -> SymInt",

    return_type=RETURN_TYPE.NEW,

    meta=torch.ops.aten._version.default,

    impl_aten=torch.ops.aten._version.default,

    doc="Tracable unbacked SymInt version of torch.Tensor._version",

)





@_tensor_version.py_impl(FakeTensorMode)                      

def _tensor_version_fake(fake_mode: FakeTensorMode, self_tensor: Any) -> SymInt:

    

    assert fake_mode.shape_env is not None

    return fake_mode.shape_env.create_unbacked_symint()





_unsafe_set_version_counter = _make_prim(

    schema="_unsafe_set_version_counter(Tensor[] tensors, SymInt[] versions) -> ()",

    return_type=RETURN_TYPE.NEW,

    meta=lambda self, version: None,

    impl_aten=torch._C._autograd._unsafe_set_version_counter,

    doc="Tracable+SymInt version of torch._C._autograd._unsafe_set_version_counter",

)

torch.fx.node.has_side_effect(_unsafe_set_version_counter)





@_tensor_version.py_impl(FunctionalTensorMode)                      

def _tensor_version_functional(mode: FunctionalTensorMode, self: Any) -> int:

    return self._version





@_unsafe_set_version_counter.py_impl(FunctionalTensorMode)                      

def _unsafe_set_version_counter_functional(

    ctx: AbstractContextManager[Any],

    tensors: tuple[torch.Tensor, ...],

    versions: tuple[int, ...],

) -> None:

    torch._C._autograd._unsafe_set_version_counter(tensors, versions)

