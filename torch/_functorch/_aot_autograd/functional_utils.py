                          

"""
This file contains utilities related to functionalization in AOTAutograd:
1. converting to/from functional tensors
2. detecting Tensor mutations - both metadata and Tensor value
3. regenerating/replaying views from their base
4. checking if a graph is functional i.e. whether it contains any mutation ops
"""



from __future__ import annotations



from dataclasses import dataclass

from typing import Optional



import torch

from torch import Tensor

from torch._logging import getArtifactLogger

from torch._subclasses.fake_tensor import FakeTensor

from torch._subclasses.functional_tensor import FunctionalTensor

from torch._subclasses.meta_utils import is_sparse_any

from torch.fx.experimental.symbolic_shapes import guard_or_false, sym_eq, SymIntEqByExpr

from torch.multiprocessing.reductions import StorageWeakRef

from torch.utils._python_dispatch import (

    is_traceable_wrapper_subclass,

    transform_subclass,

)





aot_joint_log = getArtifactLogger(__name__, "aot_joint_graph")





def to_fun(t):

    if isinstance(t, Tensor):

        if is_traceable_wrapper_subclass(t):

                                                           

                                                                                                                     

                                 

                                                                       

            out = transform_subclass(t, lambda _, inner_t: to_fun(inner_t))

            torch._mirror_autograd_meta_to(t, out)                              

            return out

        else:

            return FunctionalTensor.to_functional(t)

    else:

        return t





def sync_functional_tensor(t):

    if is_traceable_wrapper_subclass(t):

        attrs, _ctx = t.__tensor_flatten__()                              

        for attr in attrs:

            sync_functional_tensor(getattr(t, attr))

    else:

        torch._sync(t)





                                                                        

                                                                    

def from_fun(t):

    if isinstance(t, Tensor) and is_traceable_wrapper_subclass(t):

                                                       

                                                                                                                 

                             

                                                                   

        out = transform_subclass(t, lambda _, inner_t: from_fun(inner_t))

        torch._mirror_autograd_meta_to(t, out)                              

        return out



    if not isinstance(t, FunctionalTensor):

                             

        if isinstance(t, torch.Tensor):

            assert not torch._is_functional_tensor(t)                              

        return t

    sync_functional_tensor(t)

    return torch._from_functional_tensor(t.elem)





def is_fun(t):

    if isinstance(t, Tensor) and is_traceable_wrapper_subclass(t):

                                                       

                                                                                                                 

                             

                                                                   

        t_attrs, _ = t.__tensor_flatten__()                              

        t_inners = [getattr(t, attr) for attr in t_attrs]

        any_fun = any(is_fun(x) for x in t_inners)

        all_fun = all(is_fun(x) for x in t_inners)

        assert any_fun == all_fun

        return any_fun



    return isinstance(t, FunctionalTensor)





                  

                                                           

                                                               

                  

def has_data_mutation(t):

    if is_traceable_wrapper_subclass(t):

        attrs, _ = t.__tensor_flatten__()

                                                                                 

        return any(has_data_mutation(getattr(t, attr)) for attr in attrs)

    else:

        if isinstance(t, torch.Tensor):

            assert isinstance(t, FunctionalTensor)

            return torch._functionalize_has_data_mutation(t.elem)                              

        return False





def are_all_mutations_hidden_from_autograd(t):

    if is_traceable_wrapper_subclass(t):

        attrs, _ = t.__tensor_flatten__()

                                                                                                               

        return all(

            are_all_mutations_hidden_from_autograd(getattr(t, attr)) for attr in attrs

        )

    elif isinstance(t, torch.Tensor):

        assert isinstance(t, FunctionalTensor)

        return torch._functionalize_are_all_mutations_hidden_from_autograd(t.elem)

    else:

        return False





def are_all_mutations_under_no_grad_or_inference_mode(t):

    if is_traceable_wrapper_subclass(t):

        attrs, _ = t.__tensor_flatten__()

        return all(

            are_all_mutations_under_no_grad_or_inference_mode(getattr(t, attr))

            for attr in attrs

        )

    else:

        assert isinstance(t, FunctionalTensor)

        return torch._functionalize_are_all_mutations_under_no_grad_or_inference_mode(

            t.elem

        )





def was_inductor_storage_resized(t):

    if is_traceable_wrapper_subclass(t):

        attrs, _ = t.__tensor_flatten__()

        if any(was_inductor_storage_resized(getattr(t, attr)) for attr in attrs):

            raise RuntimeError(

                f"storage resizing is not supported on tensor subclass: {type(t)}"

            )

    elif not isinstance(t, torch.Tensor):

        return False

    else:

        assert isinstance(t, FunctionalTensor)

        return torch._functionalize_was_inductor_storage_resized(t.elem)





                      

                                                           

                                                               

                  

                                                                       

                                                                                   

                                                                                      

                                                                                                                   

def has_metadata_mutation(f_arg, arg, *, check_only_storage_mutation: bool):

    if is_traceable_wrapper_subclass(f_arg):

        attrs, _ = f_arg.__tensor_flatten__()

                                                                                 

        f_inner_ts = [getattr(f_arg, attr) for attr in attrs]

        inner_ts = [getattr(arg, attr) for attr in attrs]

        return any(

            has_metadata_mutation(

                f_inner_t,

                inner_t,

                check_only_storage_mutation=check_only_storage_mutation,

            )

            for f_inner_t, inner_t in zip(f_inner_ts, inner_ts)

        )

    else:

        if not isinstance(f_arg, torch.Tensor):

            assert not isinstance(arg, torch.Tensor)

            return False

        assert isinstance(f_arg, FunctionalTensor)

        assert isinstance(arg, FakeTensor)



        arg_after = torch._from_functional_tensor(f_arg.elem)

                                                                                 

        maybe_storage_changed = torch._functionalize_was_storage_changed(f_arg.elem)                              

                                                                                     

                                            

                                                                                 

                                                                                   

                                                                            

                                                                          

        if is_sparse_any(arg):

                                                                  

            same_storages = False

        else:

            same_storages = StorageWeakRef(arg.untyped_storage()) == StorageWeakRef(

                arg_after.untyped_storage()

            )

        has_storage_metadata_mutation = maybe_storage_changed and not same_storages

        if check_only_storage_mutation:

            return has_storage_metadata_mutation



                                                                                                

        if has_storage_metadata_mutation:

            return True



        maybe_metadata_mutated = torch._functionalize_has_metadata_mutation(f_arg.elem)                              

                                                                                        

                                                             

        if not maybe_metadata_mutated:

            return False



                                                           

                                                                                    

        same_sizes = arg.shape == arg_after.shape

        same_strides = arg.stride() == arg_after.stride()

        same_offsets = arg.storage_offset() == arg_after.storage_offset()

        has_metadata_mutation_ = maybe_metadata_mutated and not (

            same_sizes and same_strides and same_offsets

        )

                                                                                                              

        return has_metadata_mutation_





def gen_alias_from_base(

    aliased_base_tensor,

    target_meta_tensor,

    target_requires_grad,

    target_functional_tensor: Optional[FunctionalTensorMetadataEq] = None,

    *,

    replay_views,

):

                                                                                       

                                                                                          

                                                                     

    def patch_requires_grad(out):

        if aliased_base_tensor.requires_grad and not target_requires_grad:

            out = out.detach()

        elif not aliased_base_tensor.requires_grad and target_requires_grad:

            out.requires_grad_(True)

        return out



                                                                            

     

                                                                             

                                                                            

                                                                 

    if (

        replay_views

        and target_functional_tensor is not None

        and not torch._functionalize_is_symbolic(target_functional_tensor.tensor)

    ):

        functional_tensor = target_functional_tensor.tensor



        out = torch._functionalize_apply_view_metas(

            functional_tensor, aliased_base_tensor

        )

                                                                                 

                                                                              

                                   

        assert out.shape == target_meta_tensor.shape, (

            "incorrect out shape after application of ViewMeta sequence: "

            f"{tuple(out.shape)} (actual) vs {tuple(target_meta_tensor.shape)} (expected)"

        )

        return patch_requires_grad(out)



                                        

                                             

    if target_meta_tensor._base is not None:

                                                                                                                     

        b = target_meta_tensor._base

        abt = aliased_base_tensor

                                                                              

                                                 

        if abt is not b and (

            abt.size() != b.size()

            or abt.stride() != b.stride()

            or abt.storage_offset() != b.storage_offset()

        ):

            reshaped_base_tensor = aliased_base_tensor.as_strided(

                b.size(), b.stride(), b.storage_offset()

            )

        else:

            reshaped_base_tensor = aliased_base_tensor

        out = target_meta_tensor._view_func(reshaped_base_tensor)

                                                                                           

                                                   

                                                                                       

                                                               

         

                                                      

        if out is not None and out.shape == target_meta_tensor.shape:

            return patch_requires_grad(out)



    size = target_meta_tensor.size()

    stride = target_meta_tensor.stride()

    storage_offset = target_meta_tensor.storage_offset()

    if aliased_base_tensor.is_complex() and not target_meta_tensor.is_complex():

        aliased_out = torch.view_as_real(aliased_base_tensor).as_strided(

            size, stride, storage_offset

        )

    elif not aliased_base_tensor.is_complex() and target_meta_tensor.is_complex():

        aliased_out = torch.view_as_complex(aliased_base_tensor).as_strided(

            size, stride, storage_offset

        )

    else:

        aliased_out = aliased_base_tensor.as_strided(size, stride, storage_offset)

                                                                                         

    aliased_out = patch_requires_grad(aliased_out)

                                                                             

                                                                                      

    if aliased_out.dtype != target_meta_tensor.dtype:

        aliased_out = aliased_out.view(target_meta_tensor.dtype)

    return aliased_out





def has_same_metadata(t1, t2):

    return (

        guard_or_false(sym_eq(t1.size(), t2.size()))

        and guard_or_false(t1.layout == t2.layout)

        and (

            is_sparse_any(t1)

            or (

                guard_or_false(sym_eq(t1.stride(), t2.stride()))

                and guard_or_false(t1.storage_offset() == t2.storage_offset())

            )

        )

        and t1.is_conj() == t2.is_conj()

        and t1.is_neg() == t2.is_neg()

    )





@dataclass(frozen=True)

class MetadataKey:

    



    size: tuple[SymIntEqByExpr, ...]

    layout: torch.layout

    is_sparse: bool

                                    

    stride: Optional[tuple[SymIntEqByExpr, ...]]

    storage_offset: Optional[SymIntEqByExpr]

    is_conj: bool

    is_neg: bool



    @staticmethod

    def make(t):

        is_sparse = is_sparse_any(t)

        return MetadataKey(

            size=tuple(SymIntEqByExpr(s) for s in t.size()),

            layout=t.layout,

            is_sparse=is_sparse,

            stride=None if is_sparse else tuple(SymIntEqByExpr(s) for s in t.stride()),

            storage_offset=None if is_sparse else SymIntEqByExpr(t.storage_offset()),

            is_conj=t.is_conj(),

            is_neg=t.is_neg(),

        )





                                                                                    

                                             

class FunctionalTensorMetadataEq:

    def __init__(self, tensor: torch.Tensor) -> None:

        assert torch._is_functional_tensor(tensor)

        self.tensor = tensor



    def __eq__(self, other: object) -> bool:

                                                                                   

                                                                                 

                                                                   

        if other is None:

            return True



                                                               

        if not isinstance(other, FunctionalTensorMetadataEq):

            return NotImplemented



        return has_same_metadata(self.tensor, other.tensor)





                                  

                       

                                                              

                                                                                            

                                                                           

                                                                                                      

 

                                                                                                             

                                                                                                  

                                                          

                                                                                         

                                                                               

                                                                     

def was_tensor_updated(arg, new_arg):

    if is_traceable_wrapper_subclass(arg):

        assert is_traceable_wrapper_subclass(new_arg)

        attrs, _ = arg.__tensor_flatten__()

        new_attrs, _ = new_arg.__tensor_flatten__()

        assert attrs == new_attrs

                                                                                 

        return any(

            was_tensor_updated(getattr(arg, attr), getattr(new_arg, attr))

            for attr in attrs

        )

    else:

        return arg is not new_arg





                                  

                       

                                                              

                                                                                            

                                                                           

                                                                                                       

                                       

def was_tensor_metadata_updated(arg, new_arg):

    if is_traceable_wrapper_subclass(arg):

        assert is_traceable_wrapper_subclass(new_arg)

        attrs, _ = arg.__tensor_flatten__()

        new_attrs, _ = new_arg.__tensor_flatten__()

        assert attrs == new_attrs

                                                                                 

        return any(

            was_tensor_metadata_updated(getattr(arg, attr), getattr(new_arg, attr))

            for attr in attrs

        )

    else:

        return arg is not new_arg and StorageWeakRef(

            arg.untyped_storage()

        ) == StorageWeakRef(new_arg.untyped_storage())





                                      

def assert_functional_graph(fx_g: torch.fx.Graph) -> int:

    allowed_mutation_ops = [

        torch.ops.aten.copy_.default,

        torch.ops.aten.set_.source_Tensor,

    ]

    if hasattr(torch.ops.fsdp, "copy_"):

        allowed_mutation_ops.append(torch.ops.fsdp.copy_.default)



    placeholders = set()

    mutation_count = 0

                                                                              

                                                                           

                                                                           

    for n in fx_g.nodes:

        if n.op == "placeholder":

            placeholders.add(n)

        if isinstance(n.target, torch._ops.OpOverload):

            if n.target in allowed_mutation_ops:

                                                   

                                                                   

                                                                                            

                if "set_buffer_donor_" not in str(n.args[0]):

                    assert n.args[0] in placeholders, (

                        f"n={str(n)}, n.args[0]={str(n.args[0])}, placeholders={str(placeholders)}, graph={str(fx_g)}"

                    )

                mutation_count += 1

            else:

                assert not n.target._schema.is_mutable, (

                    f"aot_autograd expected to have an entirely functional graph, but found {n.format_node()}"

                )

    return mutation_count





def propagate_input_mutation_stacktraces(fx_g: torch.fx.Graph) -> None:

    placeholders = set()

    for n in fx_g.nodes:

        if n.op == "placeholder":

            placeholders.add(n)

        if isinstance(n.target, torch._ops.OpOverload):

            if n.target is torch.ops.aten.copy_.default:

                                                                       

                if "set_buffer_donor_" not in str(n.args[0]):

                    assert n.args[0] in placeholders, (

                        f"n={str(n)}, n.args[0]={str(n.args[0])}, placeholders={str(placeholders)}, graph={str(fx_g)}"

                    )

                    placeholders.remove(n.args[0])

                copy_from_node = n.args[1]

                                                                                  

                                                                                                   

                                                      

                if "stack_trace" in copy_from_node.meta:

                    n.meta["stack_trace"] = copy_from_node.meta["stack_trace"]





def _check_if_mutation_can_be_in_graph(

    keep_input_mutations: bool,

    mutates_data,

    mutates_metadata,

    mutations_hidden_from_autograd,

    mutations_under_no_grad_or_inference_mode,

    mutates_storage_metadata,

    mutation_inductor_storage_resize,

    requires_grad,

):

    if keep_input_mutations:

        in_graph = (

            mutates_data or mutates_storage_metadata or mutation_inductor_storage_resize

        ) and (

            (not mutates_metadata and not requires_grad)

            or mutations_hidden_from_autograd

            or mutations_under_no_grad_or_inference_mode

        )

    else:

        in_graph = False

                                                      

                                                                                

                                                                

                                       

    if mutation_inductor_storage_resize or mutates_storage_metadata:

        op_name = "resize_" if mutation_inductor_storage_resize else "set_"

        assert in_graph, f"""\
Encountered a {op_name} on a graph input, but the input has other mutations that we cannot
keep in the graph. This is not supported today. Current state:
  keep_input_mutations={keep_input_mutations}
  mutates_data={mutates_data}
  mutates_metadata={mutates_metadata}
  mutations_hidden_from_autograd={mutations_hidden_from_autograd}
  mutations_under_no_grad_or_inference_mode={mutations_under_no_grad_or_inference_mode}
  mutation_inductor_storage_resize={mutation_inductor_storage_resize}
  requires_grad={requires_grad}"""

    return in_graph

