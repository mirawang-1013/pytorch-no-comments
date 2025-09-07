                          

"""
This file contains utilities for tracing through __torch_dispatch__ based tensor subclasses and modes.
AOTAutograd's responsibility is to trace through all pytorch capabilities that live in the pytorch dispatcher,
and this includes tensor subclasses that implement __torch_dispatch__.
"""



import collections

import typing

from collections.abc import Iterable

from typing import Any, Callable, Optional, TypeVar, Union

from typing_extensions import TypeGuard



import torch

import torch.utils._pytree as pytree

from torch import SymInt, Tensor

from torch._subclasses.fake_tensor import get_plain_tensors

from torch.types import IntLikeType

from torch.utils._python_dispatch import is_traceable_wrapper_subclass



from .descriptors import (

    AOTInput,

    AOTOutput,

    DummyAOTInput,

    SubclassGetAttrAOTInput,

    SubclassGetAttrAOTOutput,

    SubclassSizeAOTInput,

    SubclassSizeAOTOutput,

    SubclassStrideAOTInput,

    SubclassStrideAOTOutput,

)

from .schemas import (

    FxValue,

    MutationType,

    PlainTensorMeta,

    SubclassCreationMeta,

    ViewAndMutationMeta,

)

from .utils import strict_zip





zip = strict_zip



T = TypeVar("T", bound=torch.Tensor)





def requires_subclass_dispatch(args, fw_metadata: ViewAndMutationMeta) -> bool:

    args_flattened = pytree.arg_tree_leaves(*args)

    any_subclass_args = any(

        is_traceable_wrapper_subclass(x)

        for x in args_flattened

        if isinstance(x, Tensor)

    )

    from torch._functorch._aot_autograd.schemas import SubclassCreationMeta



    any_subclass_outputs = any(

        type(x) is SubclassCreationMeta for x in fw_metadata.subclass_fw_graph_out_meta

    )

                                                                                                              

    return any_subclass_args or any_subclass_outputs





from .schemas import MemoryFormatMeta





def maybe_suggest_memory_format(

    t, with_memory_format: bool

) -> Optional[MemoryFormatMeta]:

    if not with_memory_format:

        return None



    return MemoryFormatMeta.from_tensor(t)





def get_subclass_typing_container(

    tensor_subclass: torch.Tensor,

) -> dict[type[torch.Tensor], list[type[torch.Tensor]]]:

    



    def _get_types_for_subclass(tensor_subclass: torch.Tensor) -> None:

        if not is_traceable_wrapper_subclass(tensor_subclass):

            return

        tracker[type(tensor_subclass)].append(tensor_subclass)

        inner_keys, _ = tensor_subclass.__tensor_flatten__()

        for key in inner_keys:

            inner_tensor = getattr(tensor_subclass, key)

            _get_types_for_subclass(inner_tensor)



    tracker: dict[Any, list[Any]] = collections.defaultdict(list)

    _get_types_for_subclass(tensor_subclass)

    return tracker





def create_subclass_metadata(

    a: Any, start_idx: int, count_symints: bool, with_memory_format: bool = False

):

    if not is_traceable_wrapper_subclass(a):

        idx = start_idx + 1

        return (

            PlainTensorMeta(

                idx,

                memory_format=maybe_suggest_memory_format(a, with_memory_format),

            ),

            idx,

        )



    inner_keys, metadata = a.__tensor_flatten__()

    new_start_idx = start_idx

    attrs = {}



    for key in inner_keys:

        new_subclass_meta, new_start_idx = create_subclass_metadata(

            getattr(a, key),

            new_start_idx,

            count_symints=count_symints,

            with_memory_format=with_memory_format,

        )

        attrs[key] = new_subclass_meta



                                                                                   

    assert isinstance(a, Tensor)



    new_start_idx = (

        new_start_idx

        + count_symints * len(enumerate_filter_symints(a.size()))

        + count_symints * len(enumerate_filter_symints(a.stride()))

    )



    return (

        SubclassCreationMeta(

            flat_tensor_start_idx=start_idx,

            arg_count=new_start_idx - start_idx,

            included_subclass_symints=count_symints,

            attrs=attrs,

            meta=metadata,

            outer_size=a.size(),                                        

            outer_stride=a.stride(),                          

            original_subclass=a,

            memory_format=maybe_suggest_memory_format(a, with_memory_format),

        ),

        new_start_idx,

    )





                                                                         

                                                                             

                                                         

def create_subclass_meta(

    curr_args: Union[list[Any], tuple[Any, ...]],

    *,

    count_symints: bool = True,

    with_memory_format: bool = False,

) -> list[Union[PlainTensorMeta, SubclassCreationMeta]]:

    idx = 0

    infos: list[Union[PlainTensorMeta, SubclassCreationMeta]] = []

    for a in curr_args:

        if is_traceable_wrapper_subclass(a):

            assert isinstance(a, Tensor)

            start_idx = idx

            subclass_meta, _ = create_subclass_metadata(

                a,

                start_idx,

                count_symints=count_symints,

                with_memory_format=with_memory_format,

            )

            infos.append(subclass_meta)

            cnt = subclass_meta.arg_count

        else:

            infos.append(

                PlainTensorMeta(

                    idx,

                    memory_format=maybe_suggest_memory_format(a, with_memory_format),

                )

            )

            cnt = 1

        idx += cnt

    return infos





def enumerate_filter_symints(lst: Iterable[IntLikeType]) -> list[tuple[int, SymInt]]:

                                            

    def symint_check(s: IntLikeType) -> TypeGuard[SymInt]:

        return isinstance(s, SymInt) and not s.node.is_nested_int()



    return [(i, s) for i, s in enumerate(lst) if symint_check(s)]





def compute_symint_placeholders(lst: Iterable[Union[None, int, SymInt]]) -> list[bool]:

                                                                        

    return [s is None for s in lst]





                                                       

                                                           

                          

AOTDescriptor = TypeVar("AOTDescriptor", AOTInput, AOTOutput)





                                                                     

             

 

                                        

 

                                                                        

                                                                            

                                                                          

                                                         

 

                                                                          

                                                                                

                      

def unwrap_tensor_subclasses(

    wrapped_args: list[FxValue],

    wrapped_args_descs: list[AOTDescriptor],

    *,

    append_symints: bool,

) -> tuple[list[FxValue], list[AOTDescriptor]]:

    def flatten_subclass(

        t: FxValue,

        desc: AOTDescriptor,

        *,

        out: tuple[list[FxValue], list[AOTDescriptor]],

    ):

                                                                                       

                 

        if not is_traceable_wrapper_subclass(t):

            out[0].append(t)

            out[1].append(desc)

            return



        attrs, _ = t.__tensor_flatten__()



        for attr in attrs:

            inner_tensor = getattr(t, attr)

            n_desc: Any = (

                SubclassGetAttrAOTInput(desc, attr)

                if isinstance(desc, AOTInput)

                else SubclassGetAttrAOTOutput(desc, attr)

            )

            flatten_subclass(inner_tensor, n_desc, out=out)



        if append_symints:

            sizes = enumerate_filter_symints(t.size())

            strides = enumerate_filter_symints(t.stride())

            out[0].extend(s for _, s in sizes)

            out[0].extend(s for _, s in strides)

            if isinstance(desc, AOTInput):

                out[1].extend(SubclassSizeAOTInput(desc, i) for i, _ in sizes)                      

                out[1].extend(SubclassStrideAOTInput(desc, i) for i, _ in strides)                      

            else:

                out[1].extend(SubclassSizeAOTOutput(desc, i) for i, _ in sizes)                      

                out[1].extend(SubclassStrideAOTOutput(desc, i) for i, _ in strides)                      



    xs_inner: list[FxValue] = []

    descs_inner: list[AOTDescriptor] = []



    for x, desc in zip(wrapped_args, wrapped_args_descs):

        flatten_subclass(typing.cast(Tensor, x), desc, out=(xs_inner, descs_inner))



    return xs_inner, descs_inner





                                                                             

                             

def runtime_unwrap_tensor_subclasses(

    wrapped_args: list[Union[Tensor, int]],

    *,

    append_symints: bool,

    subclass_metas: Optional[list[Union[PlainTensorMeta, SubclassCreationMeta]]] = None,

):

    def flatten_subclass(x: Tensor, meta: Optional[SubclassCreationMeta], *, out):

        if not is_traceable_wrapper_subclass(x):

            out.append(x)

            return out



        assert isinstance(x, Tensor)



        attrs, _ = x.__tensor_flatten__()



        for attr in attrs:

            inner_tensor = getattr(x, attr)

            inner_meta = meta.attrs.get(attr)

            flatten_subclass(inner_tensor, inner_meta, out=out)



        if append_symints:

            assert isinstance(meta, SubclassCreationMeta)

                        

            size = x.size()

            symint_placeholders = compute_symint_placeholders(meta.outer_size)

            assert len(size) == len(symint_placeholders)

            out.extend(

                [r for (r, is_symint) in zip(size, symint_placeholders) if is_symint]

            )



                          

            stride = x.stride()

            symint_placeholders = compute_symint_placeholders(meta.outer_stride)

            assert len(stride) == len(symint_placeholders)

            out.extend(

                [r for (r, is_symint) in zip(stride, symint_placeholders) if is_symint]

            )

        return out



    xs_inner: list[Union[int, Tensor, SymInt]] = []



    if append_symints:

        assert subclass_metas is not None



    for idx, x in enumerate(wrapped_args):

        if not is_traceable_wrapper_subclass(x):

            xs_inner.append(x)

            continue



        if subclass_metas is None:

            get_plain_tensors(typing.cast(Tensor, x), out=xs_inner)

        else:

            meta = subclass_metas[idx]

            assert isinstance(meta, SubclassCreationMeta)

            flatten_subclass(typing.cast(Tensor, x), meta, out=xs_inner)



    return xs_inner





def unwrap_tensor_subclasses_with_indices_to_original(wrapped_args):

    ret_unwrapped = []

    ret_indices_to_original = []

    for i, a in enumerate(wrapped_args):

        a_unwrapped, _ = unwrap_tensor_subclasses(

            [a], [DummyAOTInput(9999)], append_symints=False

        )

        ret_unwrapped.extend(a_unwrapped)

        n = len(a_unwrapped)

        ret_indices_to_original.extend([i] * n)



    return ret_unwrapped, ret_indices_to_original





def remap_unwrapped_subclass_arg_indices(wrapped_args, static_input_indices):

    static_input_indices = set(static_input_indices)

    new_ind = 0

    remapped_static_indices = []

    for i, arg in enumerate(wrapped_args):

        num_indices = 1

        if is_traceable_wrapper_subclass(arg):

            num_indices = (

                len(get_plain_tensors(typing.cast(Tensor, arg), out=[]))

                + len(enumerate_filter_symints(arg.size()))

                + len(enumerate_filter_symints(arg.stride()))

            )



        for _ in range(num_indices):

            if i in static_input_indices:

                remapped_static_indices.append(new_ind)



            new_ind += 1



    return remapped_static_indices





                                                                           

                                                                                                                        

def wrap_tensor_subclasses(

    unwrapped_args: Union[tuple[Any, ...], list[Any]],

    *,

    subclass_metas: list[Union[PlainTensorMeta, SubclassCreationMeta]],

    num_fw_outs_saved_for_bw: Optional[int] = None,

    included_subclass_symints: bool = False,

    is_runtime: bool = False,

    make_subclass_override: Optional[Callable] = None,

) -> tuple[Any, ...]:

    wrapped_args = []

    num_args_tallied = 0

    for subclass_meta in subclass_metas:

        if isinstance(subclass_meta, PlainTensorMeta):

            wrapped_args.append(unwrapped_args[subclass_meta.unwrapped_idx])

            num_args_tallied += 1

        else:

            assert isinstance(subclass_meta, SubclassCreationMeta)

            assert subclass_meta.included_subclass_symints == included_subclass_symints



            if make_subclass_override:

                wrapped_args.append(

                    make_subclass_override(subclass_meta, is_runtime, unwrapped_args)

                )

            else:

                wrapped_args.append(

                    subclass_meta.creation_fn(unwrapped_args, is_runtime=is_runtime)

                )

            num_args_tallied += subclass_meta.arg_count



                                                         

                                                                                                    

                                                                                                                     

     

                                                             

                                                                                                                   

     

                                                                                                                   

                                                                    

                                                                                          

                                                                                                  

     

                                                                                                              

                                                                                                      

                                                                   

                                                                                                                     

     

                                                                                                                 

                                                                                                     

                                 

                                                                                                    

                                                                                       

                                                                                     

    if num_fw_outs_saved_for_bw is not None:

        assert len(unwrapped_args) == num_args_tallied + num_fw_outs_saved_for_bw, (

            f"Expected the number actual unwrapped-subclass outputs {len(unwrapped_args)} to equal "

            f"the number of args calculated from subclasses ({num_args_tallied}) plus the number of "

            f"additional activations saved for the backward pass ({num_fw_outs_saved_for_bw})"

        )

        activations = unwrapped_args[num_args_tallied:]

        if isinstance(wrapped_args, tuple) and isinstance(activations, tuple):

            return wrapped_args + activations

        return tuple(list(wrapped_args) + list(activations))

    else:

        assert len(unwrapped_args) == num_args_tallied, (

            f"Expected {len(unwrapped_args)} == {num_args_tallied}"

        )

        return tuple(wrapped_args)





                                                                                                           

                                                                

                                                                

                                                        

def wrap_tensor_subclasses_maybe_joint(

    unwrapped_args, *, is_joint_structure: bool, meta: ViewAndMutationMeta

) -> Union[tuple[Any, ...], list[Any]]:

                                                                        

    if is_joint_structure:

        assert isinstance(unwrapped_args, tuple) and len(unwrapped_args) == 2

        assert isinstance(unwrapped_args[0], (tuple, list)) and isinstance(

            unwrapped_args[1], (tuple, list)

        )

        primals, tangents = unwrapped_args[0], unwrapped_args[1]

        wrapped_primals = wrap_tensor_subclasses(

            primals,

            subclass_metas=meta.subclass_inp_meta,

            included_subclass_symints=True,

        )

        wrapped_tangents = wrap_tensor_subclasses(

            tangents,

            subclass_metas=meta.subclass_tangent_meta,

            included_subclass_symints=False,

        )

        return (wrapped_primals, wrapped_tangents)

    else:

        wrapped_args = wrap_tensor_subclasses(

            unwrapped_args,

            subclass_metas=meta.subclass_inp_meta,

            included_subclass_symints=True,

        )

        return wrapped_args





def compute_inner_mutated_inp_indices_from_subclass_meta(

    fw_metadata: ViewAndMutationMeta,

    inner_metadata: ViewAndMutationMeta,

) -> list[int]:

                                                    

     

                                                                                   

                                                                                        

                                      

     

                                                                                         

                                                                                   

                                                                                      

                                                                                     

                                                                                         

                                                                                     

                                    

     

                                                                                        

                                                     



    updated_input_info = []

    inner_idx = 0

    if not fw_metadata.subclass_inp_meta:

                                                                              

        return inner_metadata.mutated_inp_runtime_indices

    assert len(fw_metadata.subclass_inp_meta) == len(fw_metadata.input_info)

    for outer_idx, inp_meta in enumerate(fw_metadata.subclass_inp_meta):

        if isinstance(inp_meta, PlainTensorMeta):

            assert outer_idx < len(fw_metadata.input_info)

            if inner_metadata is not None:

                assert inner_idx < len(inner_metadata.input_info)

                assert (

                    inner_metadata.input_info[inner_idx]

                    == fw_metadata.input_info[outer_idx]

                )

            updated_input_info.append(fw_metadata.input_info[outer_idx])

            inner_idx += 1

        else:

            assert inp_meta.original_subclass is not None

            for _ in range(inp_meta.arg_count):

                updated_input_info.append(fw_metadata.input_info[outer_idx])

                inner_idx += 1

    if inner_metadata is not None:

        assert len(inner_metadata.input_info) == len(updated_input_info)



    return [

        i

        for i, inp in enumerate(updated_input_info)

        if inp.mutation_type == MutationType.MUTATED_OUT_GRAPH

    ]

