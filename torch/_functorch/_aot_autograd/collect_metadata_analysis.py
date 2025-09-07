                          

"""
This module is one of the analysis modules - it takes as input a function or graph
and some preexisting properties, and returns some data that is useful for deciding
how to further proceed with compilation or construct runtime wrappers.

In particular, the analysis here constructs view and mutation metadata from running
a functionalized version of the graph under compilation.
"""



import collections

import contextlib

import logging

from typing import Callable, Optional



import torch

import torch.utils._pytree as pytree

from torch import Tensor

from torch._guards import detect_fake_mode

from torch._logging import getArtifactLogger

from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from torch._subclasses.meta_utils import safe_is_leaf

from torch.fx.experimental.symbolic_shapes import is_concrete_int

from torch.multiprocessing.reductions import StorageWeakRef

from torch.utils._python_dispatch import (

    is_traceable_wrapper_subclass,

    transform_subclass,

)



from .descriptors import (

    AOTInput,

    AOTOutput,

    InputMutationAOTOutput,

    IntermediateBaseAOTOutput,

    PlainAOTOutput,

    TangentAOTInput,

)

from .functional_utils import (

    are_all_mutations_hidden_from_autograd,

    are_all_mutations_under_no_grad_or_inference_mode,

    from_fun,

    has_data_mutation,

    has_metadata_mutation,

    MetadataKey,

    to_fun,

    was_inductor_storage_resized,

)

from .schemas import (

    FunctionalTensorMetadataEq,

    InputAliasInfo,

    MemoryFormatMeta,

    MutationType,

    OutputAliasInfo,

    OutputType,

    ViewAndMutationMeta,

)

from .subclass_utils import create_subclass_meta

from .utils import _get_autocast_states, KNOWN_TYPES, simple_wraps, strict_zip





zip = strict_zip



log = logging.getLogger(__name__)

static_input_logger = getArtifactLogger("torch._dynamo", "cudagraph_static_inputs")





                               

                                                                                         

                                                                                       

                               

                                                                                                  

                                                             





                                                                                  

                     

def coerce_tangent_and_suggest_memory_format(x: Tensor):

    updated = False

    if not isinstance(x, Tensor):

        return x, None, updated



    out = x.detach()



    is_subclass = is_traceable_wrapper_subclass(out)



    memory_format = MemoryFormatMeta.from_tensor(out)



    if memory_format.memory_format is not None:

        was = out

        out = out.contiguous(memory_format=memory_format.memory_format)

        updated = was is not out



                                                                                      

    out_memory_format = [memory_format] if is_subclass else memory_format



                                           

                                                                                     

                                                                                                  

                                                                                                  

                                                                                             

                                           

                                                                                                            

                                                                           

                                                                                          

                                                                                                                 

                                                                                                           

                                                                                

                                                             

                                                            

                                                               

                                                                                                      

                                                                                           

                                                                       

     

    if is_subclass and hasattr(out, "__coerce_tangent_metadata__"):

        out = out.__coerce_tangent_metadata__()                              



    if is_subclass:

        attrs = out.__tensor_flatten__()[0]



        for attr in attrs:

            elem = getattr(out, attr)

            (

                new_elem,

                new_elem_memory_format,

                elem_updated,

            ) = coerce_tangent_and_suggest_memory_format(elem)

            out_memory_format.append(new_elem_memory_format)

            if elem_updated:

                setattr(out, attr, new_elem)



    return out, out_memory_format, updated





                                                                      

                               

 

                                                                          

                                                                       

                                                                                

                                               

 

                                                                      

 

                                                               

                                                        

 

          

                                                                              

                                                                               

                                             

                                                                                         

                                      

def run_functionalized_fw_and_collect_metadata(

    f,

    *,

    flat_args_descs: list[AOTInput],

    keep_input_mutations: bool,

                                      

    is_train: bool = False,

                                                                  

    static_input_indices: Optional[list[int]] = None,

    pre_dispatch: bool = False,

                                                                              

                     

    is_export: bool = False,

) -> Callable[..., ViewAndMutationMeta]:

    memo: dict[Tensor, Tensor] = {}



    def _to_fun(t):

        if isinstance(t, Tensor):

            if t in memo:

                return memo[t]

            r = to_fun(t)

            memo[t] = r

            return r

        else:

            return t



    @simple_wraps(f)

    def inner(*flat_args):

                                                                                                                   

        assert all(isinstance(a, tuple(KNOWN_TYPES)) for a in flat_args)



        input_info: list[InputAliasInfo] = []

        output_info: list[OutputAliasInfo] = []



        prior_grad_enabled = torch.is_grad_enabled()

        prior_autocast_states = _get_autocast_states()



                                                                               

        disable_above = torch._C._ExcludeDispatchKeyGuard(

            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)

        )



                                                                                 

                                        

        mode = FunctionalTensorMode(_allow_token_discovery=True, export=is_export)

        suppress_pending = contextlib.nullcontext()

        fake_mode = detect_fake_mode()

        if fake_mode and (shape_env := fake_mode.shape_env):

            suppress_pending = shape_env.ignore_fresh_unbacked_symbols()

        with disable_above, mode, suppress_pending:

                                                                                                           

            flat_f_args = pytree.tree_map(_to_fun, flat_args)

            flat_f_args_descs = flat_args_descs

            flat_f_outs = f(*flat_f_args)



                                                                              

                                                                           

                      

            assert not pytree.tree_any(

                lambda x: isinstance(x, AOTOutput), flat_f_outs

            ), (

                f"{f} returned AOTOutput when it shouldn't. Did you remember to wrap the "

                "function with without_output_descs before passing it here?"

            )



                                                                      

                                                                            

                                   

            flat_f_outs_descs = [PlainAOTOutput(i) for i in range(len(flat_f_outs))]



                                                                       

                                                                        

                                                      

            if fake_mode:

                fake_mode.epoch += 1

                fake_mode.reset_nt_tensor_id_counter()



        if prior_autocast_states != _get_autocast_states():

            raise RuntimeError(

                "AOTAutograd does not support tracing graphs that mutate the autocast state. "

                "Dynamo will only insert autocast context managers (e.g. with torch.autocast(..)) into the graph, "

                "which will unwind all of their mutations to autocast state before the graph exits. "

                "If you encounter this error while using torch.compile, please file a bug."

            )



                                                                                                

                                                                                                                         

        for i, (arg, f_arg) in enumerate(zip(flat_args, flat_f_args)):

                                                                                              

                                                                                                   

                                                                                               

                                                                      

            mutates_data = has_data_mutation(f_arg)

            mutates_metadata = has_metadata_mutation(

                f_arg, arg, check_only_storage_mutation=False

            )

            if mutates_metadata and is_traceable_wrapper_subclass(arg):

                raise RuntimeError(

                    "Metadata mutations are currently not allowed on tensor subclasses"

                )

            mutates_storage_metadata = has_metadata_mutation(

                f_arg, arg, check_only_storage_mutation=True

            )

            mutations_hidden_from_autograd = are_all_mutations_hidden_from_autograd(

                f_arg

            )

            mutations_under_no_grad_or_inference_mode = (

                mutates_data

                and are_all_mutations_under_no_grad_or_inference_mode(f_arg)

            )

            mutation_inductor_storage_resize = was_inductor_storage_resized(f_arg)



            if mutates_storage_metadata:

                mutates_data = False



            requires_grad = isinstance(f_arg, torch.Tensor) and f_arg.requires_grad



            input_info.append(

                InputAliasInfo(

                    is_leaf=isinstance(arg, Tensor) and safe_is_leaf(arg),

                    mutates_data=mutates_data,

                    mutates_metadata=mutates_metadata,

                    mutations_hidden_from_autograd=mutations_hidden_from_autograd,

                    mutates_storage_metadata=mutates_storage_metadata,

                    mutations_under_no_grad_or_inference_mode=mutations_under_no_grad_or_inference_mode,

                    mutation_inductor_storage_resize=mutation_inductor_storage_resize,

                    requires_grad=requires_grad,

                    keep_input_mutations=keep_input_mutations,

                )

            )



                                                                                                                        

                                                                                                               

                                                                                                         

                                                                                                        



        inp_storage_refs = {

            StorageWeakRef(inpt.untyped_storage()): idx

            for idx, inpt in enumerate(flat_f_args)

            if isinstance(inpt, Tensor)

        }



                                                                                  

        inp_tensor_ids = {id(inpt) for inpt in flat_f_args if isinstance(inpt, Tensor)}

                                                                                                   

                                                                                                

                             

        out_tensor_ids = {id(o): i for i, o in enumerate(flat_f_outs)}



                                                         

        out_tensor_alias_counts: collections.defaultdict = collections.defaultdict(int)

                                                                            

                                                        

        num_aliased_tensors_that_are_multi_output_views: collections.defaultdict = (

            collections.defaultdict(int)

        )



        out_storage_to_metadata_key_to_tensors: collections.defaultdict[

            Optional[StorageWeakRef],

            collections.defaultdict[MetadataKey, set[torch.Tensor]],

        ] = collections.defaultdict(lambda: collections.defaultdict(set))



        curr_storage = None

        for o in flat_f_outs:

            if isinstance(o, torch.Tensor):

                curr_storage = StorageWeakRef(o.untyped_storage())

                out_tensor_alias_counts[curr_storage] += 1

                                                                                                                 

                                                                                       

                                                                                                                    

                 

                                                                                                    

                                                           

                                                                                                                  

                                                                                                              

                                                                       

                                                                                         

                                                                                                        

                                                                                              

                                                    

                                                                                                      

                                                                              

                 

                 

                                                                     

                           

                                             

                                                            

                                                               

                                                          

                                                                                                             

                                                                                     

                                                                                                                   

                                                                                                              

                                                                                                                          

                                                  

                                                                                                                           

                                                                                                      

                 

                                                                                                             

                                                                                                               

                                                                                                                            

                 

                                                                                               

                                                                                                               

                                                                                                             

                                                                                                              

                                                          

                                                                                                                 

                                                                                                            

                                                                                                  

                                                                                                            

                                                                                                     

                                                                                                                             

                                       

                 

                                                                                                                        

                                                                                

                                               

                                                                                                                      

                                                                                                                   

                                                                                                                      

                                                                                               

                                                                                                                         

                                                          

                                                    

                                                                              

                                                                                                                             

                                                    

                                                                                                                             

                                                                                                                   

                                                                                                              

                                       

                                                                                                          

                                                                                                              

                 

                                                   

                                                                                                                                  

                                                                                                                             

                                                         

                                                                                                                               

                                                                                                                               

                                                                                                                 

                                                                                                       

                                                                                             

                is_cur_tensor_multi_out_view = isinstance(

                    o, FunctionalTensor

                ) and torch._functionalize_is_multi_output_view(                              

                    o.elem

                )

                if is_cur_tensor_multi_out_view:

                    num_aliased_tensors_that_are_multi_output_views[curr_storage] += 1

                if o.requires_grad:

                    out_storage_to_metadata_key_to_tensors[curr_storage][

                        MetadataKey.make(o)

                    ].add(o)



                                                                                                

        intermediate_base_tensor_id_to_output_idx: dict[int, int] = {}

        intermediate_bases: list[torch.Tensor] = []

        intermediate_bases_descs: list[AOTInput] = []

                                            

                                                                                                                   

         

                   

                                             

                                                                         

         

                                                                                                      

                                                                                       

                                                           

         

                              

         

                                                                                       

                                                                                       

                                   

         

                        

         

                                                                                                                              

                                                                                                                          

                                                                                                             

                                                                                                                             

                                                       

        for o, desc in zip(flat_f_outs, flat_f_outs_descs):

            functional_tensor_storage_changed = isinstance(

                o, FunctionalTensor

            ) and torch._functionalize_was_storage_changed(                              

                o.elem

            )

            curr_storage = (

                None

                if not isinstance(o, torch.Tensor)

                else StorageWeakRef(o.untyped_storage())

            )

            outs_with_identical_metadata_that_require_grad = (

                []

                if not isinstance(o, Tensor)

                else [

                    curr

                    for curr in out_storage_to_metadata_key_to_tensors[curr_storage][

                        MetadataKey.make(o)

                    ]

                    if o is not curr

                ]

            )



                                                               

                                                                                            

                                                                                            

                                                                                           

                                     

            grad_fn = None

            if isinstance(o, Tensor):

                with FunctionalTensorMode():

                    grad_fn = o.grad_fn



            is_result_of_custom_autograd_fn = False

                                                                                            

                          

            if type(grad_fn).__name__ == "CppFunction":

                is_result_of_custom_autograd_fn = True

            if isinstance(grad_fn, torch.autograd.function.BackwardCFunction):

                is_result_of_custom_autograd_fn = True



            if not isinstance(o, Tensor):

                output_type = OutputType.non_alias

                base_idx = None

            elif (

                curr_storage in inp_storage_refs

                and grad_fn is not None

                and is_result_of_custom_autograd_fn

            ):

                output_type = OutputType.custom_function_view

                base_idx = None

            elif (

                curr_storage in inp_storage_refs

                and not functional_tensor_storage_changed

            ):

                base_idx = inp_storage_refs[curr_storage]

                is_input_tensor = id(o) in inp_tensor_ids

                num_aliased_outs = out_tensor_alias_counts[curr_storage]

                num_multi_output_view_outs = (

                    num_aliased_tensors_that_are_multi_output_views[curr_storage]

                )

                num_aliased_outs_that_are_not_multi_output_views = (

                    num_aliased_outs - num_multi_output_view_outs

                )

                if (

                    grad_fn is not None

                    and num_aliased_outs_that_are_not_multi_output_views == 0

                ):

                                                                                                                         

                                           

                               

                                                  

                                                                                                         

                                                                                                    

                                                                               

                                                                                         

                                                                                        

                                                                  

                    log.debug(

                        "Encountered AOTAutograd case: differentiable outputs that \
alias each other from a multi-output view call"

                    )

                    output_type = OutputType.non_alias

                elif is_input_tensor:

                    output_type = OutputType.is_input

                else:

                    output_type = OutputType.alias_of_input

            elif functional_tensor_storage_changed and id(o) in inp_tensor_ids:

                                                                                         

                                                                                                

                assert curr_storage is not None

                base_idx = inp_storage_refs[curr_storage]

                output_type = OutputType.is_input



                                                                         

                                                                     

                                                                                

            elif o._base is not None and o.requires_grad and o._base.requires_grad:

                num_aliased_outs = out_tensor_alias_counts[curr_storage]

                num_multi_output_view_outs = (

                    num_aliased_tensors_that_are_multi_output_views[curr_storage]

                )

                num_aliased_outs_that_are_not_multi_output_views = (

                    num_aliased_outs - num_multi_output_view_outs

                )

                                                                                                                 

                if (

                    out_tensor_alias_counts[curr_storage] == 1

                    or num_aliased_outs_that_are_not_multi_output_views <= 1

                ):

                                                            

                                                                                 

                                                                                     

                                                                                       

                                         

                                                                                                         

                                                          

                                                                                              

                                                                                                               

                                                                                                                  

                                                                                                 

                                                                                               

                    if (

                        out_tensor_alias_counts[curr_storage] != 1

                        and num_aliased_outs_that_are_not_multi_output_views <= 1

                    ):

                        log.debug(

                            "Encountered AOTAutograd case: differentiable outputs that alias each other \
from a multi-output view call"

                        )

                    output_type = OutputType.unsafe_view_alias

                    base_idx = None

                else:

                                                                      

                    maybe_existing_out_idx = out_tensor_ids.get(id(o._base), None)

                    if maybe_existing_out_idx is not None:

                                                                                                                  

                                                       

                        output_type = (

                            OutputType.alias_of_intermediate_base_is_user_output

                        )

                        base_idx = maybe_existing_out_idx

                    else:

                                                                                                    

                        maybe_existing_base_output_idx = (

                            intermediate_base_tensor_id_to_output_idx.get(

                                id(o._base), None

                            )

                        )

                        if maybe_existing_base_output_idx is not None:

                            output_type = OutputType.alias_of_intermediate

                            base_idx = maybe_existing_base_output_idx

                        else:

                                                                                                                 

                            new_out_idx = len(intermediate_bases)

                            base_idx = new_out_idx

                                                                                      

                                                                                                                      

                            output_type = (

                                OutputType.alias_of_intermediate_save_as_output

                            )

                            intermediate_base_tensor_id_to_output_idx[id(o._base)] = (

                                new_out_idx

                            )

                            intermediate_bases.append(o._base)

                                                                             

                                                          

                                                                  

                                                                 

                                                                  

                            intermediate_bases_descs.append(

                                TangentAOTInput(IntermediateBaseAOTOutput(desc))

                            )

            elif (

                                                                                     

                                                                                                           

                out_tensor_alias_counts[curr_storage] > 1

                and len(outs_with_identical_metadata_that_require_grad) > 0

                and not o.requires_grad

            ):

                                                                                                     

                                                                             

                out_alias = outs_with_identical_metadata_that_require_grad[0]

                existing_out_idx = out_tensor_ids[id(out_alias)]

                output_type = OutputType.alias_of_intermediate_base_is_user_output

                base_idx = existing_out_idx

            else:

                output_type = OutputType.non_alias

                base_idx = None



            if isinstance(o, torch.Tensor):

                dynamic_dims = {

                    i for i, s in enumerate(o.shape) if not is_concrete_int(s)

                }

            else:

                dynamic_dims = None



                                                       

             

                                                                               

                                            

             

                                                                                 

                      

            functional_tensor = None

            if (

                                                     

                                               

                                                                  

                                                                     

                 

                                                                             

                                                                   

                 

                                                                           

                                                 

                output_type

                in (

                    OutputType.alias_of_intermediate,

                    OutputType.alias_of_intermediate_save_as_output,

                    OutputType.alias_of_intermediate_base_is_user_output,

                )

            ) or (

                                                                               

                                                                     

                 

                                                                              

                                                                                 

                                                                                  

                                                                              

                          

                output_type == OutputType.alias_of_input

                and base_idx is not None

                and not input_info[base_idx].mutates_metadata

            ):

                if isinstance(o, FunctionalTensor):

                    functional_tensor = FunctionalTensorMetadataEq(o.elem)



            out_info = OutputAliasInfo(

                output_type=output_type,

                raw_type=type(o),

                base_idx=base_idx,

                dynamic_dims=dynamic_dims,

                requires_grad=isinstance(o, torch.Tensor) and o.requires_grad,

                functional_tensor=functional_tensor,

            )

            output_info.append(out_info)



                                                                          

        def view_avoid_dupes_with_primals(t):

            if isinstance(t, Tensor) and is_traceable_wrapper_subclass(t):

                return transform_subclass(

                    t, lambda _, inner_t: view_avoid_dupes_with_primals(inner_t)

                )

            if isinstance(t, Tensor):

                return t.view(t.shape)

            return t



                                                                                                           

                                                                                                                                 

                                                                              

        def _plain_fake_tensor_like_subclass(x):

            with detect_fake_mode():

                return torch.empty(

                    x.shape, dtype=x.dtype, device=x.device, layout=x.layout

                )



        def _is_subclass_mutated_input_tangent_always_subclass(inp):

            return (

                isinstance(inp, torch.nested._internal.nested_tensor.NestedTensor)

                or torch._functorch.config.disable_guess_zero_tangent_for_mutated_input_subclass

            )



        f_input_tangents_pairs = [

                                                                         

                                                                                               

                                                          

                                                                                                     

                                                                                                  

                                                                            

                      

                        

                            

                               

                         

                                   

                                                                            

                                                                                                         

             

                                                                                                                           

                                                                            

                      

                           

                            

                            

                                                

                                             

                                      

             

                                                                                                                            

                                                                                                         

                                                                          

            (

                (

                    _plain_fake_tensor_like_subclass(inp)

                    if is_traceable_wrapper_subclass(inp)

                    and not _is_subclass_mutated_input_tangent_always_subclass(inp)

                    else inp

                ),

                TangentAOTInput(InputMutationAOTOutput(inp_desc)),

            )

            for inp, inp_desc, info in zip(flat_f_args, flat_f_args_descs, input_info)

            if info.mutation_type == MutationType.MUTATED_OUT_GRAPH

            and info.mutates_data

            and info.requires_grad

        ]

        f_input_tangents, f_input_tangents_descs = (

            [x[0] for x in f_input_tangents_pairs],

            [x[1] for x in f_input_tangents_pairs],

        )



        f_output_tangents_pairs = [

            (o, TangentAOTInput(desc))

            for o, info, desc in zip(flat_f_outs, output_info, flat_f_outs_descs)

            if info.output_type

            in [

                OutputType.non_alias,

                OutputType.unsafe_view_alias,

                OutputType.custom_function_view,

            ]

            and issubclass(info.raw_type, torch.Tensor)

            and info.requires_grad

        ]

        f_output_tangents, f_output_tangents_descs = (

            [x[0] for x in f_output_tangents_pairs],

            [x[1] for x in f_output_tangents_pairs],

        )



                                                                    

        f_tangents = f_input_tangents + f_output_tangents + intermediate_bases

        f_tangents_descs = (

            f_input_tangents_descs + f_output_tangents_descs + intermediate_bases_descs

        )



                                                              

        traced_tangents = pytree.tree_map(from_fun, f_tangents)

        traced_tangents = pytree.tree_map(

            view_avoid_dupes_with_primals, traced_tangents

        )

        traced_tangents = [

            coerce_tangent_and_suggest_memory_format(tt)[0]

            for i, tt in enumerate(traced_tangents)

        ]

                                                                  

                                                                                    

        traced_tangents_descs = f_tangents_descs



        nonlocal static_input_indices

        static_input_indices = static_input_indices or []

        if torch._dynamo.compiled_autograd.in_compiled_autograd_region:

            passed_indices = set(static_input_indices)

            static_input_indices = [

                i

                for i, arg in enumerate(flat_args)

                if (isinstance(arg, torch.nn.Parameter) or i in passed_indices)

            ]



        static_input_logger.debug(

            "static input indices metadata analysis: %s", static_input_indices

        )



        f_mutated_inputs = [

            inp

            for inp, info in zip(flat_f_args, input_info)

            if info.mutation_type == MutationType.MUTATED_OUT_GRAPH

        ]

        f_metadata_mutated_inputs = [

            inp for inp, info in zip(flat_f_args, input_info) if info.mutates_metadata

        ]

                                                                                                           

                                                                                                 

                                                                                      

                                                                                            

                                                                                              

                                                                                               

                                    

        f_fw_graph_outs = list(flat_f_outs)

        if is_train or not keep_input_mutations:

            f_fw_graph_outs = f_mutated_inputs + f_fw_graph_outs

        else:

                                                       

                                                                   

            f_fw_graph_outs = f_metadata_mutated_inputs + f_fw_graph_outs

        if is_train:

            f_fw_graph_outs = f_fw_graph_outs + intermediate_bases

        fw_graph_outs = pytree.tree_map(from_fun, f_fw_graph_outs)



        grad_enabled_mutation = None

        if torch.is_grad_enabled() != prior_grad_enabled:

            grad_enabled_mutation = torch.is_grad_enabled()

            torch.set_grad_enabled(

                prior_grad_enabled

            )                                            

            log.debug(

                (

                    "grad_mode mutation encountered in graph. "

                    "Will emit mutation epilogue, to set grad_mode=%s"

                ),

                grad_enabled_mutation,

            )



        metadata = ViewAndMutationMeta(

            input_info=input_info,

            output_info=output_info,

            num_intermediate_bases=len(intermediate_bases),

            keep_input_mutations=keep_input_mutations,

            traced_tangents=traced_tangents,

            traced_tangents_descs=traced_tangents_descs,

            subclass_inp_meta=create_subclass_meta(flat_args),

            subclass_fw_graph_out_meta=create_subclass_meta(fw_graph_outs),

            subclass_tangent_meta=create_subclass_meta(

                traced_tangents, count_symints=False, with_memory_format=True

            ),

            is_train=is_train,

            grad_enabled_mutation=grad_enabled_mutation,

            static_input_indices=static_input_indices,

            tokens=mode._tokens,

        )

        return metadata



    return inner

