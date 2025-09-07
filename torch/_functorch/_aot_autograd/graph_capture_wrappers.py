                          

"""
This module is responsible for transforming functions to be traced into a form
that is easier for the downstream infra (e.g. Autograd, FX, AOTAutograd analysis)
to handle.

It does so by:
1. functionalization (including RNG functionalzation)
2. creating a joint graph when required
3. transforming mutations into extra outputs
4. dispatching subclasses
"""



import warnings

from contextlib import AbstractContextManager, contextmanager, ExitStack, nullcontext

from dataclasses import dataclass

from typing import Any, Callable, cast, Optional, TypeVar, Union

from unittest.mock import patch



import torch

import torch.fx.traceback as fx_traceback

import torch.utils._pytree as pytree

from torch import Tensor

from torch._decomp.decompositions_for_rng import PhiloxStateTracker

from torch._guards import detect_fake_mode

from torch._prims_common import CUDARngStateHelper

from torch.fx.experimental.proxy_tensor import (

    _proxy_tensor_disable_update_tensor_tracker,

    maybe_disable_thunkify,

    maybe_enable_thunkify,

)

from torch.fx.experimental.symbolic_shapes import (

    guard_or_true,

    PropagateUnbackedSymInts,

    sym_eq,

)

from torch.nn.utils import stateless

from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from torch.utils._pytree import TreeSpec



from .. import config

from .collect_metadata_analysis import run_functionalized_fw_and_collect_metadata

from .descriptors import (

    AOTInput,

    AOTOutput,

    BackwardTokenAOTOutput,

    ForwardTokenAOTInput,

    ForwardTokenAOTOutput,

    GradAOTOutput,

    InputMutationAOTOutput,

    IntermediateBaseAOTOutput,

    PhiloxBackwardBaseOffsetAOTInput,

    PhiloxBackwardSeedAOTInput,

    PhiloxForwardBaseOffsetAOTInput,

    PhiloxForwardSeedAOTInput,

    PhiloxUpdatedBackwardOffsetAOTOutput,

    PhiloxUpdatedForwardOffsetAOTOutput,

)

from .functional_utils import (

    _check_if_mutation_can_be_in_graph,

    are_all_mutations_hidden_from_autograd,

    are_all_mutations_under_no_grad_or_inference_mode,

    from_fun,

    has_data_mutation,

    has_metadata_mutation,

    is_fun,

    sync_functional_tensor,

    to_fun,

    was_inductor_storage_resized,

)

from .logging_utils import setup_stacktrace_preservation_hooks

from .schemas import (

    AOTConfig,

    FxValue,

    JointTraceFn,

    MutationType,

    OutputType,

    PreppedForAutogradTraceFn,

    SubclassMeta,

    SubclassTracingInfo,

    TraceFn,

    ViewAndMutationMeta,

)

from .subclass_utils import (

    create_subclass_meta,

    remap_unwrapped_subclass_arg_indices,

    requires_subclass_dispatch,

    unwrap_tensor_subclasses,

    wrap_tensor_subclasses_maybe_joint,

)

from .utils import (

    call_and_expect_output_descs,

    maybe_to_fresh_input,

    simple_wraps,

    without_output_descs,

)





                                                                              

                                                                              

                                                                                   

def fn_input_mutations_to_outputs(

    fn: Callable,

    args_descs: list[AOTInput],

    meta: ViewAndMutationMeta,

    keep_data_input_mutations: bool,

) -> Any:

    @simple_wraps(fn)

    def inner_fn(*args):

        outs, outs_descs = call_and_expect_output_descs(fn, args)

        assert len(meta.output_info) == len(outs)

                                                                                                

                                                                                                                     

                                                                                        

        mutated_input_pairs = [

            (x, InputMutationAOTOutput(src))

            for (i, (x, src)) in enumerate(zip(args, args_descs))

            if i in meta.mutated_inp_runtime_indices

        ]

        if mutated_input_pairs:

            mutated_inputs_to_return, mutated_inputs_to_return_descs = zip(

                *mutated_input_pairs

            )

        else:

            mutated_inputs_to_return, mutated_inputs_to_return_descs = (), ()

        return (

            (*mutated_inputs_to_return, *outs),

            (*mutated_inputs_to_return_descs, *outs_descs),

        )



    return inner_fn





@contextmanager

def disable_autocast():

    with ExitStack() as stack:

        autocast_enabled_devices = torch._C._autocast_supported_devices()

        for device_type in autocast_enabled_devices:

            if hasattr(torch, device_type):

                stack.enter_context(torch.amp.autocast(device_type, enabled=False))

        yield





                                                                  

                                                              

                         

                               

                                          

                                                

                                                                                      

                                                               

                                       

                           

                         

                                            

                                                                              

                               

def fn_prepped_for_autograd(

    fn: TraceFn,

    args_descs: list[AOTInput],

    meta: ViewAndMutationMeta,

) -> PreppedForAutogradTraceFn:

    @simple_wraps(fn)

    def inner_fn(*args):

        args_maybe_cloned = [

            maybe_to_fresh_input(i, t, meta) for i, t in enumerate(args)

        ]



        outs, outs_descs = call_and_expect_output_descs(fn, args_maybe_cloned)

        assert isinstance(outs, (tuple, list))

        outs = list(outs)

        assert len(meta.output_info) == len(outs)



        mutated_input_pairs = [

            (x, InputMutationAOTOutput(src))

            for (i, (x, src)) in enumerate(zip(args_maybe_cloned, args_descs))

            if i in meta.mutated_inp_runtime_indices

        ]

        if mutated_input_pairs:

            mutated_inputs_to_return, mutated_inputs_to_return_descs = zip(

                *mutated_input_pairs

            )

        else:

            mutated_inputs_to_return, mutated_inputs_to_return_descs = (), ()



        intermediate_bases = []

        intermediate_bases_descs = []

        for o, info, o_desc in zip(outs, meta.output_info, outs_descs):

            if info.output_type == OutputType.alias_of_intermediate_save_as_output:

                assert isinstance(o, torch.Tensor), (

                    f"Expected tensor for intermediate base, got {type(o)}"

                )

                intermediate_bases.append(o._base)

                intermediate_bases_descs.append(IntermediateBaseAOTOutput(o_desc))



        assert meta.num_intermediate_bases == len(intermediate_bases)



                                                                                            

        fw_outs_to_return = *mutated_inputs_to_return, *outs, *intermediate_bases

        fw_outs_to_return_descs = (

            *mutated_inputs_to_return_descs,

            *outs_descs,

            *intermediate_bases_descs,

        )



                                                                                                       

        mutated_inputs_grad_mask = [

            meta.input_info[meta.mutated_inp_runtime_indices[i]].mutates_data

            and meta.input_info[meta.mutated_inp_runtime_indices[i]].requires_grad

            for (i, x) in enumerate(mutated_inputs_to_return)

        ]



                                                                                                       

                                                                                                                                    

                                          

        output_grad_mask = [

            meta.output_info[i].output_type

            in [

                OutputType.non_alias,

                OutputType.unsafe_view_alias,

                OutputType.custom_function_view,

            ]

                                                                          

                                                                                         

            and issubclass(meta.output_info[i].raw_type, Tensor)

            and meta.output_info[i].requires_grad

            for (i, x) in enumerate(outs)

        ]



        intermediate_base_grad_mask = [True for _ in range(len(intermediate_bases))]



        out_grad_mask = (

            mutated_inputs_grad_mask + output_grad_mask + intermediate_base_grad_mask

        )

        assert len(out_grad_mask) == len(fw_outs_to_return)



                                                                                                                   

                                                                                      

                                                                                     

                                                                 

                                                                                                                       

        for arg in args_maybe_cloned:

            if not isinstance(arg, Tensor):

                continue

            sync_functional_tensor(arg)



        return (fw_outs_to_return, out_grad_mask), (

            fw_outs_to_return_descs,

            out_grad_mask,

        )



    return inner_fn





@dataclass

class JointFnHandle:

    post_forward: Optional[Callable] = None





                                 

                                             

                                                   

                                                                     

                                                                                      

                                                           

                                                                                                 

                                                          

                                                                                                     

                                                                                                       

def create_joint(

    fn: Any,                             

    primals_descs: Optional[list[AOTInput]] = None,

    *,

    aot_config: AOTConfig,

) -> Any:                

    joint_fn_handle = JointFnHandle()



                  

                                                            

    @simple_wraps(fn)

    def inner_fn(

        primals: list[FxValue], tangents: list[FxValue]

    ) -> tuple[

        tuple[list[FxValue], list[Optional[Tensor]]],

        tuple[list[AOTOutput], list[Optional[AOTOutput]]],

    ]:

        outs_descs = None

        if primals_descs is None:

            outs, tangent_mask = fn(*primals)

            assert not pytree.tree_any(lambda x: isinstance(x, AOTOutput), tangent_mask)

        else:

            (outs, tangent_mask), (outs_descs, _) = call_and_expect_output_descs(

                fn, primals

            )



                                                            

        if joint_fn_handle and joint_fn_handle.post_forward:

            joint_fn_handle.post_forward(primals)



        assert len(tangent_mask) == len(outs)

        outs_to_grad = [

            o for needs_tangent, o in zip(tangent_mask, outs) if needs_tangent

        ]

        assert len(outs_to_grad) == len(tangents)



                                            

        grad_primals: list[torch.Tensor] = []

        inputs_needs_grads = []

                                                 

                                                                             

        for p in primals:

            if isinstance(p, Tensor) and p.requires_grad:

                inputs_needs_grads.append(True)

                assert isinstance(p, torch.Tensor)                                 

                grad_primals.append(p)

            else:

                inputs_needs_grads.append(False)



                                             

        needed_outs = []

        needed_tangents = []

        for out, tangent in zip(outs_to_grad, tangents):

            if isinstance(out, Tensor) and out.requires_grad:

                                                                                               

                                                                                              

                                                                                                   

                                                             

                                                                           

                                                        



                                                                                                      

                                                                                

                                                                                         

                assert isinstance(tangent, torch.Tensor), (

                    f"Expected tensor tangent, got {type(tangent)}"

                )

                needed_outs.append(

                    out

                    if guard_or_true(sym_eq(out.shape, tangent.shape))

                    else out.view(tangent.shape)

                )

                needed_tangents.append(tangent)



        setup_stacktrace_preservation_hooks([out.grad_fn for out in needed_outs])



        if config.functionalize_rng_ops:

            PhiloxStateTracker.mark_beginning_of_backward()

        backward_out: tuple[Tensor, ...] = ()

                                 

        if grad_primals:

            functional_tensor_mode = torch.utils._python_dispatch._detect_infra_mode(

                torch._C._TorchDispatchModeKey.FUNCTIONAL

            )

            if functional_tensor_mode is not None:

                                     

                                                                                        

                                                                 

                                                                                                           

                                                        

                                                                                                                          

                                                              

                                                                                                           

                functional_tensor_mode._tokens_forward_output = (

                    functional_tensor_mode._tokens

                )

                functional_tensor_mode._tokens = {}



            with (

                set_partitioner_tag_is_backward(),

                fx_traceback.preserve_node_meta(),

                ExitStack() as stack,

            ):

                backward_pass_autocast = torch._functorch.config.backward_pass_autocast

                if backward_pass_autocast == "same_as_forward":

                                                      

                    pass

                elif backward_pass_autocast == "off":

                    stack.enter_context(disable_autocast())

                else:

                                                                                         

                    stack.enter_context(disable_autocast())

                    assert isinstance(backward_pass_autocast, list)

                    for kwargs in backward_pass_autocast:

                        assert isinstance(kwargs, dict)

                        stack.enter_context(torch.amp.autocast(**kwargs))



                                                                                                               

                if aot_config.no_tangents:

                    assert len(needed_tangents) == 1 and needed_tangents[0].numel() == 1

                    backward_out = torch.autograd.grad(

                        needed_outs,

                        grad_primals,

                        allow_unused=True,

                    )

                else:

                    backward_out = torch.autograd.grad(

                        needed_outs,

                        grad_primals,

                        grad_outputs=needed_tangents,

                        allow_unused=True,

                    )

        backward_out_iter = iter(backward_out)

        final_outs = (

            outs,

            [next(backward_out_iter) if i else None for i in inputs_needs_grads],

        )

        if primals_descs is None:

            return final_outs                              

        assert outs_descs is not None

        return final_outs, (

            outs_descs,

            [

                                                                         

                                                        

                GradAOTOutput(desc) if i else None                          

                for i, desc in zip(inputs_needs_grads, primals_descs)

            ],

        )



    @simple_wraps(inner_fn)

    def inner_fn_with_anomaly(

        primals: list[FxValue], tangents: list[FxValue]

    ) -> tuple[

        tuple[list[FxValue], list[Optional[Tensor]]],

        tuple[list[AOTOutput], list[Optional[AOTOutput]]],

    ]:

        with fx_traceback.preserve_node_meta(), warnings.catch_warnings():

            warnings.filterwarnings("ignore", "Anomaly Detection has been enabled.")

            with torch.autograd.detect_anomaly(check_nan=False):

                return inner_fn(primals, tangents)



    inner_fn_with_anomaly.handle = joint_fn_handle                              



    return cast(JointTraceFn, inner_fn_with_anomaly)                               





def create_functionalized_rng_ops_wrapper(

    func, args, args_descs, trace_joint=True

) -> Any:

                                                                                     

                                                                           

                                                                             

               

    fake_mode_det = detect_fake_mode()

    fake_mode: AbstractContextManager[Any] = nullcontext()

    if fake_mode_det is not None:

        fake_mode = fake_mode_det



    def override_get_rng_state(device: Union[int, str, torch.device] = "cuda"):

        out = PhiloxStateTracker.get_state_as_tensor()

        return out



    def override_set_rng_state(x, device: Union[int, str, torch.device] = "cuda"):

        PhiloxStateTracker.set_state_from_tensor(x)



    def append_rng_offsets(outs, outs_descs):

        if trace_joint:

                                                                           

                                                                                                                 

            return (

                (

                    (*outs[0], PhiloxStateTracker.get_updated_fwd_offset()),

                    (*outs[1], PhiloxStateTracker.get_updated_bwd_offset()),

                ),

                (

                    (*outs_descs[0], PhiloxUpdatedForwardOffsetAOTOutput()),

                    (*outs_descs[1], PhiloxUpdatedBackwardOffsetAOTOutput()),

                ),

            )

        else:

                                                       

                                                                          

            return (

                (*outs, PhiloxStateTracker.get_updated_fwd_offset()),

                (*outs_descs, PhiloxUpdatedForwardOffsetAOTOutput()),

            )



    def traced_joint(

        primals, tangents, fwd_seed, fwd_base_offset, bwd_seed, bwd_base_offset

    ):

        with (

            patch("torch.cuda.get_rng_state", override_get_rng_state),

            patch("torch.cuda.set_rng_state", override_set_rng_state),

        ):

            return append_rng_offsets(*func(primals, tangents))



    def traced_forward(*primals_fwd_seed_fwd_base_offset):

                                                   

        with (

            patch("torch.cuda.get_rng_state", override_get_rng_state),

            patch("torch.cuda.set_rng_state", override_set_rng_state),

        ):

            return append_rng_offsets(*func(*primals_fwd_seed_fwd_base_offset[:-2]))



    if trace_joint:

                                                           

        fwd_seed, fwd_base_offset = CUDARngStateHelper.get_torch_state_as_tuple(

            fake_mode

        )

        bwd_seed, bwd_base_offset = CUDARngStateHelper.get_torch_state_as_tuple(

            fake_mode

        )

        PhiloxStateTracker.record_state(fwd_seed, fwd_base_offset, "forward")

        PhiloxStateTracker.record_state(bwd_seed, bwd_base_offset, "backward")

        return (

            traced_joint,

            (

                *args,

                fwd_seed,

                fwd_base_offset,

                bwd_seed,

                bwd_base_offset,

            ),

            (

                *args_descs,

                PhiloxForwardSeedAOTInput(),

                PhiloxForwardBaseOffsetAOTInput(),

                PhiloxBackwardSeedAOTInput(),

                PhiloxBackwardBaseOffsetAOTInput(),

            ),

        )

    else:

                                                           

        fwd_seed, fwd_base_offset = CUDARngStateHelper.get_torch_state_as_tuple(

            fake_mode

        )

        PhiloxStateTracker.record_state(fwd_seed, fwd_base_offset, "forward")

        return (

            traced_forward,

            (*args, fwd_seed, fwd_base_offset),

            (

                *args_descs,

                PhiloxForwardSeedAOTInput(),

                PhiloxForwardBaseOffsetAOTInput(),

            ),

        )





@contextmanager

def set_partitioner_tag(tag: str):

    meta_key = "partitioner_tag"

    assert fx_traceback.has_preserved_node_meta()



    original_val = fx_traceback.current_meta.get(meta_key, None)

    fx_traceback.current_meta[meta_key] = tag

    try:

        yield

    finally:

        fx_traceback.current_meta[meta_key] = original_val





def set_partitioner_tag_is_backward():

    return set_partitioner_tag("is_backward")





def set_partitioner_tag_must_be_in_backward():

    return set_partitioner_tag("must_be_in_backward")





def set_partitioner_tag_must_be_in_forward():

    return set_partitioner_tag("must_be_in_forward")





@dataclass

class MutationCounters:

    mc_data: int

    mc_storage: int

    mc_inductor_storage_resized: int





T = TypeVar("T")





def sc_visit(

    t, fn: Callable[[Tensor], T], reduce_fn: Callable[[T, T], T], accum_init: T

) -> T:

    if not is_traceable_wrapper_subclass(t):

        return fn(t)



    accum = accum_init



    def visit(e):

        if not is_traceable_wrapper_subclass(e):

            nonlocal accum

            accum = reduce_fn(accum, fn(e))

            return



        for a in e.__tensor_flatten__()[0]:

            visit(getattr(e, a))



    visit(t)

    return accum





def _get_mutation_counter(t) -> int:

    return sc_visit(

        t,

        lambda t: torch._functionalize_mutation_counter(t.elem),                              

        lambda l, r: max(l, r),

        -1,

    )





def _get_storage_changed_counter(t) -> int:

    return sc_visit(

        t,

        lambda t: torch._functionalize_storage_changed_counter(t.elem),                              

        lambda l, r: max(l, r),

        -1,

    )





def _get_inductor_storage_resized_counter(t) -> int:

    return sc_visit(

        t,

        lambda t: torch._functionalize_inductor_storage_resized_counter(t.elem),                              

        lambda l, r: max(l, r),

        -1,

    )





def _get_mutation_counters(t) -> MutationCounters:

    return MutationCounters(

        _get_mutation_counter(t),

        _get_storage_changed_counter(t),

        _get_inductor_storage_resized_counter(t),

    )





def apply_in_graph_mutations(

    input_info,

    inpt_old,

    inpt_new,

    f_inpt,

    input_idx,

    mcs: Optional[MutationCounters] = None,

    applied_mcs: Optional[MutationCounters] = None,

):

    assert input_info.mutation_type == MutationType.MUTATED_IN_GRAPH

                                                      

                                                                                         

                                                                                  

                                                                                   

                        

                                                                               

                                                                             

                                                                     

                                                                                            

                                                                          

                                                                                 

                                                   

                                                 

                                               

    if input_info.mutates_storage_metadata:

        if mcs is None or mcs.mc_storage > applied_mcs.mc_storage:                            

            with torch.no_grad():

                inpt_old.set_(inpt_new)



                                             

                                                                             

                                                  

                                                                   

                                                                            

                                                                              

                           

    if input_info.mutation_inductor_storage_resize:

        if (

            mcs is None

            or mcs.mc_inductor_storage_resized > applied_mcs.mc_inductor_storage_resized                            

        ):

                                                                                        

            from torch._subclasses.functional_tensor import FunctionalTensor



            assert isinstance(f_inpt, FunctionalTensor)

            old_storage_size = torch._functionalize_get_storage_size(                              

                f_inpt.elem, before=True

            )

            new_storage_size = torch._functionalize_get_storage_size(                              

                f_inpt.elem, before=False

            )

            if old_storage_size != new_storage_size:

                assert old_storage_size == 0 or new_storage_size == 0, f"""\
        Encosize during tracing on input {input_idx}. Old nbytes={old_storage_size}, new nbytes={new_storage_size}
        We oresizing on graph inputs as long as the input either starts or ends with a storage size of 0
        (thee for FSDP)"""

                torch.ops.inductor.resize_storage_bytes_(inpt_old, new_storage_size)

            if new_storage_size == 0:

                                                                                                 

                                                                     

                                                                                               

                                                   

                return



                                                                                 

                                                                                  

                                                                    

                                                                                                

                                              

    if inpt_old is inpt_new:

                                                                            

                                                                                         

        return

                                                        

                                                                              

                                                               



    if not input_info.mutates_data:

        return



    if mcs is not None and mcs.mc_data <= applied_mcs.mc_data:                            

        return



    if input_info.mutations_hidden_from_autograd:

                                                                         

                                                                              

        if inpt_old.is_inference():

            maybe_preserve_vc = nullcontext()

        else:

            maybe_preserve_vc = torch.autograd._unsafe_preserve_version_counter(

                inpt_old                            

            )

        with torch.no_grad(), maybe_preserve_vc:

            inpt_old.copy_(inpt_new)

    elif input_info.mutations_under_no_grad_or_inference_mode:

                                                                         

                                                                                  

                                                



        with torch.no_grad():

            inpt_old.copy_(inpt_new)

    else:

        inpt_old.copy_(inpt_new)





                                                                        

                                                      

                

                                            

                                                                           

                                                                                 

                                                                    

                                                                                           

                                                     

                                                             

                                                                                 

                                                                                 

def create_functionalized_fn(

    fn,

    args,

    args_descs,

    *,

    meta: ViewAndMutationMeta,

    aot_config: AOTConfig,

    trace_joint: bool,

    joint_fn_handle: Optional[JointFnHandle] = None,

) -> Any:

    primals_after_forward = None

    f_args_after_forward = None

    f_args_mutation_counters_after_forward: Optional[list[MutationCounters]] = None

    inputs_mutated_in_graph = [

        info.mutation_type == MutationType.MUTATED_IN_GRAPH for info in meta.input_info

    ]

    has_input_mutated_in_graph = any(inputs_mutated_in_graph)



    @simple_wraps(fn)

    def _functionalized_f_helper(

        *args: list[FxValue],

    ) -> tuple[tuple[list[FxValue], list[Tensor]], list[Optional[AOTOutput]]]:

        with maybe_enable_thunkify():

                                                                                   

            disable_above = torch._C._ExcludeDispatchKeyGuard(

                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)

            )



            with disable_above:

                                                                                

                                                                               

                                                                              

                                                                            

                                                      

                f_args = pytree.tree_map(to_fun, args)



                if trace_joint and has_input_mutated_in_graph and joint_fn_handle:

                                                                                    

                    def _post_forward(primals):

                        nonlocal primals_after_forward

                        primals_after_forward = pytree.tree_map(from_fun, primals)

                        nonlocal f_args_after_forward

                        f_args_after_forward = f_args[0]

                        nonlocal f_args_mutation_counters_after_forward

                        f_args_mutation_counters_after_forward = [

                            MutationCounters(-1, -1, -1)

                            if not inputs_mutated_in_graph[i]

                            else _get_mutation_counters(f_arg)

                            for i, f_arg in enumerate(f_args_after_forward)

                        ]



                    joint_fn_handle.post_forward = _post_forward



                               

                f_outs, f_outs_descs = call_and_expect_output_descs(fn, f_args)



            if trace_joint:

                                                                                                   

                                                                                                       

                                                                                                 

                                                                                                                         

                                                                                                                          

                                                                                                                    

                                                                                                                      

                                                                                                

                                                                                                                 

                                                                                                                      

                                                                                                        

                assert (

                    isinstance(args, tuple)

                    and len(args) == 2

                    and isinstance(args[0], (list, tuple))

                )

                                                                                                                 

                primals_before = args[0]

                primals_after = pytree.tree_map(from_fun, f_args[0])

                for idx, (f_inpt, before, after, inpt_info) in enumerate(

                    zip(f_args[0], primals_before, primals_after, meta.input_info)

                ):

                                                                                       

                    joint_mutates_data = has_data_mutation(f_inpt)



                    joint_mutates_metadata = has_metadata_mutation(

                        f_inpt, before, check_only_storage_mutation=False

                    )



                                                                       

                    if not inpt_info.mutates_metadata:

                        assert not joint_mutates_metadata, (

                            "Found a graph input that had its metadata mutated in the backward. This is not supported"

                        )



                                                                     

                    if not inpt_info.mutation_inductor_storage_resize:

                        assert not was_inductor_storage_resized(f_inpt), (

                            "Found a graph input that had storage resizing in the backward. This is not supported"

                        )



                                                                                                           

                                                                                     

                    if (

                        joint_mutates_data

                        and not inpt_info.mutates_data

                        and not inpt_info.mutates_storage_metadata

                    ):

                                                                                 

                                                                                                                          

                                                                                                             

                        with (

                            torch.fx.traceback.preserve_node_meta(),

                            set_partitioner_tag_must_be_in_backward(),

                        ):

                                                                                               

                            assert isinstance(before, torch.Tensor) and isinstance(

                                after, torch.Tensor

                            )

                            before.copy_(after)

                        meta.indices_of_inputs_that_requires_grad_with_mutations_in_bw.append(

                            idx

                        )

                                                                                        

                                                                                                                              

                                                                                                                 

                tangents_before = args[1]

                tangents_after = pytree.tree_map(from_fun, f_args[1])

                for f_inpt, before, after in zip(

                    f_args[1], tangents_before, tangents_after

                ):

                    assert not has_metadata_mutation(

                        f_inpt, before, check_only_storage_mutation=False

                    ), (

                        "Found an input to the backward that had metadata mutated during the backward pass. This is not supported"

                    )

                    if has_data_mutation(f_inpt):

                        can_be_in_graph = _check_if_mutation_can_be_in_graph(

                            keep_input_mutations=True,

                            mutates_data=True,

                            mutates_metadata=False,

                            mutations_hidden_from_autograd=are_all_mutations_hidden_from_autograd(

                                f_inpt

                            ),

                            mutations_under_no_grad_or_inference_mode=are_all_mutations_under_no_grad_or_inference_mode(

                                f_inpt

                            ),

                            mutates_storage_metadata=False,

                            mutation_inductor_storage_resize=was_inductor_storage_resized(

                                f_inpt

                            ),

                            requires_grad=f_inpt.requires_grad,

                        )

                        assert can_be_in_graph, (

                            "a backward input that had data mutated in an autograd-aware way. This is not supported"

                        )

                                                    

                        with torch.fx.traceback.preserve_node_meta():

                                                                                               

                            assert isinstance(before, torch.Tensor) and isinstance(

                                after, torch.Tensor

                            )

                            before.copy_(after)



            if aot_config.keep_inference_input_mutations:

                                                                                     

                                                                                                                                    

                                                                                                                

                                                                                                                           

                                                                                                                                 

                                                                                                  

                                                                                                                         

                                                                              

                                                            

                 

                                  

                                   

                                   

                                     

                                              

                                                

                 

                                                                                                                               

                                                                                       

                 

                                                                                           

                                                                                                                

                                                                                                                        

                                        



                                                                      

                                                                     

                                                                                    

                                                                                                   

                                                                                     

                                                    

                                                                                          

                                                       

                                                                           

                                                                                                 

                                                                                                

                                                                                                    

                             

                mcs_applied: list[MutationCounters] = [MutationCounters(0, 0, 0)] * len(

                    meta.input_info

                )

                if f_args_mutation_counters_after_forward is not None:

                    primals_before = args[0]

                    for idx, (f_inpt, before, after, inpt_info) in enumerate(

                        zip(

                            f_args_after_forward,                          

                            primals_before,                          

                            primals_after_forward,                          

                            meta.input_info,

                        )

                    ):

                        if inpt_info.mutation_type != MutationType.MUTATED_IN_GRAPH:

                            continue



                        mcs_after_forward = f_args_mutation_counters_after_forward[idx]

                        with (

                            torch.fx.traceback.preserve_node_meta(),

                            set_partitioner_tag_must_be_in_forward(),

                            _proxy_tensor_disable_update_tensor_tracker(),

                        ):

                            apply_in_graph_mutations(

                                inpt_info,

                                before,

                                after,

                                f_inpt,

                                idx,

                                mcs_after_forward,

                                mcs_applied[idx],

                            )

                            mcs_applied[idx] = mcs_after_forward



                for idx, (inpt_old, f_inpt) in enumerate(

                    zip(args, f_args) if not trace_joint else zip(args[0], f_args[0])                          

                ):

                    if not isinstance(f_inpt, torch.Tensor):

                        continue

                    assert is_fun(f_inpt)

                    inpt_new = from_fun(f_inpt)

                    if (

                        meta.input_info[idx].mutation_type

                        != MutationType.MUTATED_IN_GRAPH

                    ):

                        continue

                    mcs: Optional[MutationCounters] = None

                    if f_args_mutation_counters_after_forward is not None:

                                                                  

                                                                               

                        mcs = _get_mutation_counters(f_inpt)

                        if mcs == mcs_applied[idx]:

                                                                                    

                            continue



                    with (

                        torch.fx.traceback.preserve_node_meta(),

                        set_partitioner_tag_must_be_in_backward(),

                    ):

                        apply_in_graph_mutations(

                            meta.input_info[idx],

                            inpt_old,

                            inpt_new,

                            f_inpt,

                            idx,

                            mcs,

                            mcs_applied[idx],

                        )



                                                                                 

                                                                                   

                                                                           

                                   

                flat_outs, outs_spec = pytree.tree_flatten(f_outs)

                flat_outs = [from_fun(o) for o in flat_outs]

                num_outs = len(meta.output_info)



                for i in range(num_outs):

                    info = meta.output_info[i]

                    if info.output_type != OutputType.is_input:

                        continue



                    assert info.base_idx is not None

                    if (

                        meta.input_info[info.base_idx].mutation_type

                        == MutationType.MUTATED_IN_GRAPH

                    ):

                        fw_args = args[0] if trace_joint else args

                        flat_outs[i] = fw_args[info.base_idx]

                return pytree.tree_unflatten(flat_outs, outs_spec), f_outs_descs



            return pytree.tree_map(from_fun, f_outs), f_outs_descs



                                                                                          

                                                                                    

                                                                                                

    def joint_helper(primals, tangents):

        return _functionalized_f_helper(primals, tangents)



    helper = joint_helper if trace_joint else _functionalized_f_helper

    if config.functionalize_rng_ops:

                                                            

        helper, args, args_descs = create_functionalized_rng_ops_wrapper(

            helper, args, args_descs, trace_joint

        )



    return helper, args, args_descs





def handle_effect_tokens_fn(

    fn,

    args,

    args_descs: list[AOTInput],

    *,

    meta: ViewAndMutationMeta,

    trace_joint: bool,

) -> Any:

    num_tokens = len(meta.tokens)



    @simple_wraps(fn)

    def inner_fn(*args):

                                                                               

        disable_above = torch._C._ExcludeDispatchKeyGuard(

            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)

        )



        with disable_above:

                                                             

            if trace_joint:

                assert isinstance(args, tuple) and isinstance(args[0], (list, tuple))

                tokens = args[0][:num_tokens]

                assert all(token.numel() == 0 for token in tokens)

                args = (args[0][num_tokens:], *args[1:])

            else:

                tokens = args[:num_tokens]

                assert all(token.numel() == 0 for token in tokens)

                args = args[num_tokens:]



                                                                           

                                                                   

            functional_tensor_mode = torch.utils._python_dispatch._detect_infra_mode(

                torch._C._TorchDispatchModeKey.FUNCTIONAL

            )

            assert functional_tensor_mode is not None

            f_tokens = pytree.tree_map(to_fun, tokens)

            for i, k in enumerate(meta.tokens.keys()):

                functional_tensor_mode._tokens[k] = f_tokens[i]



                           

            outs, outs_descs = call_and_expect_output_descs(fn, args)



                                                

                                                         

        if trace_joint:

            assert len(outs) == 2

            assert len(functional_tensor_mode._tokens_forward_output) == num_tokens

            fwd_out_tokens = functional_tensor_mode._tokens_forward_output.values()



            bwd_out_tokens = functional_tensor_mode._tokens.values()



            f_fwd_out_tokens = [from_fun(t) for t in fwd_out_tokens]

            f_bwd_out_tokens = [from_fun(t) for t in bwd_out_tokens]

            f_fwd_out_tokens_descs = [

                ForwardTokenAOTOutput(i) for i in range(len(fwd_out_tokens))

            ]

            f_bwd_out_tokens_descs = [

                BackwardTokenAOTOutput(i) for i in range(len(bwd_out_tokens))

            ]



            meta.num_backward_tokens = len(bwd_out_tokens)

            return (

                ((*f_fwd_out_tokens, *outs[0]), (*outs[1], *f_bwd_out_tokens)),

                (

                    (*f_fwd_out_tokens_descs, *outs_descs[0]),

                    (*outs_descs[1], *f_bwd_out_tokens_descs),

                ),

            )



        out_tokens = [from_fun(t) for t in functional_tensor_mode._tokens.values()]

                                                             

        out_tokens_descs = [

            ForwardTokenAOTOutput(i)

            for i in range(len(functional_tensor_mode._tokens.values()))

        ]

        return ((*out_tokens, *outs), (*out_tokens_descs, *outs_descs))



                                           

                                                     

    additional_fwd_token_inputs = [torch.tensor([])] * num_tokens

    additional_fwd_token_inputs_descs = [

        ForwardTokenAOTInput(i) for i in range(num_tokens)

    ]



    if trace_joint:

        args = ([*additional_fwd_token_inputs, *args[0]], *args[1:])

        args_descs = (                            

            [*additional_fwd_token_inputs_descs, *args_descs[0]],                      

            *args_descs[1:],

        )

    else:

        args = [*additional_fwd_token_inputs, *args]

        args_descs = [*additional_fwd_token_inputs_descs, *args_descs]

    return inner_fn, args, args_descs





                                                                                                           

               

                                                                                                         

                                                                     

                                    

                                                                                        

                                                                                          

                                                        

                                                                                                            

                                                                                                 

def aot_dispatch_subclass(

    flat_fn_maybe_joint: Union[JointTraceFn, TraceFn],

    args: Union[list[FxValue], tuple[list[FxValue], list[FxValue]]],

    args_descs: Union[list[AOTInput], tuple[list[AOTInput], list[AOTInput]]],

    *,

    is_joint_structure: bool,

    meta: ViewAndMutationMeta,

    fw_only: Callable,

) -> SubclassTracingInfo:

                                                                 

    req_subclass_dispatch = requires_subclass_dispatch(args, meta)

    if not req_subclass_dispatch:

        return SubclassTracingInfo(

            plain_tensor_trace_fn=flat_fn_maybe_joint,

            plain_tensor_args=args,

            plain_tensor_args_descs=args_descs,

            maybe_subclass_meta=None,

        )



                                           



                                                                                                              

                                                                                                  

                                                                               

                                                                                              

                                                                                                          

    subclass_meta = SubclassMeta()



                                                                         

                                                      

    def inner_fn(fn, args, *, use_trace_joint: bool):

                                                                 

        all_args = wrap_tensor_subclasses_maybe_joint(

            args, is_joint_structure=use_trace_joint, meta=meta

        )



                                                                           

        wrapped_outs, wrapped_outs_descs = call_and_expect_output_descs(fn, all_args)



        if use_trace_joint:

                                                                       

                                                                                         

            nonlocal subclass_meta

            assert isinstance(wrapped_outs, tuple) and len(wrapped_outs) == 2, (

                wrapped_outs,

                wrapped_outs_descs,

            )

                                                                                

            grad_inputs = wrapped_outs[1]

            subclass_meta.grad_input_metas = create_subclass_meta(grad_inputs)



                                                                         

                                     

            forward_outs, forward_outs_descs = unwrap_tensor_subclasses(

                wrapped_outs[0], wrapped_outs_descs[0], append_symints=True

            )

                                     

            backward_outs, backward_outs_descs = unwrap_tensor_subclasses(

                wrapped_outs[1], wrapped_outs_descs[1], append_symints=True

            )

            return (

                (forward_outs, backward_outs),

                (forward_outs_descs, backward_outs_descs),

            )



                                                                     

        return unwrap_tensor_subclasses(

            wrapped_outs, wrapped_outs_descs, append_symints=True

        )



    def joint_fn(

        primals: list[FxValue], tangents: list[FxValue]

    ) -> tuple[

        tuple[list[FxValue], list[FxValue]], tuple[list[AOTOutput], list[AOTOutput]]

    ]:

        with maybe_enable_thunkify():

            return inner_fn(

                flat_fn_maybe_joint, (primals, tangents), use_trace_joint=True

            )



    def fw_fn(*primals: FxValue) -> tuple[list[FxValue], list[AOTOutput]]:

        with maybe_enable_thunkify():

            return inner_fn(flat_fn_maybe_joint, primals, use_trace_joint=False)



    def metadata_fn(*primals: FxValue) -> tuple[list[FxValue], list[AOTOutput]]:

        @simple_wraps(fw_only)

        def inner_fw_only(*args):

            return call_and_expect_output_descs(fw_only, args)



        return inner_fn(inner_fw_only, primals, use_trace_joint=False)



    if is_joint_structure:

                                                                        

        primals_unwrapped_pair = unwrap_tensor_subclasses(

            args[0],                          

            args_descs[0],                          

            append_symints=True,

        )

                                                                        

                                            

        tangents_unwrapped_pair = unwrap_tensor_subclasses(

            args[1],                          

            args_descs[1],                          

            append_symints=False,

        )



        args_unwrapped = (primals_unwrapped_pair[0], tangents_unwrapped_pair[0])

        args_descs_unwrapped = (primals_unwrapped_pair[1], tangents_unwrapped_pair[1])

    else:

        args_unwrapped, args_descs_unwrapped = unwrap_tensor_subclasses(                            

            args,                          

            args_descs,                          

            append_symints=True,

        )

    remapped_static_indices = remap_unwrapped_subclass_arg_indices(

        args, meta.static_input_indices

    )



    if is_joint_structure:

        primals_unwrapped = args_unwrapped[0]                            

        primals_unwrapped_descs = args_descs_unwrapped[0]                            

        fn_to_trace = joint_fn                            

    else:

        primals_unwrapped = args_unwrapped                            

        primals_unwrapped_descs = args_descs_unwrapped                            

        fn_to_trace = fw_fn                            



                                                         

                                            

                                                               

                                                                                  

                                                                

                                                                               

                                          

                                                 

                                                                                

                                                                             

                                                                            

                                                                            

                                        

                                                                                 

                                                                                        

                                              

                                                                            

    meta_updated = run_functionalized_fw_and_collect_metadata(

        without_output_descs(metadata_fn),

        flat_args_descs=primals_unwrapped_descs,

        static_input_indices=remapped_static_indices,

        keep_input_mutations=meta.keep_input_mutations,

        is_train=meta.is_train,

    )(*primals_unwrapped)



    subclass_meta.fw_metadata = meta_updated



    return SubclassTracingInfo(

        plain_tensor_trace_fn=fn_to_trace,

        plain_tensor_args=args_unwrapped,

        plain_tensor_args_descs=args_descs_unwrapped,

        maybe_subclass_meta=subclass_meta,

    )





def create_functional_call(

    mod, params_spec, params_len, store_orig_mod=False, strict_out_tuple=True

):

                                                                                  

                                                      



    @simple_wraps(mod)

    def functional_call(*args, **kwargs):

        flat_params = args[:params_len]

        if isinstance(params_spec, TreeSpec):

            params = pytree.tree_unflatten(flat_params, params_spec)

        else:

            assert isinstance(params_spec, list)

            params = dict(zip(params_spec, flat_params))

        with (

            stateless._reparametrize_module(mod, params),

            maybe_disable_thunkify(),

        ):

            if isinstance(mod, torch.fx.GraphModule):

                with fx_traceback.preserve_node_meta(), warnings.catch_warnings():

                    warnings.filterwarnings(

                        "ignore", "Anomaly Detection has been enabled."

                    )

                    with torch.autograd.detect_anomaly(check_nan=False):

                        fake_mode = detect_fake_mode()

                        assert fake_mode is not None

                        fake_mode.epoch += 1

                        out = PropagateUnbackedSymInts(mod).run(

                            *args[params_len:], **kwargs

                        )

            else:

                out = mod(*args[params_len:], **kwargs)



        if strict_out_tuple and not isinstance(out, (tuple, list)):

            raise RuntimeError(

                "Graph output must be a (). This is so that we can avoid "

                "pytree processing of the outputs. Please change the module to "

                "have tuple outputs or use aot_module instead."

            )

        return out



                                                                                  

                                                                     

                                                                                         

                                                                                       

                                                                      

    if store_orig_mod and not hasattr(functional_call, "_orig_mod"):

        functional_call._orig_mod = mod                              



    return functional_call

