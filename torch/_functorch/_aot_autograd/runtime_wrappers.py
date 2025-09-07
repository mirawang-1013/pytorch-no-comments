                          

"""
This module defines runtime wrappers, which, based on previous analysis attempts to:
1. process the inputs and outputs
2. apply mutations
3. handle functionalized randomness
4. deduplicate inputs and consolidate views into their bases (see input_output_analysis)
"""



import builtins

import collections

import contextlib

import copy

import itertools

import pprint

from contextlib import AbstractContextManager, nullcontext

from dataclasses import dataclass, field

from functools import wraps

from typing import Any, Callable, Optional, TYPE_CHECKING, Union





if TYPE_CHECKING:

    from collections.abc import Sequence



import torch

import torch.fx as fx

import torch.utils.dlpack

from torch import Tensor

from torch._dynamo import config as dynamo_config

from torch._dynamo.callback import callback_handler, CallbackTrigger

from torch._dynamo.utils import CompileEventLogger, dynamo_timed, get_metrics_context

from torch._guards import (

    compile_context,

    CompileContext,

    detect_fake_mode,

    DuplicateInputs,

    tracing,

    TracingContext,

)

from torch._prims_common import CUDARngStateHelper

from torch._subclasses import FakeTensor

from torch.fx.experimental._backward_state import BackwardState

from torch.multiprocessing.reductions import StorageWeakRef

from torch.utils._python_dispatch import is_traceable_wrapper_subclass



from .. import config

from .collect_metadata_analysis import run_functionalized_fw_and_collect_metadata

from .descriptors import (

    AOTInput,

    AOTOutput,

    DummyAOTInput,

    MetadataMutationAOTOutput,

    SyntheticBaseAOTInput,

    ViewBaseAOTInput,

)

from .functional_utils import gen_alias_from_base

from .graph_capture_wrappers import aot_dispatch_subclass

from .input_output_analysis import (

    compute_overlapping_inputs,

    create_synthetic_base_metadata,

    remove_dupe_metadata,

)

from .logging_utils import describe_input, format_guard_bug_msg, track_graph_compiling

from .schemas import (

    AOTConfig,

    CompilerWrapper,

    FxValue,

    InductorWrapper,

    InputAliasInfo,

    MemoryFormatMeta,

    MutationType,

    OutputType,

    PlainTensorMeta,

    SubclassCreationMeta,

    SubclassMeta,

    TensorAlias,

    TraceFn,

    ViewAndMutationMeta,

)

from .subclass_utils import (

    requires_subclass_dispatch,

    runtime_unwrap_tensor_subclasses,

    wrap_tensor_subclasses,

)

from .utils import (

    call_and_expect_output_descs,

    call_func_at_runtime_with_args,

    make_boxed_func,

    partial_flatten_asdict,

    simple_wraps,

    strict_zip,

    without_output_descs,

)





zip = strict_zip





                                                                                                        

                                                

 

                                                                                                  

                                                                                          

                                                                                          

                                                                                                     

                                                                                        

@dataclass

class RuntimeWrapper(CompilerWrapper):

    indices_of_inps_to_detach: list[int]

    trace_joint: bool

    disable_amp: bool



    def post_compile(

        self,

        compiled_fn,

        aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        return _create_runtime_wrapper(

            compiled_fn,

            runtime_metadata=runtime_metadata,

            indices_of_inps_to_detach=self.indices_of_inps_to_detach,

            trace_joint=self.trace_joint,

            keep_input_mutations=aot_config.keep_inference_input_mutations,

            disable_amp=self.disable_amp,

        )





class NoopAliasHandler:

    def __init__(self, info, runtime_metadata, trace_joint):

        pass



    def __call__(self, orig_inputs, fw_outs, out):

        return out





def _unwrap_tensoralias(x):

    assert isinstance(x, TensorAlias)

    return x.alias





def _identity(x):

    return x





class AliasOfInputHandler:

    def __init__(self, info, runtime_metadata, trace_joint):

        self.base_idx = info.base_idx

        self.unwrap_out = _unwrap_tensoralias if trace_joint else _identity

        self.requires_grad = info.requires_grad

        self.functional_tensor = info.functional_tensor

        self.replay_views = config.view_replay_for_aliased_outputs



    def __call__(self, orig_inputs, fw_outs, out):

        aliased_base_tensor = orig_inputs[self.base_idx]

        return gen_alias_from_base(

            aliased_base_tensor,

            self.unwrap_out(out),

            self.requires_grad,

            self.functional_tensor,

            replay_views=self.replay_views,

        )





class IsInputHandler:

    def __init__(self, info, runtime_metadata, trace_joint):

        self.base_idx = info.base_idx

        self.unwrap_out = _unwrap_tensoralias if trace_joint else _identity



    def __call__(self, orig_inputs, fw_outs, out):

        aliased_base_tensor = orig_inputs[self.base_idx]

        return aliased_base_tensor





class AliasOfIntermediateHandler:

    def __init__(self, info, runtime_metadata, trace_joint):

        self._unwrap_aliased_base_tensor = _identity

        if info.output_type in (

            OutputType.alias_of_intermediate,

            OutputType.alias_of_intermediate_save_as_output,

        ):

            num_user_outputs = len(runtime_metadata.output_info)

            self.base_idx = info.base_idx + num_user_outputs

        else:

            self.base_idx = info.base_idx

            if self.base_idx in runtime_metadata.aliased_out_indices:

                self._unwrap_aliased_base_tensor = _unwrap_tensoralias



        self.unwrap_out = _unwrap_tensoralias if trace_joint else _identity

        self.requires_grad = info.requires_grad

        self.functional_tensor = info.functional_tensor

        self.replay_views = config.view_replay_for_aliased_outputs



    def __call__(self, orig_inputs, fw_outs, out):

        aliased_base_tensor = fw_outs[self.base_idx]

        return gen_alias_from_base(

            self._unwrap_aliased_base_tensor(aliased_base_tensor),

            self.unwrap_out(out),

            self.requires_grad,

            self.functional_tensor,

            replay_views=self.replay_views,

        )





_HANDLER_MAP = {

    OutputType.non_alias: NoopAliasHandler,

    OutputType.unsafe_view_alias: NoopAliasHandler,

    OutputType.custom_function_view: NoopAliasHandler,

    OutputType.alias_of_input: AliasOfInputHandler,

    OutputType.is_input: IsInputHandler,

    OutputType.alias_of_intermediate: AliasOfIntermediateHandler,

    OutputType.alias_of_intermediate_save_as_output: AliasOfIntermediateHandler,

    OutputType.alias_of_intermediate_base_is_user_output: AliasOfIntermediateHandler,

}





def make_output_handler(info, runtime_metadata, trace_joint):

    handler_type = _HANDLER_MAP[info.output_type]

    return handler_type(info, runtime_metadata, trace_joint)





                                                       

def maybe_mark_dynamic_helper(t: torch.Tensor, dims: set[int]):

    if hasattr(t, "_dynamo_weak_dynamic_indices"):

        t._dynamo_weak_dynamic_indices |= dims

    else:

        t._dynamo_weak_dynamic_indices = dims.copy()                              





def _should_disable_saved_tensors_hooks():

                                                                    

    if torch._dynamo.compiled_autograd.in_compiled_autograd_region:

        return False



    get_hooks = torch._functorch._aot_autograd.utils.top_saved_tensors_hooks

    are_inline_hooks = (

        torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable

    )



    hooks = get_hooks()

    if are_inline_hooks(hooks):

        return True



    return False





def _create_runtime_wrapper(

    compiled_fn,

    *,

    runtime_metadata: ViewAndMutationMeta,

    indices_of_inps_to_detach: list[int],

    trace_joint: bool,

    keep_input_mutations: bool,

    disable_amp: bool,

):

    if not getattr(compiled_fn, "_boxed_call", False):

        compiled_fn = make_boxed_func(compiled_fn)



                                                                  

                                                                                                                                 

                                                                                      

                                                                                          

     

                                                                                                        

                                                                                                                       

                                                                                     

                                                                                                                                

                                                                                                                                

                                                                                                           

    epilogue_args_idx = []

    epilogue_args_idx.extend(runtime_metadata.mutated_inp_runtime_indices)

    for info in runtime_metadata.output_info:

        if (

            info.output_type == OutputType.alias_of_input

            or info.output_type == OutputType.is_input

        ):

            assert isinstance(info.base_idx, int)

            epilogue_args_idx.append(info.base_idx)



    if config.unlift_effect_tokens:

        assert len(runtime_metadata.tokens) == 0



    if runtime_metadata.num_outputs_aliased > 0:

        output_handlers = tuple(

            make_output_handler(info, runtime_metadata, trace_joint)

            for info in runtime_metadata.output_info

        )



    def record_runtime_wrapper_prologue_enter() -> Optional[

        AbstractContextManager[None]

    ]:

        if (

            torch.autograd.profiler._is_profiler_enabled

            and dynamo_config.record_runtime_overhead

        ):

            cm = torch._C._profiler._RecordFunctionFast(

                "AOTDispatcher Runtime Wrapper Prologue"

            )

            cm.__enter__()

            return cm

        return None



    def record_runtime_wrapper_prologue_exit(

        cm: Optional[AbstractContextManager[None]],

    ) -> None:

        if cm is not None:

            cm.__exit__(None, None, None)



    def runtime_wrapper(args: list[Any]):

                                             

        cm = record_runtime_wrapper_prologue_enter()



                                                                                     

        orig_inputs = {i: args[i] for i in epilogue_args_idx}



        if keep_input_mutations:

            mutated_args = (

                args[i]

                for i in runtime_metadata.mutated_graph_handled_indices_seen_by_autograd

            )

            torch.autograd.graph.increment_version(mutated_args)



        if trace_joint:

            args_ = list(args)

                                                                   

            for idx in indices_of_inps_to_detach:

                if isinstance(args_[idx], torch.Tensor):

                    args_[idx] = args_[idx].detach()



                                                                                            

                                                                                                     

                                                                                            

            with (

                torch.autograd._force_original_view_tracking(True),

                torch.enable_grad(),

            ):

                record_runtime_wrapper_prologue_exit(cm)

                all_outs = call_func_at_runtime_with_args(

                    compiled_fn, args_, disable_amp=disable_amp, steal_args=True

                )

        else:

                                                                         

                                                                                    

                                                                     

                                                                                                       

                                                                                

            grad_enabled = torch.is_grad_enabled()

            try:

                if grad_enabled:

                    torch._C._set_grad_enabled(False)

                record_runtime_wrapper_prologue_exit(cm)

                all_outs = call_func_at_runtime_with_args(

                    compiled_fn, args, disable_amp=disable_amp, steal_args=True

                )

            finally:

                if grad_enabled:

                    torch._C._set_grad_enabled(True)

        del args



        num_mutated_runtime_inps = runtime_metadata.num_mutated_inp_runtime_indices

        num_intermediate_bases = runtime_metadata.num_intermediate_bases



        assert (

            len(all_outs)

            == num_mutated_runtime_inps

            + runtime_metadata.num_outputs

            + num_intermediate_bases

        )



                                                                                

        num_mutations_to_apply = runtime_metadata.num_mutated_inp_runtime_indices

        if num_mutations_to_apply > 0:

            updated_inputs = all_outs[:num_mutations_to_apply]

            fw_outs = all_outs[num_mutations_to_apply:]



            for i, inpt_idx in enumerate(runtime_metadata.mutated_inp_runtime_indices):

                meta = runtime_metadata.input_info[inpt_idx]

                if not meta.mutates_data and not meta.mutates_metadata:

                    continue

                original_inpt = orig_inputs[inpt_idx]

                updated_inpt = updated_inputs[i]

                if meta.mutates_storage_metadata:

                                                                      

                                                                                    

                                                                               

                                                                               

                                                                    

                                                                                   

                                                                                      

                                                                        

                                                                    

                                                                                

                                                                  

                    if trace_joint:

                        assert isinstance(updated_inpt, TensorAlias)

                        updated_inpt = updated_inpt.alias

                    with torch.no_grad():

                        original_inpt.set_(updated_inpt)

                    continue

                if meta.mutates_metadata and not meta.mutates_data:

                    if trace_joint:

                        assert isinstance(updated_inpt, TensorAlias)

                        updated_inpt = updated_inpt.alias

                                                                                               

                                                                      

                    original_inpt.as_strided_(

                        updated_inpt.size(),

                        updated_inpt.stride(),

                        updated_inpt.storage_offset(),

                    )

                else:

                    if meta.mutates_data and meta.mutates_metadata:

                        original_inpt.as_strided_(

                            updated_inpt.size(),

                            updated_inpt.stride(),

                            updated_inpt.storage_offset(),

                        )

                    else:

                        assert meta.mutates_data

                    if meta.is_leaf and original_inpt.requires_grad:

                                                                 

                                     

                                                  

                                            

                                                                                       

                                                                

                                                                                   

                                                                  

                                                                                                 

                                                                                                        

                                                                                

                                                                                                             

                        original_inpt.detach().copy_(updated_inpt)

                    else:

                        original_inpt.copy_(updated_inpt)

        else:

            fw_outs = all_outs



                                                                                        

                         

        if runtime_metadata.num_outputs_aliased > 0:

                                                                                                              

            expect_num_outputs = (

                len(output_handlers) + runtime_metadata.num_intermediate_bases

            )

            assert len(fw_outs) == expect_num_outputs

            ret_outs = [

                handler(orig_inputs, fw_outs, out)

                for out, handler in builtins.zip(fw_outs, output_handlers)

            ]

        else:

            ret_outs = fw_outs



        if runtime_metadata.dynamic_outputs:

            for t, o in zip(ret_outs, runtime_metadata.output_info):

                if o.dynamic_dims is None:

                    continue

                maybe_mark_dynamic_helper(t, o.dynamic_dims)

        if runtime_metadata.grad_enabled_mutation is not None:

            torch._C._set_grad_enabled(runtime_metadata.grad_enabled_mutation)

        return ret_outs



    if not (trace_joint and _should_disable_saved_tensors_hooks()):

        return runtime_wrapper



                                   

    def _runtime_wrapper(*args, **kwargs):

        with _disable_saved_tensors_hooks():

            return runtime_wrapper(*args, **kwargs)



    return _runtime_wrapper





                                           

@dataclass

class FunctionalizedRngRuntimeWrapper(InductorWrapper):

                                                              

                                                                    

                                                                                                  

                                                                                             

                                                                                                 

                                                                                             

                                     

    return_new_outs: bool = True



    def pre_compile(

        self,

        flat_fn: torch.fx.GraphModule,

        flat_args,

        aot_config,

        *,

        fw_metadata,

    ) -> None:

        if config.functionalize_rng_ops:

                                                       

            fake_mode = detect_fake_mode()

            assert fake_mode is not None

            seed, offset = CUDARngStateHelper.get_torch_state_as_tuple(fake_mode)

            flat_args.extend([seed, offset])

                                                        

                                                                  

                                                             



    def post_compile(

        self,

        compiled_fn,

        aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        @wraps(compiled_fn)

        def wrapper(runtime_args: list[Any]):

            if runtime_metadata.is_rng_op_functionalized:

                                                 

                seed, offset = CUDARngStateHelper.get_torch_state_as_tuple()

                runtime_args.extend([seed, offset])

                out = compiled_fn(runtime_args)

                out = self._functionalized_rng_runtime_epilogue(

                    runtime_metadata,

                    out,

                                                                                                                              

                    runtime_metadata.num_forward_returns,

                )

                return out

            return compiled_fn(runtime_args)



        return wrapper



                                                                                  

                                

    def _functionalized_rng_runtime_epilogue(

        self,

        metadata: ViewAndMutationMeta,

        outs,

        offset_index,

    ):

        if metadata.is_rng_op_functionalized:

            assert metadata.num_outputs_rng_offset == 1

            new_rng_offset = outs[offset_index]

            CUDARngStateHelper.set_new_offset(new_rng_offset)

            if self.return_new_outs:

                user_outs = outs[:offset_index] + outs[offset_index + 1 :]

                return user_outs

            else:

                return outs



        return outs





                                           

@dataclass

class FakifiedOutWrapper(InductorWrapper):

    out_metas: list[torch.Tensor] = field(default_factory=list)

                                       

                                           

                                               

    fwd_output_strides: Optional[list[Optional[list[int]]]] = None

    needs_post_compile: bool = True



    def pre_compile(

        self,

        fw_module: fx.GraphModule,                                               

        flat_args,

        aot_config,

        *,

        fw_metadata,

    ) -> None:

        tracing_context = torch._guards.TracingContext.try_get()

        if tracing_context and tracing_context.fakify_first_call:

            self.out_metas = [

                n.meta["val"] for n in (list(fw_module.graph.nodes)[-1].args[0])

            ]

        else:

            self.needs_post_compile = False



    def _compute_output_meta_with_inductor_strides(self):

        out = self.out_metas

        fwd_output_strides = self.fwd_output_strides

        if not fwd_output_strides:

            return out



        from torch.fx.experimental.symbolic_shapes import statically_known_true



        for i in range(len(out)):

            if not isinstance(out[i], Tensor):

                continue

            strides = fwd_output_strides[i]

                                                                            

                                                                           

                                                                              

                                                                          

                                                      

             

                                                                

                                                                                     

            if strides is None:

                continue

            if all(

                statically_known_true(s1 == s2)

                for s1, s2 in zip(out[i].stride(), strides)

            ):

                continue

            out[i] = out[i].as_strided(out[i].shape, strides)

        return out



                               

    def set_fwd_output_strides(self, fwd_output_strides):

        self.fwd_output_strides = fwd_output_strides



    def post_compile(

        self,

        compiled_fn,

        aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        if self.needs_post_compile:

            assert self.fwd_output_strides is not None

            fakified_out = self._compute_output_meta_with_inductor_strides()



            @wraps(compiled_fn)

            def wrapper(runtime_args):

                nonlocal fakified_out

                if fakified_out is not None:

                    out = fakified_out

                    fakified_out = None

                    return out

                return compiled_fn(runtime_args)



            return wrapper

                                                                                       

        return compiled_fn





                                                                           

                                                                                                                

                                                                                                         

                                                                                    

@dataclass

class AOTDispatchSubclassWrapper(CompilerWrapper):

    trace_joint: bool

    fw_only: Optional[Callable]                                        

    maybe_subclass_meta: Optional[SubclassMeta]

    num_fw_outs_saved_for_bw: Optional[int]



    def pre_compile(

        self,

        flat_fn: TraceFn,

        flat_args: list[FxValue],

        flat_args_descs: list[AOTInput],

        aot_config: AOTConfig,

        *,

        fw_metadata: ViewAndMutationMeta,

    ):

        (new_flat_fn, new_flat_args, new_flat_args_descs, subclass_meta) = (

            aot_dispatch_subclass(

                flat_fn,

                flat_args,

                flat_args_descs,

                is_joint_structure=self.trace_joint,

                meta=fw_metadata,

                fw_only=self.fw_only,                          

            )

        )

        self.maybe_subclass_meta = subclass_meta

        return new_flat_fn, new_flat_args, new_flat_args_descs, fw_metadata



    def post_compile(

        self,

        compiled_fn,

        _aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        if self.maybe_subclass_meta is None:

            return compiled_fn



        subclass_metas = runtime_metadata.subclass_fw_graph_out_meta



        @wraps(compiled_fn)

        def inner_fn(args: list[Any]):

            unwrapped_args = runtime_unwrap_tensor_subclasses(

                args,

                subclass_metas=runtime_metadata.subclass_inp_meta,

                append_symints=True,

            )

            args.clear()

                                                   

            unwrapped_outs = compiled_fn(unwrapped_args)

            wrapped_outs = wrap_tensor_subclasses(

                unwrapped_outs,

                subclass_metas=subclass_metas,

                num_fw_outs_saved_for_bw=self.num_fw_outs_saved_for_bw,

                is_runtime=True,

                included_subclass_symints=True,

            )

            return wrapped_outs



                

        inner_fn._boxed_call = True                              

        return inner_fn





@dataclass

class EffectTokensWrapper(CompilerWrapper):

    def post_compile(

        self,

        compiled_fn,

        _aot_config,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        num_tokens = len(runtime_metadata.tokens)



        @wraps(compiled_fn)

        def inner_fn(args: list[Any]):

            if num_tokens > 0:

                                                                                                 

                old_args = args

                args = [*([None] * num_tokens), *args]

                old_args.clear()



            outs = compiled_fn(args)



                                                        

            if outs is None:

                return None

                                                                                          

            return outs[num_tokens:] if num_tokens != 0 else outs



                

        inner_fn._boxed_call = True                              

        return inner_fn





             

 

                                                                              

                                                                            

                                                                             

                                                                        

                                                                           

                                                             

 

                                  

 

                

                    

 

                                              

 

                

                    

 

       

 

                                                                            

                                                                           

                                                                        

 

                                              

                                          

                                

 

                                                                              

                                    

 

                                              

                                          

                                

 

                     

 

                                                     

 

                                                                 

                                                                

 

                                                                     

                                

 

                                                                             

 

                        

                                  

                                  

 

                                    

                   

 

                                                                       

                                                                              

                                                                             

                                                                    

                                                                           

                                        

 

                                                                         

                                                                        

                                                                              

             

 

                                                                      

                                            

 

                                                                            

 

                                                                           

                                                                          

                                                                          

                                                                             

 

                                                                        

                                                                   

             

 

@dataclass

class AOTDedupeWrapper(CompilerWrapper):

    keep_arg_mask: list[bool] = field(default_factory=list)

    add_dupe_map: list[int] = field(default_factory=list)

    old_input_metadata: list[InputAliasInfo] = field(default_factory=list)

    needs_post_compile: bool = True



                                          

                                                

    def remove_dupe_args(self, args):

        return [t for t, keep in zip(args, self.keep_arg_mask) if keep]



    def add_dupe_args(self, args):

        return [args[i] for i in self.add_dupe_map]



    def pre_compile(

        self,

        flat_fn: TraceFn,

        flat_args: list[FxValue],

        flat_args_descs: list[AOTInput],

        aot_config: AOTConfig,

        *,

        fw_metadata: ViewAndMutationMeta,

    ) -> tuple[TraceFn, list[FxValue], list[AOTInput], ViewAndMutationMeta]:

                                                                            

                                    



                                                                                

                                     

        leaf_flat_args: list[FxValue] = []

        leaf_flat_args_descs: list[AOTInput] = []

        args_set = set()

        ok = True



        for i, (a, a_desc) in enumerate(zip(flat_args, flat_args_descs)):

            if not isinstance(a, torch.Tensor):

                leaf_flat_args.append(a)

                leaf_flat_args_descs.append(a_desc)

            elif a not in args_set:

                args_set.add(a)

                leaf_flat_args.append(a)

                leaf_flat_args_descs.append(a_desc)

            elif (

                not fw_metadata.input_info[i].mutates_data

                and not fw_metadata.input_info[i].mutates_metadata

            ):

                leaf_flat_args.append(a.detach().requires_grad_(a.requires_grad))

                leaf_flat_args_descs.append(a_desc)

            else:

                ok = False

                break



        if ok:

            self.needs_post_compile = False

            return flat_fn, leaf_flat_args, leaf_flat_args_descs, fw_metadata



        if requires_subclass_dispatch(leaf_flat_args, fw_metadata):

            raise RuntimeError(

                """\
        Encountered duplicate inputs that are mutated in the graph, but at least one input/output
        to the graph is a tensor subclass. This is not supported today. You can try to
        remove the aliasing yourself as a workaround, or otherwise file an issue on github."""

            )



                                                                            

        if aot_config.is_export:

            raise RuntimeError(

                f"""\
        Encountered duplicated inputs that are mutated in the graph you are trying to export.
        This functionality is currently not supported. If needed, please file a github issue.

        fw_metadata={str(fw_metadata)}
            """

            )



                                              

         

                                                                                                

                                                                            

         

                                                                   

                                                                     

                                                                                            

                                                                     

         

                                                   

         

                                                                

                                                             

         

                                                 

         

                                                                                       

                                                                                       

                                                                                                      



        seen_args: dict[Tensor, int] = {}

                                                                                 

        keep_arg_mask: list[bool] = []

        add_dupe_map: list[int] = []

        duped_arg_len = len(flat_args)



        j = 0                                

        for t in flat_args:

            if isinstance(t, torch.Tensor):

                if t in seen_args:

                    keep_arg_mask.append(False)

                    add_dupe_map.append(seen_args[t])

                    continue

                seen_args[t] = j



            keep_arg_mask.append(True)

            add_dupe_map.append(j)

            j += 1

        assert len(add_dupe_map) == duped_arg_len, (

            f"Expects add_dupe_map to have length {duped_arg_len} but got {len(add_dupe_map)}"

        )



        self.keep_arg_mask = keep_arg_mask

        self.add_dupe_map = add_dupe_map



        deduped_flat_args = self.remove_dupe_args(flat_args)

                                                                           

                                                                             

                                                       

        deduped_flat_args_descs = self.remove_dupe_args(flat_args_descs)



                                                                   

        updated_fw_metadata = remove_dupe_metadata(

            fw_metadata, keep_arg_mask, add_dupe_map

        )



        if (

            tracing_context := TracingContext.try_get()

            and aot_config.aot_autograd_arg_pos_to_source

        ):

                                                                                             

                                                                                                           

                                                                                              

            for dupe_arg_pos, (kept_pos, keep_arg) in enumerate(

                zip(add_dupe_map, keep_arg_mask)

            ):

                if not keep_arg:

                    dupe_arg_source = aot_config.aot_autograd_arg_pos_to_source[

                        dupe_arg_pos

                    ]

                    kept_arg_source = aot_config.aot_autograd_arg_pos_to_source[

                        kept_pos

                    ]

                    tracing_context.guards_context.aotautograd_guards.append(                              

                        DuplicateInputs(kept_arg_source, dupe_arg_source)

                    )



        @simple_wraps(flat_fn)

        def wrapped_flat_fn(

            *args: FxValue,

        ) -> tuple[list[FxValue], list[AOTOutput]]:

            outs, out_descs = call_and_expect_output_descs(

                flat_fn, self.add_dupe_args(args)

            )

            return outs, out_descs



        if config.debug_assert:

            ref_fw_metadata = run_functionalized_fw_and_collect_metadata(

                without_output_descs(wrapped_flat_fn),

                flat_args_descs=deduped_flat_args_descs,

                static_input_indices=aot_config.static_input_indices,

                keep_input_mutations=fw_metadata.keep_input_mutations,

                is_train=fw_metadata.is_train,

            )(*deduped_flat_args)

            assert ref_fw_metadata == updated_fw_metadata, (

                f"ref_metadata={str(ref_fw_metadata)}, actual_metadata={str(updated_fw_metadata)}"

            )



        return (

            wrapped_flat_fn,

            deduped_flat_args,

            deduped_flat_args_descs,

            updated_fw_metadata,

        )



    def post_compile(

        self,

        compiled_fn,

        aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        if not self.needs_post_compile:

            return compiled_fn



        @wraps(compiled_fn)

        def wrapped_compiled_fn(args: list[Any]):

            deduped_args = self.remove_dupe_args(args)

            args.clear()

            return compiled_fn(deduped_args)



        wrapped_compiled_fn._boxed_call = True                              



                                                                        

                                          

                                     

                                        



        @wraps(wrapped_compiled_fn)

        def debugged_compiled_fn(args):

                                                                            

            new_args = self.add_dupe_args(self.remove_dupe_args(args))

            seen: dict[Any, None] = {}

            for i, (x, y) in enumerate(zip(new_args, args)):

                seen[y] = None

                assert x is y, format_guard_bug_msg(

                    aot_config,

                    f"{describe_input(i, aot_config)} would be a duplicate of "

                    f"{describe_input(self.add_dupe_map[i], aot_config)}",

                )

                                                                            

                                                                           

                                                                              

                                                                              

                                                                             

                                                

             

                                                               

            """
            assert len(seen) == unique_args, format_guard_bug_msg(aot_config,
                f"there would be {unique_args} distinct arguments"
            )
            """

            return wrapped_compiled_fn(args)



        debugged_compiled_fn._boxed_call = True                              



        return debugged_compiled_fn





                                                                                   

                                   

                                                                                                        

 

                                                 

                                                                 

                                                                                            

                                                   

@dataclass

class AOTSyntheticBaseWrapper(CompilerWrapper):

                                                                      

                                                                                                

    trace_joint: bool                              

    needs_post_compile: bool = True

    aliased_arg_idx_with_metadata_mutations: list[int] = field(default_factory=list)



    def pre_compile(

        self,

        flat_fn: TraceFn,

        flat_args: list[FxValue],

        flat_args_descs: list[AOTInput],

        aot_config: AOTConfig,

        *,

        fw_metadata: ViewAndMutationMeta,

    ) -> tuple[Callable, list[FxValue], list[AOTInput], ViewAndMutationMeta]:

        is_inference = not self.trace_joint

        (

            flat_args_with_synthetic_bases,

            flat_args_descs_with_synthetic_bases,

            synthetic_base_info,

        ) = merge_view_inputs(

            aot_config,

            flat_args,

            flat_args_descs,

            fw_metadata.input_info,

            is_inference=is_inference,

        )



                                                   

        if synthetic_base_info is None:

            self.needs_post_compile = False

            return flat_fn, flat_args, flat_args_descs, fw_metadata



                                                                           

        if requires_subclass_dispatch(flat_args, fw_metadata):

            raise RuntimeError(

                """\
        Encountered aliased inputs that are mutated in the graph, but at least one input/output
        to the graph is a tensor subclass. This is not supported today. You can try to
        remove the aliasing yourself as a workaround, or otherwise file an issue on github."""

            )



        if aot_config.is_export:

            raise RuntimeError(

                f"""\
        Encountered aliased inputs that are mutated in the graph you are trying to export.
        This functionality is currently not supported. If needed, please file a github issue.

        synthetic_base_info={str(synthetic_base_info)}

        fw_metadata={str(fw_metadata)}
                """

            )



        assert len(fw_metadata.input_info) == len(synthetic_base_info)



                                                                          

        (

            fw_metadata_updated,

            aliased_arg_idx_with_metadata_mutations,

        ) = create_synthetic_base_metadata(

            fw_metadata,

            synthetic_base_info,

            flat_args,

            flat_args_with_synthetic_bases,

            flat_args_descs_with_synthetic_bases,

        )

                                              

        self.old_input_info = fw_metadata.input_info



        self.aliased_arg_idx_with_metadata_mutations = (

            aliased_arg_idx_with_metadata_mutations

        )

        replay_views = config.view_replay_for_aliased_outputs



        def _unpack_synthetic_bases(primals: tuple[Any, ...]) -> list[Any]:

            f_args_inner = []

            for inner_idx_or_tuple in synthetic_base_info:

                if isinstance(inner_idx_or_tuple, int):

                    f_args_inner.append(primals[inner_idx_or_tuple])

                else:

                    inner_base_idx, view_tensor = inner_idx_or_tuple

                    base = primals[inner_base_idx]

                    view_arg = gen_alias_from_base(

                        base,

                        view_tensor,

                        view_tensor.requires_grad,

                        replay_views=replay_views,

                    )

                    f_args_inner.append(view_arg)

            return f_args_inner



        @simple_wraps(flat_fn)

        def wrapped_flat_fn(*args):

            unpacked_args = _unpack_synthetic_bases(args)

                                                                                                   

                                                                                                           

                                                                            

                                                                                             

                                              

                                                                                                 

                                                                                                    

             

                                                                                                                  

                                                                    

                                                                                             

                                                                                                            

                                                                  

            aliased_args_with_metadata_mutations = [

                x

                for i, x in enumerate(unpacked_args)

                if i in self.aliased_arg_idx_with_metadata_mutations

            ]

            out, out_descs = call_and_expect_output_descs(flat_fn, unpacked_args)

            if len(aliased_args_with_metadata_mutations) > 0:

                                                                  

                return (*out, *aliased_args_with_metadata_mutations), (

                    *out_descs,

                    *(

                        [

                            MetadataMutationAOTOutput(i)

                            for i in range(

                                len(self.aliased_arg_idx_with_metadata_mutations)

                            )

                        ]

                    ),

                )

            else:

                return out, out_descs



        if config.debug_assert:

            ref_fw_metadata = run_functionalized_fw_and_collect_metadata(

                without_output_descs(wrapped_flat_fn),

                flat_args_descs=flat_args_descs_with_synthetic_bases,

                static_input_indices=aot_config.static_input_indices,

                keep_input_mutations=fw_metadata.keep_input_mutations,

                is_train=fw_metadata.is_train,

            )(*flat_args_with_synthetic_bases)

            assert ref_fw_metadata == fw_metadata_updated, (

                f"ref_metadata={pprint.pformat(partial_flatten_asdict(ref_fw_metadata))}, "

                f"\nactual_metadata={pprint.pformat(partial_flatten_asdict(fw_metadata_updated))}"

            )

        return (

            wrapped_flat_fn,

            flat_args_with_synthetic_bases,

            flat_args_descs_with_synthetic_bases,

            fw_metadata_updated,

        )



    def post_compile(

        self,

        compiled_fn,

        aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        if not self.needs_post_compile:

            return compiled_fn



        is_inference = not self.trace_joint



        @wraps(compiled_fn)

        def wrapped_compiled_fn(args):

                                                                      

                                                    

            args_with_synthetic_bases, _, synthetic_base_info = merge_view_inputs(

                aot_config, args, None, self.old_input_info, is_inference=is_inference

            )

            assert synthetic_base_info is not None

            aliased_args_w_metadata_mutations = [

                args[i] for i in self.aliased_arg_idx_with_metadata_mutations

            ]

            num_aliased_args_with_metadata_mutations = len(

                aliased_args_w_metadata_mutations

            )

            args.clear()

            outs = compiled_fn(args_with_synthetic_bases)

            if num_aliased_args_with_metadata_mutations > 0:

                                                                             

                                                                                                                

                                                                                                 

                      

                              

                               

                                

                                               

                mutated_metadata_inps = outs[-num_aliased_args_with_metadata_mutations:]

                user_outs = outs[:-num_aliased_args_with_metadata_mutations]

                for inp, mutated_inp in zip(

                    aliased_args_w_metadata_mutations, mutated_metadata_inps

                ):

                    inp.as_strided_(

                        mutated_inp.size(),

                        mutated_inp.stride(),

                        mutated_inp.storage_offset(),

                    )

                return user_outs

            return outs



        return wrapped_compiled_fn





                                                                 

                                                          

 

              

               

                 

                

                     

                

         

 

                                                                                             

                               

                                                

 

                                                                                

                                                                                                 

                                                                                              

                                         

                                                                   

 

                                                                                              

                                                                                                       

                           

                              

                              

                          

                                                                   

                                              

                                 

                           

 

                        

                                                           

              

                                                 

                                                                          

                                                              

                           

                                                                                 

                                                       

                                             

                                           

                        

                

 

                

                                                                                                  

                                                                                            

                                            

 

                                       

                                                                                                      

                                                                         

                                                                                            

                                                                                  

                                                                                               

 

                                        

            

                                         

                         

                                                                                              

                                                                                                           

                                      

                                      

                           

def merge_view_inputs(

    aot_config: AOTConfig,

    fwd_inputs: list[Any],

                                                                   

    fwd_inputs_descs: Optional[list[AOTInput]],

    mutated_input_info: list[InputAliasInfo],

    *,

                                                                                

    is_inference: bool,

) -> tuple[

    list[Any], list[AOTInput], Optional[list[Union[int, tuple[int, torch.Tensor]]]]

]:

    if fwd_inputs_descs is None:

        fwd_inputs_descs = [DummyAOTInput(i) for i in range(len(fwd_inputs))]



    def _are_differentiable_views(view1, view2):

        if view1 is view2:

            return True

        if view1._base is None and view2._base is None:

            return False

        if view1._base is view2._base or view1._base is view2 or view1 is view2._base:

            return True

        return False



    def _same_dtype_views(view1, view2):

        if view1.dtype != view2.dtype:

            return False

        if view1._base is not None and view1.dtype != view1._base.dtype:

            return False

        if view2._base is not None and view2.dtype != view2._base.dtype:

            return False

        return True



    assert len(fwd_inputs) == len(mutated_input_info)

    if not [info for info in mutated_input_info if info.mutates_data]:

                                                   

        return fwd_inputs, fwd_inputs_descs, None



    storage_ref_to_idx: dict[StorageWeakRef, list[int]] = collections.defaultdict(list)

    base_args = []

    other_args = []

    base_args_descs = []

    other_args_descs = []

    for i, (inpt, source) in enumerate(zip(fwd_inputs, fwd_inputs_descs)):

        if isinstance(inpt, Tensor):

            storage_ref = StorageWeakRef(inpt.untyped_storage())

            storage_ref_to_idx[storage_ref].append(i)

        else:

            other_args.append(inpt)

            other_args_descs.append(source)

                                         

                                                                                                                  

                  

                                                                                                                      

                                                                                                         

                                                                                      

    inner_calling_convention_meta: dict[int, Union[int, tuple[int, torch.Tensor]]] = {}

    for aliased_input_indices in storage_ref_to_idx.values():

        if len(aliased_input_indices) <= 1 or not any(

                                                                   

                                                                                                 

            mutated_input_info[inpt_idx].mutates_data

            for inpt_idx in aliased_input_indices

        ):

            other_args.extend(

                fwd_inputs[curr_idx] for curr_idx in aliased_input_indices

            )

            other_args_descs.extend(

                fwd_inputs_descs[curr_idx] for curr_idx in aliased_input_indices

            )

            continue



                                                                                  

                                                                                     

                                                                                                              

                                  

                                                                                                                

                                                                                   

        aliased_input_indices_no_false_sharing = compute_overlapping_inputs(

            aot_config, fwd_inputs, aliased_input_indices

        )

        if len(aliased_input_indices_no_false_sharing) <= 1:

            other_args.extend(

                fwd_inputs[curr_idx] for curr_idx in aliased_input_indices

            )

            other_args_descs.extend(

                fwd_inputs_descs[curr_idx] for curr_idx in aliased_input_indices

            )

            continue



                                                                                

                                                                                     

                                                                                                

                                               

                                                                            

        for idx1, idx2 in zip(

            aliased_input_indices, aliased_input_indices[1:], strict=False

        ):

            view1 = fwd_inputs[idx1]

            view2 = fwd_inputs[idx2]

                                                                                        

                                                                                   

            if not is_inference:

                assert _are_differentiable_views(view1, view2), (

                    "aot_autograd() does not yet handle non-differentiable view input mutations."

                )

                                                                                              

                                  

            assert _same_dtype_views(view1, view2), (

                "aot_autograd() does not yet handle input mutations on views with different dtypes."

            )

        non_none_bases = [

            (i, fwd_inputs[i]._base)

            for i in aliased_input_indices

            if fwd_inputs[i]._base is not None

        ]

        aliases_with_none_bases = [

            fwd_inputs[i] for i in aliased_input_indices if fwd_inputs[i]._base is None

        ]

        synthetic_base_desc: AOTInput

        if len(non_none_bases) == 0:

                                                          

                                                                                          

                                                                                            

                                             

                                              

                                                                                              

                                                                                                      

                                                                                            

                                                                                               

                                                                                      

                                                                

                                                                                   

                                                                                              

                                                                                                 

                                                                                                      

             

                                                           

                                                                                            

                                                                            

                                                                                

                                                            

                                                                                      

                                      

            example_idx = aliased_input_indices[0]

            example_alias = fwd_inputs[example_idx]

                                                                               

                                                                                           

            synthetic_base = torch.empty(

                (0,), dtype=example_alias.dtype, device=example_alias.device

            )

                                                                                      

                                                                                          

            synthetic_base.set_(example_alias.untyped_storage())

            synthetic_base_desc = SyntheticBaseAOTInput(fwd_inputs_descs[example_idx])

        else:

                                                                                       

            i, synthetic_base = non_none_bases[0]

            synthetic_base_desc = ViewBaseAOTInput(fwd_inputs_descs[i])

            for _, other_base in non_none_bases[1:]:

                assert other_base is synthetic_base, (

                    "aot_autograd() does not yet handle non-differentiable view input mutations."

                )

            for alias in aliases_with_none_bases:

                assert alias is synthetic_base, (

                    "aot_autograd() does not yet handle non-differentiable view input mutations."

                )

        base_args.append(synthetic_base)

        base_args_descs.append(synthetic_base_desc)

        for curr_view_idx in aliased_input_indices:

            curr_view = fwd_inputs[curr_view_idx]

            base_idx = len(base_args) - 1

                                                                                      

                                                                

            inner_calling_convention_meta[curr_view_idx] = (base_idx, curr_view)

    if len(base_args) == 0:

        assert len(other_args) == len(fwd_inputs)

                                                                               

        return fwd_inputs, fwd_inputs_descs, None

    else:

        from torch.fx.experimental.symbolic_shapes import SymIntEqByExpr



        def make_hashable(arg):

            if isinstance(arg, torch.SymInt):

                                                                                   

                                                                         

                return SymIntEqByExpr(arg)

            return arg



                            

                                                                                                     

                                                                                                                            

                                                                                                                                   

        args_to_functionalization = base_args + other_args

        args_to_functionalization_descs = base_args_descs + other_args_descs



                                               

                                                                                      

        arg_to_old_idx_map = collections.defaultdict(list)

        for i, arg in enumerate(fwd_inputs):

            arg_to_old_idx_map[make_hashable(arg)].append(i)

                                                                                                         

        for hashable_arg in arg_to_old_idx_map:

            arg_to_old_idx_map[hashable_arg] = list(

                reversed(arg_to_old_idx_map[hashable_arg])

            )



        for i, other_arg in enumerate(other_args):

            new_idx = len(base_args) + i

            old_idx = arg_to_old_idx_map[make_hashable(other_arg)].pop()

            inner_calling_convention_meta[old_idx] = new_idx



                                  

        post_processed_calling_convention_meta: list[

            Union[int, tuple[int, torch.Tensor]]

        ] = [-1 for _ in range(len(inner_calling_convention_meta))]

        for k, v in inner_calling_convention_meta.items():

            post_processed_calling_convention_meta[k] = v

                                                                                               

        for x in post_processed_calling_convention_meta:

            assert x != -1

        return (

            args_to_functionalization,

            args_to_functionalization_descs,

            post_processed_calling_convention_meta,

        )





                                      

                                                                                                      

                                                                                                

                                                                      

 

                                                                                    

                                                                                                     

@dataclass

class AutogradLazyBackwardCompileInfo:

    bw_module: Callable

    placeholder_list: list[Any]

    saved_context: Optional[TracingContext]

    saved_compile_context: Optional[CompileContext]





                                                                                       

                                                                                              

                                                                                                   

@dataclass

class CachedAutogradLazyBackwardCompileInfo:

    bw_module_fn: Callable





def _raise_if_functorch_active():

                                                                                

    stack = torch._C._functorch.peek_interpreter_stack()

    torch._check(

        stack is None,

        lambda: (

            "It looks like you're trying to call a compiled backward function within vmap/grad/vjp, "

            "which isn't supported. Try wrapping vmap inside torch.compile, or skip compiling the "

            "backward function."

        ),

    )





                                                                                                             

def _backward_prologue_functional(

    ctx_saved_tensors, ctx_symints, metadata, maybe_subclass_metadata, *flat_args

):

                                                                      

                                                                                       

                                                                                                            

                                                                                     

                                                                                                       

                                                        

                                                      

                                                                                                           

                                                                                                       

    _raise_if_functorch_active()



    num_intermediate_bases = metadata.num_intermediate_bases

    num_mutated_runtime_inps = metadata.num_mutated_inp_runtime_indices

    expected_grad_outs = (

        metadata.num_outputs + num_mutated_runtime_inps + num_intermediate_bases

    )

    deterministic = metadata.deterministic

    global_deterministic = torch.are_deterministic_algorithms_enabled()

    if deterministic is not None:

        torch._check(

            not (not deterministic and global_deterministic),

            lambda: (

                "This compiled backward function is being run with "

                "torch.use_deterministic_algorithms(True), "

                "but it was previously generated during the forward function while "

                "torch.use_deterministic_algorithms(False) was set."

            ),

        )



    assert len(flat_args) == expected_grad_outs

    out_info = metadata.output_info



    inp_tangents, out_tangents, intermediate_base_tangents = (

        flat_args[:num_mutated_runtime_inps],

        flat_args[

            num_mutated_runtime_inps : num_mutated_runtime_inps + metadata.num_outputs

        ],

        flat_args[num_mutated_runtime_inps + metadata.num_outputs :],

    )

                                                

                                                                                   

                                                                                                                  

    input_info = metadata.input_info

    inp_tangents_filtered = [

        x

        for x, info_idx in zip(

            inp_tangents,

            metadata.mutated_inp_runtime_indices,

        )

        if input_info[info_idx].mutates_data and input_info[info_idx].requires_grad

    ]

                                                                                                      

    out_tangents_filtered = [

        x

        for x, info in zip(out_tangents, out_info)

        if info.output_type

        in [

            OutputType.non_alias,

            OutputType.unsafe_view_alias,

            OutputType.custom_function_view,

        ]

        and issubclass(info.raw_type, torch.Tensor)

        and info.requires_grad

    ]

                                                                                                

    flat_bw_args_with_grads = [

        *inp_tangents_filtered,

        *out_tangents_filtered,

        *intermediate_base_tangents,

    ]

    num_flat_bw_args_with_grads = len(flat_bw_args_with_grads)



                    

                            

                                                                     

                                                  

       

                         

                                                                                                   

                                                       

                                                    

                                                             

    rng_args = []

    if metadata.is_rng_op_functionalized:

                                         

        rng_args = CUDARngStateHelper.get_torch_state_as_tuple()



    bw_tokens = [None] * metadata.num_backward_tokens



                                                                                               

                               



                                                                             

                                                            

    num_ctx_saved_tensors = len(ctx_saved_tensors)

    all_args = [

        *ctx_symints,

        *ctx_saved_tensors,

        *flat_bw_args_with_grads,

        *bw_tokens,

        *rng_args,

    ]

    del ctx_saved_tensors



                                         

                                                                              

                                                                                     

     

                                                                                 

                                                                         

                                                       

                                                                                   

                                                                                          

                                                               

                                                                           

                                                                                                      

                                                                                         

                                                                                        

                                                                                         

     

                                                                          

                                                         

     

                                                                         

                                                                                                 

                                                                                                 

    del flat_bw_args_with_grads



    tangents_start_idx = (

        len(all_args) - num_flat_bw_args_with_grads - len(rng_args) - len(bw_tokens)

    )

    assert tangents_start_idx == len(ctx_symints) + num_ctx_saved_tensors

    tangents_end_idx = len(all_args) - len(rng_args) - len(bw_tokens)



                                                            

                                                        

    if maybe_subclass_metadata is not None:

        tangents = all_args[tangents_start_idx:tangents_end_idx]



        if len(tangents) != len(metadata.subclass_tangent_meta):

            raise RuntimeError(

                "The grad inputs should be same number as forward output tangents"

            )



        flat_processed_tangents = list(

            itertools.chain.from_iterable(

                (

                    AOTDispatchAutograd.process_runtime_tangent(

                        t,

                        m,

                    )[1]

                )

                for t, m in zip(

                    tangents,

                    metadata.subclass_tangent_meta,

                )

            )

        )



        all_args = (

            runtime_unwrap_tensor_subclasses(

                all_args[:tangents_start_idx],

                                                                   

                                                          

                                                                         

                                                                      

                                                                        

                                                      

                append_symints=False,

            )

            + flat_processed_tangents

            + runtime_unwrap_tensor_subclasses(

                all_args[tangents_end_idx:],

                append_symints=False,

            )

        )

    else:

        all_args = [

            (

                AOTDispatchAutograd.process_runtime_tangent(

                    t,

                    metadata.subclass_tangent_meta[i - tangents_start_idx],

                )[0]

                if (tangents_start_idx <= i < tangents_end_idx)

                else t

            )

            for i, t in enumerate(all_args)

        ]



                                                                                 

    if (

        torch.is_grad_enabled()

        and metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw

    ):

        raise RuntimeError(

            "aot_autograd does not support input mutations with requires_grad in backward for create_graph=True"

        )



    return all_args





def initialize_rng_states(

    num_rng: int,

    graphsafe_idx: int,

    fwd_rng_states: list[torch.Generator],

    bwd_rng_states: list[torch.Generator],

):

    

    with torch.utils._python_dispatch._disable_current_modes():

        seeds = torch.randint(0, torch.iinfo(torch.int64).max, (num_rng,), device="cpu")

        fwd_rng_states.extend(

            [

                torch.cuda.default_generators[graphsafe_idx]

                .clone_state()

                .manual_seed(int(seeds[i]))

                for i in range(num_rng)

            ]

        )

        bwd_rng_states.extend(

            [

                torch.cuda.default_generators[graphsafe_idx]

                .clone_state()

                .manual_seed(int(seeds[i]))

                for i in range(num_rng)

            ]

        )





                                                                                                             

def _backward_epilogue_functional(

    metadata, maybe_subclass_metadata, out, *, make_subclass_override=None

):

                                         

    num_bw_tokens = metadata.num_backward_tokens

    if num_bw_tokens > 0:

        out = out[:-num_bw_tokens]



                                                                          

    out = FunctionalizedRngRuntimeWrapper()._functionalized_rng_runtime_epilogue(

        metadata, out, offset_index=len(out) - 1

    )

    out = tuple(out)



                                                                                                               

    if maybe_subclass_metadata is not None:

        assert maybe_subclass_metadata.grad_input_metas is not None

        outs_wrapped = wrap_tensor_subclasses(

            out,

            subclass_metas=maybe_subclass_metadata.grad_input_metas,

            included_subclass_symints=True,

            is_runtime=True,

            make_subclass_override=make_subclass_override,

        )

        return outs_wrapped

    return out





def coerce_to_expected_memory_format(x: torch.Tensor, memory_format: MemoryFormatMeta):

    if memory_format.memory_format is not None:

                                       

        if not x.is_contiguous(memory_format=memory_format.memory_format):

            x = x.contiguous(memory_format=memory_format.memory_format)

        return x



    expected_size = memory_format.size

    assert expected_size is not None

    expected_stride = memory_format.stride

    assert expected_stride is not None

                                              

                                                               



    if x.shape == expected_size and x.stride() == expected_stride:

                                                                                     

        return x



                                         

                                                                           

                                                  

    restrided = torch.empty_strided(

        size=expected_size,

        stride=expected_stride,

        dtype=x.dtype,

        device=x.device,

        layout=x.layout,

        requires_grad=x.requires_grad,

    )

    restrided.copy_(x)

    return restrided





@contextlib.contextmanager

def _disable_saved_tensors_hooks():

    error_message = (

        "Saved tensors hooks were specialized as GraphModules."

        "In this case aot_autograd inlines them in forward and backward graph "

        "and disables them during runtime of aot_autograd compiled region."

        "If you see this error, that means that there is some unexpected push or pop manipulation "

        "during aot_autograd compiled region runtime."

        "Compilation with different hooks must result in recompilation."

    )

    fail_if_non_empty = False

    maybe_prev_message = None

    try:

        maybe_prev_message = (

            torch._C._autograd._saved_tensors_hooks_get_disabled_error_message()

        )

        torch._C._autograd._saved_tensors_hooks_disable(

            error_message, fail_if_non_empty

        )

        yield

    finally:

        if maybe_prev_message is None:

            torch._C._autograd._saved_tensors_hooks_enable()

        else:

            torch._C._autograd._saved_tensors_hooks_disable(

                maybe_prev_message, fail_if_non_empty

            )





                                                          

                                                                                                  

class AOTDispatchAutograd:

    @staticmethod

    def process_runtime_tangent(x, meta: Union[PlainTensorMeta, SubclassCreationMeta]):

        if not isinstance(x, torch.Tensor):

            return x, [x]



        if isinstance(x, FakeTensor):

            assert meta.memory_format

            x = coerce_to_expected_memory_format(x, meta.memory_format)

            return x, [x]



        expected_type: Optional[type] = torch.Tensor

        expected_meta = None

        if isinstance(meta, SubclassCreationMeta):

            expected_type = meta.original_subclass_type

            expected_meta = meta.meta



        runtime_type = type(x)

                                                                   

                                                      

                                                                     

        if isinstance(x, torch._subclasses.functional_tensor.FunctionalTensor):

            runtime_type = torch.Tensor



        runtime_meta = None

        runtime_subclass_keys: Sequence[str] = []



        if is_traceable_wrapper_subclass(x):

            runtime_subclass_keys, runtime_meta = x.__tensor_flatten__()



        def maybe_coerce(x):

            same_type: bool = expected_type == runtime_type

            same_meta: bool = expected_meta == runtime_meta



            if same_type and same_meta:

                return x



            if not hasattr(x, "__coerce_same_metadata_as_tangent__"):

                return None



            if same_type:

                                                                                                  

                return x.__coerce_same_metadata_as_tangent__(expected_meta)



            return x.__coerce_same_metadata_as_tangent__(expected_meta, expected_type)



                                              

        orig_x = x

        x = maybe_coerce(x)

        if x is None:

            raise RuntimeError(

                f"""
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.

Expected metadata: {str(expected_meta)}, expected type: {str(expected_type)}

Runtime metadata: {str(runtime_meta)}, runtime type: {str(runtime_type)}

shape: {str(orig_x.shape)}
To fix this, your tensor subclass must implement the dunder method __force_to_same_metadata__.
"""

            )



                                          

        assert meta.memory_format

        x = coerce_to_expected_memory_format(x, meta.memory_format)



        if not is_traceable_wrapper_subclass(x):

            return x, [x]



        assert isinstance(meta, SubclassCreationMeta)

        if orig_x is not x:

            runtime_subclass_keys = x.__tensor_flatten__()[0]



        assert len(meta.attrs) == len(runtime_subclass_keys)

        leaves = []

        for i, (attr, attr_meta) in enumerate(meta.attrs.items()):

            elem = getattr(x, attr)

            new_elem, elem_leaves = AOTDispatchAutograd.process_runtime_tangent(

                elem, attr_meta

            )

            if new_elem is not elem:

                setattr(x, attr, new_elem)

            leaves.extend(elem_leaves)



        return x, leaves



    @staticmethod

    def post_compile(

        compiled_fw_func,                                          

        compiled_bw_func,                                          

        maybe_subclass_meta: Optional[SubclassMeta],

        num_symints_saved_for_bw_: int,

        backward_state_indices: list[int],

        disable_amp: bool,

        indices_of_inps_to_detach: list[int],

        lazy_backward_info: Optional[

            Union[

                AutogradLazyBackwardCompileInfo,

                CachedAutogradLazyBackwardCompileInfo,

            ]

        ],

        aot_config: AOTConfig,

        *,

        fw_metadata: ViewAndMutationMeta,                    

        try_save_cache_entry: Optional[Callable],                                      

    ):

                                                                                 

                                                                                             

                                                                                                                

                                                                                           

                                                                                                       

                            

                                   

                          

                                        

                                        

                                        

                                

                                                                                 

                                                                                          

                                                                                            

                                                                                                        

                                                                  

                                                                                              

                                                                              

        num_rng = fw_metadata.num_graphsafe_rng_states

        graphsafe_idx = fw_metadata.graphsafe_rng_state_index

        fwd_rng_states: list[torch.Generator] = []

        bwd_rng_states: list[torch.Generator] = []

        curr_fwd_iter = itertools.count(0)

        backward_state_position = 0

        pending_forwards: set[int] = set()

        saved_backward_tensor_states: dict[int, list[torch.Tensor]] = {}



        class CompiledFunction(torch.autograd.Function):

            compiled_fw = compiled_fw_func

            compiled_bw = compiled_bw_func

            metadata: ViewAndMutationMeta = fw_metadata                            

            maybe_subclass_metadata: Optional[SubclassMeta] = maybe_subclass_meta

            num_symints_saved_for_bw = num_symints_saved_for_bw_

            _aot_id = aot_config.aot_id

            _lazy_backward_info = lazy_backward_info



            @staticmethod

            def _compiled_autograd_key(ctx):

                return (ctx._autograd_function_id, *ctx.symints)



            @staticmethod

            def forward(ctx, *deduped_flat_tensor_args):

                args = deduped_flat_tensor_args

                if backward_state_indices:

                    bw_state = args[backward_state_indices[0]]

                    assert isinstance(bw_state, BackwardState)

                    ctx._compiled_autograd_backward_state = bw_state



                if num_rng:

                    if len(fwd_rng_states) == 0:

                        assert graphsafe_idx is not None

                        initialize_rng_states(

                            num_rng, graphsafe_idx, fwd_rng_states, bwd_rng_states

                        )



                    _curr_iter = next(curr_fwd_iter)

                    ctx._curr_iter = _curr_iter



                                                                     

                                                                           

                    if _curr_iter != backward_state_position:

                        saved_backward_tensor_states[_curr_iter] = [

                            rng_state.get_state() for rng_state in fwd_rng_states

                        ]



                    pending_forwards.add(_curr_iter)

                    args = (*args, *fwd_rng_states)



                                                                                                       

                                                                       

                                                                                                              

                                                                                                               

                                                                    

                                                                                                            

                                           

                fw_outs = call_func_at_runtime_with_args(

                    CompiledFunction.compiled_fw,

                    args,

                    disable_amp=disable_amp,

                )



                num_outputs = CompiledFunction.metadata.num_outputs

                num_outputs_aliased = CompiledFunction.metadata.num_outputs_aliased

                num_mutated_runtime_inps = (

                    CompiledFunction.metadata.num_mutated_inp_runtime_indices

                )

                num_forward_returns = CompiledFunction.metadata.num_forward_returns



                                                                                                  

                tensors_saved_for_backwards = fw_outs[

                    CompiledFunction.metadata.tensors_saved_for_backwards_slice

                ]

                assert all(

                    isinstance(x, torch.Tensor) for x in tensors_saved_for_backwards

                )



                def mark_dynamic_activations(activations: list[torch.Tensor]):

                    for (

                        idx,

                        dims,

                    ) in CompiledFunction.metadata.dynamic_saved_tensors_idxs.items():

                        maybe_mark_dynamic_helper(activations[idx], dims)

                    return activations



                                                                   

                ctx.save_for_backward(

                    *mark_dynamic_activations(

                        [

                            x.detach() if x._is_view() else x

                            for x in tensors_saved_for_backwards

                        ]

                    )

                )

                symint_outs = fw_outs[

                    CompiledFunction.metadata.symints_saved_for_backwards_slice

                ]

                assert all(

                    isinstance(x, (int, float, torch.SymInt, torch.SymFloat))

                    for x in symint_outs

                ), str([type(x) for x in symint_outs])

                ctx.symints = symint_outs



                raw_returns = fw_outs[0:num_forward_returns]



                                                                               

                                                                         

                if num_mutated_runtime_inps > 0:

                    for i, idx in enumerate(

                        CompiledFunction.metadata.mutated_inp_runtime_indices

                    ):

                                                                                                            

                                                                                                                               

                        info = CompiledFunction.metadata.input_info[idx]

                        if info.mutates_metadata and not info.mutates_data:

                            raw_return_idx = i

                            raw_returns[raw_return_idx] = TensorAlias(

                                raw_returns[raw_return_idx]

                            )



                    if config.debug_assert:

                        user_mutated_inputs_raw = raw_returns[

                            0:num_mutated_runtime_inps

                        ]

                        mut_inp_infos = [

                            x

                            for x in CompiledFunction.metadata.input_info

                            if x.mutates_data or x.mutates_metadata

                        ]

                        assert len(user_mutated_inputs_raw) == len(mut_inp_infos)



                if CompiledFunction.metadata.num_unsafe_view_outputs > 0:

                    for idx in CompiledFunction.metadata.unsafe_view_out_indices:

                        raw_return_idx = num_mutated_runtime_inps + idx

                        o = raw_returns[raw_return_idx]

                        raw_returns[raw_return_idx] = torch.ops.aten._unsafe_view(

                            o, o.shape

                        )



                if num_outputs_aliased > 0:

                    for idx in CompiledFunction.metadata.aliased_out_indices:

                        raw_return_idx = num_mutated_runtime_inps + idx

                        raw_returns[raw_return_idx] = TensorAlias(

                            raw_returns[raw_return_idx]

                        )



                    if config.debug_assert:

                        intermediates_raw = raw_returns[

                            num_mutated_runtime_inps + num_outputs :

                        ]

                        assert not any(

                            isinstance(x, TensorAlias) for x in intermediates_raw

                        )



                                                                                             

                                                              

                raw_returns_not_including_intermediate_bases = raw_returns[

                    : num_mutated_runtime_inps + num_outputs

                ]

                raw_returns_meta = [

                    x

                    for x in CompiledFunction.metadata.input_info

                    if x.mutation_type == MutationType.MUTATED_OUT_GRAPH

                ] + CompiledFunction.metadata.output_info



                fw_outs_not_requiring_grad = [

                    x

                    for (i, x) in enumerate(

                        raw_returns_not_including_intermediate_bases

                    )

                    if isinstance(x, torch.Tensor)

                    and not raw_returns_meta[i].requires_grad

                ]

                ctx.mark_non_differentiable(*fw_outs_not_requiring_grad)

                ctx._materialize_non_diff_grads = False

                return tuple(raw_returns)



            @staticmethod

            def backward(ctx, *flat_args):

                all_args = _backward_prologue_functional(

                    ctx.saved_tensors,

                    ctx.symints,

                    CompiledFunction.metadata,

                    CompiledFunction.maybe_subclass_metadata,

                    *flat_args,

                )



                if num_rng:

                    nonlocal backward_state_position, bwd_rng_states

                    curr_backward_iter = ctx._curr_iter

                    retain_graph = (

                        torch._C._autograd._get_current_graph_task_keep_graph()

                    )



                                                                                           

                                                                               

                    if (

                        backward_state_position in pending_forwards

                        and backward_state_position not in saved_backward_tensor_states

                        and (

                            backward_state_position != curr_backward_iter

                            or retain_graph

                        )

                    ):

                        saved_backward_tensor_states[backward_state_position] = [

                            rng_state.get_state() for rng_state in bwd_rng_states

                        ]



                                                    

                    if curr_backward_iter in saved_backward_tensor_states:

                        if backward_state_position != curr_backward_iter:

                            for bwd_state, saved_state in zip(

                                bwd_rng_states,

                                saved_backward_tensor_states[curr_backward_iter],

                            ):

                                bwd_state.set_state(saved_state)

                        if not retain_graph:

                            del saved_backward_tensor_states[curr_backward_iter]

                    else:

                        assert backward_state_position == curr_backward_iter



                    backward_state_position = curr_backward_iter + 1

                    if not retain_graph:

                        pending_forwards.remove(curr_backward_iter)

                    all_args.extend(bwd_rng_states)



                def impl_fn(double_ctx=None):

                    out = CompiledFunction._backward_impl(ctx, all_args)

                    return _backward_epilogue_functional(

                        CompiledFunction.metadata,

                        CompiledFunction.maybe_subclass_metadata,

                        out,

                    )



                needs_grad = torch.is_grad_enabled() and any(

                    t.requires_grad for t in all_args if isinstance(t, torch.Tensor)

                )

                if needs_grad:

                                     

                    return CompiledFunction._double_backward(ctx, impl_fn, all_args)

                else:

                    return impl_fn()



            @staticmethod

            def _double_backward(ctx, impl_fn, all_args):

                                                                                                

                                                                            

                                                                                 

                class CompiledFunctionBackward(torch.autograd.Function):

                                                                                       

                    _aot_id = aot_config.aot_id



                    @staticmethod

                    def forward(double_ctx, *unused_args):

                        return impl_fn(double_ctx)



                    @staticmethod

                    def backward(double_ctx, *args):

                        raise RuntimeError(

                            "torch.compile with aot_autograd does not currently support double backward"

                        )



                CompiledFunctionBackward._compiled_autograd_key = (                               

                    CompiledFunction._compiled_autograd_key

                )



                return CompiledFunctionBackward.apply(*all_args)



            @staticmethod

            def _backward_impl(ctx, all_args):

                from torch._inductor.async_compile import async_compile_pool_manager



                                                                                         

                assert not backward_state_indices, (

                    "BackwardState requires CompiledAutograd"

                )

                ctx.maybe_clear_saved_tensors()



                saved_tensors_use_once = (

                    not torch._C._autograd._get_current_graph_task_keep_graph()

                )



                if CompiledFunction.compiled_bw is None:

                    assert lazy_backward_info is not None

                    assert isinstance(

                        lazy_backward_info, AutogradLazyBackwardCompileInfo

                    )



                    if not saved_tensors_use_once:

                        fw_metadata.bw_donated_idxs = []

                                                                                                         

                        if (

                            hasattr(lazy_backward_info, "saved_context")

                            and hasattr(lazy_backward_info.saved_context, "fw_metadata")

                            and hasattr(

                                lazy_backward_info.saved_context.fw_metadata,                            

                                "bw_donated_idxs",

                            )

                        ):

                            lazy_backward_info.saved_context.fw_metadata.bw_donated_idxs = (                            

                                []

                            )



                    bw_module = lazy_backward_info.bw_module

                    placeholder_list = lazy_backward_info.placeholder_list

                    saved_context = lazy_backward_info.saved_context

                    saved_compile_context = lazy_backward_info.saved_compile_context



                    context = torch._C._DisableAutocast if disable_amp else nullcontext

                    metrics_context = get_metrics_context()

                    with (

                        tracing(saved_context),

                        compile_context(saved_compile_context),

                        async_compile_pool_manager(),

                        context(),

                        track_graph_compiling(aot_config, "backward"),

                        metrics_context,

                        dynamo_timed(

                            "backward._backward_impl",

                            phase_name="entire_backward_compile",

                            log_pt2_compile_event=True,

                            dynamo_compile_column_us="backward_cumulative_compile_time_us",

                            log_waitcounter=True,

                            waitcounter_name_override="entire_backward_compile",

                        ),

                        callback_handler.install_callbacks(

                            CallbackTrigger.LAZY_BACKWARD,

                            str(CompileContext.current_compile_id()),

                        ),

                    ):

                        CompileEventLogger.compilation_metric(is_forward=False)

                                                                  

                        CompiledFunction.compiled_bw = aot_config.bw_compiler(

                            copy.deepcopy(bw_module), placeholder_list

                        )

                                                

                        if try_save_cache_entry is not None:

                            try_save_cache_entry(

                                CompiledFunction.compiled_bw,

                                bw_module,

                                fw_metadata,

                                aot_config,

                            )



                if (

                    torch._functorch.config.donated_buffer

                    and not saved_tensors_use_once

                    and fw_metadata.bw_donated_idxs != []

                ):

                    torch._check(

                        False,

                        lambda: (

                            "This backward function was compiled with non-empty donated "

                            "buffers which requires create_graph=False and retain_graph=False. "

                            "Please keep backward(create_graph=False, retain_graph=False) "

                            "across all backward() function calls, or set "

                            "torch._functorch.config.donated_buffer=False to disable "

                            "donated buffer."

                        ),

                    )



                out = call_func_at_runtime_with_args(

                    CompiledFunction.compiled_bw,

                    all_args,

                    steal_args=True,

                    disable_amp=disable_amp,

                )

                return out



        compiled_function = RuntimeWrapper(

            indices_of_inps_to_detach=indices_of_inps_to_detach,

            trace_joint=True,

            disable_amp=disable_amp,

        ).post_compile(

            CompiledFunction.apply,

            aot_config,

            runtime_metadata=fw_metadata,

        )



        return compiled_function





@dataclass

class DebugAssertWrapper(CompilerWrapper):

    flat_requires_grad: list[Optional[bool]] = field(default_factory=list)



    def post_compile(

        self,

        compiled_fn,

        aot_config: AOTConfig,

        *,

        runtime_metadata: ViewAndMutationMeta,

    ):

        @wraps(compiled_fn)

        def debug_compiled_function(args: list[Any]):

                                                

                                                       

                                                                           

                                                



                                                                     

                                                                   

                                                                     

                                              

            for i, a in enumerate(args):

                can_require_grad = self.flat_requires_grad[i]

                if can_require_grad is None:

                    assert not isinstance(a, Tensor)

                elif not can_require_grad:

                    assert not a.requires_grad, format_guard_bug_msg(

                        aot_config,

                        f"{describe_input(i, aot_config)} would not require grad",

                    )



            return compiled_fn(args)



        return debug_compiled_function





def pre_compile(

    wrappers: list[CompilerWrapper],

    flat_fn: TraceFn,

    flat_args: list[FxValue],

    flat_args_descs: list[AOTInput],

    aot_config: AOTConfig,

    *,

    fw_metadata: ViewAndMutationMeta,

) -> tuple[TraceFn, list[FxValue], list[AOTInput], ViewAndMutationMeta]:

    

    for wrapper in wrappers:

        flat_fn, flat_args, flat_args_descs, fw_metadata = wrapper.pre_compile(

            flat_fn, flat_args, flat_args_descs, aot_config, fw_metadata=fw_metadata

        )

    return flat_fn, flat_args, flat_args_descs, fw_metadata





def post_compile(

    wrappers: list[CompilerWrapper],

    compiled_fn: Callable,

    aot_config: AOTConfig,

    *,

    runtime_metadata: ViewAndMutationMeta,

) -> tuple[Callable, ViewAndMutationMeta]:

    

    for wrapper in reversed(wrappers):

        compiled_fn = wrapper.post_compile(

            compiled_fn, aot_config, runtime_metadata=runtime_metadata

        )

    return compiled_fn, runtime_metadata





def make_runtime_safe(

    fw_metadata: ViewAndMutationMeta,

    maybe_subclass_meta: Optional[SubclassMeta],

):

    

    fw_metadata.make_runtime_safe()

    if maybe_subclass_meta is not None:

        maybe_subclass_meta.fw_metadata.make_runtime_safe()

        if maybe_subclass_meta.grad_input_metas:

            for meta in maybe_subclass_meta.grad_input_metas:

                if isinstance(meta, SubclassCreationMeta):

                    meta.make_runtime_safe()

