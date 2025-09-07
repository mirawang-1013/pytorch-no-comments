                     



import contextlib

import itertools

from contextlib import nullcontext

from functools import wraps

from typing import Any, Callable, Optional

from unittest.mock import patch



import torch

import torch._dynamo.logging

import torch.nn as nn

import torch.utils._pytree as pytree

import torch.utils.dlpack

from torch import Tensor

from torch._decomp.decompositions_for_rng import PhiloxStateTracker, rng_decompositions

from torch._dispatch.python import enable_python_dispatcher

from torch._dynamo import compiled_autograd

from torch._dynamo.utils import (

    CompileEventLogger,

    dynamo_timed,

    preserve_rng_state,

    set_feature_use,

)

from torch._guards import detect_fake_mode

from torch._inductor.cudagraph_utils import BoxedDeviceIndex

from torch._inductor.utils import BoxedBool

from torch._subclasses import FakeTensor, FakeTensorMode

from torch.export._tree_utils import reorder_kwargs

from torch.fx.experimental.proxy_tensor import make_fx

from torch.fx.experimental.symbolic_shapes import ShapeEnv





static_inputs_log = torch._logging.getArtifactLogger(

    __name__, "cudagraph_static_inputs"

)

from . import config

from ._aot_autograd.autograd_cache import (              

    AOTAutogradCache,

    autograd_cache_key,

    should_use_local_autograd_cache,

    should_use_remote_autograd_cache,

)

from ._aot_autograd.collect_metadata_analysis import (              

    run_functionalized_fw_and_collect_metadata,

)

from ._aot_autograd.descriptors import (

    AOTInput,

    BufferAOTInput,

    ParamAOTInput,

    PlainAOTInput,

)

from ._aot_autograd.frontend_utils import (

    _detect_attribute_assignment,

    _try_get_metadata_from_dynamo,

    construct_fake_mode,

    process_inputs,

)

from ._aot_autograd.functional_utils import (              

    _check_if_mutation_can_be_in_graph,

    are_all_mutations_hidden_from_autograd,

    are_all_mutations_under_no_grad_or_inference_mode,

    assert_functional_graph,

    from_fun,

    gen_alias_from_base,

    has_data_mutation,

    has_metadata_mutation,

    is_fun,

    sync_functional_tensor,

    to_fun,

)

from ._aot_autograd.graph_capture_wrappers import (              

    aot_dispatch_subclass,

    create_functional_call,

    create_functionalized_fn,

    create_functionalized_rng_ops_wrapper,

    create_joint,

    fn_input_mutations_to_outputs,

    fn_prepped_for_autograd,

)

from ._aot_autograd.graph_compile import (              

    aot_stage1_graph_capture,

    aot_stage2_compile,

    aot_stage2_export,

)

from ._aot_autograd.input_output_analysis import (              

    compute_overlapping_inputs,

    create_graph_signature,

    create_synthetic_base_metadata,

    remove_dupe_metadata,

)

from ._aot_autograd.logging_utils import (              

    callback_set,

    describe_input,

    format_guard_bug_msg,

    get_aot_compilation_context,

    get_aot_graph_name,

    get_graph_being_compiled,

    graph_being_compiled,

    model_name,

    nth_graph,

    set_model_name,

    setup_stacktrace_preservation_hooks,

    track_graph_compiling,

)

from ._aot_autograd.runtime_wrappers import (              

    AOTDedupeWrapper,

    AOTSyntheticBaseWrapper,

)

from ._aot_autograd.schemas import (              

    AOTConfig,

    AOTDispatchCompiler,

    AOTGraphCapture,

    AOTState,

    BackwardSignature,

    FakifiedFlatArgs,

    FQN,

    GraphInputName,

    GraphOutputName,

    GraphSignature,

    InputAliasInfo,

    JointWithDescriptors,

    MutationType,

    OutputAliasInfo,

    OutputType,

    SerializableAOTDispatchCompiler,

    SubclassCreationMeta,

    SubclassMeta,

    TensorAlias,

    ViewAndMutationMeta,

)

from ._aot_autograd.subclass_utils import (              

    requires_subclass_dispatch,

    unwrap_tensor_subclasses,

    unwrap_tensor_subclasses_with_indices_to_original,

    wrap_tensor_subclasses,

    wrap_tensor_subclasses_maybe_joint,

)

from ._aot_autograd.utils import (              

    _get_autocast_states,

    _get_symint_hints,

    call_func_at_runtime_with_args,

    create_tree_flattened_fn,

    KNOWN_TYPES,

    make_boxed_compiler,

    make_boxed_func,

    maybe_to_fresh_input,

    normalize_as_list,

    partial_flatten_asdict,

    root_module_when_exporting_non_strict,

    simple_wraps,

    strict_zip,

)

from .partitioners import default_partition





zip = strict_zip



                                                                   

                                                                    

                                                                

                                                                   

                                                                

 

                                                                      

                                                                   

                                                                  

                                                                    

                                                                         

AOT_COUNTER = itertools.count()



                                                                                                                       

                                                                                                                       

 

                                                                                                              

                                                                                                   

 

                                                                                                             

                                              

                                                                                                       

 

                                           

 

                                                                                                

                                                              

                                                                                         

                                                                                                                

                                                                   

                                                                                                                   

 

                              

           

               

                    

                

 

                                                

                    

                                                                          

                                                                                            

 

                                                

 

                                

                          

                            

                           

 

                                                      

                                                        

                  

                   

 

                                   

                                                

                           

 

                          

                                                 

                        

                

 

                                                                                                 

                                                                                       

                                                      

                                                    

                                                                                                         

                             





                                               

 

                                                                                                  

                                                                                                                    

 

                              

           

            

                    

                

 

                                                                                      

                                

                       

                            

                           

 

                                                                

                                        

                  

                   

 

                                   

                                                

                           

 

                          

                                                 

                              

                





                                                                

 

                                                                                           

      

                                                                                                                     

                                                                                                                      

                     

                                                     

                                                         

                                                                                                                             

 

                                                              

                                                                                                                               

                                                                                                                                

                                                                                                            

                                                                                   

                                                                                                                                    

                                                                                                                         

                                                                                                                               

                                                                                                                       

                                             

                                                                                                                       

                                       

 

                                                                                     

                                                                           

                                                                                         

                                                                                                           

                                                                                                     

                            

 

                              

           

                  

                             

                                  

                       

 

                                                                                      

                                

                  

                             

                                  

                                                        

                                     

 

                                                          

                                               

                                                 

                  

                   

 

                                   

                                                          

                                     

 

                          

                                                           

                                      

                                           

                                             

                                                      

                                               





                                                                  

 

                                                                                                                         

                                                                                                              

                                                                                                                

                                   

 

                                                                                                           

                                                                                                    

                                  

 

                                                                  

 

                              

                   

               

                      

                

                  

 

                                                                                      

                                  

                          

                                    

                          

                                         

                                      

                           

 

                                                                  

                                                 

                                                     

                                                    

                                        

                     

                      

 

                                      

                                                   

                           

 

                                                            

                                                                                          

                                  

                                         

                                                    

                                                                                                       

                        

                





                                                              

 

                                                                                          

                                                                                         

                                    

 

                                                                                        

                                                        

                                                                            

                                                                              

                                                              

                                                             

 

                                                                           

                                                                    

                                                                      

                                                                          

                                                                          

                          

 

                                                                          

                                                                       

                                                                     

                                                                         

                                                                    

 

                                                                             

                                                                          

                                       



                                             

 

                                                

                                                                                   

                                                                              

                                                                             

                                                                               

                                                                              

                     

 

                               

                                                                     

                      

                                                                      

                        

                                 

 

                                                                    

                                                                                 

                                        

                                                               

                                                                          

                                                       

 

                                                                              

                                                                                

                                                                         

                                                                                  

                                                                             

          

 

                       

                                           

                                                                     

                      

                                                                      

                        

                                                        

                         



 

 

                                                                                                                       

                                                                                                                       





aot_autograd_decompositions = {}





def create_aot_state(

    stack: contextlib.ExitStack,

    flat_fn,

    fake_flat_args: FakifiedFlatArgs,

    flat_args_descs: list[AOTInput],

    aot_config: AOTConfig,

    fake_mode: FakeTensorMode,

    shape_env: Optional[ShapeEnv],

) -> AOTState:

    



                                                                              

                                                      

    stack.enter_context(

        dynamo_timed("create_aot_dispatcher_function", log_pt2_compile_event=True)

    )



                                   

                                                                            

                                                                           



    if aot_config.decompositions is None:

        aot_config.decompositions = {}



    aot_config.decompositions = {

        **aot_autograd_decompositions,

        **aot_config.decompositions,

    }



    if config.functionalize_rng_ops:

                                                                             

        aot_config.decompositions = {

            **rng_decompositions,

            **aot_config.decompositions,

        }



                                                                           

                   



    python_dispatcher_mode = (

        enable_python_dispatcher() if shape_env is not None else nullcontext()

    )



                                                                  

                                                                            

                                                                                 

                                        

    stack.enter_context(torch.autograd.set_multithreading_enabled(False))

    stack.enter_context(preserve_rng_state())

    stack.enter_context(fake_mode)

    stack.enter_context(python_dispatcher_mode)

    stack.enter_context(PhiloxStateTracker())

    stack.enter_context(

        torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing()

    )



    from torch._library.fake_class_registry import FakeScriptObject, maybe_to_fake_obj



                                                           

                                                                                

                        

    def _dup_fake_script_obj(fake_flat_args):

        return [

            maybe_to_fake_obj(detect_fake_mode(fake_flat_args), arg.real_obj)

            if isinstance(arg, FakeScriptObject)

            else arg

            for arg in fake_flat_args

        ]



    needs_autograd = any(

        x.requires_grad for x in fake_flat_args if isinstance(x, Tensor)

    )



    with enable_python_dispatcher():

                                                                   

                                                                       

        with patch("torch.cuda.set_rng_state", lambda *args: None):

            mod = root_module_when_exporting_non_strict(flat_fn)

            if mod is not None:

                ctx = _detect_attribute_assignment(mod)

            else:

                ctx = nullcontext()



            if torch._functorch.config.fake_tensor_propagate_real_tensors:

                                                                     

                                                       

                dynamo_timed_ctx = nullcontext()

            else:

                dynamo_timed_ctx = dynamo_timed(

                    "aot_collect_metadata", log_pt2_compile_event=True

                )



            with dynamo_timed_ctx, ctx:

                fw_metadata = run_functionalized_fw_and_collect_metadata(

                    flat_fn,

                    flat_args_descs=flat_args_descs,

                    static_input_indices=aot_config.static_input_indices,

                    keep_input_mutations=aot_config.keep_inference_input_mutations,

                    is_train=needs_autograd,

                    pre_dispatch=aot_config.pre_dispatch,

                    is_export=aot_config.is_export,

                )(*_dup_fake_script_obj(fake_flat_args))



            req_subclass_dispatch = requires_subclass_dispatch(

                fake_flat_args, fw_metadata

            )

            CompileEventLogger.try_add_pt2_compile(

                "backend_compile", requires_subclass_dispatch=req_subclass_dispatch

            )



            output_and_mutation_safe = not any(

                x.requires_grad

                                                                              

                                                                                                       

                                                                                                    

                                                 

                and not (

                    x.output_type in (OutputType.alias_of_input, OutputType.is_input)

                    and fw_metadata.input_info[x.base_idx].requires_grad

                )

                for x in fw_metadata.output_info

            ) and not any(

                x.requires_grad

                and x.mutates_data

                and not x.mutations_under_no_grad_or_inference_mode

                and not x.mutations_hidden_from_autograd

                for x in fw_metadata.input_info

            )



            if needs_autograd and output_and_mutation_safe:

                                                                    

                                                                       

                                                         

                needs_autograd = False

                                                                                          

                                                                                          

                                                            

                                                                                                

                                              

                if req_subclass_dispatch:

                    fw_metadata = run_functionalized_fw_and_collect_metadata(

                        flat_fn,

                        flat_args_descs=flat_args_descs,

                        keep_input_mutations=aot_config.keep_inference_input_mutations,

                        is_train=False,

                        pre_dispatch=aot_config.pre_dispatch,

                        static_input_indices=aot_config.static_input_indices,

                    )(*fake_flat_args)

                else:

                    fw_metadata = ViewAndMutationMeta(

                        input_info=fw_metadata.input_info,

                        output_info=fw_metadata.output_info,

                        num_intermediate_bases=fw_metadata.num_intermediate_bases,

                        keep_input_mutations=aot_config.keep_inference_input_mutations,

                        traced_tangents=fw_metadata.traced_tangents,

                        traced_tangents_descs=fw_metadata.traced_tangents_descs,

                        subclass_inp_meta=fw_metadata.subclass_inp_meta,

                        subclass_fw_graph_out_meta=fw_metadata.subclass_fw_graph_out_meta,

                        subclass_tangent_meta=fw_metadata.subclass_tangent_meta,

                        is_train=False,

                        tokens=fw_metadata.tokens,

                        static_input_indices=fw_metadata.static_input_indices,

                    )



    if fw_metadata.num_intermediate_bases > 0:

        assert not req_subclass_dispatch, f"""\
torch.compile is currently being used with tensor subclass inputs.
We are attempting to a compile a graph with two graph outputs
that alias one another, specifically output indices:

    {[i for i, x in enumerate(fw_metadata.output_info) if x.output_type == OutputType.alias_of_intermediate]}

ANY output aliasing (even for regular tensors) is currently unsupported if
there are any subclass outputs. If you run into this, please file a github
issue"""



    if aot_config.is_export:

                                                                                             

                                                                

                                                                                                    

        if len([x for x in fw_metadata.input_info if x.mutates_metadata]) != 0:

            raise RuntimeError(

                f"""\
Found an input that received a metadata mutation, through e.g. a call to `.resize_()` or `.transpose_()`.
This is currently banned in the aot_export workflow. If you need this functionality, please file a github issue.

fw_metadata={str(fw_metadata)}"""

            )

                                                                                

                                                                                      

                                                                                                

                                                                                                      

        if (

            len(

                [

                    x

                    for x in fw_metadata.input_info

                    if x.requires_grad and x.mutates_data

                ]

            )

            != 0

            and aot_config.export_trace_joint

        ):

            raise RuntimeError(

                f"""\
Found a graph input that requires gradients, and received a mutation.
This is currently banned in the aot_export workflow. If you need this functionality, please file a github issue.

fw_metadata={str(fw_metadata)}"""

            )

        if req_subclass_dispatch:

            raise RuntimeError(

                """\
aot_export is not currently supported with traceable tensor subclass.
If you need this feature, please comment on <CREATE_ISSUE_LINK>"""

            )



                                                                                                    

                                                                                                        

        if config.functionalize_rng_ops:

            raise RuntimeError(

                """\
Functionalized RNG is not currently supported in the aot_export workflow. Please file a github issue,
or otherwise set torch._functorch.config.functionalize_rng_ops = False."""

            )



    return AOTState(

        needs_autograd=needs_autograd,

        flat_args=_dup_fake_script_obj(fake_flat_args),

        flat_args_descs=flat_args_descs,

        fw_metadata=fw_metadata,

                                           

        aot_config=aot_config,

        stack=stack,

    )





def aot_function(

    fn: Callable,

    fw_compiler: Callable,

    bw_compiler: Optional[Callable] = None,

    partition_fn: Callable = default_partition,

    decompositions: Optional[dict] = None,

    num_params_buffers: int = 0,

    keep_inference_input_mutations: bool = False,

    inference_compiler: Optional[Callable] = None,

    *,

                                                 

    dynamic=False,

    enable_log=True,

) -> Callable:

    



    if bw_compiler is None:

        bw_compiler = fw_compiler

    if inference_compiler is None:

        inference_compiler = fw_compiler

    aot_config = AOTConfig(

        fw_compiler=fw_compiler,

        bw_compiler=bw_compiler,

        inference_compiler=inference_compiler,

        partition_fn=partition_fn,

        decompositions=decompositions,

        num_params_buffers=num_params_buffers,

        aot_id=next(AOT_COUNTER),

        keep_inference_input_mutations=keep_inference_input_mutations,

        dynamic_shapes=dynamic,

        aot_autograd_arg_pos_to_source=None,

        is_export=False,

        no_tangents=False,

        enable_log=enable_log,

    )

    cached_res = None



    @wraps(fn)

    def returned_function(*args, **kwargs):

        nonlocal cached_res

                                     

        flat_args = pytree.arg_tree_leaves(*args, **kwargs)



                                                       

        if cached_res is None:

            flat_fn, out_spec = create_tree_flattened_fn(fn, args, kwargs)

            (fake_mode, shape_env) = construct_fake_mode(flat_args, aot_config)

            fake_flat_args: FakifiedFlatArgs = process_inputs(

                flat_args, aot_config, fake_mode, shape_env

            )

                                                                               

                                                                

            fake_flat_args_descs = [

                PlainAOTInput(i) for i in range(len(fake_flat_args))

            ]

            with contextlib.ExitStack() as stack:

                aot_state = create_aot_state(

                    stack,

                    flat_fn,

                    fake_flat_args,

                    fake_flat_args_descs,

                    aot_config,

                    fake_mode,

                    shape_env,

                )

                aot_graph_capture = aot_stage1_graph_capture(aot_state, flat_fn)

                compiled_fn, _ = aot_stage2_compile(aot_state, aot_graph_capture)

            cached_res = (compiled_fn, out_spec)



        cached_fn, out_spec = cached_res

        out = cached_fn(flat_args)

        return out_spec.unflatten(out)



    return returned_function





def aot_module(mod: nn.Module, *args, **kwargs) -> nn.Module:

    

                                              

    torch._dynamo.utils.assert_no_fake_params_or_buffers(mod)



    def functional_call(named_params, named_buffers, *args, **kwargs):

        params_and_buffers = {**named_params, **named_buffers}

        return torch.func.functional_call(mod, params_and_buffers, args, kwargs)



    named_params = dict(mod.named_parameters(remove_duplicate=False))

    named_buffers = dict(mod.named_buffers(remove_duplicate=False))

    num_params_buffers = len(named_params) + len(named_buffers)

    compiled_f = aot_function(

        functional_call, *args, num_params_buffers=num_params_buffers, **kwargs

    )



    class AOTModule(nn.Module):

        def __init__(self) -> None:

            super().__init__()

            self.orig_module = mod



        def forward(self, *args, **kwargs):

            return compiled_f(

                named_params,

                named_buffers,

                *args,

                **kwargs,

            )



    return AOTModule()





def prepare_aot_module_simplified(

    mod: nn.Module,

    args,

    kwargs,

    fw_compiler: Optional[AOTDispatchCompiler],

    bw_compiler: Optional[AOTDispatchCompiler],

    partition_fn: Callable,

    decompositions: dict,

    keep_inference_input_mutations,

    inference_compiler: Optional[AOTDispatchCompiler],

    boxed_forward_device_index: BoxedDeviceIndex,

    ignore_shape_env: bool,

    flatten: bool,

    *,

    force_non_lazy_backward_lowering: bool = False,

):

    if not flatten:

        assert kwargs is None

    elif kwargs is None:

        kwargs = {}



                                                                         

                                                      

    params = dict(mod.named_parameters(remove_duplicate=False))

    buffers = dict(dict(mod.named_buffers(remove_duplicate=False)))



    params_flat, params_spec = list(params.values()), list(params.keys())

    params_len = len(params_flat)



    buffers_flat, buffers_spec = list(buffers.values()), list(buffers.keys())

    buffers_len = len(buffers_flat)



    params_buffers = {**params, **buffers}

    params_buffers_flat = params_flat + buffers_flat

    params_buffers_spec = params_spec + buffers_spec



                                                             



                                                                      

                                      

    functional_call = create_functional_call(

        mod, params_buffers_spec, params_len + buffers_len, strict_out_tuple=not flatten

    )



    full_args = [*params_flat, *buffers_flat, *args]

    in_spec, out_spec = None, None

    if flatten:

        functional_call, out_spec = create_tree_flattened_fn(

            functional_call, full_args, kwargs

        )

        full_args, in_spec = pytree.tree_flatten((full_args, kwargs))



    del kwargs



                          



    full_args_descs = []

    full_args_descs.extend(ParamAOTInput(fqn) for fqn in params_spec)

    full_args_descs.extend(BufferAOTInput(fqn) for fqn in buffers_spec)

                                                                

    full_args_descs.extend(

        PlainAOTInput(i) for i in range(len(full_args) - len(full_args_descs))

    )



                                                                          

                                              

    if tracing_context := torch._guards.TracingContext.try_get():

                                                                           

                 

        tracing_context.params_flat = params_buffers_flat

        (

            tracing_context.params_flat_unwrap_subclasses,

            tracing_context.params_unwrapped_to_flat_index,

        ) = unwrap_tensor_subclasses_with_indices_to_original(params_buffers_flat)



                                                                                  

    (

        aot_autograd_arg_pos_to_source,

        static_input_indices,

    ) = _try_get_metadata_from_dynamo(mod, params_buffers.keys(), len(full_args))



    dynamic_shapes = False

    for x in full_args:

        if isinstance(x, FakeTensor):

            dynamic_shapes = x.fake_mode.shape_env is not None

            break



    aot_config = AOTConfig(

        fw_compiler=fw_compiler,

        bw_compiler=bw_compiler,

        inference_compiler=inference_compiler,

        partition_fn=partition_fn,

        decompositions=decompositions,

        num_params_buffers=params_len + buffers_len,

        aot_id=next(AOT_COUNTER),

        keep_inference_input_mutations=keep_inference_input_mutations,

        dynamic_shapes=dynamic_shapes,

        aot_autograd_arg_pos_to_source=aot_autograd_arg_pos_to_source,

        static_input_indices=static_input_indices,

        is_export=False,

        no_tangents=False,

        cache_info=None,

        ignore_shape_env=ignore_shape_env,

        precompile_backend_id=getattr(mod, "_backend_id", None),

        force_non_lazy_backward_lowering=force_non_lazy_backward_lowering,

    )

    fake_mode, shape_env = construct_fake_mode(full_args, aot_config)

                                                                               

    fake_flat_args = process_inputs(

        full_args, aot_config, fake_mode, shape_env, ignore_shape_env

    )



    return (

        functional_call,

        params_buffers_flat,

        params_spec,

        buffers_spec,

        fake_flat_args,

        full_args_descs,

        aot_config,

        fake_mode,

        shape_env,

        in_spec,

        out_spec,

    )





def aot_module_simplified(

    mod: nn.Module,

    args,

    fw_compiler: AOTDispatchCompiler,

    bw_compiler: Optional[AOTDispatchCompiler] = None,

    partition_fn: Callable = default_partition,

    decompositions: Optional[dict] = None,

    keep_inference_input_mutations=False,

    inference_compiler: Optional[AOTDispatchCompiler] = None,

                                                                             

                     

    cudagraphs: Optional[BoxedBool] = None,

    boxed_forward_device_index: Optional[BoxedDeviceIndex] = None,

    ignore_shape_env: bool = False,

) -> nn.Module:

    



    if cudagraphs is None:

        cudagraphs = BoxedBool(torch._inductor.config.triton.cudagraphs)

    if bw_compiler is None:

        bw_compiler = fw_compiler

    if inference_compiler is None:

        inference_compiler = fw_compiler



    with contextlib.ExitStack() as stack:

        (

            functional_call,

            params_buffers_flat,

            _params_spec,

            _buffers_spec,

            fake_flat_args,

            full_args_descs,

            aot_config,

            fake_mode,

            shape_env,

            _in_spec,

            _out_spec,

        ) = prepare_aot_module_simplified(

            mod,

            args,

            None,

            fw_compiler,

            bw_compiler,

            partition_fn,

            decompositions,

            keep_inference_input_mutations,

            inference_compiler,

            boxed_forward_device_index,

            ignore_shape_env,

            flatten=False,

        )



        compiled_fn = None



        if isinstance(fw_compiler, SerializableAOTDispatchCompiler):

            local = should_use_local_autograd_cache()

            remote = should_use_remote_autograd_cache()

            if local or remote:

                set_feature_use("aot_autograd_remote_cache", remote)

                compiled_fn = AOTAutogradCache.try_load(

                    mod,

                    fake_flat_args,

                    aot_config,

                    cudagraphs,

                    boxed_forward_device_index,

                    local,

                    remote,

                )



        if compiled_fn is None:

            stack.enter_context(compiled_autograd._disable())

            aot_state = create_aot_state(

                stack,

                functional_call,

                fake_flat_args,

                full_args_descs,

                aot_config,

                fake_mode,

                shape_env,

            )

            aot_graph_capture = aot_stage1_graph_capture(aot_state, functional_call)

            compiled_fn, _ = aot_stage2_compile(aot_state, aot_graph_capture)



    if isinstance(mod, torch._dynamo.utils.GmWrapper):

                                                                                  

                                                                            

                                                                             

                                                                          

        def forward(runtime_args: list[Any]):

            flat_args = []

            flat_args.extend(params_buffers_flat)

            flat_args.extend(runtime_args)

            runtime_args.clear()

            return compiled_fn(flat_args)



    else:

                                                                              

                                                                         

                                                                         

                                               

                                                                                 

        def forward(*runtime_args: tuple[Any]):

            full_args = []

            full_args.extend(params_buffers_flat)

            full_args.extend(runtime_args)

            return compiled_fn(full_args)



                          

    forward.zero_grad = mod.zero_grad

    forward.named_parameters = mod.named_parameters

    forward.named_buffers = mod.named_buffers



    return forward





def boxed_nop_preserve_node_meta(fx_g, example_inputs):

    def run(args):

        with torch.fx.traceback.preserve_node_meta():

            return torch.fx.Interpreter(fx_g).boxed_run(args)



    run._boxed_call = True

    return run





def aot_export_joint_with_descriptors(

    stack: contextlib.ExitStack,

    mod: nn.Module,

    args,

    kwargs=None,

    *,

    decompositions: Optional[dict] = None,

    keep_inference_input_mutations=False,

    ignore_shape_env=False,

    fw_compiler: Optional[AOTDispatchCompiler] = boxed_nop_preserve_node_meta,

    bw_compiler: Optional[AOTDispatchCompiler] = boxed_nop_preserve_node_meta,

) -> JointWithDescriptors:

    



    (

        functional_call,

        _params_buffers_flat,

        params_spec,

        buffers_spec,

        fake_flat_args,

        full_args_descs,

        aot_config,

        fake_mode,

        shape_env,

        in_spec,

        out_spec,

    ) = prepare_aot_module_simplified(

        mod,

        args,

        kwargs,

        fw_compiler,

        bw_compiler,

        default_partition,

        decompositions,

        keep_inference_input_mutations,

        None,

        None,

        ignore_shape_env,

        flatten=True,

                                                                        

                                                                        

                                                                          

                                                                       

                  

        force_non_lazy_backward_lowering=True,

    )



                                                                           

                        

    stack.enter_context(compiled_autograd._disable())



    aot_state = create_aot_state(

        stack,

        functional_call,

        fake_flat_args,

        full_args_descs,

        aot_config,

        fake_mode,

        shape_env,

    )



                          

    aot_graph_capture = aot_stage1_graph_capture(aot_state, functional_call)



    assert out_spec.spec is not None



    return JointWithDescriptors(

        _aot_state=aot_state,

        _aot_graph_capture=aot_graph_capture,

        params_spec=params_spec,

        buffers_spec=buffers_spec,

        in_spec=in_spec,

        out_spec=out_spec.spec,

    )





def aot_compile_joint_with_descriptors(jd: JointWithDescriptors) -> callable:

    

    compiled_fn, _ = aot_stage2_compile(jd._aot_state, jd._aot_graph_capture)



                                                       

    @simple_wraps(compiled_fn)

    @torch._dynamo.nonstrict_trace                               

    def unflattened_compiled_fn(*args, **kwargs):

        flat_inputs = pytree.tree_flatten((args, reorder_kwargs(kwargs, jd.in_spec)))[0]

                                                

        flat_outputs = compiled_fn(flat_inputs)

        return pytree.tree_unflatten(flat_outputs, jd.out_spec)



    return unflattened_compiled_fn





def aot_export_module(

    mod: nn.Module,

    args,

    *,

    decompositions: Optional[dict] = None,

                                                           

                                                                  

    trace_joint: bool,

                                                                            

                                                                                            

    output_loss_index: Optional[int] = None,

    pre_dispatch: bool = False,

                                                                                                                                 

    dynamic_shapes: Optional[bool] = None,

    kwargs=None,

) -> tuple[torch.fx.GraphModule, GraphSignature]:

    

    if pre_dispatch and trace_joint:

        raise RuntimeError("pre_dispatch is not supported when trace_joint is True.")

    named_parameters = dict(mod.named_parameters(remove_duplicate=False))

    named_buffers = dict(mod.named_buffers(remove_duplicate=False))



    params_and_buffers = {

        **dict(named_parameters),

        **dict(named_buffers),

    }

    params_and_buffers_flat, params_spec = pytree.tree_flatten(params_and_buffers)

    params_and_buffers_flat = tuple(params_and_buffers_flat)

    params_len = len(params_and_buffers_flat)



    kwargs = kwargs or {}



    functional_call = create_functional_call(

        mod, params_spec, params_len, store_orig_mod=True

    )



    num_fw_outs = None



    if trace_joint:

                                                                                                      

                                                                              

                                                                                      

                                   

        def fn_to_trace(*args):

            nonlocal num_fw_outs

            out = functional_call(*args)

            if output_loss_index is None:

                raise RuntimeError(

                    """\
If trace_joint=Trueit is required that one of your forward outputs must be a scalar loss.
You must specify the which (index) output is the loss with output_loss_index."""

                )

            if isinstance(out, (torch.Tensor)):

                out = (out,)

            if not isinstance(out, (tuple, list)):

                raise RuntimeError(

                    f"Expected forward output to be either a tensor or a list/tuple of tensors. found {type(out)}"

                )



            for i, o in enumerate(out):

                                                                                                  

                                                                                    

                                                                                                   

                                    

                                                       

                if o.requires_grad and i != output_loss_index:

                    raise RuntimeError(

                        f"""\
Found an output of the forward that requires gradients, that was not the scalar loss.
We require all outputs to the forward that are not the scalar loss to not require gradient,
because we will only compute a backward graph against the scalar loss.
You can fix this by calling .detach() on each of your forward outputs that is not the loss.
You specified that output index {output_loss_index} is the loss, but we found that
the output at index {i} requires gradients."""

                    )

            out_loss = out[output_loss_index]

            num_fw_outs = len(out)

            if not out_loss.requires_grad:

                raise RuntimeError(

                    f"""\
The output at index {output_loss_index} was marked as the loss, but it does not require gradients"""

                )

            if out_loss.numel() != 1:

                raise RuntimeError(

                    f"""\
We require the output marked as the loss (at index {output_loss_index}) to be a scalar, but it has shape {out_loss.shape}"""

                )

            return out



        ctx = nullcontext

    else:

                                                                                     

                                                                                                       

        ctx = nullcontext if pre_dispatch else torch.no_grad

        fn_to_trace = functional_call



    full_args = []

                       

                                                                            

                                                                        

                                                                           

               

    full_args.extend(params_and_buffers_flat)

                          

    full_args.extend(args)



    with ctx():

        fx_g, metadata, in_spec, out_spec = _aot_export_function(

            fn_to_trace,

            full_args,

            decompositions=decompositions,

            num_params_buffers=params_len,

            no_tangents=True,

            pre_dispatch=pre_dispatch,

            dynamic_shapes=dynamic_shapes,

            trace_joint=trace_joint,

            kwargs=kwargs,

        )



                                                                    

    if trace_joint:



        @wraps(functional_call)

        def flattened_joint(*args):

                                                                                                        

                                                                                        

                                                            

                                                                                                

                                                         

                      

                                                                                               

                                           

                                                                                                  

                                                                                             

                                                                                  

                                                                                  

                                                          

                                                                                             

                                                                                     

                                                              

            fake_tangents = [

                None

                for _ in range(

                    metadata.num_outputs + metadata.num_mutated_inp_runtime_indices

                )

            ]

            fw_outs, gradients = fx_g(args, fake_tangents)

            assert len(gradients) == len(args)

            output_gradients = []

            for a, grad in zip(args, gradients):

                if isinstance(a, torch.Tensor) and a.requires_grad:

                    assert grad is not None, """\
Found a parameter that did not receive a gradient.
"This is most likely a bug, but if this needs to be supported please comment on this Github issue:
https://github.com/pytorch/pytorch/issues/101192
"""

                    output_gradients.append(grad)

                else:

                    assert grad is None

            return *fw_outs, *output_gradients



        fx_g = make_fx(flattened_joint, record_module_stack=True)(*full_args)



    user_args_flat = pytree.arg_tree_leaves(*args, **kwargs)

    return fx_g, create_graph_signature(

        fx_g,

        metadata,

        in_spec,

        out_spec,

        user_args_flat=user_args_flat,

        params_and_buffers_flat=params_and_buffers_flat,

        param_names=list(named_parameters.keys()),

        buffer_names=list(named_buffers.keys()),

        trace_joint=trace_joint,

        num_user_fw_outs=num_fw_outs,

        loss_index=output_loss_index,

    )





def aot_export_joint_simple(

    func: Callable,

    args,

    *,

    trace_joint: bool,

                                                                                

                                                    

                                                                          

    num_params_buffers: int = 0,

    decompositions: Optional[dict] = None,

) -> torch.fx.GraphModule:

    

    if trace_joint:

        ctx = nullcontext

    else:

                                                                                     

        ctx = torch.no_grad



    with ctx():

        fx_g, metadata, in_spec, out_spec = _aot_export_function(

            func,

            args,

            decompositions=decompositions,

            trace_joint=trace_joint,

        )

        in_spec, _kw_in_spec = in_spec.children_specs

                                                                                               

                                                                                     

                                                                       

                                                                                 



                        

    if (

        len([x for x in metadata.input_info if x.mutates_data or x.mutates_metadata])

        != 0

    ):

        raise RuntimeError(

            f"aot_export_joint_simple does not support input mutations. {str(metadata)}"

        )

                        

    if (

        len([x for x in metadata.output_info if x.output_type != OutputType.non_alias])

        != 0

    ):

        raise RuntimeError(

            f"aot_export_joint_simple does not support outputs that alias inputs. {str(metadata)}"

        )

                

    if in_spec.is_leaf():

        raise RuntimeError(

            f"aot_export_joint_simple requires inputs to be a single list/tuple. in_spec={str(in_spec)}"

        )

    if not all(child.is_leaf() for child in in_spec.children_specs):

        raise RuntimeError(

            f"aot_export_joint_simple requires individual inputs not to be pytrees. in_spec={str(in_spec)}"

        )

    if out_spec.is_leaf():

        raise RuntimeError(

            f"aot_export_joint_simple requires outputs to be a single list/tuple. out_spec={str(out_spec)}"

        )

    if not all(child.is_leaf() for child in out_spec.children_specs):

        raise RuntimeError(

            f"aot_export_joint_simple requires individual outputs not to be pytrees. out_spec={str(out_spec)}"

        )

                                                                       

                                                                    



    if config.debug_assert:

                                                                                                            

        fw_module, _bw_module = aot_config.default_partition(              

            fx_g,

            args,

            num_fwd_outputs=len(fw_metadata.output_infos),              

        )

                                                                    

        fake_mode = detect_fake_mode(args)

        if fake_mode is None:

            fake_mode = FakeTensorMode()

        with fake_mode:

            fw_module(*args)

    return fx_g





                                                                          

                                                             

                                                                                               

                                                                                     

def _aot_export_function(

    func: Callable,

    args,

    *,

    num_params_buffers: int = 0,

    decompositions: Optional[dict] = None,

                                                                                        

                                                            

                                                                         

                                                                               

                                                                                     

                                         

                                                                                             

    no_tangents: bool = False,

    pre_dispatch: bool = False,

                                                                                                     

    dynamic_shapes: Optional[bool] = None,

    keep_input_mutations: bool = False,

                                                                              

    trace_joint: bool = False,

    kwargs=None,

) -> tuple[torch.fx.GraphModule, ViewAndMutationMeta, pytree.TreeSpec, pytree.TreeSpec]:

    kwargs = kwargs or {}



    flat_fn, out_spec = create_tree_flattened_fn(func, args, kwargs)

    flat_args, in_spec = pytree.tree_flatten((args, kwargs))



    fake_mode = None

    if dynamic_shapes is None:

                                                                  

        fake_mode = detect_fake_mode(flat_args)

        if (

            fake_mode is None

            and hasattr(func, "_orig_mod")

            and isinstance(func._orig_mod, torch.fx.GraphModule)

        ):

            vals = [

                node.meta["val"]

                for node in func._orig_mod.graph.nodes

                if "val" in node.meta

            ]

            fake_mode = detect_fake_mode(vals)

        dynamic_shapes = fake_mode is not None and fake_mode.shape_env is not None



                                                                      

                                              

                                                                                 

    aot_config = AOTConfig(

        fw_compiler=None,

        bw_compiler=None,

        inference_compiler=None,

        partition_fn=None,

        decompositions=decompositions,

        num_params_buffers=num_params_buffers,

        aot_id=next(AOT_COUNTER),

                                                                                    

                                                              

                                              

        keep_inference_input_mutations=keep_input_mutations,

        dynamic_shapes=dynamic_shapes,

        aot_autograd_arg_pos_to_source=None,

        is_export=True,

        no_tangents=no_tangents,

        pre_dispatch=pre_dispatch,

        export_trace_joint=trace_joint,

    )

    if fake_mode is None:

        fake_mode, shape_env = construct_fake_mode(flat_args, aot_config)

    else:

        shape_env = fake_mode.shape_env

    fake_flat_args = process_inputs(flat_args, aot_config, fake_mode, shape_env)

                                                          

    fake_flat_args_descs = [PlainAOTInput(i) for i in range(len(fake_flat_args))]



    with contextlib.ExitStack() as stack:

        aot_state = create_aot_state(

            stack,

            flat_fn,

            fake_flat_args,

            fake_flat_args_descs,

            aot_config,

            fake_mode,

            shape_env,

        )

        aot_graph_capture = aot_stage1_graph_capture(aot_state, flat_fn)

        fx_g, meta = aot_stage2_export(aot_state, aot_graph_capture)



    return fx_g, meta, in_spec, out_spec.spec





compiled_function = aot_function

compiled_module = aot_module

