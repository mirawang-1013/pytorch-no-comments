from __future__ import annotations



import contextlib

import copy

import enum

import functools

import io

import itertools

import json

import logging

import os

import sys

import time

import warnings

from abc import ABC, abstractmethod

from collections import defaultdict

from contextlib import AbstractContextManager

from dataclasses import dataclass

from inspect import currentframe

from itertools import count

from operator import attrgetter

from typing import Any, Callable, Optional, TYPE_CHECKING, TypeVar, Union

from typing_extensions import Never, override, ParamSpec, Protocol, TypedDict, Unpack

from unittest import mock



import torch._inductor.async_compile

import torch.fx

import torch.utils._pytree as pytree

from functorch.compile import min_cut_rematerialization_partition

from torch import fx

from torch._dispatch.python import enable_python_dispatcher

from torch._dynamo import (

    compiled_autograd,

    config as dynamo_config,

    logging as dynamo_logging,

    utils as dynamo_utils,

)

from torch._dynamo.device_interface import get_interface_for_device

from torch._dynamo.repro.after_aot import wrap_compiler_debug

from torch._dynamo.utils import (

    chromium_event_timed,

    CompileEventLogger,

    counters,

    detect_fake_mode,

    dynamo_timed,

    flatten_graph_inputs,

    get_metrics_context,

    lazy_format_graph_code,

    set_feature_use,

)

from torch._functorch import config as functorch_config

from torch._functorch._aot_autograd.subclass_parametrization import (

    unwrap_tensor_subclass_parameters,

)

from torch._functorch.aot_autograd import (

    aot_export_module,

    GraphOutputName,

    make_boxed_func,

    SerializableAOTDispatchCompiler,

)

from torch._inductor.codecache import code_hash, FxGraphCache, output_code_log

from torch._inductor.cudagraph_utils import (

    BoxedDeviceIndex,

    format_default_skip_message,

    log_cudagraph_skip_and_bump_counter,

    PlaceholderInfo,

)

from torch._inductor.debug import (

    create_mapping_pre_post_grad_nodes,

    save_args_for_compile_fx_inner,

)

from torch._inductor.output_code import (

    CompiledAOTI,

    CompiledFxGraph,

    CompiledFxGraphConstantsWithGm,

    get_expanded_dims,

    index_expanded_dims,

    OutputCode,

)

from torch._inductor.runtime.cache_dir_utils import cache_dir

from torch._inductor.utils import (

    BoxedBool,

    count_tangents,

    fresh_cache,

    get_all_devices,

    InputType,

    is_gpu,

    should_assume_input_aligned,

    should_use_remote_fx_graph_cache,

    tensor_is_aligned,

)

from torch._library.fake_class_registry import FakeScriptObject

from torch._logging import trace_structured

from torch._utils_internal import compile_time_strobelight_meta

from torch.fx import GraphModule

from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols, SymExprPrinter

from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from torch.monitor import _WaitCounter

from torch.utils._ordered_set import OrderedSet



from .._dynamo.backends.common import aot_autograd

from .._dynamo.exc import ShortenTraceback, SkipFrame

from ..fx._lazy_graph_module import _use_lazy_graph_module

from ..fx.graph import _PyTreeCodeGen

from ..utils._triton import has_triton

from . import config, metrics

from .codegen.common import get_wrapper_codegen_for_device, init_backend_registration

from .debug import DebugContext

from .decomposition import select_decomp_table

from .exc import InductorError

from .fx_passes.joint_graph import joint_graph_passes

from .fx_passes.post_grad import post_grad_passes, view_to_reshape

from .fx_passes.pre_grad import pre_grad_passes

from .graph import GraphLowering

from .ir import get_device_type, IRNode

from .output_code import complex_memory_overlap as complex_memory_overlap              

from .triton_bundler import TritonBundler

from .utils import (

    align_inputs_from_check_idxs,

    clone_preserve_strides,

    copy_misaligned_inputs,

    get_cloned_parameter_buffer_name,

    get_first_incompatible_cudagraph_node,

    maybe_get_suppress_shape_guards_ctx,

    output_node,

    remove_unaligned_input_idxs,

    shape_env_from_inputs,

)

from .virtualized import V





if TYPE_CHECKING:

    from collections.abc import Generator, Sequence



    from torch._inductor.output_code import _StrideExprStr

    from torch._ops import OpOverload

    from torch.export.pt2_archive._package_weights import Weights



    from .ir import ExternKernelNode





_P = ParamSpec("_P")

_T = TypeVar("_T")



if TYPE_CHECKING or not config.is_fbcode():

                     

    def time_and_log(attr: str) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:

        return dynamo_utils.identity



    def log_optimus_to_scuba(*args: object, **kwargs: object) -> None:

        pass



else:

    from torch._inductor.fb.utils import log_optimus_to_scuba, time_and_log



if TYPE_CHECKING:

    import types



    from torch._functorch._aot_autograd.schemas import (

        FQN,

        GraphInputName,

        GraphSignature,

    )





class FxCompileMode(enum.Enum):

    NORMAL = 0

                                                                             

                                                        

    SERIALIZE = 1

                                                       

    SUBPROCESS = 2





@dataclass

class FxCompileConfig:

    mode: FxCompileMode

    use_async: bool

    use_progressive: bool





def _fx_compile_mode_default() -> FxCompileConfig:

    name = "TORCHINDUCTOR_FX_COMPILE_MODE"

    value = os.environ.get(name)

    if value is None:

        return FxCompileConfig(FxCompileMode.NORMAL, False, False)



    use_async = False

    use_progressive = False



    if value.lower().startswith("progressive+"):

        use_progressive = True

        value = value[12:]

    if value.lower().startswith("async+"):

        use_async = True

        value = value[6:]



    try:

        value = value.upper()

        return FxCompileConfig(FxCompileMode[value], use_async, use_progressive)

    except KeyError:

        import logging



        log = logging.getLogger(__name__)

        log.error(

            "Invalid value of %s for %s. Expected one of %s. Using default.",

            value,

            name,

            ", ".join(sorted(repr(x) for x in FxCompileMode.__members__.keys())),

        )

                                                                          

        os.environ.pop(name)

        return FxCompileConfig(FxCompileMode.NORMAL, False, False)





def _get_progression_configs() -> list[dict[str, Any]]:

                                 

    return [

        {"max_autotune": True},

    ]





_fx_compile_config = _fx_compile_mode_default()

fx_compile_mode = _fx_compile_config.mode

fx_compile_async = _fx_compile_config.use_async

fx_compile_progressive = _fx_compile_config.use_progressive



log = logging.getLogger(__name__)

perf_hint_log = torch._logging.getArtifactLogger(__name__, "perf_hints")

pre_grad_graphs_log = torch._logging.getArtifactLogger(__name__, "pre_grad_graphs")

post_grad_graphs_log = torch._logging.getArtifactLogger(__name__, "post_grad_graphs")

static_inputs_log = torch._logging.getArtifactLogger(

    __name__, "cudagraph_static_inputs"

)

inductor_metrics_log = torch._logging.getArtifactLogger(__name__, "inductor_metrics")





def get_static_input_idxs(num_fixed: int) -> list[int]:

                                                                                               

                                                                          

                                                                                      

                                 

    context = torch._guards.TracingContext.try_get()

    fixed = list(range(num_fixed))

    if not context or not context.fw_metadata:

        return fixed



    return context.fw_metadata.static_input_indices





def record_original_output_strides(gm: GraphModule) -> None:

    output_node = gm.graph.find_nodes(op="output")[0]

    output_strides = []



    if not isinstance(output_node.args[0], torch.fx.Node):

        output_node_args = output_node.args[0]

    else:

        output_node_args = output_node.args



    for output in output_node_args:

        if (

            isinstance(output, torch.fx.Node)

            and (val := output.meta.get("val")) is not None

            and isinstance(val, torch.Tensor)

        ):

            output_strides.append(val.stride())

        else:

            output_strides.append(None)

    output_node.meta["original_output_strides"] = output_strides





def _recursive_record_original_output_strides(gm: GraphModule) -> None:

                                                                 

    for node in gm.graph.find_nodes(

        op="call_function", target=torch.ops.higher_order.invoke_subgraph

    ):

        subgraph = getattr(gm, node.args[0].target)

        _recursive_record_original_output_strides(subgraph)



    record_original_output_strides(gm)





def _recursive_record_user_visible_output_idxs(gm: GraphModule) -> None:

                                                                 

    for node in gm.graph.find_nodes(

        op="call_function", target=torch.ops.higher_order.invoke_subgraph

    ):

        subgraph = getattr(gm, node.args[0].target)



        for node in subgraph.graph.find_nodes(op="output"):

            node.meta["user_visible_output_idxs"] = [

                idx

                for idx in range(len(node.args[0]))

                if isinstance(node.args[0][idx], torch.fx.Node)

            ]

        _recursive_record_user_visible_output_idxs(subgraph)





@functools.lru_cache(None)

def _step_logger() -> Callable[..., None]:

    return dynamo_logging.get_step_logger(log)





@functools.cache

def _warn_tf32_disabled() -> None:

    if (

        torch.cuda.is_available()

        and not torch.backends.cuda.matmul.allow_tf32

        and torch.cuda.get_device_capability() >= (8, 0)

    ):

        warnings.warn(

            "TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. "

            "Consider setting `torch.set_float32_matmul_precision('high')` for better performance."

        )





def _resolve_name_collision(mod: GraphModule, gm: GraphModule) -> None:

    



    existing_keys = OrderedSet(

        [name for name, val in mod.named_parameters(remove_duplicate=False)]

    )

    existing_keys.update(

        OrderedSet([name for name, val in mod.named_buffers(remove_duplicate=False)])

    )



    def find_smallest_i(graph: fx.Graph, prefix: str) -> int:

        i = 0

        for node in graph.nodes:

            if node.op == "get_attr" and node.target.startswith(prefix):

                if len(node.target) > len(prefix):

                    post_fix = node.target.split(prefix)[-1]

                    if post_fix.isdigit():

                        i = max(i, int(post_fix))

        for key in existing_keys:

            if key.startswith(prefix):

                if len(key) > len(prefix):

                    post_fix = key.split(prefix)[-1]

                    if post_fix.isdigit():

                        i = max(i, int(post_fix))

        return i + 1



    for node in gm.graph.nodes:

        if node.op == "get_attr":

            target_name = node.target

            if not target_name.startswith(

                "_tensor_constant"

            ) and not target_name.startswith("_torchbind_obj"):

                continue



            if not hasattr(mod, target_name):

                continue

            gm_target = attrgetter(target_name)(gm)

            model_target = attrgetter(target_name)(mod)

            if isinstance(gm_target, FakeScriptObject):

                if (

                    isinstance(model_target, FakeScriptObject)

                    and gm_target.real_obj is model_target.real_obj

                ):

                    continue

            elif (

                torch.equal(gm_target, model_target)

                and gm_target.dtype == model_target.dtype

            ):

                continue



            prefix = (

                "_tensor_constant"

                if target_name.startswith("_tensor_constant")

                else "_torchbind_obj"

            )

            new_id = find_smallest_i(gm.graph, prefix)

            new_target_name = f"{prefix}{new_id}"

            node.target = new_target_name

            setattr(gm, new_target_name, gm_target)

            existing_keys.add(new_target_name)





def _unlift_graph(

    mod: GraphModule, gm: GraphModule, graph_signature: GraphSignature

) -> GraphModule:

    from torch.export.unflatten import _assign_attr, _AttrKind



    _resolve_name_collision(mod, gm)



    state_dict: dict[str, Union[torch.nn.parameter.Parameter, torch.Tensor]] = {}

    for name, param in mod.named_parameters(remove_duplicate=False):

        state_dict[name] = param

        _assign_attr(

            param,

            gm,

            name,

            attr_kind=_AttrKind.PARAMETER,

        )

    for name, buffer in mod.named_buffers(remove_duplicate=False):

        state_dict[name] = buffer

        _assign_attr(

            buffer,

            gm,

            name,

            attr_kind=_AttrKind.BUFFER,

        )



    placeholder_nodes = gm.graph.find_nodes(op="placeholder")

    lifted_inputs: list[Optional[FQN]] = []



                                                                            

                                                                                

                                                                   

                                                                                 

                       

    for node in placeholder_nodes:

        node_name = node.name

        if node_name in graph_signature.inputs_to_parameters:

            parameter_name = graph_signature.inputs_to_parameters[node_name]

            lifted_inputs.append(parameter_name)

        elif node_name in graph_signature.inputs_to_buffers:

            buffer_name = graph_signature.inputs_to_buffers[node_name]

            lifted_inputs.append(buffer_name)

            gm.meta[get_cloned_parameter_buffer_name(buffer_name)] = (

                clone_preserve_strides(state_dict[buffer_name])

            )

        else:

            assert node_name in graph_signature.user_inputs

            lifted_inputs.append(None)



    from torch.export._unlift import _unlift



    outputs: tuple[torch.fx.Node, ...] = tuple(gm.graph.output_node().args[0])                          

    mutated_outputs = []

    buffer_mutations = graph_signature.buffers_to_mutate

    user_input_mutations = graph_signature.user_inputs_to_mutate

    output_tokens = graph_signature.output_tokens

    for idx, out in enumerate(outputs):

        value: Optional[Union[FQN, GraphInputName]] = None



        if idx < len(buffer_mutations) + len(user_input_mutations) + len(output_tokens):

            name = GraphOutputName(out.name)

            if name in buffer_mutations:

                value = buffer_mutations[name]

            elif name in user_input_mutations:

                value = user_input_mutations[name]



        mutated_outputs.append(value)



    unlifted_gm = _unlift(

        gm,

        lifted_inputs,

        mutated_outputs,

        pytree.LeafSpec(),

        None,

    )

    return unlifted_gm





def _get_subgraph_names(

    gm: GraphModule, skip_invoke_subgraph: bool = False

) -> Generator[str, None, None]:

    all_subgraph_names: OrderedSet[str] = OrderedSet(

        x.target for x in gm.graph.find_nodes(op="get_attr")

    )

    fx_subgraph_names: OrderedSet[str] = OrderedSet()

    for child_name, child_module in gm.named_children():

                                                                        

                                                      

        if child_name in all_subgraph_names and isinstance(

            child_module, torch.fx.GraphModule

        ):

            fx_subgraph_names.add(child_name)



    if skip_invoke_subgraph:

        for node in gm.graph.find_nodes(

            op="call_function", target=torch.ops.higher_order.invoke_subgraph

        ):

            fx_subgraph_names.discard(node.args[0].target)



    yield from fx_subgraph_names





def _recursive_pre_grad_passes(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

) -> GraphModule:

    with dynamo_timed(

        "_recursive_pre_grad_passes",

        log_pt2_compile_event=True,

        dynamo_compile_column_us="pre_grad_pass_time_us",

    ):

        add_passes = config.add_pre_grad_passes

        remove_passes = config.remove_pre_grad_passes

        for subgraph_name in _get_subgraph_names(gm):

            subgraph = getattr(gm, subgraph_name)

                                                                               

            new_subgraph = _recursive_pre_grad_passes(subgraph, ())

            setattr(gm, subgraph_name, new_subgraph)

        return pre_grad_passes(gm, example_inputs, add_passes, remove_passes)





def _recursive_joint_graph_passes(

    gm: GraphModule, skip_invoke_subgraph: bool = False

) -> None:

    with dynamo_timed(

        "_recursive_joint_graph_passes",

        log_pt2_compile_event=True,

        dynamo_compile_column_us="joint_graph_pass_time_us",

    ):

                                                                             

                                                                      

                                                                                

                                                                            

                                                                              

                               

        for subgraph_name in _get_subgraph_names(gm, skip_invoke_subgraph):

            subgraph = getattr(gm, subgraph_name)

            _recursive_joint_graph_passes(subgraph, skip_invoke_subgraph)

        joint_graph_passes(gm)





def _recursive_post_grad_passes(gm: GraphModule, is_inference: bool = False) -> None:

    with dynamo_timed(

        "_recursive_post_grad_passes",

        log_pt2_compile_event=True,

        dynamo_compile_column_us="post_grad_pass_time_us",

    ):

        for subgraph_name in _get_subgraph_names(gm):

            subgraph = getattr(gm, subgraph_name)

            _recursive_post_grad_passes(subgraph, is_inference)

        post_grad_passes(gm, is_inference)





def split_const_gm(

    gm: GraphModule,

    skip_constructor: bool = True,

    lifted_constant_names: Optional[list[str]] = None,

    skip_folding_node_fn: Optional[Callable[[torch.fx.Node], bool]] = None,

) -> tuple[GraphModule, dict[str, int]]:

    

    from torch._inductor.constant_folding import (

        CONST_MODULE_TAG,

        META_TAG,

        MODULE_TAG,

        replace_node_with_constant,

        run_and_get_constant_graph,

    )



    const_gm = run_and_get_constant_graph(

        gm, skip_constructor, lifted_constant_names, skip_folding_node_fn

    )

    const_result = const_gm() if lifted_constant_names is None else None



    const_outputs = {

        x.name: idx for idx, x in enumerate(tuple(const_gm.graph.nodes)[-1].args[0])

    }



    to_erase_node = []

    to_replace_node = []

    const_output_index = {}

    for node in gm.graph.nodes:

        if node.name in const_outputs:

            to_replace_node.append(node)

        elif node.meta[META_TAG] == CONST_MODULE_TAG and node.op != "placeholder":

            to_erase_node.append(node)



    for node in to_replace_node:

        new_const_name = "_FOLDED_CONST_" + node.name

        replace_node_with_constant(

            gm,

            node,

            (

                const_result[const_outputs[node.name]]                      

                if lifted_constant_names is None

                else None

            ),

            new_const_name,

        )

        const_output_index[new_const_name] = const_outputs[node.name]

    for node in to_erase_node[::-1]:

        if node.users:

            for n in node.users:

                assert n.meta[META_TAG] == MODULE_TAG, f"node: {node} user not empty."

        else:

            gm.graph.erase_node(node)

    gm.recompile()



    return const_gm, const_output_index





def is_tf32_warning_applicable(gm: GraphModule) -> bool:

    aten = torch.ops.aten

    tf32_ops = OrderedSet(

        [

            aten.mm.default,

            aten.addmm.default,

            aten.bmm.default,

            aten.baddbmm.default,

        ]

    )

    for target in tf32_ops:

        for node in gm.graph.find_nodes(op="call_function", target=target):

            if (

                isinstance(node.meta.get("val", None), torch.Tensor)

                and node.meta["val"].dtype == torch.float32

                and node.meta["val"].device.type == "cuda"

            ):

                return True

    return False





def maybe_disable_comprehensive_padding(

    example_inputs: Sequence[InputType],

) -> AbstractContextManager[None, None]:

    

    has_gpu = any(

        is_gpu(t.device.type) for t in example_inputs if isinstance(t, torch.Tensor)

    )



    if config.disable_padding_cpu and config.comprehensive_padding and not has_gpu:

        perf_hint_log.info("Skip comprehensive padding on CPU")

        return config.patch(comprehensive_padding=False)

    elif config.aot_inductor.use_runtime_constant_folding:

        perf_hint_log.info(

            "Skip comprehensive padding for use_runtime_constant_folding"

        )

        return config.patch(comprehensive_padding=False)

    else:

        return contextlib.nullcontext()





def maybe_disable_graph_partition(

    cpp_wrapper: bool, aot_mode: bool

) -> AbstractContextManager[None, None]:

    

    if cpp_wrapper or aot_mode:

        return config.patch(graph_partition=False)

    else:

        return contextlib.nullcontext()





def fake_tensor_prop(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

    force_allow_non_fake_inputs: bool = False,

) -> torch._subclasses.FakeTensorMode:

    

                                                               

    with enable_python_dispatcher():

        fake_mode = detect_fake_mode(example_inputs)

        if not fake_mode:

            fake_mode = torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True)

            FakeTensorProp(gm, mode=fake_mode).propagate(*example_inputs)

        else:

            ctx = (

                contextlib.nullcontext()

                if not force_allow_non_fake_inputs

                else mock.patch.object(fake_mode, "allow_non_fake_inputs", True)

            )

            with ctx:                              

                FakeTensorProp(gm, mode=fake_mode).propagate_dont_convert_inputs(

                    *example_inputs

                )



    return fake_mode





                               

def get_patched_config_dict(

    config_patches: Optional[Union[str, dict[str, Any]]] = None,

) -> dict[str, Any]:

    with config.patch(config_patches):

        return config.get_config_copy()





@contextlib.contextmanager

def with_fresh_cache_if_config() -> Generator[None, None, None]:

    if config.force_disable_caches:

                                                                         

                                                                          

                                          

        with fresh_cache(dir=cache_dir(), delete=False):

            yield

    else:

        yield





class _CompileFxKwargs(TypedDict, total=False):

    cudagraphs: Optional[BoxedBool]

    static_input_idxs: Sequence[int]

    is_backward: bool

    graph_id: Optional[int]

    cpp_wrapper: bool

    aot_mode: bool

    is_inference: bool

    layout_opt: Optional[bool]

    extern_node_serializer: Optional[Callable[[list[ExternKernelNode]], Any]]

    boxed_forward_device_index: Optional[BoxedDeviceIndex]

    fx_wrapper: bool





class _CompileFxCallable(Protocol):

    def __call__(

        self,

        gm: GraphModule,

        example_inputs: Sequence[InputType],

        **kwargs: Unpack[_CompileFxKwargs],

    ) -> OutputCode: ...





def compile_fx_inner(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

    **kwargs: Unpack[_CompileFxKwargs],

) -> OutputCode:

    kwargs.setdefault("cudagraphs", None)

    kwargs.setdefault("static_input_idxs", ())

    kwargs.setdefault("is_backward", False)

    kwargs.setdefault("graph_id", None)

    kwargs.setdefault("cpp_wrapper", False)

    kwargs.setdefault("fx_wrapper", False)

    kwargs.setdefault("is_inference", False)

    kwargs.setdefault("boxed_forward_device_index", None)

    kwargs.setdefault("layout_opt", None)

    kwargs.setdefault("extern_node_serializer", None)



                                                                                          

                                                                                   

                                                                                 

                                 

    with contextlib.ExitStack() as stack:

        stack.enter_context(torch.utils._python_dispatch._disable_current_modes())

        stack.enter_context(_use_lazy_graph_module(dynamo_config.use_lazy_graph_module))

        stack.enter_context(

            dynamo_utils.dynamo_timed(

                "compile_fx_inner",

                phase_name="inductor_compile",

                log_pt2_compile_event=True,

                log_waitcounter=True,

                waitcounter_name_override="compile_inductor",

                dynamo_compile_column_us="inductor_cumulative_compile_time_us",

            )

        )

        stack.enter_context(with_fresh_cache_if_config())

        stack.enter_context(DebugContext())

        CompileEventLogger.pt2_compile(

            "inductor_compile",

            is_backward=kwargs["is_backward"],

        )

        return wrap_compiler_debug(_compile_fx_inner, compiler_name="inductor")(

            gm,

            example_inputs,

            **kwargs,

        )





@time_and_log(attr="compilation time (in seconds)")

def _compile_fx_inner(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

    **graph_kwargs: Unpack[_CompileFxKwargs],

) -> OutputCode:

    

    aot_mode: bool = V.aot_compilation



                                                                                  

                                                           

    torch._inductor.async_compile.CompiledTritonKernels.cache_clear()



    if dynamo_utils.count_calls(gm.graph) == 0 and not aot_mode:

                                                                              

                             

        from torch._dynamo.utils import CompileEventLogLevel

        from torch.fx._lazy_graph_module import _LazyGraphModule



        _LazyGraphModule.force_recompile(gm)

        compile_id = torch._guards.CompileContext.current_compile_id()

        CompileEventLogger.log_instant_event(

            "backward no-op",

            metadata={"compile_id": compile_id},

            log_level=CompileEventLogLevel.PT2_COMPILE,

        )



        return make_boxed_func(gm.forward)



    static_input_idxs: Sequence[int] = graph_kwargs.setdefault("static_input_idxs", ())

    static_inputs_log.debug("static input idxs compile_fx_inner: %s", static_input_idxs)

    inputs_to_check = get_input_idxs_to_check(example_inputs, static_input_idxs)



    assert isinstance(next(iter(reversed(gm.graph.nodes))).args[0], (tuple, list)), (

        f"inductor can only compile FX graphs which return a tuple/list, but got {gm.graph}"

    )



    if graph_kwargs.get("cudagraphs") is None:

        graph_kwargs["cudagraphs"] = BoxedBool(config.triton.cudagraphs)

    if config.save_args:

        save_args_for_compile_fx_inner(

            gm,

            example_inputs,

            **graph_kwargs,

        )



    start = time.time()



    fx_graph_remote_cache = should_use_remote_fx_graph_cache()



                                                         

    init_backend_registration()

    backends_support_caching = all(

        backend.supports_caching

        for backend in (

            get_wrapper_codegen_for_device(

                device.type, config.cpp_wrapper, config.fx_wrapper

            )

            for device in get_all_devices(gm)

        )

        if backend is not None

    )



    with dynamo_timed(

        "fx_codegen_and_compile", log_pt2_compile_event=True, log_waitcounter=True

    ):

        use_cache = (

            not config.force_disable_caches

            and (config.fx_graph_cache or fx_graph_remote_cache)

            and not aot_mode

            and backends_support_caching

            and not torch._functorch.config.bundled_autograd_cache

        )

        local = config.fx_graph_cache

        remote = fx_graph_remote_cache

        set_feature_use("fx_cache", use_cache)



        log.debug(

            "FX cache status: use_cache=%s, local=%s, remote=%s, aot_mode=%s, force_disable_caches=%s",

            use_cache,

            local,

            remote,

            aot_mode,

            config.force_disable_caches,

        )



                                                                                                

                                                             

        for i, input in enumerate(example_inputs):

            if (

                isinstance(input, torch.Tensor)

                and is_gpu(input.device.type)

                and i in static_input_idxs

            ):

                input._is_inductor_static = True                              



        mb_compiled_graph: Optional[OutputCode] = None

        key_info = None

        cache_info = None

        remote_cache = None

        constants = CompiledFxGraphConstantsWithGm(gm)

                                                                             

                                                                                 

        start_time = time.time_ns()



        if use_cache:

            (key_info, cache_info) = FxGraphCache.prepare_key(

                gm, example_inputs, graph_kwargs, inputs_to_check, remote

            )



                                    

            if key_info is not None:

                key, debug_lines = key_info

                log.debug("FX cache key generated: %s", key)

                if remote:

                    remote_cache = FxGraphCache.get_remote_cache()

                    log.debug("Using remote FX cache")

                mb_compiled_graph, cache_info = FxGraphCache.load_with_key(

                    key,

                    debug_lines,

                    example_inputs,

                    local,

                    remote_cache,

                    is_backward=graph_kwargs.get("is_backward", False),

                    constants=constants,

                )

            else:

                log.debug("Failed to generate FX cache key")



        if torch._functorch.config.bundled_autograd_cache:

            assert mb_compiled_graph is None

            assert cache_info is None

                                                              

                                                                 

                                                                   

                                  

            TritonBundler.begin_compile()

            try:

                mb_compiled_graph = fx_codegen_and_compile(

                    gm, example_inputs, inputs_to_check, **graph_kwargs

                )

                assert mb_compiled_graph is not None

                (

                    triton_bundle,

                    triton_bundler_meta,

                ) = TritonBundler.collect()

                mb_compiled_graph.set_triton_bundle(triton_bundle)

            except (ShortenTraceback, SkipFrame):

                raise

            except Exception as e:

                raise InductorError(e, currentframe()).with_traceback(

                    e.__traceback__

                ) from None

            finally:

                TritonBundler.end_compile()



                                                                     

                                                                   

                                              

        elif cache_info is None or cache_info["cache_state"] == "bypass":

            assert mb_compiled_graph is None

            log.debug(

                "FX cache bypass reason: %s",

                (

                    cache_info.get("cache_bypass_reason", "unknown")

                    if cache_info is not None

                    else "FX cache disabled or key generation failed"

                ),

            )

            mb_compiled_graph = fx_codegen_and_compile(

                gm, example_inputs, inputs_to_check, **graph_kwargs

            )



                                                         

        elif cache_info["cache_state"] == "miss":

            assert mb_compiled_graph is None

            assert key_info is not None

            log.debug("FX cache miss, compiling and saving to cache")

            TritonBundler.begin_compile()

            try:

                mb_compiled_graph = fx_codegen_and_compile(

                    gm, example_inputs, inputs_to_check, **graph_kwargs

                )

                assert mb_compiled_graph is not None

                mb_compiled_graph._time_taken_ns = time.time_ns() - start_time

                cache_key, debug_lines = key_info

                mb_compiled_graph._fx_graph_cache_key = cache_key

                mb_compiled_graph._fx_graph_cache_debug_lines = debug_lines

                (

                    triton_bundle,

                    triton_bundler_meta,

                ) = TritonBundler.collect()

                mb_compiled_graph.set_triton_bundle(triton_bundle)

            except (ShortenTraceback, SkipFrame):

                raise

            except Exception as e:

                raise InductorError(e, currentframe()).with_traceback(

                    e.__traceback__

                ) from None

            finally:

                TritonBundler.end_compile()

            if triton_bundler_meta is not None:

                cache_info["triton_bundler_meta"] = str(triton_bundler_meta)

            cache_info["time_taken_ns"] = mb_compiled_graph._time_taken_ns

            log.debug("Saving compiled graph to FX cache with key: %s", cache_key)

            FxGraphCache._save_graph(

                cache_key,

                mb_compiled_graph,

                example_inputs,

                local,

                remote_cache,

            )



                                                                        

                                  

        else:

            assert cache_info["cache_state"] == "hit"

            assert mb_compiled_graph is not None

            assert key_info is not None

            (cache_key, debug_lines) = key_info

            log.debug("FX cache hit with key: %s", cache_key)

            mb_compiled_graph._fx_graph_cache_key = cache_key

            mb_compiled_graph._fx_graph_cache_debug_lines = debug_lines



        assert mb_compiled_graph is not None

        compiled_graph = mb_compiled_graph



                                                                   

                                                   

                                                                              

                                

        cache_state = (

            cache_info["cache_state"] if cache_info is not None else "disabled"

        )

                            

                            

                             

                               

                                 

        CompileEventLogger.instant(

            f"fx_graph_cache_{cache_state}",

            metadata=cache_info or {},

            time_ns=start_time,

        )

                                              

                                                         

        CompileEventLogger.pt2_compile(

            "inductor_compile",

            cache_state=cache_state,

            cache_event_time=start_time,

            key=cache_info.get("key") if cache_info else None,

            components=cache_info.get("components") if cache_info else None,

            cache_bypass_reason=(

                cache_info.get("cache_bypass_reason")

                if cache_info

                else "cache not enabled"

            ),

            remote_cache_enabled=remote,

            local_cache_enabled=local,

        )



                                                                   

        if cache_info is not None:

            trace_structured(

                "artifact",

                metadata_fn=lambda: {

                    "name": f"fx_graph_cache_{cache_state}",

                    "encoding": "json",

                },

                payload_fn=lambda: json.dumps(cache_info),

            )

        compiled_graph.post_compile(example_inputs, constants, graph_kwargs)



    log.debug("FX codegen and compilation took %.3fs", time.time() - start)



                                                                                                        

    if log.isEnabledFor(logging.INFO):

        mm_table_data = []

        for key, value in counters["aten_mm_info"].items():

            parts = key.split("_")

            if len(parts) < 3:

                                               

                mm_table_data.append([key, "-", "?", "?", "?", value])

                continue



                                                                                     

            name = "_".join(parts[:-4]) if len(parts) >= 4 else "_".join(parts[:-3])

            is_batched = name.endswith(("bmm", "baddbmm"))



            if is_batched and len(parts) >= 4:

                                                                    

                batch, m, n, k = parts[-4:]

                name = "_".join(parts[:-4])

                mm_table_data.append([name, batch, m, n, k, value])

            else:

                                                                 

                m, n, k = parts[-3:]

                name = "_".join(parts[:-3])

                mm_table_data.append([name, "-", m, n, k, value])



        log.info("Overview info of inductor aten mms: ")

        log.info(

            "{:<30} | {:<20} | {:<20} | {:<20} | {:<20} | {:<20}".format(              

                "Name", "B", "M", "N", "K", "Count"

            )

        )

        log.info("-" * 130)

        for row in mm_table_data:

            log.info("{:<30} | {:<20} | {:<20} | {:<20} | {:<20} | {:<20}".format(*row))              

            log.info("-" * 130)



                                                                     

                                        

    torch._inductor.async_compile.CompiledTritonKernels.cache_clear()



    _step_logger()(

        logging.INFO,

        "torchinductor done compiling "

        f"{'BACKWARDS' if graph_kwargs['is_backward'] else 'FORWARDS'} "

        f"graph {graph_kwargs['graph_id']}",

    )

    return compiled_graph





class _FxCompileStat:

                                               

    codegen_and_compile: int = 0



    def __repr__(self) -> str:

        return f"codegen_and_compile: {self.codegen_and_compile}"





class FxCompile(ABC):

    



                                      

    _compile_stats: dict[type[FxCompile], _FxCompileStat] = defaultdict(_FxCompileStat)



                                                                                

                                                                               

                                                      

    @abstractmethod

    def codegen_and_compile(

        self,

        gm: GraphModule,

        example_inputs: Sequence[InputType],

        inputs_to_check: Sequence[int],

        graph_kwargs: _CompileFxKwargs,

    ) -> OutputCode: ...



    @classmethod

    def _reset_stats(cls) -> None:

        cls._compile_stats.clear()





class _InProcessFxCompile(FxCompile):

    @override

    def codegen_and_compile(

        self,

        gm: GraphModule,

        example_inputs: Sequence[InputType],

        inputs_to_check: Sequence[int],

        graph_kwargs: _CompileFxKwargs,

    ) -> OutputCode:

        

                                                                           

                                    

                                                                        

                                          



        assert "cudagraphs" in graph_kwargs and graph_kwargs["cudagraphs"] is not None

        cudagraphs: BoxedBool = graph_kwargs["cudagraphs"]

        static_input_idxs: Sequence[int] = graph_kwargs.get("static_input_idxs", ())

        is_backward: bool = graph_kwargs.get("is_backward", False)

        graph_id: Optional[int] = graph_kwargs.get("graph_id", None)

        cpp_wrapper: bool = graph_kwargs.get("cpp_wrapper", False)

        fx_wrapper: bool = graph_kwargs.get("fx_wrapper", False)

        aot_mode: bool = V.aot_compilation

        is_inference: bool = graph_kwargs.get("is_inference", False)

        extern_node_serializer: Optional[Callable[[list[ExternKernelNode]], Any]] = (

            graph_kwargs.get("extern_node_serializer", None)

        )



        with (

            _WaitCounter("pytorch.wait_counter.actual_codegen_and_compile").guard(),

            dynamo_utils.preserve_rng_state(),

        ):

            if (sleep_sec := config.sleep_sec_TESTING_ONLY) is not None:

                import time



                log.warning(

                    "Sleeping for %s since sleep_sec_TESTING_ONLY is set", sleep_sec

                )

                time.sleep(sleep_sec)



            if is_tf32_warning_applicable(gm):

                _warn_tf32_disabled()



            inductor_counters = counters["inductor"].copy()



                                                                    

                                        

            sys.setrecursionlimit(max(sys.getrecursionlimit(), 2000))



            _step_logger()(

                logging.INFO,

                "torchinductor compiling "

                f"{'BACKWARDS' if is_backward else 'FORWARDS'} "

                f"graph {graph_id}",

            )



            fd = io.StringIO()

            torch._dynamo.repro.after_aot.save_graph_repro(

                fd, gm, example_inputs, "inductor", save_dir=None

            )

            runnable_graph_str = fd.getvalue()



            trace_structured(

                "artifact",

                metadata_fn=lambda: {

                    "name": "fx_graph_runnable",

                    "encoding": "string",

                },

                payload_fn=lambda: runnable_graph_str,

            )



            V.debug.fx_graph(gm, example_inputs)

                                                                                      

                                

                                                                                                                



            shape_env = shape_env_from_inputs(example_inputs)



                                                                                   

                                                                        

             

                                                                                      

                                                                                    

                                                                                   

                                                            

                                                                                             

                                                                                                          

                              

             

                                                         

                                                                                                         

             

                                                                                      

                           

            view_to_reshape(gm)



            with dynamo_timed(

                "additional_fake_tensor_prop", log_pt2_compile_event=True

            ):

                                                                                    

                                                                                        

                                                                                       

                        

                with torch.no_grad():

                    fake_mode = fake_tensor_prop(gm, example_inputs)



            _recursive_record_original_output_strides(gm)



                                                                            

                                                                          

                                          

            trace_structured(

                "artifact",

                metadata_fn=lambda: {

                    "name": "before_post_grad_graph",

                    "encoding": "string",

                },

                payload_fn=lambda: gm.print_readable(

                    print_output=False, include_stride=True, include_device=True

                ),

            )

            with V.set_fake_mode(fake_mode):

                                                         

                cuda_context = get_cuda_device_context(gm)

                with cuda_context:

                    _recursive_post_grad_passes(gm, is_inference=is_inference)

                V.debug.fx_graph_transformed(gm, example_inputs)

                post_grad_graphs_log.debug(

                    "%s",

                    lazy_format_graph_code(

                        "AFTER POST GRAD",

                        gm,

                        include_stride=True,

                        include_device=True,

                        colored=True,

                    ),

                )



                                                                           

                                                                       

                              

                inductor_post_grad_graph_str = gm.print_readable(

                    print_output=False,

                    include_stride=True,

                    include_device=True,

                    fast_sympy_print=True,

                )

                                                                        

                                                 

                trace_structured(

                    "artifact",

                    metadata_fn=lambda: {

                        "name": "after_post_grad_graph",

                        "encoding": "string",

                    },

                    payload_fn=lambda: inductor_post_grad_graph_str,

                )

                if config.trace.provenance_tracking_level != 0:

                    provenance_tracking_json = (

                        torch.fx.traceback.get_graph_provenance_json(gm.graph)

                    )

                    torch._inductor.debug._inductor_post_to_pre_grad_nodes = (

                        create_mapping_pre_post_grad_nodes(

                            torch._inductor.debug._pre_grad_graph_id,

                            provenance_tracking_json,

                        )

                    )



                metrics_context = get_metrics_context()

                if metrics_context.in_progress():

                                                                       

                    if sys.version_info < (3, 10):

                        num_graph_breaks = sum(counters["graph_break"].values())

                    else:

                        num_graph_breaks = counters["graph_break"].total()

                    CompileEventLogger.compilation_metric(

                        overwrite=True, num_graph_breaks=num_graph_breaks

                    )

                if config.is_fbcode():

                    try:

                        log_optimus_to_scuba(

                            extra_logging={

                                "pt2_configs": str(get_patched_config_dict())

                            }

                        )

                    except Exception:

                                                                                       

                                                                          

                        log.warning("failed to log pt2_configs")



            with (

                V.set_fake_mode(fake_mode),

                maybe_disable_comprehensive_padding(example_inputs),

                maybe_disable_graph_partition(cpp_wrapper, aot_mode),

            ):

                const_output_index = None

                const_graph = None

                const_wrapper_code = None

                const_kernel_code = None



                if aot_mode and config.aot_inductor.use_runtime_constant_folding:

                                                                                 

                                                                      

                    const_gm, const_output_index = split_const_gm(

                        gm,

                        skip_folding_node_fn=lambda node: node.op == "get_attr"

                        and isinstance(node.target, str)

                        and (

                            node.target.startswith("_torchbind_obj")

                            or isinstance(node.meta.get("val", None), FakeScriptObject)

                        ),

                    )



                    const_graph = GraphLowering(

                        const_gm,

                        example_inputs=[],

                        shape_env=shape_env,

                        graph_id=graph_id,

                        cpp_wrapper=cpp_wrapper,

                        aot_mode=aot_mode,

                        extern_node_serializer=extern_node_serializer,

                        is_inference=is_inference,

                        is_backward=is_backward,

                        is_const_graph=True,

                        fx_wrapper=fx_wrapper,

                    )

                    with (

                        V.set_graph_handler(const_graph),

                        V.set_extern_kernel_nodes([]),

                    ):

                        assert cpp_wrapper, "AOT mode only supports C++ wrapper"

                        const_graph.run()

                        const_wrapper_code, const_kernel_code = (

                            const_graph.codegen_with_cpp_wrapper()

                        )



                graph = GraphLowering(

                    gm,

                                                                                                                        

                                                                                                                        

                                                                          

                    example_inputs=example_inputs,

                    shape_env=shape_env,

                    graph_id=graph_id,

                    cpp_wrapper=cpp_wrapper,

                    aot_mode=aot_mode,

                    extern_node_serializer=extern_node_serializer,

                    is_inference=is_inference,

                    is_backward=is_backward,

                    const_output_index=const_output_index,

                    const_wrapper_code=(

                        const_wrapper_code.value if const_wrapper_code else None

                    ),

                    const_kernel_code=(

                        const_kernel_code.value if const_kernel_code else None

                    ),

                    const_module=const_graph,

                    inputs_to_check=inputs_to_check,

                    fx_wrapper=fx_wrapper,

                )

                metrics_helper = metrics.CachedMetricsHelper()



                                                                                     

                                                                         

                graph.freeze_runtime_asserts()

                with V.set_graph_handler(graph), V.set_extern_kernel_nodes([]):

                    graph.run(*example_inputs)

                    output_strides: list[Optional[tuple[_StrideExprStr, ...]]] = []

                    if graph.graph_outputs is not None:

                                                                                  

                                                                                

                        p = SymExprPrinter()

                        for out in graph.graph_outputs:

                            if (

                                isinstance(out, IRNode)

                                and out.has_tensor_output()

                                and len(free_unbacked_symbols(out.get_stride())) == 0

                            ):

                                                                             

                                output_strides.append(

                                    tuple(p.doprint(s) for s in out.get_layout().stride)

                                )

                            else:

                                output_strides.append(None)



                    _check_triton_bf16_support(graph)



                                                                                

                                                                                 

                                                   



                    compiled_fn: Any

                    compiled_fn_runner = None

                    with dynamo_timed(

                        "GraphLowering.compile_to_fn", log_pt2_compile_event=True

                    ):

                        if graph.aot_mode and graph.fx_wrapper:

                            assert not graph.cpp_wrapper

                            compiled_fn = graph.codegen()[0].gm                              

                            output_code_log.debug(

                                "Output graph module: \n%s",

                                compiled_fn.print_readable(print_output=False),

                            )



                        elif graph.aot_mode:

                            from .codecache import AotCodeCompiler



                            assert graph.cpp_wrapper, (

                                "AOT mode only supports C++ wrapper"

                            )

                            wrapper_code, kernel_code = graph.codegen_with_cpp_wrapper()

                            output_code_log.debug(

                                "Output wrapper code: \n%s", wrapper_code.value

                            )

                            if kernel_code.value:

                                output_code_log.debug(

                                    "Output kernel code:\n%s", kernel_code.value

                                )



                            serialized_extern_kernel_nodes = None

                            if V.extern_kernel_nodes:

                                serialized_extern_kernel_nodes = (

                                    graph.extern_node_serializer(V.extern_kernel_nodes)

                                )

                                output_code_log.debug(

                                    "Serialized Extern Kernel Nodes: \n%s",

                                    serialized_extern_kernel_nodes,

                                )



                            with dynamo_timed(

                                "AotCodeCompiler.compile", log_pt2_compile_event=True

                            ):

                                                                                      

                                compiled_fn = AotCodeCompiler.compile(

                                    graph,

                                    wrapper_code.value,

                                    kernel_code.value,

                                    serialized_extern_kernel_nodes,

                                    device_type=graph.device_type,

                                    additional_files=[

                                        *dict.fromkeys(

                                            graph.wrapper_code.additional_files

                                            + (

                                                const_graph.wrapper_code.additional_files

                                                if const_graph

                                                else []

                                            )

                                        )

                                    ],

                                )

                        else:

                            compiled_module = graph.compile_to_module()

                            compiled_fn = compiled_module.call

                            compiled_fn_runner = getattr(

                                compiled_module, "runner", None

                            )



                                                                   

                    inductor_provenance_tracking_node_mappings = None

                    inductor_kernel_stack_trace_str = None

                    if config.trace.provenance_tracking_level != 0:

                        inductor_provenance_tracking_node_mappings = json.dumps(

                            torch._inductor.debug.dump_inductor_provenance_info()

                        )

                        inductor_kernel_stack_trace_str = json.dumps(

                            torch._inductor.debug._inductor_kernel_stack_trace

                        )

                        trace_structured(

                            "artifact",

                            metadata_fn=lambda: {

                                "name": "inductor_provenance_tracking_node_mappings",

                                "encoding": "json",

                            },

                            payload_fn=lambda: inductor_provenance_tracking_node_mappings,

                        )

                        trace_structured(

                            "artifact",

                            metadata_fn=lambda: {

                                "name": "inductor_provenance_tracking_kernel_stack_traces",

                                "encoding": "json",

                            },

                            payload_fn=lambda: inductor_kernel_stack_trace_str,

                        )



                    node_runtimes = None

                    if inductor_metrics_log.isEnabledFor(logging.INFO):

                        num_bytes, nodes_num_elem, node_runtimes = graph.count_bytes()

                        metrics.num_bytes_accessed += num_bytes

                        metrics.node_runtimes += node_runtimes

                        metrics.nodes_num_elem += nodes_num_elem

                        inductor_metrics_log.info(

                            "Graph Metrics:\n%s",

                            {

                                "num_bytes_accessed": num_bytes,

                                "nodes_num_elem": nodes_num_elem,

                                "node_runtimes": node_runtimes,

                            },

                        )



                                                                                  

                    if config.log_tlparse:

                        _, _, node_runtimes = graph.count_bytes()

                        torch._inductor.debug.log_runtime_and_tensor_meta(node_runtimes)



                                                                                      

                    torch._inductor.debug.log_collective_schedule(graph.scheduler.nodes)



                    if (

                        cudagraphs

                        and config.triton.cudagraph_skip_dynamic_graphs

                        and not V.graph.disable_cudagraphs_reason

                        and torch._inductor.utils.any_is_symbolic(*example_inputs)

                    ):

                        stack_trace = None

                        for node in gm.graph.nodes:

                            meta_val = node.meta.get("val", None)

                            if (

                                node.op == "placeholder"

                                or not isinstance(meta_val, torch.Tensor)

                                or not torch._inductor.utils.any_is_symbolic(meta_val)

                            ):

                                continue



                            if stack_trace := node.meta.get("stack_trace", None):

                                break

                        disable = "graph with symbolic shapes inputs and config.triton.cudagraph_skip_dynamic_graphs=True."

                        if stack_trace:

                            disable = f"{disable} Found from {stack_trace}\n"

                        else:

                            disable = f"{disable}\n"

                        V.graph.disable_cudagraphs_reason = disable



                    if cudagraphs and not V.graph.disable_cudagraphs_reason:

                        maybe_incompat_node = get_first_incompatible_cudagraph_node(gm)

                        if maybe_incompat_node:

                            disable = f"disabling cudagraphs due to incompatible op {maybe_incompat_node.target}"

                            if stack_trace := maybe_incompat_node.meta.get(

                                "stack_trace", None

                            ):

                                disable = f"{disable} Found from {stack_trace}\n"

                            V.graph.disable_cudagraphs_reason = disable



                    if V.aot_compilation:

                        assert isinstance(

                            compiled_fn, (str, list, torch.fx.GraphModule)

                        ), type(compiled_fn)

                        return CompiledAOTI(compiled_fn)



                                                              

                    if cudagraphs and not V.graph.disable_cudagraphs_reason:

                        from torch._inductor.cudagraph_utils import (

                            check_lowering_disable_cudagraph,

                        )



                        V.graph.disable_cudagraphs_reason = (

                            check_lowering_disable_cudagraph(

                                V.graph.device_node_mapping

                            )

                        )



                    self._compile_stats[type(self)].codegen_and_compile += 1



                    if (

                        torch._inductor.debug.RECORD_GRAPH_EXECUTION

                        and torch._inductor.debug.GRAPH_COMPILE_IDS is not None

                    ):

                        compile_id = str(

                            torch._guards.CompileContext.current_compile_id()

                        )

                        graph_id = graph_kwargs.get("graph_id")

                        if graph_id is not None:

                            torch._inductor.debug.GRAPH_COMPILE_IDS[graph_id] = (

                                compile_id

                            )



                    return CompiledFxGraph(

                        compiled_fn,

                        graph,

                        gm,

                        output_strides,

                        V.graph.disable_cudagraphs_reason,

                        metrics_helper.get_deltas(),

                        counters["inductor"] - inductor_counters,

                        cudagraphs,

                        example_inputs,

                        static_input_idxs,

                        graph_kwargs,

                        inputs_to_check,

                        runnable_graph_str,

                        inductor_post_grad_graph_str,

                        compiled_fn_runner,

                        inductor_provenance_tracking_node_mappings,

                        inductor_kernel_stack_trace_str,

                    )





def fx_codegen_and_compile(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

                                                                              

                                                      

    inputs_to_check: Sequence[int],

    **graph_kwargs: Unpack[_CompileFxKwargs],

) -> OutputCode:

    scheme: FxCompile



    if fx_compile_mode == FxCompileMode.NORMAL:

        scheme = _InProcessFxCompile()

    elif fx_compile_mode == FxCompileMode.SERIALIZE:

        from .compile_fx_ext import _DebugSerdeFxCompile



        scheme = _DebugSerdeFxCompile()

    elif fx_compile_mode == FxCompileMode.SUBPROCESS:

        from .compile_fx_subproc import _SubprocessFxCompile



        scheme = _SubprocessFxCompile()



    if fx_compile_async:

        from .compile_fx_async import _AsyncFxCompile

        from .compile_fx_ext import _OutOfProcessFxCompile



        assert isinstance(scheme, _OutOfProcessFxCompile), (

            "async is only valid with an out-of-process compile mode"

        )

        scheme = _AsyncFxCompile(scheme)



    if fx_compile_progressive:

        from .compile_fx_async import _ProgressiveFxCompile

        from .compile_fx_ext import _OutOfProcessFxCompile



        assert isinstance(scheme, _OutOfProcessFxCompile), (

            "progressive is only valid with an out-of-process compile mode"

        )



        progression_configs = _get_progression_configs()



                                                     

        fast_scheme = _InProcessFxCompile()



        scheme = _ProgressiveFxCompile(fast_scheme, scheme, progression_configs)



    return scheme.codegen_and_compile(gm, example_inputs, inputs_to_check, graph_kwargs)





def get_input_idxs_to_check(

    inputs: Sequence[InputType],

    static_input_idxs: Sequence[int],

) -> Sequence[int]:

    

    ids_to_check = []



    for i, input in enumerate(inputs):

        if not isinstance(input, torch.Tensor):

                                              

            continue

        if not is_gpu(input.device.type):

                                                    

            continue

        with maybe_get_suppress_shape_guards_ctx():

                                                                                       

                                                         

            if i in static_input_idxs and tensor_is_aligned(input):

                continue

            if not should_assume_input_aligned(input):

                continue



                              

                                                               

                                                                                     

                                                                              

                                                    

        ids_to_check.append(i)



    return ids_to_check





def cudagraphify(

    model: Callable[..., Any],

    static_input_idxs: Sequence[int] = (),

    *,

    device_index: int,

    stack_traces: list[Optional[str]],

    is_backward: bool,

    is_inference: bool,

    constants: tuple[torch.Tensor, ...] = (),

    placeholders: Sequence[PlaceholderInfo] = (),

    mutated_input_idxs: tuple[int, ...] = (),

) -> Callable[..., Any]:

    from torch._inductor.cudagraph_trees import (

        cudagraphify_impl as new_cudagraphify_impl,

    )



    cudagraphify_fn: Callable[..., Any]

    if config.triton.cudagraph_trees:

        cudagraphify_fn = functools.partial(

            new_cudagraphify_impl,

            device_index=device_index,

            stack_traces=stack_traces,

            is_backward=is_backward,

            is_inference=is_inference,

            constants=constants,

            placeholders=placeholders,

            mutated_input_idxs=mutated_input_idxs,

            compile_id=torch._guards.CompileContext.current_compile_id(),

        )

    else:

        cudagraphify_fn = cudagraphify_impl



    compiled_fn = None



    def run(new_inputs: Sequence[InputType]) -> Any:

        nonlocal compiled_fn

        if compiled_fn is None:

            with dynamo_utils.preserve_rng_state():

                compiled_fn = cudagraphify_fn(model, new_inputs, static_input_idxs)                          

        return compiled_fn(new_inputs)                          



    return run





def static_input(x: torch.Tensor) -> torch.Tensor:

    

    return torch.empty_strided(x.size(), x.stride(), dtype=x.dtype, device=x.device)





def index_expanded_dims_and_copy_(

    dst: torch.Tensor,

    src: torch.Tensor,

    expanded_dims: list[int],

) -> None:

    

    dst = index_expanded_dims(dst, expanded_dims)

    src = index_expanded_dims(src, expanded_dims)

    dst.copy_(src)





def cudagraphify_impl(

    model: Callable[..., Any],

    inputs: list[torch.Tensor],

    static_input_idxs: Sequence[int] = (),

) -> Callable[[list[InputType]], Any]:

    

    check_input_idxs = get_input_idxs_to_check(inputs, static_input_idxs)                          

    static_input_idxs: OrderedSet[int] = OrderedSet(

        remove_unaligned_input_idxs(inputs, static_input_idxs)                          

    )

    copy_misaligned_inputs(inputs, check_input_idxs)                          



    assert isinstance(inputs, list)



    inps_expanded_dims = [

        get_expanded_dims(x) if idx not in static_input_idxs else []

        for idx, x in enumerate(inputs)

    ]



                                   

    static_inputs = [

        (

            x

            if not isinstance(x, torch.Tensor)

            else static_input(x)

            if idx not in static_input_idxs

            else x.detach()

        )

        for idx, x in enumerate(inputs)

    ]



                                                  

    for idx, (x, expanded_dims) in enumerate(zip(inputs, inps_expanded_dims)):

        if isinstance(x, torch.Tensor) and idx not in static_input_idxs:

            index_expanded_dims_and_copy_(static_inputs[idx], x, expanded_dims)



            

    torch.cuda.synchronize()

    stream = torch.cuda.Stream()

    stream.wait_stream(torch.cuda.current_stream())

                                                            

    with torch.cuda.stream(stream):

        model(list(static_inputs))

    stream.synchronize()

    torch.cuda.current_stream().wait_stream(stream)

    torch.cuda.synchronize()



            

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):

        static_outputs = model(list(static_inputs))

    if not isinstance(static_outputs, (list, tuple)):

        static_outputs = (static_outputs,)



    if config.size_asserts:



        def run(new_inputs: list[InputType]) -> Callable[[list[InputType]], Any]:

            assert len(static_inputs) == len(new_inputs)

            for idx, (dst, src, expanded_dims) in enumerate(

                zip(static_inputs, new_inputs, inps_expanded_dims)

            ):

                if not isinstance(dst, torch.Tensor):

                    continue

                assert isinstance(src, torch.Tensor)

                if idx in static_input_idxs:

                    assert dst.data_ptr() == src.data_ptr()

                else:

                                                                        

                                         

                                                            

                    index_expanded_dims_and_copy_(dst, src, expanded_dims)

            new_inputs.clear()

            graph.replay()

            return static_outputs



    else:

        copy_indices = [

            idx for idx in range(len(static_inputs)) if idx not in static_input_idxs

        ]



        def run(new_inputs: list[InputType]) -> Callable[[list[InputType]], Any]:

            for idx in copy_indices:

                expanded_dims = inps_expanded_dims[idx]

                src = new_inputs[idx]

                assert isinstance(src, torch.Tensor)

                index_expanded_dims_and_copy_(static_inputs[idx], src, expanded_dims)

            new_inputs.clear()

            graph.replay()

            return static_outputs



    return align_inputs_from_check_idxs(run, check_input_idxs, OrderedSet())





def compile_fx_aot(

    model_: GraphModule,

    example_inputs_: list[InputType],

    inner_compile: _CompileFxCallable = compile_fx_inner,

    config_patches: Optional[dict[str, Any]] = None,

) -> Union[list[Union[str, Weights]], str, GraphModule]:

    assert isinstance(model_, GraphModule), model_



                                          

    unwrap_tensor_subclass_parameters(model_)



    config_patches: dict[str, Any] = copy.deepcopy(config_patches or {})



    if not (config_patches.get("fx_wrapper", False) or config.fx_wrapper):

                                                        

        config_patches["cpp_wrapper"] = True



    output_path = config_patches.get(

        "aot_inductor.output_path", config.aot_inductor.output_path

    )



    if output_path:

        assert not output_path.endswith(".pt2"), (

            "The output path for aot_compile should not have an extension with .pt2 "

            "this is for specifying the output path for the .so in AOTInductor. "

            "If you would like to package the AOTInductor generated files "

            "into a pt2, please call `torch._inductor.aoti_compile_and_package`."

        )

    else:

        config_patches = {

            **config_patches,

            "aot_inductor.output_path": code_hash(model_.code),

        }



    from .utils import maybe_aoti_standalone_config



    config_patches = maybe_aoti_standalone_config(config_patches)



    extern_node_serializer = config_patches.pop("extern_node_serializer", None)

    saved_compile_id = model_.meta.get("dynamo_compile_id", None)

    saved_compile_context = torch._guards.CompileContext(saved_compile_id)

    with (

        V.set_aot_compilation(True),

        torch._guards.compile_context(saved_compile_context),

        chromium_event_timed(

            "compile_fx_aot",

            log_pt2_compile_event=True,

            reset_event_log_on_exit=True,

        ),

        get_metrics_context(),

    ):

        compiled_artifacts = compile_fx(

            model_,

            example_inputs_,

            inner_compile=functools.partial(

                inner_compile,

                extern_node_serializer=extern_node_serializer,

            ),

            config_patches=config_patches,

        )



        assert isinstance(compiled_artifacts, CompiledAOTI)



        return compiled_artifacts.filename





_graph_counter = count(0)





def fw_compiler_freezing(

    aot_autograd_model: GraphModule,

    aot_example_inputs: Sequence[InputType],

    dynamo_model: GraphModule,

    num_example_inputs: int,

    inner_compile: Callable[..., Any],

    cudagraphs: BoxedBool,

    graph_id: int,

    forward_device: BoxedDeviceIndex,

) -> Callable[[list[object]], Sequence[torch.Tensor]]:

    from torch._inductor.freezing import convert_conv_weights_to_channels_last, freeze



                                  

    _recursive_joint_graph_passes(aot_autograd_model)



    layout_opt = GraphLowering.decide_layout_opt(aot_autograd_model, is_inference=True)

    if layout_opt:

                                                 

        fake_tensor_prop(aot_autograd_model, aot_example_inputs, True)

        convert_conv_weights_to_channels_last(aot_autograd_model)



    opt_model, preserved_arg_indices = freeze(

        dynamo_model,

        aot_autograd_model,

        aot_example_inputs,                          

    )



    aot_example_inputs = [aot_example_inputs[ind] for ind in preserved_arg_indices]



    fake_mode = detect_fake_mode(aot_example_inputs)



                                                            

    *_, model_outputs_node = opt_model.graph.nodes

    model_outputs = model_outputs_node.args[0]

    model_outputs_node.meta["user_visible_output_idxs"] = [

        idx for idx, n in enumerate(model_outputs) if isinstance(n, torch.fx.Node)

    ]



    static_input_idxs: list[Any] = []

                                                    

    tracing_context = torch._guards.TracingContext.try_get()

    unwrapped_args_offsets = [0]

    max_offset_idx = 0

    if tracing_context is not None:

        assert tracing_context.params_flat_unwrap_subclasses is not None

        params_flat_unwrap = tracing_context.params_flat_unwrap_subclasses

        max_offset_idx = max(0, len(params_flat_unwrap) - 1)

        preserved_indices_params_flat = OrderedSet[int]()

        unwrapped_idxs = tracing_context.params_unwrapped_to_flat_index

        assert unwrapped_idxs is not None

        current_offset = 0

        if len(params_flat_unwrap) > 0:

            unwrapped_args_offsets = []



        for i in range(len(params_flat_unwrap)):

            if i not in preserved_arg_indices:

                params_flat_unwrap[i] = None

                if i > 0 and unwrapped_idxs[i] == unwrapped_idxs[i - 1]:

                    current_offset += 1

            else:

                preserved_indices_params_flat.add(unwrapped_idxs[i])

            unwrapped_args_offsets.append(current_offset)



                                                                        

        assert tracing_context.params_flat is not None

        for i in range(len(tracing_context.params_flat)):

            if i not in preserved_indices_params_flat:

                tracing_context.params_flat[i] = None



        if tracing_context.fw_metadata:

            static_input_idxs = tracing_context.fw_metadata.static_input_indices



    with mock.patch.object(fake_mode, "allow_non_fake_inputs", True):

        optimized_function = inner_compile(

            opt_model,

            aot_example_inputs,

            static_input_idxs=static_input_idxs,

            cudagraphs=cudagraphs,

            graph_id=graph_id,

            is_inference=True,

            boxed_forward_device_index=forward_device,

            layout_opt=layout_opt,

        )



                                                                                              

                                      

    if V.aot_compilation:

        return optimized_function



    def wrapper(args: list[object]) -> Sequence[torch.Tensor]:

        args_new = [

            args[i - unwrapped_args_offsets[min(i, max_offset_idx)]]

            for i in preserved_arg_indices

        ]

        args.clear()

        return optimized_function(args_new)



    wrapper._boxed_call = True                              



    return wrapper





def get_cpp_wrapper_config() -> dict[str, object]:

    if config.triton.cudagraphs:

        log_cudagraph_skip_and_bump_counter(

            format_default_skip_message("cpp wrapper enabled")

        )



    return {

                                                                                             

        "triton.autotune_at_compile_time": (

            config.triton.autotune_at_compile_time

            if config.triton.autotune_at_compile_time is not None

            else has_triton()

        ),

        "triton.autotune_cublasLt": False,

        "triton.cudagraphs": False,                       

        "triton.store_cubin": True,

    }





def get_cuda_device_context(gm: torch.fx.GraphModule) -> AbstractContextManager[None]:

    

    if not torch.cuda.is_available():

        return contextlib.nullcontext()



    cuda_devices: OrderedSet[torch.device] = OrderedSet(

        device for device in get_all_devices(gm) if device.type == "cuda"

    )



    return (

        torch.cuda.device(next(iter(cuda_devices)))                              

        if len(cuda_devices) == 1

        else contextlib.nullcontext()

    )





def partition_fn(

    gm: GraphModule,

    joint_inputs: Sequence[object],

    **kwargs: object,

) -> tuple[GraphModule, GraphModule]:

    cuda_context = get_cuda_device_context(gm)

    with cuda_context:

                                                     

                                                                       

                          

        _recursive_joint_graph_passes(gm, skip_invoke_subgraph=True)



    static_lifetime_input_indices: Optional[list[int]] = kwargs.pop(                            

        "static_lifetime_input_indices", None

    )



    with dynamo_utils.dynamo_timed(

        "min_cut_rematerialization_partition", log_pt2_compile_event=True

    ):

        return min_cut_rematerialization_partition(

            gm,

            joint_inputs,

            compiler="inductor",

            static_lifetime_input_indices=static_lifetime_input_indices,

            **kwargs,

        )





def get_num_model_outputs(model: GraphModule) -> int:

    model_outputs_node = output_node(model)

    model_outputs = pytree.arg_tree_leaves(*model_outputs_node.args)

    return len(model_outputs)





@dataclass(frozen=True)

class CompilerConfigExtra:

    cudagraphs: BoxedBool

    graph_id: int

    forward_device: BoxedDeviceIndex





def create_compiler_config_extra(config: types.ModuleType) -> CompilerConfigExtra:

                                                                   

                                                                     

                                                                         

                                                                        

    cudagraphs = BoxedBool(config.triton.cudagraphs)



                                                                       

                                                                    

                                                                      

                  

    graph_id = next(_graph_counter)



                                        

    forward_device = BoxedDeviceIndex(None)



    return CompilerConfigExtra(

        cudagraphs=cudagraphs,

        graph_id=graph_id,

        forward_device=forward_device,

    )





def compile_fx_forward(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

    num_orig_model_outputs: int,

    num_example_inputs: int,

    compiler_config_extra: CompilerConfigExtra,

    inner_compile: Callable[..., OutputCode] = compile_fx_inner,

    is_inference: bool = False,

) -> OutputCode:

    



    if is_inference:

                                      

        trace_structured(

            "artifact",

            metadata_fn=lambda: {

                "name": "before_joint_graph",

                "encoding": "string",

            },

            payload_fn=lambda: gm.print_readable(

                print_output=False, include_stride=True, include_device=True

            ),

        )



        _recursive_joint_graph_passes(gm)



        trace_structured(

            "artifact",

            metadata_fn=lambda: {

                "name": "after_joint_graph",

                "encoding": "string",

            },

            payload_fn=lambda: gm.print_readable(

                print_output=False, include_stride=True, include_device=True

            ),

        )



    fixed = torch._inductor.utils.num_fw_fixed_arguments(

        num_example_inputs, len(example_inputs)

    )



    model_outputs_node = output_node(gm)

    if config.keep_output_stride:

        model_outputs = pytree.arg_tree_leaves(*model_outputs_node.args)

        num_model_outputs = len(model_outputs)



        context = torch._guards.TracingContext.try_get()

                                                       

        if context is not None and context.fw_metadata and not is_inference:

            original_output_start_index = (

                context.fw_metadata.num_mutated_inp_runtime_indices

            )

        else:

            original_output_start_index = 0



        assert num_orig_model_outputs <= num_model_outputs



                                                   

                                           

                       

                                                         

                      

                                                         

                                                                         

                                                                  

                                                                             

                                                                                

                          

                                                                          

                                                                               

        orig_output_end_idx = original_output_start_index + num_orig_model_outputs

                                                                                       

                                                            

        assert orig_output_end_idx <= num_model_outputs



        model_outputs_node.meta["user_visible_output_idxs"] = [

            idx

            for idx in range(original_output_start_index, orig_output_end_idx)

            if isinstance(model_outputs[idx], torch.fx.Node)

        ]

    else:

        model_outputs_node.meta["user_visible_output_idxs"] = []



                                                                 

                                                                 

                      

    _recursive_record_user_visible_output_idxs(gm)



    return inner_compile(

        gm,

        example_inputs,

        static_input_idxs=get_static_input_idxs(fixed),

        cudagraphs=compiler_config_extra.cudagraphs,

        graph_id=compiler_config_extra.graph_id,

        is_inference=is_inference,

        boxed_forward_device_index=compiler_config_extra.forward_device,

    )





def compile_fx_backward(

    gm: GraphModule,

    example_inputs: Sequence[InputType],

    compiler_config_extra: CompilerConfigExtra,

    inner_compile: Callable[..., OutputCode] = compile_fx_inner,

) -> OutputCode:

    

    from torch._dynamo.convert_frame import compile_lock



    with compile_lock:

        model_outputs_node = output_node(gm)

        if config.bw_outputs_user_visible:

            model_outputs = pytree.arg_tree_leaves(*model_outputs_node.args)

            model_outputs_node.meta["user_visible_output_idxs"] = [

                idx

                for idx, n in enumerate(model_outputs)

                if isinstance(n, torch.fx.Node)

            ]

        else:

            model_outputs_node.meta["user_visible_output_idxs"] = []



        fixed = count_tangents(gm)

        with (

            config.patch(get_cpp_wrapper_config())

            if config.cpp_wrapper

            else contextlib.nullcontext()

        ):

            return inner_compile(

                gm,

                example_inputs,

                static_input_idxs=list(range(fixed)),

                cudagraphs=compiler_config_extra.cudagraphs,

                is_backward=True,

                graph_id=compiler_config_extra.graph_id,

                boxed_forward_device_index=compiler_config_extra.forward_device,

            )





def run_pre_grad_passes(

    model_: GraphModule, example_inputs_: Sequence[InputType]

) -> GraphModule:

                                                            

                                     

    trace_structured(

        "artifact",

        metadata_fn=lambda: {

            "name": "before_pre_grad_graph",

            "encoding": "string",

        },

        payload_fn=lambda: model_.print_readable(

            print_output=False, include_stride=True, include_device=True

        )

        + f"\n\n # graph id: {id(model_.graph)}",

    )

    pre_grad_graphs_log.debug(

        "%s",

        lazy_format_graph_code(

            "BEFORE PRE GRAD",

            model_,

            include_stride=True,

            include_device=True,

            colored=True,

        ),

    )

    torch._inductor.debug._pre_grad_graph_id = id(model_.graph)



    if config.trace.provenance_tracking_level == 1:

        for node in model_.graph.nodes:

            if node.stack_trace:

                torch._inductor.debug._inductor_pre_grad_node_stack_trace[node.name] = (

                    node.stack_trace

                )



    model_ = _recursive_pre_grad_passes(model_, example_inputs_)

    trace_structured(

        "artifact",

        metadata_fn=lambda: {

            "name": "after_pre_grad_graph",

            "encoding": "string",

        },

        payload_fn=lambda: model_.print_readable(

            print_output=False, include_stride=True, include_device=True

        )

        + f"\n\n # graph id: {id(model_.graph)}",

    )

    return model_





def compile_fx(

    model_: GraphModule,

    example_inputs_: Sequence[InputType],

    inner_compile: Callable[..., OutputCode] = compile_fx_inner,

    config_patches: Optional[dict[str, Any]] = None,

    decompositions: Optional[dict[OpOverload, Callable[..., Any]]] = None,

    ignore_shape_env: bool = False,

) -> Union[Callable[[list[object]], Sequence[torch.Tensor]], str, list[str], Weights]:

    

                                                                                   

    if any(

        isinstance(e, torch.Tensor) and e.device.type in ("cuda", "xpu")

        for e in example_inputs_

    ):

        torch._inductor.async_compile.AsyncCompile.wakeup()



                                                                          

                                                



    if config_patches:

        with config.patch(config_patches):

            return compile_fx(

                model_,

                example_inputs_,

                                                                                    

                inner_compile=config.patch(config_patches)(inner_compile),

                decompositions=decompositions,

                ignore_shape_env=ignore_shape_env,

            )



                                                       

    if config.cpp_wrapper or config.fx_wrapper:

        cpp_wrapper_config = config.cpp_wrapper

        fx_wrapper_config = config.fx_wrapper



        with (

            config.patch(

                {

                    "cpp_wrapper": False,                                               

                    "fx_wrapper": False,                                               

                    **get_cpp_wrapper_config(),

                }

            ),

            V.set_real_inputs(example_inputs_),

        ):

            inputs_: Sequence[InputType] = example_inputs_



            if isinstance(model_, GraphModule):

                fake_inputs = [

                    node.meta.get("val")

                    for node in model_.graph.nodes

                    if node.op == "placeholder"

                ]

                                                                                            

                                           

                fake_inputs = [

                    inp if isinstance(inp, torch.Tensor) else None

                    for inp in fake_inputs

                ]



                if any(v is not None for v in fake_inputs):

                                                                        

                    for idx, fi, i in zip(count(), fake_inputs, inputs_):

                        if fi is not None:

                            assert isinstance(i, torch.Tensor)

                            if fi.device != i.device:

                                raise ValueError(

                                    f"Device mismatch between fake input and example input at position #{idx}: "

                                    f"{fi.device} vs {i.device}. If the model was exported via torch.export(), "

                                    "make sure torch.export() and torch.aot_compile() run on the same device."

                                )

                    inputs_ = fake_inputs                            

            from torch._export.non_strict_utils import _fakify_script_objects



            fake_mode = detect_fake_mode(inputs_)

            with _fakify_script_objects(model_, inputs_, {}, fake_mode) as (

                patched_mod,

                fake_args,

                _,

                _,

                _,

            ):

                return compile_fx(

                    patched_mod,

                    fake_args,

                    inner_compile=functools.partial(

                        inner_compile,

                        cpp_wrapper=cpp_wrapper_config,

                        fx_wrapper=fx_wrapper_config,

                    ),

                    decompositions=decompositions,

                    ignore_shape_env=ignore_shape_env,

                )



    recursive_compile_fx = functools.partial(

        compile_fx,

        inner_compile=inner_compile,

        decompositions=decompositions,

        ignore_shape_env=ignore_shape_env,

    )



    if not graph_returns_tuple(model_):

        return make_graph_return_tuple(

            model_,

            example_inputs_,

            recursive_compile_fx,

        )



    if isinstance(model_, GraphModule) and isinstance(

        model_.graph._codegen, _PyTreeCodeGen

    ):

                                                     

        return handle_dynamo_export_graph(

            model_,

            example_inputs_,

            recursive_compile_fx,

        )



                        



    with (

        _use_lazy_graph_module(dynamo_config.use_lazy_graph_module),

        enable_python_dispatcher(),

        torch.fx.traceback.preserve_node_meta(

            config.trace.provenance_tracking_level == 1

        ),

        torch._inductor.debug.reset_provenance_globals(),

    ):

                                                                          

                                                                          

                                                                           

                                      

                                

        if isinstance(model_, GraphModule):

            model_ = run_pre_grad_passes(model_, example_inputs_)



                                                          

                                                                        

                                   

        if any(isinstance(x, (list, tuple, dict)) for x in example_inputs_):

            return flatten_graph_inputs(

                model_,

                example_inputs_,

                recursive_compile_fx,

            )



        assert not config._raise_error_for_testing



        num_example_inputs = len(example_inputs_)



        compiler_config_extra = create_compiler_config_extra(config)



        decompositions = (

            decompositions if decompositions is not None else select_decomp_table()

        )



        def fw_compiler_base(

            gm: GraphModule,

            example_inputs: Sequence[InputType],

            is_inference: bool,

        ) -> OutputCode:

            with dynamo_utils.dynamo_timed("compile_fx.<locals>.fw_compiler_base"):

                if isinstance(model_, GraphModule):

                    num_orig_model_outputs = get_num_model_outputs(model_)

                else:

                    num_orig_model_outputs = get_num_model_outputs(gm)

                return compile_fx_forward(

                    gm,

                    example_inputs,

                    num_orig_model_outputs=num_orig_model_outputs,

                    num_example_inputs=num_example_inputs,

                    compiler_config_extra=compiler_config_extra,

                    inner_compile=inner_compile,

                    is_inference=is_inference,

                )



        fw_compiler: Callable[[GraphModule, Sequence[InputType]], OutputCode] = (

            functools.partial(fw_compiler_base, is_inference=False)

        )

        fw_compiler = SerializableAOTDispatchCompiler(OutputCode, fw_compiler)



        if config.freezing and not torch.is_grad_enabled():

            inference_compiler: Callable[..., Any] = functools.partial(

                fw_compiler_freezing,

                dynamo_model=model_,

                num_example_inputs=num_example_inputs,

                inner_compile=inner_compile,

                cudagraphs=compiler_config_extra.cudagraphs,

                graph_id=compiler_config_extra.graph_id,

                forward_device=compiler_config_extra.forward_device,

            )

        else:

            inference_compiler = functools.partial(fw_compiler_base, is_inference=True)

            inference_compiler = SerializableAOTDispatchCompiler(

                OutputCode, inference_compiler

            )



        @compile_time_strobelight_meta(phase_name="backward")

        def bw_compiler(

            gm: GraphModule, example_inputs: Sequence[InputType]

        ) -> OutputCode:

            with (

                dynamo_utils.dynamo_timed("compile_fx.<locals>.bw_compiler"),

            ):

                return compile_fx_backward(

                    gm,

                    example_inputs,

                    compiler_config_extra=compiler_config_extra,

                    inner_compile=inner_compile,

                )



        bw_compiler = SerializableAOTDispatchCompiler(OutputCode, bw_compiler)



        fake_mode = detect_fake_mode(

            example_inputs_

        ) or torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True)

        tracing_context = (

            torch._guards.TracingContext.try_get()

            or torch._guards.TracingContext(fake_mode)

        )



        if V.aot_compilation:

            from .utils import is_valid_aoti_model_name



            is_valid_aoti_model_name()



            with functorch_config.patch(unlift_effect_tokens=True):

                gm, graph_signature = aot_export_module(

                    model_,

                    example_inputs_,

                    trace_joint=False,

                    decompositions=decompositions,

                )



                from torch._export.utils import _detect_fake_mode_from_gm



                fake_mode = _detect_fake_mode_from_gm(gm)

                                                                                  

                                                                                 

                                                                             

                                                                                 

                                                                                 

                                    

                for node in gm.graph.nodes:

                    if node.op == "get_attr" and "val" not in node.meta:

                        target = attrgetter(node.target)(gm)

                        if isinstance(target, torch.Tensor):

                            assert fake_mode is not None

                            node.meta["val"] = fake_mode.from_tensor(

                                target, static_shapes=True

                            )

                        elif isinstance(target, torch.ScriptObject):

                            node.meta["val"] = (

                                torch._library.fake_class_registry.maybe_to_fake_obj(

                                    fake_mode, target

                                )

                            )

                        elif isinstance(target, FakeScriptObject):

                            node.meta["val"] = target



            unlifted_gm = _unlift_graph(model_, gm, graph_signature)

            if "dynamo_flat_name_to_original_fqn" in model_.meta:

                unlifted_gm.meta["dynamo_flat_name_to_original_fqn"] = model_.meta[

                    "dynamo_flat_name_to_original_fqn"

                ]



            if "dynamo_compile_id" in model_.meta:

                unlifted_gm.meta["dynamo_compile_id"] = model_.meta["dynamo_compile_id"]



                                                                                                     

                                                                                                    

                                                

                                                                                                   

                                                                                                      

                                                              

            disable_amp = torch._C._is_any_autocast_enabled()

            context = (

                torch._C._DisableAutocast if disable_amp else contextlib.nullcontext

            )

            with V.set_fake_mode(fake_mode), compiled_autograd._disable(), context():

                return inference_compiler(unlifted_gm, example_inputs_)



        with (

            V.set_fake_mode(fake_mode),

            torch._guards.tracing(tracing_context),

            compiled_autograd._disable(),

            functorch_config.patch(unlift_effect_tokens=True),

        ):

            try:

                return aot_autograd(

                    fw_compiler=fw_compiler,

                    bw_compiler=bw_compiler,

                    inference_compiler=inference_compiler,

                    decompositions=decompositions,

                    partition_fn=partition_fn,

                    keep_inference_input_mutations=True,

                    cudagraphs=compiler_config_extra.cudagraphs,

                    boxed_forward_device_index=compiler_config_extra.forward_device,

                    ignore_shape_env=ignore_shape_env,

                )(model_, example_inputs_)

            except ShortenTraceback as e:

                                                                   

                                                                                      

                raise e.remove_dynamo_frames() from None                             





def graph_returns_tuple(gm: GraphModule) -> bool:

    

    if not isinstance(gm, GraphModule):

        return True                                 

    (rv,) = output_node(gm).args

    if isinstance(rv, (list, tuple)):

        return True

    if (

        isinstance(rv, torch.fx.node.Node)

        and hasattr(rv.target, "_schema")

        and len(rv.target._schema.returns) > 1

        and all(str(ret.type) == "Tensor" for ret in rv.target._schema.returns)

    ):

                                                                   

        return True

    return False





def make_graph_return_tuple(

    gm: GraphModule,

    inputs: Sequence[InputType],

    compile_gm: Callable[..., Any],

) -> Callable[..., Any]:

    

    node = output_node(gm)

    (rv,) = node.args

    rv, spec = pytree.tree_flatten(rv)

    with gm.graph.inserting_before(node):

        gm.graph.output(rv)

    gm.graph.erase_node(node)

    assert graph_returns_tuple(gm)



    compiled_fn = compile_gm(gm, inputs)



    @functools.wraps(compiled_fn)

    def wrapper(*args: Any, **kwargs: Any) -> Any:

        return pytree.tree_unflatten(compiled_fn(*args, **kwargs), spec)



    return wrapper





def handle_dynamo_export_graph(

    gm: GraphModule,

    inputs: Sequence[InputType],

    compile_gm: Callable[..., Any],

) -> Callable[..., Any]:

    

    codegen = gm.graph._codegen

    gm.graph._codegen = torch.fx.graph.CodeGen()

    gm.recompile()



    compiled_fn = compile_gm(gm, codegen.process_inputs(*inputs))



    @functools.wraps(compiled_fn)                      

    def wrapper(*args: Any) -> Any:

        return codegen.process_outputs(compiled_fn(*codegen.process_inputs(*args)))



    return wrapper





def _check_triton_bf16_support(graph: GraphLowering) -> None:

    def warn_and_skip(device: Optional[torch.device]) -> Never:

        from torch._dynamo.exc import SkipFrame



        assert device is not None



        device_interface = get_interface_for_device(device.type)

        device_props = device_interface.get_device_properties(device)

        warnings.warn(

            f"{device_props.name} does not support bfloat16 compilation natively, skipping"

        )

        raise SkipFrame("BF16 is not supported")



    for node in itertools.chain(graph.graph_inputs.values(), graph.graph_outputs):

        if not isinstance(node, IRNode):

            continue

        device_type = get_device_type(node)

        if (

            not device_type

            or not is_gpu(device_type)

            or node.get_dtype() != torch.bfloat16

        ):

            continue

                                                                            

                                                      

        device_interface = get_interface_for_device(device_type)

        if device_interface.is_bf16_supported(including_emulation=False):

            return

        warn_and_skip(node.get_device())





def _aoti_flatten_inputs(

    gm: torch.fx.GraphModule,

    args: Union[list[Any], tuple[Any, ...]],

    kwargs: Optional[dict[str, Any]] = None,

    *,

    options: Optional[dict[str, Any]] = None,

) -> tuple[list[Any], dict[str, Any]]:

    

    from .compile_fx import graph_returns_tuple



    assert graph_returns_tuple(gm), (

        "Graph output must be a tuple(). This is so that we can avoid "

        "pytree processing of the outputs. Please change the module to "

        "have tuple outputs."

    )



                                                                        

    in_spec = None

    out_spec = None

    if isinstance(gm.graph._codegen, torch.fx.graph._PyTreeCodeGen):

        codegen = gm.graph._codegen

        gm.graph._codegen = torch.fx.graph.CodeGen()

        gm.recompile()



        if codegen.pytree_info.in_spec is not None:

            in_spec = codegen.pytree_info.in_spec

        if codegen.pytree_info.out_spec is not None:

            out_spec = codegen.pytree_info.out_spec



    else:

        if hasattr(gm, "_in_spec"):

            in_spec = gm._in_spec

        if hasattr(gm, "_out_spec"):

            out_spec = gm._out_spec



    serialized_in_spec = pytree.treespec_dumps(in_spec) if in_spec is not None else ""

    serialized_out_spec = (

        pytree.treespec_dumps(out_spec) if out_spec is not None else ""

    )



    flat_args_with_path, received_spec = pytree.tree_flatten_with_path(

        (args, kwargs or {})

    )



    if any(isinstance(x[1], torch.ScriptObject) for x in flat_args_with_path):

        from torch._dynamo.exc import UserError, UserErrorType



        raise UserError(

            UserErrorType.INVALID_INPUT,

            "TorchBind objects found in inputs. TorchBind object inputs are not supported in AOTInductor. "

            "TorchBind objects can only be attributes.",

        )



                                                                                

                               

    flat_example_inputs = [

        x[1] if isinstance(x[1], torch.Tensor) else None for x in flat_args_with_path

    ]



    if in_spec is not None and received_spec != in_spec:

        raise ValueError(              

            "Trying to flatten user inputs with exported input tree spec: \n"

            f"{in_spec}\n"

            "but actually got inputs with tree spec of: \n"

            f"{received_spec}"

        )



    options = (

        {

            "aot_inductor.serialized_in_spec": serialized_in_spec,

            "aot_inductor.serialized_out_spec": serialized_out_spec,

        }

        if options is None

        else {

            **options,

            "aot_inductor.serialized_in_spec": serialized_in_spec,

            "aot_inductor.serialized_out_spec": serialized_out_spec,

        }

    )

    return flat_example_inputs, options

