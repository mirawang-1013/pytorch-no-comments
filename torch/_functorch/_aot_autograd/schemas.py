                          

"""
The various dataclasses, Enums, namedtuples etc used in AOTAutograd. This includes
input/output types, metadata, config, function signatures etc.
"""



from __future__ import annotations



import collections

import dataclasses

import functools

import itertools

from dataclasses import dataclass, field

from enum import Enum

from typing import (

    Any,

    Callable,

    NewType,

    Optional,

    Protocol,

    TYPE_CHECKING,

    TypeVar,

    Union,

)



import torch

import torch.utils._pytree as pytree

from torch import SymInt, Tensor

from torch._subclasses import FakeTensor

from torch._subclasses.fake_tensor import is_fake

from torch.fx.experimental._backward_state import BackwardState

from torch.utils._python_dispatch import is_traceable_wrapper_subclass



from .. import config

from .functional_utils import (

    _check_if_mutation_can_be_in_graph,

    FunctionalTensorMetadataEq,

)

from .utils import strict_zip





if TYPE_CHECKING:

    import contextlib

    from collections.abc import Iterable, Sequence



    from torch._guards import Source

    from torch._inductor.output_code import OutputCode

    from torch._inductor.utils import InputType

    from torch._ops import OpOverload



    from .descriptors import AOTInput, AOTOutput

    from .graph_capture_wrappers import JointFnHandle





zip = strict_zip





OutputType = Enum(

    "OutputType",

    (

                                

        "non_alias",

                                 

        "alias_of_input",

                                       

        "is_input",

                                                                    

                                                         

                                                           

                                                                     

                                                           

        "alias_of_intermediate_save_as_output",

                                                                       

                                                                      

        "alias_of_intermediate",

                                                                              

                                                                          

                                               

        "alias_of_intermediate_base_is_user_output",

                                                    

        "unsafe_view_alias",

                                                                          

                                                                                                              

                                                                                             

        "custom_function_view",

    ),

)





                                                 

@dataclass(frozen=True)

class OutputAliasInfo:

                                 

                                        

                                     

                                                                   

                                                                                             

                                                                                          

                           

                                                                                    

    output_type: OutputType

                                                            

    raw_type: type

                        

                        

                               

                                                                        

                                                                           

                               

                                                                                    

                                                             

                         

                                                                          

                                                             

    base_idx: Optional[int]

                                                                      

    dynamic_dims: Optional[set[int]]

                   

    requires_grad: bool

                                                          

     

                                                    

     

                                                                                

                                                                                    

                                                                                

                          

    functional_tensor: Optional[FunctionalTensorMetadataEq] = None





class MutationType(Enum):

    NOT_MUTATED = 1

    MUTATED_IN_GRAPH = 2

    MUTATED_OUT_GRAPH = 3





                                             

@dataclass(frozen=True)

class InputAliasInfo:

    is_leaf: bool

    mutates_data: bool

    mutates_metadata: bool

    mutations_hidden_from_autograd: bool

    mutations_under_no_grad_or_inference_mode: bool

    mutation_inductor_storage_resize: bool

    mutates_storage_metadata: bool

    requires_grad: bool

    keep_input_mutations: bool



    def __post_init__(self):

        if self.mutates_storage_metadata:

                                                                     

                                                                               

                                                                            

                                                                                

            assert self.mutates_metadata



    @functools.cached_property

    def mutation_type(self) -> MutationType:

        if (

            (not self.mutates_data)

            and (not self.mutates_metadata)

            and not (self.mutation_inductor_storage_resize)

        ):

            return MutationType.NOT_MUTATED



        if _check_if_mutation_can_be_in_graph(

            self.keep_input_mutations,

            self.mutates_data,

            self.mutates_metadata,

            self.mutations_hidden_from_autograd,

            self.mutations_under_no_grad_or_inference_mode,

            self.mutates_storage_metadata,

            self.mutation_inductor_storage_resize,

            self.requires_grad,

        ):

            return MutationType.MUTATED_IN_GRAPH



        return MutationType.MUTATED_OUT_GRAPH





@dataclass

class MemoryFormatMeta:

                                                                              

    size: Optional[Sequence[int]] = None

    stride: Optional[Sequence[int]] = None



                                                                                         

    memory_format: Optional[torch.memory_format] = None



    @staticmethod

    def from_tensor(t: torch.Tensor) -> Optional[MemoryFormatMeta]:

                                                     

                                         

                                                                                                            

                                  

                                                             

        use_memory_format: bool = (

            not torch._functorch.config.guess_tangent_strides_as_outputs

            or is_traceable_wrapper_subclass(t)

        )

        if not use_memory_format:

            is_static_shape = True

            for s in itertools.chain(t.shape, t.stride()):

                if not isinstance(s, int):

                    is_static_shape = False

                    break



            use_memory_format = not is_static_shape



        if use_memory_format:

            return MemoryFormatMeta(

                memory_format=torch._prims_common.suggest_memory_format(t),

            )



        return MemoryFormatMeta(

            size=t.size(),

            stride=t.stride(),

        )





@dataclass

class PlainTensorMeta:

    unwrapped_idx: int

    memory_format: Optional[MemoryFormatMeta] = None





@dataclass

class SubclassCreationMeta:

    



                                                                

                                                                                       

    flat_tensor_start_idx: int

                                                     

                                                        

                                                         

                                                    

    arg_count: int

                                                                                      

                                 

    included_subclass_symints: bool

                                                                       

                                                                                    

                               

    attrs: dict[str, Union[SubclassCreationMeta, PlainTensorMeta]]

    outer_size: Iterable[Union[None, int, torch.SymInt]]

    outer_stride: Iterable[Union[None, int, torch.SymInt]]

    meta: Any

                                          

                                                                                   

                                                                            

                                                             

                                                                

    original_subclass: Optional[torch.Tensor]



                                                                                                    

    original_subclass_type: Optional[type] = None

    memory_format: Optional[MemoryFormatMeta] = None



    def compute_outer_size_and_stride(

        self,

        all_args,

        *,

        curr_start_idx: int,

    ):

        from .subclass_utils import compute_symint_placeholders



        def compute(outer, start_idx):

            placeholders = compute_symint_placeholders(outer)

            has_symbolic = any(placeholders)



            if has_symbolic:

                start = curr_start_idx

                end = start_idx + sum(placeholders)

                it_args = iter(all_args[start:end])

                it_placeholders = iter(placeholders)

                return pytree.tree_map_only(

                    lambda _: next(it_placeholders), lambda _: next(it_args), outer

                ), start + len(placeholders)

            else:

                return outer, start_idx



        outer_size, next_idx = compute(self.outer_size, curr_start_idx)

        outer_stride, _ = compute(self.outer_stride, next_idx)

        return outer_size, outer_stride



    def creation_fn(

        self,

        all_args,

        *,

        is_runtime: bool,

    ):

        inner_tensors = {}



        curr_start_idx = self.flat_tensor_start_idx

        for attr, creation_meta in self.attrs.items():

            if isinstance(creation_meta, PlainTensorMeta):

                subclass = all_args[curr_start_idx]

                curr_start_idx += 1

            else:

                subclass = creation_meta.creation_fn(

                    all_args,

                    is_runtime=is_runtime,

                )

                curr_start_idx += creation_meta.arg_count

            inner_tensors[attr] = subclass



        if is_runtime:

            assert self.original_subclass_type is not None

            original_subclass_type = self.original_subclass_type

        else:

            original_subclass_type = type(self.original_subclass)



        if is_runtime:

            outer_size, outer_stride = self.compute_outer_size_and_stride(

                all_args,

                curr_start_idx=curr_start_idx,

            )

        else:

            outer_size, outer_stride = self.outer_size, self.outer_stride



        rebuilt = original_subclass_type.__tensor_unflatten__(                              

            inner_tensors, self.meta, outer_size, outer_stride

        )



        if not is_runtime:

                                                                                                                  

                                                                                                                  

                                                                                      

                                                  

            torch._mirror_autograd_meta_to(self.original_subclass, rebuilt)                              



        return rebuilt



    def make_runtime_safe(self):

        def _make_size_runtime_safe(x: Union[None, int, torch.SymInt]) -> Optional[int]:

            dummy = -1

            if isinstance(x, torch.SymInt):

                                                                          

                                                         

                return dummy if x.node.is_nested_int() else None

            return x



        assert self.original_subclass is not None

        self.original_subclass_type = type(self.original_subclass)

        self.original_subclass = None



                                               

                                                                                   

                                                                                                    

                                                        

                                                                                                                                                                                 

        self.outer_size = tuple(map(_make_size_runtime_safe, self.outer_size))

        self.outer_stride = tuple(map(_make_size_runtime_safe, self.outer_stride))



                                         

        for creation_meta in self.attrs.values():

            if isinstance(creation_meta, SubclassCreationMeta):

                creation_meta.make_runtime_safe()



    def __post_init__(self):

                                                         

        assert is_fake(self.original_subclass)





                                                                                      

                                                           

                                                                                      

                                                                                      

                                       

@dataclass(eq=False)

class ViewAndMutationMeta:

                            

                                                                                             

    input_info: list[InputAliasInfo]



                             

                                                                                            

    output_info: list[OutputAliasInfo]



                                                                                                    

                                                      

                                                                                          

                                                                                 

                                                                                                    

    num_intermediate_bases: int



                                                                                              

    keep_input_mutations: bool



                                                                                           

                                     

                                                                                    

                                                   

                                                                                               

                                                                                             

                                                            

    traced_tangents: list[Any]



              

    traced_tangents_descs: list[AOTInput]



                                                                                          

                                                                                                 

                                                               



                                             

                                                   

                                                                                                          

                                                                                         

                                                                               

                                                              



                            

    subclass_inp_meta: list[Union[PlainTensorMeta, SubclassCreationMeta]]

                                                                            

                                                                             

                                                    

                                                                             

                                                                                        

                                                                            

                                      

    subclass_fw_graph_out_meta: list[Union[PlainTensorMeta, SubclassCreationMeta]]

                                      

    subclass_tangent_meta: list[Union[PlainTensorMeta, SubclassCreationMeta]]

                               

                                                

    is_train: bool = False



                                                                                           

                                     

                                                                                          

                                                                                           

                                                               

    traced_tangent_metas: Optional[list[Any]] = None



    num_symints_saved_for_bw: Optional[int] = None



                                                                                    

                                                                                       

                                                                                  

                                                                                       

                                                                                  

    grad_enabled_mutation: Optional[bool] = None



                                                                               

                                                                               

                                                                          

            

    deterministic: Optional[bool] = None



                                                                                         

    static_input_indices: list[int] = field(default_factory=list)



                                                                          

                                                                       

                                                                        

    tokens: dict[Any, torch.Tensor] = field(default_factory=dict)



                                                        

                                                                                                    

                                                                    

                                                                                                                 

                                                                                                  

                                                                       

    indices_of_inputs_that_requires_grad_with_mutations_in_bw: list[int] = field(

        default_factory=list

    )



                                                        

                                                                                                  

                          

    bw_donated_idxs: Optional[list[int]] = None



                                                                                 

                                          

    num_backward_tokens: int = 0



                                                                                 

                                           

    num_graphsafe_rng_states: int = 0



    graphsafe_rng_state_index: Optional[int] = None



    def __post_init__(self):

                                                                 

                                                                                     

                                                                                   

        mutated_inp_runtime_indices = [

            i

            for i, m in enumerate(self.input_info)

            if (m.mutation_type == MutationType.MUTATED_OUT_GRAPH)

        ]



        mutated_graph_handled_indices = [

            i

            for i, m in enumerate(self.input_info)

            if m.mutation_type == MutationType.MUTATED_IN_GRAPH

        ]

        self.mutated_graph_handled_indices = mutated_graph_handled_indices

        self.num_mutated_graph_handled_indices = len(self.mutated_graph_handled_indices)



        mutated_graph_handled_indices_seen_by_autograd = [

            i

            for i in mutated_graph_handled_indices

            if not self.input_info[i].mutations_hidden_from_autograd

        ]



        self.mutated_graph_handled_indices_seen_by_autograd = (

            mutated_graph_handled_indices_seen_by_autograd

        )

        self.num_mutated_graph_handled_indices_seen_by_autograd = len(

            self.mutated_graph_handled_indices_seen_by_autograd

        )



        aliased_out_indices = [

            i

            for i, m in enumerate(self.output_info)

            if m.output_type

            not in [

                OutputType.non_alias,

                OutputType.unsafe_view_alias,

                OutputType.custom_function_view,

            ]

        ]

        unsafe_view_out_indices = [

            i

            for i, m in enumerate(self.output_info)

            if m.output_type is OutputType.unsafe_view_alias

        ]



                                                     

                                                

                                                                                 

        self.mutated_inp_runtime_indices = mutated_inp_runtime_indices

        self.num_mutated_inp_runtime_indices = len(self.mutated_inp_runtime_indices)



                                        

                                                

                                                                                          

        self.aliased_out_indices = aliased_out_indices

        self.unsafe_view_out_indices = unsafe_view_out_indices

        self.num_outputs = len(self.output_info)

        self.num_outputs_non_aliased = len(

            [

                x

                for x in self.output_info

                if x.output_type

                in [

                    OutputType.non_alias,

                    OutputType.unsafe_view_alias,

                    OutputType.custom_function_view,

                ]

            ]

        )

        self.num_outputs_aliased_to_inputs = len(

            [

                x

                for x in self.output_info

                if x.output_type

                in [

                    OutputType.alias_of_input,

                    OutputType.is_input,

                ]

            ]

        )

        self.num_unsafe_view_outputs = len(self.unsafe_view_out_indices)

        self.num_outputs_aliased_to_intermediates = len(

            [

                x

                for x in self.output_info

                if x.output_type

                in [

                    OutputType.alias_of_intermediate,

                    OutputType.alias_of_intermediate_save_as_output,

                    OutputType.alias_of_intermediate_base_is_user_output,

                ]

            ]

        )

        self.num_outputs_aliased = (

            self.num_outputs_aliased_to_inputs

            + self.num_outputs_aliased_to_intermediates

        )



                                                                   

                                                                

        self.dynamic_outputs = any(o.dynamic_dims for o in self.output_info)



                                                                                

                                                     

                                                  

        self.dynamic_saved_tensors_idxs: dict[int, set[int]] = {}



                                                 

                                                                                                 

                                                                                

                                                                                              

        self.output_types = [

            torch.Tensor if isinstance(x, FakeTensor) else type(x)

            for x in self.traced_tangents

        ]



        self.is_rng_op_functionalized = config.functionalize_rng_ops

                                                                            

                                                                             

                                                                               

                                                                               

                                                                     

                                                                     

                     

        self.num_outputs_rng_offset = 1 if self.is_rng_op_functionalized else 0



                                                                                                                               

                                                                                                

        self.num_forward_returns = (

            self.num_mutated_inp_runtime_indices

            + self.num_outputs

            + self.num_intermediate_bases

        )

                                                                            

                                                                         

                                                                        

                                                                          

                                                                            

                           

        self.num_forward = self.num_forward_returns + self.num_outputs_rng_offset



    def make_runtime_safe(self):

        

                                                                                                      

                                                                                                   

                                             

        assert self.traced_tangent_metas is None



        def extract_metadata(t):

            if isinstance(t, torch.Tensor) and is_traceable_wrapper_subclass(t):

                (inner_tensors, flatten_spec) = t.__tensor_flatten__()                              

                                                                                    

                                                                                                

                                                                                  

                                                                                          

                                                         

                return (inner_tensors, flatten_spec)

            else:

                return None



        self.traced_tangent_metas = [extract_metadata(t) for t in self.traced_tangents]

                                          

        self.traced_tangents = []

        new_output_info = []

        for out in self.output_info:

            if config.view_replay_for_aliased_outputs:

                new_out = out

            else:

                                                                               

                                                                        

                                                                    

                new_out = dataclasses.replace(out, functional_tensor=None)

            new_output_info.append(new_out)

        self.output_info = new_output_info

        for inp_meta in self.subclass_inp_meta:

            if isinstance(inp_meta, SubclassCreationMeta):

                inp_meta.make_runtime_safe()

        for inp_meta in self.subclass_fw_graph_out_meta:

            if isinstance(inp_meta, SubclassCreationMeta):

                inp_meta.make_runtime_safe()

        for inp_meta in self.subclass_tangent_meta:

            if isinstance(inp_meta, SubclassCreationMeta):

                inp_meta.make_runtime_safe()



    @property

    def tensors_saved_for_backwards_slice(self):

        assert self.num_symints_saved_for_bw is not None

        if self.num_symints_saved_for_bw > 0:

            return slice(self.num_forward, -self.num_symints_saved_for_bw)

        else:

            return slice(self.num_forward, None)



    @property

    def symints_saved_for_backwards_slice(self):

        assert self.num_symints_saved_for_bw is not None

        if self.num_symints_saved_for_bw > 0:

            return slice(-self.num_symints_saved_for_bw, None)

        else:

            return slice(0, 0)               



    def __eq__(self, other):

        if not isinstance(other, ViewAndMutationMeta):

            return NotImplemented

        return (

            self.input_info == other.input_info

            and self.output_info == other.output_info

            and self.num_intermediate_bases == other.num_intermediate_bases

            and self.keep_input_mutations == other.keep_input_mutations

            and self.is_rng_op_functionalized == other.is_rng_op_functionalized

            and self.num_outputs_rng_offset == other.num_outputs_rng_offset

            and len(self.traced_tangents) == len(other.traced_tangents)

            and all(

                x.shape == y.shape and x.dtype == y.dtype

                for x, y in zip(self.traced_tangents, other.traced_tangents)

            )

            and self.num_backward_tokens == other.num_backward_tokens

        )





@dataclass(eq=False)

class SubclassMeta:

                                                                                                              

                                                                                

                                                                           

    fw_metadata: ViewAndMutationMeta



                                                           

                                                                                                                     

     

                                                                                                                        

                                                                                             

     

                                                         

     

                                       

                                            

     

                                                                                                          

                                                                                                           

                                                                                                                   

                                                                                                                   

     

                                                                                    

                                                                                                               

     

                                             

                                                                      

                                                                                       

     

                                                                  

    grad_input_metas: Optional[list[Union[PlainTensorMeta, SubclassCreationMeta]]] = (

        None

    )



    def __init__(self) -> None:

                                                                  

        pass





                            

                                                                                           

                                                                                

                                                                

                                                                          

                                         

@dataclass(frozen=True)

class TensorAlias:

    alias: torch.Tensor





@dataclass

class BackwardSignature:

    



    gradients_to_parameters: dict[str, str]

    gradients_to_user_inputs: dict[str, str]

    loss_output: str





GraphOutputName = NewType("GraphOutputName", str)

GraphInputName = NewType("GraphInputName", str)

FQN = NewType("FQN", str)





@dataclass

class GraphSignature:

    



    parameters: list[FQN]

    buffers: list[FQN]



    user_inputs: list[GraphInputName]

    user_outputs: list[GraphOutputName]

    inputs_to_parameters: dict[GraphInputName, FQN]

    inputs_to_buffers: dict[GraphInputName, FQN]



                                            

                                                             

                                 

                                                        

                                                

    buffers_to_mutate: dict[GraphOutputName, FQN]

    parameters_to_mutate: dict[GraphOutputName, FQN]

    user_inputs_to_mutate: dict[GraphOutputName, GraphInputName]



    in_spec: pytree.TreeSpec

    out_spec: pytree.TreeSpec



    backward_signature: Optional[BackwardSignature]



    input_tokens: list[GraphInputName]

    output_tokens: list[GraphOutputName]



    @classmethod

    def from_tracing_metadata(

        cls,

        *,

        in_spec: pytree.TreeSpec,

        out_spec: pytree.TreeSpec,

        graph_input_names: list[str],

        graph_output_names: list[str],

        view_mutation_metadata: ViewAndMutationMeta,

        named_parameters: list[str],

        named_buffers: list[str],

        num_user_inputs: int,

        num_user_outputs: int,

        trace_joint: bool,

        loss_index: Optional[int],

        backward_signature: Optional[BackwardSignature],

    ) -> GraphSignature:

        graph_inputs = graph_input_names

        graph_outputs = graph_output_names

        parameters = list(named_parameters)

        buffers = list(named_buffers)

        num_tokens = len(view_mutation_metadata.tokens)



                                         

                                                                         

                                                                                         

                                                                               

                                                

                                                                                   



                                            

        start, stop = 0, num_tokens

        input_tokens = graph_inputs[start:stop]



        start, stop = stop, stop + len(parameters)

        inputs_to_parameters = dict(zip(graph_inputs[start:stop], parameters))



        start, stop = stop, stop + len(buffers)

        inputs_to_buffers = dict(

            zip(

                graph_inputs[start:stop],

                buffers,

            )

        )



        start, stop = stop, stop + num_user_inputs

        user_inputs = graph_inputs[start:stop]



                                                      

        assert len(graph_inputs) - stop == 0



                                             

        start, stop = 0, num_tokens

        output_tokens = graph_outputs[start:stop]



        names = [*input_tokens, *parameters, *buffers, *user_inputs]

        mutations = []

        for idx, input_info in enumerate(view_mutation_metadata.input_info):

            if input_info.mutates_data:

                if trace_joint:

                                                                 

                    assert idx >= len(parameters)

                mutations.append(names[idx + num_tokens])



        assert len(mutations) == view_mutation_metadata.num_mutated_inp_runtime_indices



        start, stop = (

            stop,

            stop + view_mutation_metadata.num_mutated_inp_runtime_indices,

        )

        outputs_to_mutations = dict(zip(graph_outputs[start:stop], mutations))



        user_inputs_to_mutate = {}

        buffers_to_mutate = {}

        parameters_to_mutate = {}

        for output_name, mutation_name in outputs_to_mutations.items():

            if mutation_name in user_inputs:

                user_inputs_to_mutate[output_name] = mutation_name

            else:

                assert mutation_name in buffers or mutation_name in parameters

                if mutation_name in buffers:

                    buffers_to_mutate[output_name] = mutation_name

                else:

                    parameters_to_mutate[output_name] = mutation_name



        start, stop = stop, stop + num_user_outputs

        user_outputs = graph_outputs[start:stop]



        unused_outputs = len(graph_outputs) - stop

        if backward_signature is not None:

            unused_outputs -= len(backward_signature.gradients_to_parameters) + len(

                backward_signature.gradients_to_user_inputs

            )

        assert unused_outputs == 0



        return GraphSignature(

            parameters=parameters,                          

            buffers=buffers,                          

            user_inputs=user_inputs,                          

            user_outputs=user_outputs,                          

            inputs_to_buffers=inputs_to_buffers,                          

            inputs_to_parameters=inputs_to_parameters,                          

            user_inputs_to_mutate=user_inputs_to_mutate,

            buffers_to_mutate=buffers_to_mutate,                          

            parameters_to_mutate=parameters_to_mutate,                          

            in_spec=in_spec,

            out_spec=out_spec,

            backward_signature=backward_signature,

            input_tokens=input_tokens,                          

            output_tokens=output_tokens,                          

        )





@dataclass

class AOTAutogradCacheInfo:

    cache_key: str

    start_time_ns: int

    forward_symints: list[torch.SymInt]





@dataclass

class AOTConfig:

    



    fw_compiler: Callable

    bw_compiler: Callable

    partition_fn: Callable

    decompositions: dict[OpOverload, Callable]

    num_params_buffers: int

    aot_id: int

    keep_inference_input_mutations: bool

    is_export: bool = False

    no_tangents: bool = False

    dynamic_shapes: bool = False

    aot_autograd_arg_pos_to_source: Optional[list[Source]] = None

    static_input_indices: Optional[list[int]] = None

    inference_compiler: Optional[Callable] = None

    enable_log: bool = True

                                             

    pre_dispatch: bool = False

                                     

    cache_info: Optional[AOTAutogradCacheInfo] = None

                                                                       

                                                                

                                     

                                      

    ignore_shape_env: bool = False

    precompile_backend_id: Optional[str] = None

    force_non_lazy_backward_lowering: bool = False

                                                         

                                                           

    export_trace_joint: bool = False



    def __post_init__(self):

        if self.pre_dispatch:

            assert self.is_export, "Can only have pre_dispatch IR for export."





                  

                                                                           

           

                                                                

SubclassTracingInfo = collections.namedtuple(

    "SubclassTracingInfo",

    [

        "plain_tensor_trace_fn",

        "plain_tensor_args",

        "plain_tensor_args_descs",

        "maybe_subclass_meta",

    ],

)





@dataclass

class AOTState:

    



                                                                            

                                                                          

                                                                            

                                                                            

                                                             

    needs_autograd: bool



                                                                          

                                                                          

                                                                        

                                                                           

                                                                         

                                                                             

                                                                           

                                                                            

                   

     

                                                                         

                      

    flat_args: list[FxValue]



                                                    

    flat_args_descs: list[AOTInput]



                                                                              

                                                                    

    fw_metadata: ViewAndMutationMeta



                             

                                                                           

    aot_config: AOTConfig



                                                                       

                                                                           

                                                                           

                                                                      

                                                                           

                                                                             

                                                                           

                                                                          

                                                                          

     

                                                                             

                                                           

    stack: contextlib.ExitStack





FxValue = Union[Tensor, int, SymInt, BackwardState]





class CompilerWrapper:

    



    def pre_compile(

        self,

        flat_fn,

        flat_args: list[FxValue],

        flat_args_descs: list[AOTInput],

        aot_config: AOTConfig,

        *,

        fw_metadata: ViewAndMutationMeta,

    ) -> tuple[Callable, list[FxValue], list[AOTInput], ViewAndMutationMeta]:

        

        return flat_fn, flat_args, flat_args_descs, fw_metadata



    def post_compile(self, compiled_fn, aot_config, *, runtime_metadata) -> Callable:

        

        return compiled_fn





class InductorWrapper:

    



    def pre_compile(

        self,

        fw_module: torch.fx.GraphModule,

        flat_args: list[Tensor],

        aot_config: AOTConfig,

        *,

        fw_metadata: ViewAndMutationMeta,

    ) -> None:

        

        return



    def post_compile(self, compiled_fn, aot_config, *, runtime_metadata) -> Callable:

        

        return compiled_fn





@dataclass

class AOTGraphCapture:                                        

                                                                     

                                                                           

                                                                              

                                                                

                                                                            

                                                                        

                                

    wrappers: list[CompilerWrapper]



                                                                            

                                                                        

                                                                       

                                                                          

    graph_module: torch.fx.GraphModule



                                                                              

                                                                         

                                                                             

                   

    updated_flat_args: Union[list[Any], tuple[list[Any], list[Any]]]



    updated_flat_args_descs: Union[

        list[AOTInput], tuple[list[AOTInput], list[AOTInput]]

    ]



                                                                

    maybe_subclass_meta: Any





FakifiedFlatArgs = NewType("FakifiedFlatArgs", list[Any])





TOutputCode = TypeVar("TOutputCode", bound="OutputCode")





class AOTDispatchCompiler(Protocol):

    



    def __call__(

        self,

        gm: torch.fx.GraphModule,

        example_inputs: Sequence[InputType],

    ) -> Any: ...





                             

class SerializableAOTDispatchCompiler(AOTDispatchCompiler):

    



    def __init__(

        self,

        output_code_ty: type[TOutputCode],

        compiler_fn: Callable[[torch.fx.GraphModule, Sequence[InputType]], TOutputCode],

    ):

        self.output_code_ty = output_code_ty

        self.compiler_fn = compiler_fn



    def __call__(

        self,

        gm: torch.fx.GraphModule,

        example_inputs: Sequence[InputType],

    ) -> OutputCode:

        return self.compiler_fn(gm, example_inputs)





class FlatFn(Protocol):

    def __call__(self, *args: FxValue) -> list[FxValue]: ...





class TraceFn(Protocol):

    def __call__(self, *args: FxValue) -> tuple[list[FxValue], list[AOTOutput]]: ...





class PreppedForAutogradTraceFn(Protocol):

    def __call__(

        self,

        *args: FxValue,

    ) -> tuple[tuple[list[FxValue], list[bool]], list[AOTOutput]]: ...





class JointTraceFn(Protocol):

    handle: JointFnHandle



    def __call__(

        self, primals: list[FxValue], tangents: list[FxValue]

    ) -> tuple[

        tuple[list[FxValue], list[Optional[Tensor]]],

        tuple[list[AOTOutput], list[Optional[AOTOutput]]],

    ]: ...





@dataclass

class JointWithDescriptors:

    _aot_state: AOTState

    _aot_graph_capture: AOTGraphCapture



                                                                           

                                                              

    params_spec: list[str]

    buffers_spec: list[str]



    in_spec: pytree.TreeSpec

    out_spec: pytree.TreeSpec



    @property

    def graph_module(self):

        return self._aot_graph_capture.graph_module



    @graph_module.setter

    def graph_module(self, value):

        self._aot_graph_capture.graph_module = value

