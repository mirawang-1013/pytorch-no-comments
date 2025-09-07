



from __future__ import annotations



import contextlib

import dataclasses

import functools

import gc

import itertools

import operator

import sys

import threading

import traceback

import warnings

import weakref

from collections import defaultdict

from contextlib import AbstractContextManager

from enum import auto, Enum

from typing import Any, Callable, cast, Optional, TYPE_CHECKING, TypeVar, Union



import torch.fx

from torch import Tensor

from torch._dynamo.callback import CallbackTrigger

from torch._dynamo.mutation_guard import GenerationTracker

from torch._dynamo.utils import counters, dynamo_timed, preserve_rng_state

from torch._inductor.compile_fx import (

    align_inputs_from_check_idxs,

    copy_misaligned_inputs,

    get_expanded_dims,

    get_input_idxs_to_check,

    index_expanded_dims,

    remove_unaligned_input_idxs,

    static_input,

)

from torch._inductor.cudagraph_utils import (

    check_for_mutation,

    CheckInvariantStatus,

    FunctionID,

    log_cudagraph_skip_and_bump_counter,

    log_data_ptr_mismatch,

    maybe_warning_due_to_dynamic_shape,

    ModelType,

    OutputType,

    PlaceholderInfo,

    WrappedFunction,

)

from torch.multiprocessing.reductions import StorageWeakRef

from torch.storage import UntypedStorage

from torch.utils import _pytree as pytree

from torch.utils._ordered_set import OrderedSet

from torch.utils.weak import TensorWeakRef





if TYPE_CHECKING:

    from collections.abc import Generator, Iterator, Sequence



    from torch._guards import CompileId

    from torch._inductor.utils import InputType

    from torch.cuda import _POOL_HANDLE

    from torch.types import _bool



StorageWeakRefPointer = int

StorageDataPtr = int

NBytes = int

S = TypeVar("S", bound="StorageWeakRefWrapper")





if torch.backends.cuda.is_built():

    from torch._C import (

        _cuda_CUDAAllocator_AllocatorState as AllocatorState,

        _set_cached_tensors_enabled as _set_cached_tensors_enabled,

    )

else:



    class AllocatorState:                          

        pass



    def _set_cached_tensors_enabled(enabled: _bool) -> None:

        pass





log = torch._logging.getArtifactLogger(__name__, "cudagraphs")





from . import config





@dataclasses.dataclass(frozen=True)

class GraphID:

    



    id: int





def clear_cublass_cache() -> None:

    

    torch._C._cuda_clearCublasWorkspaces()





@contextlib.contextmanager

def clear_cublas_manager() -> Generator[None, None, None]:

    

    clear_cublass_cache()

    try:

        yield

    finally:

        clear_cublass_cache()





@contextlib.contextmanager

def disable_conv_cache_emptying() -> Generator[None, None, None]:

    prev = torch._C._cuda_get_conv_benchmark_empty_cache()

    torch._C._cudnn_set_conv_benchmark_empty_cache(False)

    try:

        yield

    finally:

        torch._C._cudnn_set_conv_benchmark_empty_cache(prev)





@contextlib.contextmanager

def enable_history_recording() -> Generator[None, None, None]:

    

    enabled = torch._C._cuda_isHistoryEnabled()

    try:

        if not enabled:

            torch.cuda.memory._record_memory_history()

        yield

    finally:

        if not enabled:

            torch.cuda.memory._record_memory_history(None)





def get_history_recording() -> AbstractContextManager[None]:

                                     

    if not config.triton.cudagraph_trees_history_recording:

        return contextlib.nullcontext()

    return enable_history_recording()





class TreeManagerContainer:

    



    def __init__(self, device_index: int) -> None:

                                                              

                                                                                         

                                                                                             

        self.tree_manager: Optional[CUDAGraphTreeManager] = None



                                                                      

        self.live_cudagraphify_fns = 0



        self.device_index = device_index



                                                                                    

                                                                                              

                       

        self.live_storages_count = 0

        self.graph: Optional[torch.cuda.CUDAGraph] = None



        self.lock = threading.Lock()



    def _finalize_tensor(self) -> None:

        with self.lock:

            self.live_storages_count -= 1

            if self.live_storages_count == 0:

                self.graph = None



                                                                

                                             

                if self.live_cudagraphify_fns == 0:

                    self.tree_manager = None



    def finalize_cudagraphify_fn(self) -> None:

        with self.lock:

            self.live_cudagraphify_fns -= 1

            if self.live_cudagraphify_fns == 0:

                self._finalize_tree_manager()



    def _finalize_tree_manager(self) -> None:

        assert self.lock.locked()

        self.tree_manager = None



                                                                     

                                                                     

                             



                               

                                                                           

           



                                                             

                                                                         

                                               

                                 

                               

                                    

                                       

                          

                                     

                                           

                                                           



    def add_strong_reference(self, fn: Callable[..., Any]) -> None:

        with self.lock:

            self.live_cudagraphify_fns += 1



        weakref.finalize(fn, self.finalize_cudagraphify_fn)



    def get_tree_manager(self) -> CUDAGraphTreeManager:

        with self.lock:

            if self.tree_manager is None:

                self.tree_manager = CUDAGraphTreeManager(self.device_index)

            return self.tree_manager





local = threading.local()



                             

local.tree_manager_containers = {}

local.tree_manager_locks = defaultdict(threading.Lock)





                                                  

class MarkStepBox:

    mark_step_counter = 0





                                                                                

                                 

torch._C._stash_obj_in_tls("tree_manager_containers", local.tree_manager_containers)

torch._C._stash_obj_in_tls("tree_manager_locks", local.tree_manager_locks)





def mark_step_begin() -> None:

    



                                                                 

    MarkStepBox.mark_step_counter -= 1





def reset_cudagraph_trees() -> None:

    

                                                  

    container_dict = get_obj(local, "tree_manager_containers")

    locks_dict = get_obj(local, "tree_manager_locks")

    for device, lock in locks_dict.items():

        with lock:

            container = container_dict.get(device)

            if not container or not container.tree_manager:

                continue



            container.tree_manager.shutdown()



    _set_cached_tensors_enabled(False)

    container_dict.clear()



    MarkStepBox.mark_step_counter = 0





def get_obj(local: Any, attr_name: str) -> Any:

    if hasattr(local, attr_name):

        return getattr(local, attr_name)

    else:

        assert torch._C._is_key_in_tls(attr_name)

        return torch._C._get_obj_in_tls(attr_name)





def get_container(device_index: int) -> TreeManagerContainer:

    container_dict = get_obj(local, "tree_manager_containers")

    lock = get_obj(local, "tree_manager_locks")[device_index]



    with lock:

        if device_index not in container_dict:

            container_dict[device_index] = TreeManagerContainer(device_index)



        return container_dict[device_index]





def get_manager(

    device_index: int, create_if_none_exists: bool = True

) -> Optional[CUDAGraphTreeManager]:

    if create_if_none_exists:

        return get_container(device_index).get_tree_manager()

    return get_container(device_index).tree_manager





def is_cudagraph_capture_sizes(int_key: Union[int, tuple[int, ...]]) -> bool:

    

    return (

        config.triton.cudagraph_capture_sizes is None

        or int_key in config.triton.cudagraph_capture_sizes

    )





def cudagraphify_impl(

    model: ModelType,

    inputs: list[InputType],

    static_input_idxs: Sequence[int],

    *args: Any,

    **kwargs: Any,

) -> ModelType:

    fn_cache: dict[tuple[int, ...], Callable[..., Any]] = {}



                                                  

    int_key = [i for i, v in enumerate(inputs) if isinstance(v, int)]

    get_ints: Any = operator.itemgetter(*int_key) if int_key else lambda _: None



    has_warn = False



    del inputs



    def deferred_cudagraphify(inputs: list[InputType]) -> OutputType:

        nonlocal has_warn



        int_key = get_ints(inputs)



        if not is_cudagraph_capture_sizes(int_key):

            return model(inputs)



        fn = fn_cache.get(int_key)

        if fn is not None:

            return fn(inputs)



        if int_key is None:

            log.info("recording cudagraph tree for graph without symints")

        else:

            log.info("recording cudagraph tree for symint key %s", int_key)



        if not has_warn:

            has_warn = maybe_warning_due_to_dynamic_shape(fn_cache, int_key)



                                                                                     

                          

        check_input_idxs = get_input_idxs_to_check(inputs, static_input_idxs)

        new_static_input_idxs = remove_unaligned_input_idxs(inputs, static_input_idxs)

        copy_misaligned_inputs(inputs, check_input_idxs)



        fn, out = cudagraphify(model, inputs, new_static_input_idxs, *args, **kwargs)

                                                                           

        mutated_input_idxs: OrderedSet[int] = OrderedSet()

        fn = align_inputs_from_check_idxs(

            fn, inputs_to_check=check_input_idxs, mutated_input_idxs=mutated_input_idxs

        )

        fn_cache[int_key] = fn



        return out



    return deferred_cudagraphify





@contextlib.contextmanager

def dynamo_timed_cudagraph(

    name: str,

    compile_id: Optional[CompileId],

    mode: Optional[CompilationMode],

) -> Generator[Any, None, None]:

    

    with dynamo_timed(

        name,

        log_pt2_compile_event=True,

        compile_id=compile_id,

        is_backward=mode == CompilationMode.BACKWARD,

        dynamo_compile_column_us="runtime_cudagraphify_time_us",

    ):

        yield





def cudagraphify(

    model: ModelType,

    inputs: list[InputType],

    static_input_idxs: Sequence[int] = (),

    *,

    device_index: int,

    is_backward: bool,

    is_inference: bool,

    stack_traces: Optional[StackTraces] = None,

    constants: tuple[torch.Tensor, ...] = (),

    placeholders: tuple[PlaceholderInfo, ...] = (),

    mutated_input_idxs: tuple[int, ...] = (),

    compile_id: Optional[CompileId] = None,

) -> tuple[ModelType, OutputType]:

    assert not (is_backward and is_inference)

    mode = (

        CompilationMode.BACKWARD

        if is_backward

        else (CompilationMode.INFERENCE if is_inference else CompilationMode.FORWARD)

    )



    with dynamo_timed_cudagraph("cudagraphify.get_container", compile_id, mode):

        manager = get_container(device_index).get_tree_manager()



    return manager.add_function(

        model,

        inputs,

        static_input_idxs,

        stack_traces,

        mode,

        constants,

        placeholders,

        mutated_input_idxs,

        compile_id,

    )





class StorageWeakRefWrapper:

    



    __slots__ = ["ref", "_data_ptr", "extra_ref_check"]



    storage_ref: Optional[StorageWeakRef]



    def __init__(

        self,

        inp: Union[Tensor, UntypedStorage],

        extra_ref_check: Optional[Callable[[], bool]] = None,

    ) -> None:

        

        if isinstance(inp, Tensor):

            stor = inp.untyped_storage()

        else:

            assert isinstance(inp, UntypedStorage)

            stor = inp

        self.ref = StorageWeakRef(stor)

        self._data_ptr = stor.data_ptr()

        self.extra_ref_check = extra_ref_check



    @classmethod

    def from_weakref_and_data_ptr(

        cls: type[StorageWeakRefWrapper],

        cdata: Any,

        data_ptr: int,

        extra_ref_check: Optional[Callable[[], bool]] = None,

    ) -> StorageWeakRefWrapper:

        instance = cls.__new__(cls)

        instance._data_ptr = data_ptr

        instance.ref = StorageWeakRef.from_weakref(cdata)

        instance.extra_ref_check = extra_ref_check

        return instance



    def __call__(self) -> Optional[StorageWeakRefPointer]:

        if self.expired():

            return None



        return self.ref.cdata



    def swap_weakref(self, cdata: Any) -> None:

        self.ref.__del__()

        self.ref.cdata = cdata



    def data_ptr(self) -> int:

        

        return self._data_ptr



    def remove_extra_reference(self) -> None:

        self.extra_ref_check = None



    def expired(self) -> bool:

        if self.extra_ref_check is not None and not self.extra_ref_check():

            return False



                                                                          

        stor_count = torch._C._storage_Use_Count(self.ref.cdata)

        return (stor_count - (self.extra_ref_check is not None)) == 0



    def __repr__(self) -> str:

        if self.ref is None or self.ref.expired():

            return f"StorageWeakRefWrapper to {self.data_ptr()}; dead"

        else:

            return f"StorageWeakRefWrapper to {self.data_ptr()}; alive"





def is_live(weak_ref: Optional[StorageWeakRefWrapper]) -> bool:

    return maybe_deref(weak_ref) is not None





def maybe_deref(

    weak_ref: Optional[StorageWeakRefWrapper],

) -> Optional[tuple[StorageWeakRefPointer, int]]:

    if weak_ref is None:

        return None

    r = weak_ref()

    if r is None:

        return None

                                                                     

    return r, weak_ref.data_ptr()





@contextlib.contextmanager

def _use_cuda_memory_pool_manager(

    device: int, mem_pool: tuple[int, int], stream: torch.cuda.Stream

) -> Generator[None, None, None]:

    

    torch.cuda.synchronize()

    stream.wait_stream(torch.cuda.current_stream())



    with torch.cuda.stream(stream), torch.device(device):

                                                                                     

                                                                                  

                           

        torch._C._cuda_beginAllocateCurrentThreadToPool(device, mem_pool)

        try:

            yield

        finally:

            torch._C._cuda_endAllocateToPool(device, mem_pool)

            torch._C._cuda_releasePool(device, mem_pool)



    torch.cuda.current_stream().wait_stream(stream)





def map_to_ref(t: Optional[Tensor]) -> Optional[StorageWeakRefWrapper]:

    if not isinstance(t, torch.Tensor):

        assert t is None

        return None

    return StorageWeakRefWrapper(t)





                                                                                                     

                        

PathOutputIndex = tuple[int, int]



                                                                 

PathLiveness = list[list[bool]]



StackTraces = list[Optional[str]]





class CUDAWarmupNode:

    



    def __init__(

        self,

        wrapped_function: WrappedFunction,

        parent: Optional[Union[CUDAGraphNode, CUDAWarmupNode]],

        cuda_graphs_pool: tuple[int, int],

        existing_cuda_graph: Optional[torch.cuda.CUDAGraph],

        device_index: int,

        stack_traces: Optional[StackTraces],

        stream: torch.cuda.Stream,

        already_warm: bool,

        id: GraphID,

    ) -> None:

        self.wrapped_function = wrapped_function

        self.parent: Optional[Union[CUDAGraphNode, CUDAWarmupNode]] = parent

        self.cuda_graphs_pool = cuda_graphs_pool

        self.outputs_weakrefs: list[Optional[StorageWeakRefWrapper]] = []

        self.tensor_weakrefs: list[Optional[TensorWeakRef]] = []

        self.existing_cuda_graph = existing_cuda_graph

        self.has_run = False

        self.device_index = device_index

        self.stack_traces = stack_traces

        self.stream = stream

        self.already_warm = already_warm

        self.id = id



    def run(self, new_inputs: Any) -> OutputType:

        assert not self.has_run, "Wrapped function should never be run twice"



                                                                                                             

                                         

        existing_path_data_ptrs = OrderedSet(

            [t.data_ptr() for t in self.path_live_weakrefs() if t()]

        )



        def get_non_cudagraph_inps() -> list[weakref.ReferenceType[UntypedStorage]]:

            non_cudagraph_inps = [

                weakref.ref(t.untyped_storage())

                for t in itertools.chain(new_inputs, self.wrapped_function.constants)

                if isinstance(t, torch.Tensor)

                and t.untyped_storage().data_ptr() not in existing_path_data_ptrs

            ]

            return non_cudagraph_inps



        non_cudagraph_inps_storages = get_non_cudagraph_inps()



        if config.triton.slow_path_cudagraph_asserts and not self.already_warm:

            refs = list(self.path_live_weakrefs())

            check_memory_pool(self.device_index, self.cuda_graphs_pool, refs)



        with (

            torch.cuda.device(self.device_index),

            disable_conv_cache_emptying(),

            clear_cublas_manager(),

            _use_cuda_memory_pool_manager(

                self.device_index, self.cuda_graphs_pool, self.stream

            ),

            get_history_recording(),

        ):

            out = self.wrapped_function.model(new_inputs)



                                                                               

                                                                                     

                                        

                                                                                      

                                                                                             



        non_cudagraph_inps_storage_ptrs = OrderedSet[Any]()

        for storage in non_cudagraph_inps_storages:

            s = storage()

            if s is not None:

                non_cudagraph_inps_storage_ptrs.add(s._cdata)



        assert len(new_inputs) == 0



                                                                

        def add_ref(o: Any) -> bool:

            return (

                isinstance(o, torch.Tensor)

                and o.is_cuda

                and o.untyped_storage()._cdata not in non_cudagraph_inps_storage_ptrs

                and o.untyped_storage().data_ptr() != 0

            )



        self.outputs_weakrefs.extend(

            [map_to_ref(o) if add_ref(o) else None for o in out]

        )

        self.tensor_weakrefs.extend(

            [TensorWeakRef(o) if add_ref(o) else None for o in out]

        )



        if config.triton.slow_path_cudagraph_asserts and not self.already_warm:

            out_refs = list(self.path_live_weakrefs())

            check_memory_pool(self.device_index, self.cuda_graphs_pool, out_refs)



        return out



    @property

    def _path_from_root(

        self,

    ) -> Generator[Union[CUDAGraphNode, CUDAWarmupNode], None, None]:

        nodes = []

        node: Union[CUDAGraphNode, CUDAWarmupNode] = self

        while node:

            nodes.append(node)

            node = node.parent                            



        yield from reversed(nodes)



    def path_live_weakrefs(self) -> Iterator[StorageWeakRefWrapper]:

        

        for node in self._path_from_root:

            for output in node.outputs_weakrefs:

                if is_live(output):

                    yield output                      



    def all_outputs_are_dead(self) -> bool:

        return not list(self.path_live_weakrefs())



    def _is_cuda_graph_recorded_tensor(self, t: torch.Tensor) -> bool:

        for storage_weak_ref in self.path_live_weakrefs():

            if t.untyped_storage().data_ptr() == storage_weak_ref.data_ptr():

                return True

        return False





                                                   

InputList = list                 

OutputList = list                  

LevelList = list                                       





class OutputAliasInfo:

    pass





class _UnaliasedStorage(OutputAliasInfo):

    





UnaliasedStorage = _UnaliasedStorage()





class AliasesPriorGraphOutput(OutputAliasInfo):

    



    __slots__ = ["index"]



    index: PathOutputIndex



    def __init__(self, index: PathOutputIndex) -> None:

        assert isinstance(index, tuple)

        self.index = index





class AliasesNewOutput(OutputAliasInfo):

    



    __slots__ = ["index"]



    index: int



    def __init__(self, index: int) -> None:

        assert isinstance(index, int)

        self.index = index





class CUDAGraphNode:

    



    def __init__(

        self,

        wrapped_function: WrappedFunction,

        id: GraphID,

        parent: Optional[CUDAGraphNode],

        inputs: list[InputType],

        cuda_graphs_pool: _POOL_HANDLE,

        device_index: int,

        stack_traces: Optional[StackTraces],

        stream: torch.cuda.Stream,

        mode: Optional[CompilationMode],

        compile_id: Optional[CompileId],

    ) -> None:

        assert isinstance(inputs, (list, tuple))



        self.wrapped_function = wrapped_function

        self.id = id

        self.device = device_index

        self.stack_traces = stack_traces

        self.stream = stream



                                                                          

                                                 

        self.rerecord_if_static_inputs_change = (

            torch._dynamo.config.inline_inbuilt_nn_modules

            or torch._inductor.config.triton.cudagraph_support_input_mutation

        )



                                                                                       

        self._parent = weakref.ref(parent) if parent is not None else None

                                                                             

        self.cuda_graphs_pool = cuda_graphs_pool



                                                                                        

                                                          

        self.children: dict[FunctionID, list[CUDAGraphNode]] = defaultdict(list)



                                                                                    

                                                                             

                                                                                            

                                                                                           

                                                                                        

                                                                                   

                                                                                        

                            



                                                                                    

                                                                                       

                                                              

                                                                 

        self.outputs_weakrefs: OutputList[Optional[StorageWeakRefWrapper]] = []

        self.path_weakrefs: LevelList[OutputList[Optional[StorageWeakRefWrapper]]] = [

            node.outputs_weakrefs for node in self._path_from_root

        ]

        self.path_stacktraces: LevelList[Optional[StackTraces]] = [

            node.stack_traces for node in self._path_from_root

        ]

        self.tensor_weakrefs: OutputList[Optional[TensorWeakRef]] = []



                                                                  

        self.cudagraph_managed_idxs: list[int] = [

            idx

            for idx, t in enumerate(inputs)

            if isinstance(t, torch.Tensor) and self._is_cuda_graph_recorded_tensor(t)

        ]



                                                                                   

        self.live_cudagraph_managed_path_refs: InputList[Optional[PathOutputIndex]] = [

            (

                self._is_alias_of_live_recorded_tensor(t)

                if isinstance(t, torch.Tensor)

                else None

            )

            for t in inputs

        ]



                                                                                      

                                                                 

        self.preserved_aliased_inputs: InputList[bool] = [False] * len(inputs)



        self.static_input_idxs: list[int] = list(

            OrderedSet(wrapped_function.static_input_idxs)

            | OrderedSet(self.cudagraph_managed_idxs)

        )



        self.non_static_input_idx: LevelList[int] = [

            i for i in range(len(inputs)) if i not in self.static_input_idxs

        ]



        counters["inductor"]["cudagraph_recorded_non_static_inputs"] += len(

            self.non_static_input_idx

        )



        self.non_managed_static_input_idxs: LevelList[int] = [

            i

            for i in wrapped_function.static_input_idxs

            if i not in self.cudagraph_managed_idxs

        ]



        def maybe_get_static_data_ptr(

            idx: int,

            inputs: list[InputType],

            static_input_idxs: list[int],

        ) -> Optional[int]:

            inp = inputs[idx]

            if isinstance(inp, torch.Tensor) and idx in static_input_idxs:

                return inp.data_ptr()

            return None



        self.static_input_data_ptrs: InputList[Optional[int]] = [

            maybe_get_static_data_ptr(i, inputs, self.static_input_idxs)

            for i in range(len(inputs))

        ]



                                                                                           

                                                                                               

                                                                                              

                                                                                                     

                                                                                                 

                                                                                                

                            



                                                                     

        self.expanded_dims: list[list[int]] = [

            get_expanded_dims(x)

            if isinstance(x, torch.Tensor) and idx not in self.static_input_idxs

            else []

            for idx, x in enumerate(inputs)

        ]



                                                                       

                                                                    

        self.recorded_liveness_before_graph: LevelList[OutputList[bool]] = []

        self.recorded_liveness_after_graph: LevelList[OutputList[bool]] = []



                                                                               

                                                                                

                        

        self.expected_dead_indices_before_graph: list[PathOutputIndex] = []

        self.expected_dead_indices_after_graph: list[PathOutputIndex] = []



                                                

        self.live_indices_after_graph: list[PathOutputIndex] = []



        if self.parent is not None:

            previous_liveness = self.parent.recorded_liveness_after_graph

            curr_liveness = self._get_liveness(self.path_weakrefs)



            different_indices = self._get_different_indices(

                previous_liveness, curr_liveness

            )



            self.recorded_liveness_before_graph = curr_liveness

            self.expected_dead_indices_before_graph = different_indices



        rng_states = [inp for inp in inputs if isinstance(inp, torch.Generator)]

        recording_inputs = self._allocate_and_copy_recording_inputs(inputs)

                                                                                     

        inputs.clear()

        del inputs



                                                   

        self.graph: Optional[torch.cuda.CUDAGraph] = torch.cuda.CUDAGraph()



                                                                                

        with torch.cuda.device(self.device):

            for rng_state in rng_states:

                self.graph.register_generator_state(rng_state)



                                                                                    

                                                                                     

                                                                                             

                                                                                     

                                                                                            

                                               

        self.reconstructed_inputs: list[InputType] = [

            self._reconstruct_from_tensor_metadata(self._tensor_metadata(x))

            if isinstance(x, torch.Tensor)

            else x

            for x in recording_inputs

        ]



                             

                                                                             

                                                                           

                                                                 

                                                                            

                                                                             

                                                                             

                                                                     

                                                                      



                                      



        self.checkpointed_caching_state: Optional[AllocatorState] = None



                                                   

                                                           

                                                  

                                                                              

                                                          

        self.output_storage_alias: OutputList[Optional[OutputAliasInfo]] = []



                                                                                        

                                                                                            

                                                                                  

                                                                                           

                                                   

                                                                                                      

                                                               

                                                                                                  

                                    

        self.unaliased_in_all_paths: OutputList[bool] = []

        self.cached_tensor_outputs: OutputList[Optional[Tensor]] = []



                                                                                            

                                                                                             

                                                         

        self.static_output_tensors: OutputList[Optional[Tensor]] = []



                                 

        with dynamo_timed_cudagraph("CUDAGraphNode.record", compile_id, mode):

            self.recording_outputs: Optional[OutputType] = self._record(

                wrapped_function.model, recording_inputs

            )

        self.outputs_metadata: OutputList[Union[dict[str, Any], int, None]] = []



                                                                                                         

                                                                                                         

                                        

        assert self.recording_outputs is not None

        for out in self.recording_outputs:

            if isinstance(out, torch.Tensor):

                self.outputs_metadata.append(

                    self._tensor_metadata(out, ignore_storage_offset=False)

                )

            else:

                assert isinstance(out, (int, type(None))), type(out)

                self.outputs_metadata.append(out)



        self.graph.replay()



    def _copy_inputs_and_remove_from_src(

        self, dsts: list[InputType], srcs: list[InputType]

    ) -> None:

        dst_tensors = []

        src_tensors = []

        for idx in self.non_static_input_idx:

            if not isinstance(srcs[idx], torch.Tensor):

                continue

            expanded_dims = self.expanded_dims[idx]

            dst_tensors.append(index_expanded_dims(dsts[idx], expanded_dims))                          

            src_tensors.append(index_expanded_dims(srcs[idx], expanded_dims))                          

            srcs[idx] = None                               

                              

        if dst_tensors:

            torch._foreach_copy_(dst_tensors, src_tensors)



    def check_static_inputs_are_stable(self, new_inputs: list[InputType]) -> None:

                                                                                                        

        if (

            not self.rerecord_if_static_inputs_change

            and not torch._C._tensors_data_ptrs_at_indices_equal(

                new_inputs,                          

                self.static_input_data_ptrs,

                self.non_managed_static_input_idxs,

            )

        ):

                               

            error_msg = log_data_ptr_mismatch(

                self.wrapped_function.placeholders,

                new_inputs,

                self.static_input_data_ptrs,

                self.non_managed_static_input_idxs,

                CheckInvariantStatus.StaticInputIdxMismatch,

            )

            torch._check(False, lambda: error_msg)



    def run_first_inputs(self, new_inputs: list[InputType]) -> OutputType:

        if config.triton.fast_path_cudagraph_asserts:

            self.debug_check_invariants_before_invocation()



                                                  

                                                                                       

        assert len(new_inputs) == 0

        outputs = self.recording_outputs

        self.recording_outputs = None

        assert outputs is not None

        return outputs



    def run(self, new_inputs: list[InputType]) -> OutputType:

        self.check_static_inputs_are_stable(new_inputs)



        self._copy_inputs_and_remove_from_src(self.reconstructed_inputs, new_inputs)



        self.run_graph()



        outputs = self.reconstruct_outputs()

        new_inputs.clear()



        if config.triton.fast_path_cudagraph_asserts:

            self.debug_check_invariants_after_invocation()



        if config.triton.force_cudagraph_sync:

            torch.cuda.synchronize()



                                                   

        self.static_inputs_stable = False



        return outputs



    def reconstruct_outputs(self) -> OutputType:

        



                                                                   

                                                                               

                                                                             

        if not self.cached_tensor_outputs:

            self._initialize_cached_tensors()



        outputs: OutputType = []



        for i, (storage_info, metadata) in enumerate(

            zip(self.output_storage_alias, self.outputs_metadata)

        ):

            if not isinstance(metadata, dict):                   

                assert isinstance(metadata, (int, type(None)))

                outputs.append(metadata)

                continue



            cached_t = self.cached_tensor_outputs[i]

            if cached_t is not None:

                                                                  

                                                                                  

                                                                                  

                                                                                                

                                                     

                if cached_t._backward_hooks is not None:

                    cached_t._backward_hooks = None



                                                                           

                outputs.append(cached_t)

                continue



            static_t = self.static_output_tensors[i]

            if static_t is not None:

                assert self.outputs_weakrefs[i] is None

                outputs.append(static_t)

                continue



            storage = self.prepare_alias_info_for_tensor_construction(

                storage_info, metadata

            )



            if isinstance(storage, UntypedStorage) or storage is None:

                out = self._reconstruct_from_tensor_metadata(metadata, storage)

            else:

                assert isinstance(storage, int)

                out = self._reconstruct_from_tensor_metadata(

                    metadata, cast(torch.Tensor, outputs[storage]).untyped_storage()

                )



            outputs.append(out)

            w = self.outputs_weakrefs[i]

            assert w is not None

            w.swap_weakref(out.untyped_storage()._weak_ref())



        return outputs



    def prepare_alias_info_for_tensor_construction(

        self,

        out_alias_info: Optional[OutputAliasInfo],

        metadata: Union[dict[str, Any], int, None],

    ) -> Union[UntypedStorage, None, int]:

        if (

            isinstance(metadata, (int, type(None)))

            or out_alias_info is UnaliasedStorage

        ):

            return None



        if isinstance(out_alias_info, AliasesPriorGraphOutput):

            depth, existing_output_index = out_alias_info.index

            ref = self.path_weakrefs[depth][existing_output_index]

            assert ref is not None

            return torch.UntypedStorage._new_with_weak_ptr(ref())



        assert isinstance(out_alias_info, AliasesNewOutput)

        return out_alias_info.index



    def prepare_storages_for_construction(

        self,

    ) -> list[Union[UntypedStorage, None, int]]:

        output_storages = []

        for output_storage_alias, metadata in zip(

            self.output_storage_alias, self.outputs_metadata

        ):

            output_storages.append(

                self.prepare_alias_info_for_tensor_construction(

                    output_storage_alias, metadata

                )

            )



        return output_storages



    def run_graph(self) -> None:

        assert self.graph is not None

        self.graph.replay()



    def all_outputs_are_dead(self) -> bool:

        

        for depth, output_index in self.live_indices_after_graph:

            if is_live(self.path_weakrefs[depth][output_index]):

                return False

        return True



    def _record(self, model: ModelType, inputs: list[InputType]) -> OutputType:

        

        assert self.graph is not None



        def static_input_iter() -> Generator[torch.Tensor, None, None]:

            for i in self.wrapped_function.static_input_idxs:

                _inp = inputs[i]

                if isinstance(

                    _inp, torch.Tensor

                ) and not self._is_cuda_graph_recorded_tensor(_inp):

                    yield _inp



                                                                

        static_input_persistent_storage_ptrs: dict[int, StorageWeakRefWrapper] = {

            inp.untyped_storage().data_ptr(): StorageWeakRefWrapper(inp)

            for inp in itertools.chain(

                static_input_iter(), self.wrapped_function.constants

            )

        }



        if config.triton.slow_path_cudagraph_asserts:

                                                                                 

            memory = (

                [] if self.parent is None else list(self.parent.path_live_weakrefs())

            )

            memory += [

                StorageWeakRefWrapper(elem)

                for i, elem in enumerate(inputs)

                if isinstance(elem, torch.Tensor)

                and i not in self.wrapped_function.static_input_idxs

                and elem.untyped_storage().data_ptr() != 0

            ]

            check_memory_pool(self.device, self.cuda_graphs_pool, memory)



        with (

            preserve_rng_state(),

            torch.cuda.device(self.device),

            clear_cublas_manager(),

            torch.cuda.graph(

                self.graph,

                stream=self.stream,

                pool=self.cuda_graphs_pool,

                capture_error_mode="thread_local",

            ),

            get_history_recording(),

        ):

            static_outputs = model(inputs)



                                             

        assert len(inputs) == 0



        if not isinstance(static_outputs, (list, tuple)):

            static_outputs = (static_outputs,)



        self._add_first_outputs(static_outputs, static_input_persistent_storage_ptrs)



        return static_outputs



    def _add_first_outputs(

        self,

        outputs: OutputType,

        static_input_persistent_storage_ptrs: dict[int, StorageWeakRefWrapper],

    ) -> None:

        



                                                                                  

                                   

        prev_liveness = self.recorded_liveness_before_graph

        curr_liveness = self._get_liveness(self.path_weakrefs)



        delta = self._get_different_indices(prev_liveness, curr_liveness)

        self.expected_dead_indices_after_graph = delta



        assert len(self.outputs_weakrefs) == 0

                                                     

        output_new_storages_index: dict[StorageDataPtr, int] = {}



        self.unaliased_in_all_paths = [False for _ in range(len(outputs))]

        self.static_output_tensors = [None for _ in range(len(outputs))]



        for i, o in enumerate(outputs):

            if o is None or not isinstance(o, torch.Tensor):

                self.output_storage_alias.append(UnaliasedStorage)

                continue



            torch._check(

                o.is_cuda or o.untyped_storage().data_ptr() == 0,

                lambda: (

                    "Expected all cuda outputs in cuda graph recording. Non cuda output "

                    f"from {self.stack_traces[i] if self.stack_traces else '(unknown)'}"

                ),

            )



            ref = static_input_persistent_storage_ptrs.get(

                o.untyped_storage().data_ptr(), None

            )

                                                                                                         

                                                              

            is_empty_storage = o.untyped_storage().data_ptr() == 0

            if (ref and ref() is not None) or is_empty_storage:

                self.output_storage_alias.append(None)

                self.static_output_tensors[i] = o

                continue



            path_ref = self._is_alias_of_live_recorded_tensor(o)

            if path_ref is not None:

                self._mark_prior_graph_output_as_aliased(path_ref)



                for idx, inp_path_ref in enumerate(

                    self.live_cudagraph_managed_path_refs

                ):

                    if path_ref == inp_path_ref:

                        self.preserved_aliased_inputs[idx] = True

                self.output_storage_alias.append(AliasesPriorGraphOutput(path_ref))

                continue



            if o.untyped_storage().data_ptr() in output_new_storages_index:

                index = output_new_storages_index[o.untyped_storage().data_ptr()]

                self.unaliased_in_all_paths[index] = False

                self.output_storage_alias.append(AliasesNewOutput(index))

                continue



            output_new_storages_index[o.untyped_storage().data_ptr()] = i

            self.output_storage_alias.append(UnaliasedStorage)

            self.unaliased_in_all_paths[i] = True



        if self.stack_traces is None:

            self.stack_traces = [None for _ in range(len(outputs))]

        else:

            assert len(self.stack_traces) == len(outputs), (

                "Wrong number of stack traces passed in"

            )



        assert not self.outputs_weakrefs

        for out, static_output_tensor in zip(outputs, self.static_output_tensors):

            if not isinstance(out, torch.Tensor) or static_output_tensor is not None:

                self.outputs_weakrefs.append(None)

                self.tensor_weakrefs.append(None)

            else:

                self.outputs_weakrefs.append(StorageWeakRefWrapper(out))

                self.tensor_weakrefs.append(TensorWeakRef(out))



        self.recorded_liveness_after_graph = self._get_liveness(self.path_weakrefs)

        self.checkpointed_caching_state = torch._C._cuda_getCheckpointState(

            self.device, self.cuda_graphs_pool

        )



                                              

        for depth in range(len(self.path_weakrefs)):

            for output_index in range(len(self.path_weakrefs[depth])):

                if is_live(self.path_weakrefs[depth][output_index]):

                    self.live_indices_after_graph.append((depth, output_index))



        self.debug_check_invariants_after_invocation()

        if config.triton.slow_path_cudagraph_asserts:

            check_memory_pool(

                self.device, self.cuda_graphs_pool, list(self.path_live_weakrefs())

            )



    def _mark_prior_graph_output_as_aliased(self, index: PathOutputIndex) -> None:

        

        depth, output_index = index

        node = list(self._path_from_root)[depth]

        node.unaliased_in_all_paths[output_index] = False

        x = self.path_weakrefs[depth][output_index]

        assert x is not None

        x.remove_extra_reference()



    def _initialize_cached_tensors(self) -> None:

                                                                                        

                    

        assert len(self.outputs_weakrefs) == len(self.outputs_metadata)



        for i, (storage_info, metadata, make_cached) in enumerate(

            zip(

                self.output_storage_alias,

                self.outputs_metadata,

                self.unaliased_in_all_paths,

            )

        ):

            if not make_cached:

                self.cached_tensor_outputs.append(None)

                continue



            assert storage_info is UnaliasedStorage

            assert isinstance(metadata, dict)

            s = self.create_storage(metadata)

            out = self._reconstruct_from_tensor_metadata(metadata, storage=s)                          



                                                                                             

                                                                                        

                                                                                         

                                                                                              

                                                

                                                                                        

                                   



            torch._C._add_cached_tensor(out)



            self_ref = weakref.ref(self)



                                                                                               

            def check_refcount(i: int) -> bool:

                self_loc = self_ref()

                if self_loc is None:

                    return False

                return self_loc.get_output_refcount(i) == 2



            check = functools.partial(check_refcount, i=i)



            self.outputs_weakrefs[i] = StorageWeakRefWrapper(out, extra_ref_check=check)

            self.cached_tensor_outputs.append(out)



    def get_output_refcount(self, index: int) -> int:

        return sys.getrefcount(self.cached_tensor_outputs[index])



    @property

    def parent(self) -> Optional[CUDAGraphNode]:

        

        return self._parent() if self._parent is not None else None



    @property

    def _path_to_root(self) -> Generator[CUDAGraphNode, None, None]:

        

        node = self

        while node:

            yield node

            node = node.parent                            



    @property

    def _path_from_root(self) -> Generator[CUDAGraphNode, None, None]:

        

        nodes = reversed(list(self._path_to_root))

        yield from nodes



    def _is_cuda_graph_recorded_tensor(self, t: torch.Tensor) -> bool:

        

        for output_refs in self.path_weakrefs:

            for storage_weak_ref in output_refs:

                if storage_weak_ref is None:

                    continue

                                                                                      

                                           

                data_ptr = storage_weak_ref.data_ptr()

                if t.untyped_storage().data_ptr() == data_ptr:

                    return True



        return False



    def _is_alias_of_live_recorded_tensor(

        self, t: torch.Tensor

    ) -> Optional[PathOutputIndex]:

        for depth, output_refs in enumerate(self.path_weakrefs):

            for output_index, storage_ref in enumerate(output_refs):

                if (storage_and_ptr := maybe_deref(storage_ref)) is not None:

                    _storage, ptr = storage_and_ptr

                    if ptr == t.untyped_storage().data_ptr():

                        return (depth, output_index)



        return None



    @staticmethod

    def _check_liveness(

        indices: list[PathOutputIndex],

        output_refs: list[list[Optional[StorageWeakRefWrapper]]],

    ) -> bool:

        

        for depth, output_index in indices:

            w = output_refs[depth][output_index]

            assert w is not None

            if w() is not None:

                return False

        return True



    def add_child(self, function_id: FunctionID, node: CUDAGraphNode) -> None:

        

        self.children[function_id].append(node)



    @staticmethod

    def _get_different_indices(

        prev: list[list[bool]], curr: list[list[bool]]

    ) -> list[PathOutputIndex]:

        

        dead_indices = []

        assert len(prev) <= len(curr)

        for i, (outputs1, outputs2) in enumerate(zip(prev, curr)):

            assert len(outputs1) == len(outputs2)

            for j, (output1, output2) in enumerate(zip(outputs1, outputs2)):

                if output1 != output2:

                    dead_indices.append((i, j))



        return dead_indices



    @staticmethod

    def _get_liveness(

        weakrefs: list[list[Optional[StorageWeakRefWrapper]]],

    ) -> list[list[bool]]:

        

        if len(weakrefs) == 0:

            return []



        return [pytree.tree_map(is_live, outputs) for outputs in weakrefs]



    def debug_assert_invariants(

        self, expected_liveness: list[list[bool]], newly_dead: list[PathOutputIndex]

    ) -> None:

        if not config.triton.fast_path_cudagraph_asserts:

            return



        for i, node in enumerate(self._path_from_root):

            assert self.path_weakrefs[i] is node.outputs_weakrefs



        nodes = list(self._path_from_root)



        live_blocks = get_block_addrs(self.cuda_graphs_pool)



        live_storage_data_ptrs = OrderedSet[Any]()

        live_storage_weak_ptrs = OrderedSet[Any]()



        for depth, outputs_liveness in enumerate(expected_liveness):

            for output_idx, output_liveness in enumerate(outputs_liveness):

                                                                                    

                w = self.path_weakrefs[depth][output_idx]

                if (stor_weak_ptr_and_data_ptr := maybe_deref(w)) is not None:

                    assert output_liveness

                    stor_weak_ptr, stor_data_ptr = stor_weak_ptr_and_data_ptr

                    assert (stor_data_ptr in live_storage_data_ptrs) == (

                        stor_weak_ptr in live_storage_weak_ptrs

                    )

                    live_storage_data_ptrs.add(stor_data_ptr)

                    live_storage_weak_ptrs.add(stor_weak_ptr)



                    is_persistent_alias = (

                        nodes[depth].static_output_tensors[output_idx] is not None

                    )



                    if is_persistent_alias:

                        assert stor_data_ptr not in live_blocks



        for depth, output_index in newly_dead:

            assert not is_live(self.path_weakrefs[depth][output_index])



    def debug_check_invariants_before_invocation(self) -> None:

        self.debug_assert_invariants(

            self.recorded_liveness_before_graph, self.expected_dead_indices_before_graph

        )



    def debug_check_invariants_after_invocation(self) -> None:

        self.debug_assert_invariants(

            self.recorded_liveness_before_graph, self.expected_dead_indices_after_graph

        )



    def data_ptrs_dead_since_invocation(self) -> list[int]:

        

        curr_liveness = self._get_liveness(self.path_weakrefs)

        _get_different_indices = self._get_different_indices(

            self.recorded_liveness_after_graph, curr_liveness

        )



        path = list(self._path_from_root)

        ptrs_to_deallocate = []

        for depth, output_index in _get_different_indices:

            ptrs_to_deallocate.append(

                path[depth].outputs_metadata[output_index]["data_ptr"]                       

            )



        return ptrs_to_deallocate



    def path_live_weakrefs(self) -> Iterator[StorageWeakRefWrapper]:

        for i, j in self.live_indices_after_graph:

            out = self.path_weakrefs[i][j]

            if out is not None and is_live(out):

                yield out



    def remove_node_cached_tensors(self) -> None:

        for t in self.cached_tensor_outputs:

            if t is not None:

                torch._C._remove_cached_tensor(t)

        self.cached_tensor_outputs.clear()



        for i, unaliased in enumerate(self.unaliased_in_all_paths):

            if unaliased:

                n = self.outputs_weakrefs[i]

                assert n is not None

                n.remove_extra_reference()



    def remove_path_cached_tensors(self) -> None:

        for node in self._path_from_root:

            node.remove_node_cached_tensors()



    def clear_path_state(self) -> None:

        

                                                                                



    @staticmethod

    def _tensor_metadata(

        x: torch.Tensor, ignore_storage_offset: bool = True

    ) -> dict[str, Any]:

        assert isinstance(x, torch.Tensor)

                                                                      

                                                        

        return {

            "nbytes": x.untyped_storage().nbytes(),

            "data_ptr": x.untyped_storage().data_ptr(),

            "size": x.shape,

            "stride": x.stride(),

            "dtype": x.dtype,

            "device": x.device,

            "storage_offset": x.storage_offset() if not ignore_storage_offset else 0,

        }



    def _reconstruct_from_tensor_metadata(

        self, metadata: dict[str, Any], storage: Optional[UntypedStorage] = None

    ) -> Tensor:

        s = self.create_storage(metadata) if storage is None else storage

        return torch._C._construct_CUDA_Tensor_From_Storage_And_Metadata(metadata, s)                          



    def create_storage(self, metadata: dict[str, Any]) -> torch.types.Storage:

        return torch._C._construct_storage_from_data_pointer(

            metadata["data_ptr"], metadata["device"], metadata["nbytes"]

        )



    def _allocate_and_copy_recording_inputs(

        self, inputs: list[InputType]

    ) -> list[InputType]:

        



        torch.cuda.synchronize()

        self.stream.wait_stream(torch.cuda.current_stream())

        recording_inputs: list[InputType] = []



        with (

            warnings.catch_warnings(record=True),

            torch.cuda.device(self.device),

            _use_cuda_memory_pool_manager(

                self.device,

                mem_pool=self.cuda_graphs_pool,

                stream=self.stream,

            ),

        ):

            for i, inp in enumerate(inputs):

                if not isinstance(inp, torch.Tensor):

                    assert isinstance(inp, (int, torch.Generator))

                    recording_inputs.append(inp)

                elif i not in self.static_input_idxs:

                                                      

                    recording_inputs.append(static_input(inp))

                else:

                    recording_inputs.append(inp)



            self._copy_inputs_and_remove_from_src(recording_inputs, inputs)



        return recording_inputs



    def check_invariants(

        self, inputs: list[InputType]

    ) -> tuple[CheckInvariantStatus, Callable[..., str]]:

        



        _logger = functools.partial(

            log_data_ptr_mismatch,

            self.wrapped_function.placeholders,

            inputs,

            self.static_input_data_ptrs,

        )



                                                        

                                                                 

                                                                                           

        if not torch._C._tensors_data_ptrs_at_indices_equal(

            inputs,                          

            self.static_input_data_ptrs,

            self.cudagraph_managed_idxs,

        ):

            status = CheckInvariantStatus.CudagraphManagedIdxMismatch

            _logger = functools.partial(

                _logger,

                self.cudagraph_managed_idxs,

                status,

            )

            return status, _logger



        if not self._check_liveness(

            self.expected_dead_indices_before_graph, self.path_weakrefs

        ):

            status = CheckInvariantStatus.ExpectedDeadIndicesBeforeGraphMismatch

            return status, lambda: f"{status}"



                                                         

                                                                         

                                                                                                    

                                          

        if (

            self.rerecord_if_static_inputs_change

            and not torch._C._tensors_data_ptrs_at_indices_equal(

                inputs,                          

                self.static_input_data_ptrs,

                self.static_input_idxs,

            )

        ):

            status = CheckInvariantStatus.StaticInputIdxMismatch

            _logger = functools.partial(

                _logger,

                self.static_input_idxs,

                status,

            )

            return status, _logger



                                                                                    

                                                                                  

                                                                  

        for idx in self.cudagraph_managed_idxs:

            if not self.preserved_aliased_inputs[idx]:

                inputs[idx] = None                               



        torch._check(

            self._check_liveness(

                self.expected_dead_indices_after_graph, self.path_weakrefs

            ),

            lambda: "TODO: graph recording observed an input tensor deallocate during graph "

            " recording that did not occur during replay. Please file an issue.",

        )

        return CheckInvariantStatus.SUCCESS, lambda: f"{CheckInvariantStatus.SUCCESS}"



    def num_descendants(self) -> int:

        

        num_desc = 0

        for children in self.children.values():

            for child in children:

                num_desc += 1

                num_desc += child.num_descendants()

        return num_desc





def get_cudagraph_segments(pool_id: tuple[int, int]) -> Any:

    segments = torch.cuda.memory_snapshot()

    return [segment for segment in segments if segment["segment_pool_id"] == pool_id]





def get_block_addrs(pool_id: tuple[int, int], live_only: bool = True) -> list[int]:

    blocks = []



    for segment in get_cudagraph_segments(pool_id):

        addr = segment["address"]

        for block in segment["blocks"]:

            if block["state"] == "active_allocated" or not live_only:

                blocks.append(addr)



            addr += block["size"]



    return blocks





def format_tb(frames: list[Any]) -> str:

    formatted_traceback = [

        traceback.FrameSummary(entry["filename"], entry["line"], entry["name"])

        for entry in frames

    ]



    return "".join(traceback.format_list(formatted_traceback))





def check_memory_pool(

    device: int,

    pool_id: tuple[int, int],

    live_storages_ptrs: list[StorageWeakRefWrapper],

) -> None:

    assert all(isinstance(elem, StorageWeakRefWrapper) for elem in live_storages_ptrs)              

    unique_storages = {stor.data_ptr() for stor in live_storages_ptrs if stor()}                    



                                                                                     

                           

    if torch._C._cuda_checkPoolLiveAllocations(device, pool_id, unique_storages):

        return



                                                                                                   

                                                                                           

    gc.collect()

    torch.cuda.synchronize()



    segments = get_cudagraph_segments(pool_id)



    allocated_not_in_live_storages = {}



    for segment in segments:

        addr = segment["address"]

        for block in segment["blocks"]:

            if block["state"] == "active_allocated":

                if addr not in unique_storages:

                    allocated_not_in_live_storages[addr] = block

                else:

                    unique_storages.remove(addr)



            addr += block["size"]



    torch._check(

        len(unique_storages) == 0,

        lambda: f"These storage data ptrs are not allocated in pool {pool_id} but should be {unique_storages}",

    )



    if len(allocated_not_in_live_storages) != 0:

        formatted = []

        for dp, block in allocated_not_in_live_storages.items():

            trace = format_tb(block.get("frames", []))

            formatted.append(f"Data Pointer: {dp}, history: \n{trace}")

        formatted_s = "\n".join(formatted)

        msg = (

            f"These live storage data ptrs are in the cudagraph pool but not "

            f"accounted for as an output of cudagraph trees: \n\n{formatted_s}"

        )

        raise RuntimeError(msg)





class ExecutionState(Enum):

    



    NONE = auto()

    WARMUP = auto()

    RECORDING = auto()

    EXECUTION = auto()





class CompilationMode(Enum):

    FORWARD = auto()

    BACKWARD = auto()

    INFERENCE = auto()





class CUDAGraphTreeManager:

    



    def __init__(self, device_index: int) -> None:

                                                                                

                                                                                   

                                                                               

                                             

        self.roots: dict[FunctionID, list[CUDAGraphNode]] = defaultdict(list)



                                                      

        self.ids_to_funcs: dict[FunctionID, WrappedFunction] = {}



        self.ids_to_stack_traces: dict[FunctionID, Optional[StackTraces]] = {}



        self.warmed_up_functions: OrderedSet[FunctionID] = OrderedSet()

                                                                       

                                         

        self.warned_functions: OrderedSet[FunctionID] = OrderedSet()

        torch._C._set_cached_tensors_enabled(True)



                                                     

        self.warned_mutation: OrderedSet[FunctionID] = OrderedSet()



                                                                                       

                                                                                           

                                                                                               

                                                                                              

                          



        with torch.cuda.device(device_index):

            torch.cuda.synchronize()

            self.stream = torch.cuda.Stream()

            self.stream.wait_stream(torch.cuda.current_stream())



                                     

            self.graph: Optional[torch.cuda.CUDAGraph] = torch.cuda.CUDAGraph()

            self.cuda_graphs_thread_pool = torch.cuda.graph_pool_handle()



            with (

                warnings.catch_warnings(record=True),

                torch.cuda.graph(

                    self.graph,

                    pool=self.cuda_graphs_thread_pool,

                    stream=self.stream,

                    capture_error_mode="thread_local",

                ),

            ):

                pass



        self.graph_counter = itertools.count(0)

        self.func_counter = itertools.count(0)



                                                                                   

                                                                                 

        self.non_cudagraph_managed_mutation_hint: dict[

            Optional[GraphID], dict[FunctionID, bool]

        ] = defaultdict(dict)

        self.warmup_node_counter = itertools.count(start=-1, step=-1)



                                                                                    

                                                                           

        self.num_rerecord: dict[Optional[GraphID], dict[FunctionID, int]] = defaultdict(

            lambda: defaultdict(lambda: 0)

        )



                                                                                       

                                                                         

        self.path_state = ExecutionState.NONE

        self.device_index = device_index



                                                                                  

                                                                                     

                                                                                           

                                                              

        self.current_node: Optional[Union[CUDAGraphNode, CUDAWarmupNode]] = None



                                                                                

                                                                                 

                                                        

        self.current_gen: int = -1



                                                                           

                        

        self.debug_fail_counter = 0

                                                               

        self.debug_checkpointing_counter = 0



        self.id_to_mode: dict[FunctionID, CompilationMode] = {}

        self.id_to_compile_id: dict[FunctionID, Optional[CompileId]] = {}



                                              

                                                                                                

                                                                                               

                                                                                                  

                                                                                                   

                                                                                                  

                                                                                                      

                                                                                                

                                                                                           

                                                                             

                                   

                                   

                                        



        self.running_forwards_with_pending_backwards = False

        self.mode: Optional[CompilationMode] = None



        self.disable_invalidate_aliases = (

            False

            if not torch._environment.is_fbcode()

            else torch._utils_internal.justknobs_check(

                "pytorch/inductor:disable_cudagraph_alias_invalidation"

            )

        )



    def run(self, new_inputs: list[InputType], function_id: FunctionID) -> OutputType:

        assert self.graph is not None, "Running CUDAGraph after shutdown"

        self.mode = self.id_to_mode[function_id]

        self.compile_id = self.id_to_compile_id[function_id]

        out = self._run(new_inputs, function_id)



                                                                        

        if self.mode == CompilationMode.FORWARD:

            self.running_forwards_with_pending_backwards = True

        elif self.mode == CompilationMode.BACKWARD:

            self.running_forwards_with_pending_backwards = False



        return out



    def set_to_running_backward(self) -> None:

        self.running_forwards_with_pending_backwards = False

        self.mode = CompilationMode.BACKWARD



    def _get_cuda_graph_recorded_tensor_checker(self) -> Callable[[Tensor], bool]:

        return (

            self.current_node._is_cuda_graph_recorded_tensor

            if isinstance(self.current_node, (CUDAGraphNode, CUDAWarmupNode))

            else lambda _: False

        )



    def new_warmup_node_id(self) -> GraphID:

        return GraphID(next(self.warmup_node_counter))



    def _update_non_cudagraph_managed_mutation(

        self, function_id: FunctionID, inputs: list[InputType]

    ) -> None:

        node_id = self._get_node_id()

        if maybe_mutation_str := check_for_mutation(

            self.ids_to_funcs[function_id],

            inputs,

            self._get_cuda_graph_recorded_tensor_checker(),

        ):

            self.non_cudagraph_managed_mutation_hint[node_id][function_id] = True

                                       

            if function_id in self.warned_mutation:

                return

            self.warned_mutation.add(function_id)

            log_cudagraph_skip_and_bump_counter(maybe_mutation_str)

        else:

            self.non_cudagraph_managed_mutation_hint[node_id][function_id] = False



    def _get_node_id(self) -> Optional[GraphID]:

        if self.current_node is None:

            return None

        elif isinstance(self.current_node, (CUDAGraphNode, CUDAWarmupNode)):

            return self.current_node.id

        else:

            raise RuntimeError(f"Unknown node type {type(self.current_node)}")



    def exceed_rerecord_limit(

        self, node_id: Optional[GraphID], function_id: FunctionID

    ) -> bool:

        if torch._dynamo.config.inline_inbuilt_nn_modules:

            return False



        return (

            self.num_rerecord[node_id][function_id]

            > torch._inductor.config.triton.cudagraph_unexpected_rerecord_limit

        )



    def _run(self, new_inputs: list[InputType], function_id: FunctionID) -> OutputType:

                                                                

                                                                         

                                                                         

                              

        if self.in_recording:

            self.try_end_curr_recording(function_id)



        if self.in_warmup:

            self.try_end_curr_warmup(function_id)



        node_id = self._get_node_id()

        if function_id not in self.non_cudagraph_managed_mutation_hint[node_id]:

            self._update_non_cudagraph_managed_mutation(function_id, new_inputs)



                                                                                            

                                                                                             

                                                                       

        if self.non_cudagraph_managed_mutation_hint[node_id][

            function_id

        ] or self.exceed_rerecord_limit(node_id, function_id):

            return self.ids_to_funcs[function_id].model(new_inputs)



                                                                                               

                                                                                           

                                                                                                

                                                                                                   

                                      

        if (

            (

                not (

                    function_id in self.warmed_up_functions

                    or config.triton.skip_cudagraph_warmup

                )

            )

            or self.in_warmup

            or config.triton.force_cudagraphs_warmup

        ):

                                                                                                        

                                                                                                

            if self.path_state == ExecutionState.EXECUTION:

                self.apply_checkpoint_execution_state_in_allocator()



            return self.run_eager(new_inputs, function_id)



        assert not isinstance(self.current_node, CUDAWarmupNode)

        child_nodes = (

            self.roots if self.current_node is None else self.current_node.children

        )



        if not self.in_recording:

            unexpected_rerecord, unexpected_rerecord_reason = False, lambda: ""

            for child in child_nodes[function_id]:

                                                                                          

                                                                           

                           

                status, status_logger = child.check_invariants(new_inputs)

                if status == CheckInvariantStatus.SUCCESS:

                    return self.execute_node(child, new_inputs)



                if (

                    status == CheckInvariantStatus.StaticInputIdxMismatch

                    or status == CheckInvariantStatus.CudagraphManagedIdxMismatch

                ):

                    unexpected_rerecord = True

                    unexpected_rerecord_reason = status_logger



                                                                              

                                                                              

                                                                          

                                        

            if self.current_node is not None and function_id in self.roots:

                self.try_end_curr_execution()



                                                                            

                if self.current_node is None:

                    return self.run(new_inputs, function_id)



            if len(self.ids_to_funcs[function_id].mutated_input_idxs) > 0:

                self._update_non_cudagraph_managed_mutation(function_id, new_inputs)

                if self.non_cudagraph_managed_mutation_hint[self._get_node_id()][

                    function_id

                ]:

                    return self.ids_to_funcs[function_id].model(new_inputs)



                                                                                     

                                                                                   

                                                          

            if unexpected_rerecord:

                curr_node_id = self._get_node_id()

                self.num_rerecord[curr_node_id][function_id] += 1

                if self.exceed_rerecord_limit(curr_node_id, function_id):

                    _id = curr_node_id.id if curr_node_id else None

                    log_cudagraph_skip_and_bump_counter(

                        f"skipping cudagraph due to function {function_id.id} exceeding max "

                        f"re-recording limit "

                        f"(={torch._inductor.config.triton.cudagraph_unexpected_rerecord_limit}) "

                        f"on cudagraph node {_id} due to {unexpected_rerecord_reason()}."

                    )

                    return self.ids_to_funcs[function_id].model(new_inputs)



                                                                   

            self.debug_fail_counter += 1



            self.try_end_curr_execution()

            if self.current_node is not None:

                self.apply_checkpoint_execution_state_in_allocator()



                                            

        return self.record_function(new_inputs, function_id)



    def shutdown(self) -> None:

        

        nodes = []

        for roots in self.roots.values():

            nodes.extend(roots)



        while nodes:

            node = nodes.pop()

            for children in node.children.values():

                nodes.extend(children)

            node.remove_node_cached_tensors()

            node.graph = None



        self.graph = None

        self.roots = None                            

        self.current_node = None



    def record_function(

        self, new_inputs: list[InputType], function_id: FunctionID

    ) -> OutputType:

        assert not isinstance(self.current_node, CUDAWarmupNode)

        with torch._dynamo.callback_handler.install_callbacks(

            CallbackTrigger.CUDAGRAPH_RECORDING, str(self.compile_id)

        ):

            graph_id = self.new_graph_id()

            log.debug(

                "Recording function %d of graph recording id %d",

                function_id.id,

                graph_id.id,

            )

            torch.cuda.synchronize()

            node = CUDAGraphNode(

                self.ids_to_funcs[function_id],

                graph_id,

                self.current_node,

                new_inputs,

                self.cuda_graphs_thread_pool,

                self.device_index,

                self.ids_to_stack_traces[function_id],

                self.stream,

                self.mode,

                self.compile_id,

            )

            if self.current_node is None:

                self.roots[function_id].append(node)

            else:

                self.current_node.add_child(function_id, node)

            self.current_node = node

            self.path_state = ExecutionState.RECORDING

            self.update_generation()

            torch.cuda.synchronize()

            return node.run_first_inputs(new_inputs)



    def execute_node(

        self, node: CUDAGraphNode, new_inputs: list[InputType]

    ) -> OutputType:

        self.current_node = node

        self.path_state = ExecutionState.EXECUTION

        self.update_generation()

        return node.run(new_inputs)



    def run_eager(

        self, new_inputs: list[InputType], function_id: FunctionID

    ) -> OutputType:

                                                                                

                               

        already_warm = function_id in self.warmed_up_functions

        if not already_warm:

            log.debug("Running warmup of function %d", function_id.id)

        else:

            log.debug(

                "Running eager of function %d because ancestor needed to warm up",

                function_id.id,

            )

        self.warmed_up_functions.add(function_id)

        node = CUDAWarmupNode(

            self.ids_to_funcs[function_id],

            self.current_node,

            self.cuda_graphs_thread_pool,

            self.graph,

            self.device_index,

            self.ids_to_stack_traces[function_id],

            self.stream,

            already_warm,

            self.new_warmup_node_id(),

        )

        self.current_node = node

        self.path_state = ExecutionState.WARMUP

        self.update_generation()

        return node.run(new_inputs)



    def new_graph_id(self) -> GraphID:

        return GraphID(next(self.graph_counter))



    def new_func_id(self) -> FunctionID:

        return FunctionID(next(self.func_counter))



    def add_function(

        self,

        model: ModelType,

        inputs: list[InputType],

        static_input_idxs: Sequence[int],

        stack_traces: Optional[StackTraces],

        mode: CompilationMode,

        constants: tuple[torch.Tensor, ...],

        placeholders: tuple[PlaceholderInfo, ...],

        mutated_input_idxs: tuple[int, ...],

        compile_id: Optional[CompileId],

    ) -> tuple[

        ModelType,

        OutputType,

    ]:

        id = self.new_func_id()

        self.ids_to_stack_traces[id] = stack_traces

        self.ids_to_funcs[id] = WrappedFunction(

            model,

            list(static_input_idxs),

            id,

            tuple(t for t in constants if isinstance(t, torch.Tensor) and t.is_cuda),

            placeholders,

            mutated_input_idxs,

        )

        self.id_to_mode[id] = mode

        self.id_to_compile_id[id] = compile_id

        fn = functools.partial(self.run, function_id=id)



                                                      

        get_container(self.device_index).add_strong_reference(fn)

        return fn, fn(inputs)



    @property

    def in_recording(self) -> bool:

        return self.path_state == ExecutionState.RECORDING



    @property

    def in_warmup(self) -> bool:

        return self.path_state == ExecutionState.WARMUP



    def get_roots(self) -> Iterator[CUDAGraphNode]:

        for nodes in self.roots.values():

            yield from nodes



    @property

    def current_node(self) -> Optional[Union[CUDAGraphNode, CUDAWarmupNode]]:

        return self._current_node



    @current_node.setter

    def current_node(

        self, value: Optional[Union[CUDAGraphNode, CUDAWarmupNode]]

    ) -> None:

        self._current_node = value

        if value is None:

            self.path_state = ExecutionState.NONE



    def update_generation(self) -> None:

        self.current_gen = self.get_curr_generation()



    @staticmethod

    def get_curr_generation() -> int:

        if MarkStepBox.mark_step_counter != 0:

            return MarkStepBox.mark_step_counter



        return GenerationTracker.generation



    @staticmethod

    def user_invoked_mark_step() -> bool:

        return MarkStepBox.mark_step_counter != 0



    def can_start_new_generation(self) -> bool:

        if not self.in_new_torch_compile_invocation():

            return False



        if self.user_invoked_mark_step():

            return True



        return not self.running_forwards_with_pending_backwards



    def in_new_torch_compile_invocation(self) -> bool:

        return self.current_gen != self.get_curr_generation()



    def try_end_curr_recording(self, function_id: FunctionID) -> None:

        

        assert self.in_recording

        assert self.current_node is not None



                                                                         

        if self.can_start_new_generation():

            self.dealloc_current_path_weakrefs()

            self.clear_current_path_state_and_set_to_none()

            return



        if self.current_node.all_outputs_are_dead():

            self.clear_current_path_state_and_set_to_none()

            return



        self.check_warn_on_unable_to_start_executing(function_id)



    def try_end_curr_execution(self) -> None:

        



        assert not self.in_recording

        if self.current_node is None:

            return



        if self.can_start_new_generation():

            self.clear_current_path_state_and_set_to_none()

            return



        if self.current_node.all_outputs_are_dead():

            self.clear_current_path_state_and_set_to_none()



    def try_end_curr_warmup(self, function_id: FunctionID) -> None:

        if self.can_start_new_generation():

            self.dealloc_current_path_weakrefs()

            self.current_node = None

            return



        assert self.current_node is not None

        if self.current_node.all_outputs_are_dead():

            self.current_node = None

            return



        self.check_warn_on_unable_to_start_executing(function_id)



    def check_warn_on_unable_to_start_executing(self, function_id: FunctionID) -> None:

        

        if (

            function_id in self.warned_functions

            or not self.in_new_torch_compile_invocation()

        ):

            return



        assert self.current_node is not None

        existing_nodes = [

            node

            for node in self.current_node._path_from_root

            if node.wrapped_function.id == function_id

        ]



        if len(existing_nodes) <= 1:

            return



                               

        parents = OrderedSet(

            [

                n.parent.wrapped_function.id

                for n in itertools.chain(existing_nodes, (self.current_node,))

                if n.parent is not None

            ]

        )

        if len(parents) == len(existing_nodes):

            return



        self.warned_functions.add(function_id)

        warnings.warn(

            "Unable to hit fast path of CUDAGraphs because of pending, uninvoked backwards. "

            "Consider running with torch.no_grad() or using torch.compiler.cudagraph_mark_step_begin() "

            "before each model invocation"

        )



    @staticmethod

    def format_dealloc_msg(stack_trace: Optional[str]) -> str:

        stack_trace = (

            stack_trace.strip() if stack_trace else "[Could not find stack trace]"

        )

        return (

            "Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run. "

            f"Stack trace: {stack_trace}. "

            "To prevent overwriting, clone the tensor outside of torch.compile() "

            "or call torch.compiler.cudagraph_mark_step_begin() before each model invocation."

        )



    def dealloc_current_path_weakrefs(self) -> None:

        assert self.current_node is not None

                                                                                    

                                           



        stor_stack_trace: dict[int, Optional[str]] = {}

        for node in self.current_node._path_from_root:

            assert node.stack_traces is not None

            assert len(node.tensor_weakrefs) == len(node.stack_traces)

            for t, stack_trace in zip(node.tensor_weakrefs, node.stack_traces):

                ten = None if t is None else t()

                if ten is None:

                    continue



                torch._C._set_storage_access_error_msg(

                    ten, self.format_dealloc_msg(stack_trace)

                )



                                                                                                     

                                                                                       

                                                                                       

                                                   

            if self.disable_invalidate_aliases:

                continue



            for storage_ref, stack_trace in zip(

                node.outputs_weakrefs, node.stack_traces

            ):

                if not storage_ref:

                    continue



                stor_stack_trace[storage_ref.data_ptr()] = stack_trace



        deleted = OrderedSet[Any]()

        for storage_ref in self.current_node.path_live_weakrefs():

            _storage_deref = storage_ref()

            if _storage_deref and storage_ref.data_ptr() not in deleted:

                deleted.add(storage_ref.data_ptr())



                msg = self.format_dealloc_msg(

                    stor_stack_trace.get(storage_ref.data_ptr())

                )

                torch._C._free_And_Remove_DeleterFn(_storage_deref)



                if self.disable_invalidate_aliases:

                    continue



                torch._C._set_storage_data_ptr_access_error_msg(_storage_deref, msg)



    def clear_current_path_state_and_set_to_none(self) -> None:

        assert isinstance(self.current_node, CUDAGraphNode)

        self.current_node.clear_path_state()

        self.current_node = None



    def apply_checkpoint_execution_state_in_allocator(self) -> None:

        

        assert isinstance(self.current_node, CUDAGraphNode)

        self.debug_checkpointing_counter += 1

        log.debug(

            "Checkpointing cuda caching allocator state. Number of checkpoints %d",

            self.debug_checkpointing_counter,

        )



        state = self.current_node.checkpointed_caching_state

        device = self.current_node.device

        assert state is not None and device is not None



                                                                         

        stale_storages: list[int] = []



                                                                               

                                            

        self.current_node.remove_path_cached_tensors()

        live_storages_wrappers = list(self.current_node.path_live_weakrefs())



                                                                 

        live_storages_weak_refs: list[int] = [t() for t in live_storages_wrappers]                      

        ptrs_to_deallocate = self.current_node.data_ptrs_dead_since_invocation()

        torch._C._cuda_setCheckpointPoolState(

            device, state, stale_storages, live_storages_weak_refs

        )



                                         

        for ptr in OrderedSet(ptrs_to_deallocate):

            torch._C._cuda_cudaCachingAllocator_raw_delete(ptr)



                                                                                          

        if config.triton.slow_path_cudagraph_asserts:

            check_memory_pool(

                self.device_index, self.cuda_graphs_thread_pool, live_storages_wrappers

            )

            for wrapper in live_storages_wrappers:

                storage_ptr = wrapper()

                assert storage_ptr is not None

                assert torch._C._has_Standard_Deleter(storage_ptr)

                assert wrapper.data_ptr() not in ptrs_to_deallocate



    def live_cudagraph_pool_storages_in_curr_execution(

        self,

    ) -> list[StorageWeakRefPointer]:

        if self.current_node is None:

            return []

                                                                      

                                                                   

        return [t() for t in self.current_node.path_live_weakrefs()]                      

