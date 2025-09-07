                          

import uuid

from collections import defaultdict

from collections.abc import Iterable

from dataclasses import dataclass

from time import perf_counter_ns

from typing import Any, Optional

from warnings import warn



import torch

import torch.cuda

from torch._C import _get_privateuse1_backend_name

from torch._C._profiler import _ExperimentalConfig

from torch.autograd import (

    _disable_profiler,

    _enable_profiler,

    _kineto_step,

    _prepare_profiler,

    _ProfilerResult,

    _supported_activities,

    _toggle_collection_dynamic,

    DeviceType,

    kineto_available,

    ProfilerActivity,

    ProfilerConfig,

    ProfilerState,

)

from torch.autograd.profiler_util import (

    _filter_name,

    _filter_stack_entry,

    _rewrite_name,

    EventList,

    FunctionEvent,

    MEMORY_EVENT_NAME,

    MemRecordsAcc,

    OUT_OF_MEMORY_EVENT_NAME,

)

from torch.futures import Future





__all__ = [

    "profile",

    "record_function",

    "emit_itt",

    "emit_nvtx",

    "load_nvprof",

    "EnforceUnique",

    "parse_nvprof_trace",

    "KinetoStepTracker",

    "EventList",

    "FunctionEvent",

    "MemRecordsAcc",

]



try:

                                

    from contextlib import ContextDecorator as _ContextDecorator

except ImportError:

    import functools



    class _ContextDecorator:                          

        def __enter__(self):

            raise NotImplementedError



        def __exit__(self, exc_type, exc_val, exc_tb):

            raise NotImplementedError



        def __call__(self, func):

            @functools.wraps(func)

            def wrapped(*args, **kwargs):

                with self:

                    return func(*args, **kwargs)



            return wrapped





                                                             

                                                 

_is_profiler_enabled: bool = False





def _set_is_profiler_enabled(enable: bool):

    global _is_profiler_enabled

    _is_profiler_enabled = enable





def _run_on_profiler_start():

    _set_is_profiler_enabled(True)





def _run_on_profiler_stop():

    _set_is_profiler_enabled(False)





@dataclass

class _ProfilerStats:

    



    profiling_window_duration_sec: float = 0

    number_of_events: int = 0

    profiler_prepare_call_duration_us: int = 0

    profiler_enable_call_duration_us: int = 0

    profiler_disable_call_duration_us: int = 0

    parse_kineto_call_duration_us: int = 0

    function_events_build_tree_call_duration_us: int = 0





class profile:

    



    def __init__(

        self,

        enabled=True,

        *,

        use_cuda=False,              

        use_device=None,

        record_shapes=False,

        with_flops=False,

        profile_memory=False,

        with_stack=False,

        with_modules=False,

        use_kineto=False,

        use_cpu=True,

        experimental_config=None,

        acc_events=False,

        custom_trace_id_callback=None,

    ):

        self.enabled: bool = enabled

        if not self.enabled:

            return

        self.use_cuda = use_cuda

        if self.use_cuda:

            warn(

                "The attribute `use_cuda` will be deprecated soon, "

                "please use ``use_device = 'cuda'`` instead.",

                FutureWarning,

                stacklevel=2,

            )

            self.use_device: Optional[str] = "cuda"

        else:

            self.use_device = use_device

                                                                                   

        self._function_events: Optional[EventList] = None

        self._old_function_events: Optional[EventList] = None

                                                  

        self._needs_processing = False

        self.entered = False

        self.record_shapes = record_shapes

        self.with_flops = with_flops

        self.record_shapes |= self.with_flops

        self.profile_memory = profile_memory

        self.with_stack = with_stack

        self.with_modules = with_modules

        self.use_cpu = use_cpu

        self.acc_events = acc_events

        if experimental_config is None:

            experimental_config = _ExperimentalConfig()

        self.experimental_config = experimental_config

        self.kineto_results: Optional[_ProfilerResult] = None

        self.profiling_start_time_ns = 0

        self.profiling_end_time_ns = 0

        self._stats = _ProfilerStats()

        self.custom_trace_id_callback = custom_trace_id_callback

        self.trace_id = ""

        if not self.use_cpu:

            assert use_kineto, (

                "Device-only events supported only with Kineto (use_kineto=True)"

            )



        if self.use_device is not None:

            VALID_DEVICE_OPTIONS = ["cuda", "xpu", "mtia", "hpu"]

            if _get_privateuse1_backend_name() != "privateuseone":

                VALID_DEVICE_OPTIONS.append(_get_privateuse1_backend_name())

            if self.use_device not in VALID_DEVICE_OPTIONS:

                warn(f"The {self.use_device} is not a valid device option.")

                self.use_device = None



            if self.use_device == "cuda" and not torch.cuda.is_available():

                warn("CUDA is not available, disabling CUDA profiling")

                self.use_cuda = False

                self.use_device = None



            if self.use_device == "xpu" and not torch.xpu.is_available():

                warn("XPU is not available, disabling XPU profiling")

                self.use_device = None



            if self.use_device == "hpu" and not (

                hasattr(torch, "hpu") and torch.hpu.is_available()

            ):

                warn("HPU is not available, disabling HPU profiling")

                self.use_device = None



        self.kineto_activities = set()

        if self.use_cpu:

            self.kineto_activities.add(ProfilerActivity.CPU)



        self.profiler_kind = ProfilerState.KINETO

        if self.use_device == "cuda":

            if not use_kineto or ProfilerActivity.CUDA not in _supported_activities():

                assert self.use_cpu, "Legacy CUDA profiling requires use_cpu=True"

                self.profiler_kind = ProfilerState.KINETO_GPU_FALLBACK

            else:

                self.kineto_activities.add(ProfilerActivity.CUDA)

        elif self.use_device == "xpu":

            assert use_kineto and ProfilerActivity.XPU in _supported_activities(), (

                "Legacy XPU profiling is not supported. Requires use_kineto=True on XPU devices."

            )

            self.kineto_activities.add(ProfilerActivity.XPU)

        elif self.use_device == "mtia":

            assert use_kineto and ProfilerActivity.MTIA in _supported_activities(), (

                "Legacy MTIA profiling is not supported. Requires use_kineto=True on MTIA devices."

            )

            self.kineto_activities.add(ProfilerActivity.MTIA)

        elif self.use_device == "hpu":

            assert use_kineto and ProfilerActivity.HPU in _supported_activities(), (

                "Legacy HPU profiling is not supported. Requires use_kineto=True on HPU devices."

            )

            self.kineto_activities.add(ProfilerActivity.HPU)

        elif self.use_device is not None and self.use_device != "privateuseone":

            if (

                not use_kineto

                or ProfilerActivity.PrivateUse1 not in _supported_activities()

            ):

                assert self.use_cpu, (

                    "Legacy custombackend profiling requires use_cpu=True"

                )

                self.profiler_kind = ProfilerState.KINETO_PRIVATEUSE1_FALLBACK

            else:

                self.kineto_activities.add(ProfilerActivity.PrivateUse1)



        assert len(self.kineto_activities) > 0, (

            "No activities specified for the profiler"

        )



    def default_trace_id(self):

                         

        uuid_raw = uuid.uuid4()



        return f"{uuid_raw.int:032X}"



    def create_trace_id(self):

        if self.custom_trace_id_callback:

            return self.custom_trace_id_callback()

        return self.default_trace_id()



    def config(self, create_trace_id=False):

                                                                               

        if create_trace_id:

            trace_id = self.create_trace_id()

            self.trace_id = trace_id

        return ProfilerConfig(

            self.profiler_kind,

            self.record_shapes,

            self.profile_memory,

            self.with_stack,

            self.with_flops,

            self.with_modules,

            self.experimental_config,

            self.trace_id,

        )



    def __enter__(self):

        if not self.enabled:

            return

        if self.entered:

            raise RuntimeError("Profiler context manager is not reentrant")

        self._prepare_trace()

        self._start_trace()

        return self



    def _prepare_trace(self):

        self.entered = True

        t0 = perf_counter_ns()

        _prepare_profiler(self.config(create_trace_id=True), self.kineto_activities)

        t1 = perf_counter_ns()

        self._stats.profiler_prepare_call_duration_us = int((t1 - t0) / 1000)



    def _start_trace(self):

        self.entered = True

        _run_on_profiler_start()

        t0 = perf_counter_ns()

        _enable_profiler(self.config(create_trace_id=False), self.kineto_activities)

        t1 = perf_counter_ns()

        self._stats.profiler_enable_call_duration_us = int((t1 - t0) / 1000)

        self.profiling_start_time_ns = t1



    def __exit__(self, exc_type, exc_val, exc_tb):

        if not self.enabled:

            return

        if self.use_device and hasattr(torch, self.use_device):

            device_module = getattr(torch, self.use_device)

            if hasattr(device_module, "synchronize"):

                device_module.synchronize()



        if self._function_events and self.acc_events:

            self._old_function_events = self._function_events

        self._function_events = None

        self._needs_processing = True



        t0 = perf_counter_ns()



        self.kineto_results = _disable_profiler()

        t1 = perf_counter_ns()

        self._stats.profiler_disable_call_duration_us = int((t1 - t0) / 1000)

        self.profiling_end_time_ns = t0



        _run_on_profiler_stop()



        self._stats.profiling_window_duration_sec = (

            (self.profiling_end_time_ns - self.profiling_start_time_ns) * 1.0 / 1e9

        )



                                                                                    

                                                                         

        if self.acc_events:

            self._ensure_function_events()

        return False



    def __repr__(self):

        if self._needs_processing:

            self._ensure_function_events()

        if self._function_events is None:

            return "<unfinished torch.autograd.profile>"

        return repr(self._function_events)



    def __str__(self):

        if self._needs_processing:

            self._ensure_function_events()

        if self._function_events is None:

            return "<unfinished torch.autograd.profile>"

        return str(self._function_events)



    def _ensure_function_events(self):

        

        if self._function_events is not None:

            return

        self._needs_processing = False



        t0 = perf_counter_ns()

        parsed_results = []

        if self.kineto_results:

            parsed_results = self._parse_kineto_results(self.kineto_results)

        t1 = perf_counter_ns()

        self._stats.parse_kineto_call_duration_us = int((t1 - t0) / 1000)



        self._function_events = EventList(

            parsed_results,

            use_device=self.use_device,

            profile_memory=self.profile_memory,

            with_flops=self.with_flops,

        )

        t0 = perf_counter_ns()

        self._function_events._build_tree()

        t1 = perf_counter_ns()

        self._stats.function_events_build_tree_call_duration_us = int((t1 - t0) / 1000)

        self._stats.number_of_events = len(self._function_events)



        if self._old_function_events and self.acc_events:

            for evt in self._old_function_events:

                self._function_events.append(evt)

            self._old_function_events = None



        if self._function_events is None:

            raise RuntimeError("Profiler didn't finish running")



    @property

    def function_events(self):

        if self._function_events is None or self._needs_processing:

            self._ensure_function_events()

        return self._function_events



    def table(

        self,

        sort_by=None,

        row_limit=100,

        max_src_column_width=75,

        max_name_column_width=55,

        max_shapes_column_width=80,

        header=None,

        top_level_events_only=False,

    ):

        self._ensure_function_events()

        assert self._function_events is not None

        return self._function_events.table(

            sort_by=sort_by,

            row_limit=row_limit,

            max_src_column_width=max_src_column_width,

            max_name_column_width=max_name_column_width,

            max_shapes_column_width=max_shapes_column_width,

            header=header,

            top_level_events_only=top_level_events_only,

        )



    table.__doc__ = EventList.table.__doc__



    def export_chrome_trace(self, path):

        

        if kineto_available():

            self.kineto_results.save(path)                            

        else:

            self._ensure_function_events()

            return self._function_events.export_chrome_trace(path)                            



    export_chrome_trace.__doc__ = EventList.export_chrome_trace.__doc__



    def export_stacks(self, path: str, metric: str = "self_cpu_time_total"):

        self._ensure_function_events()

        assert self._function_events is not None, "Expected profiling results"

        assert self.with_stack, "export_stacks() requires with_stack=True"

        return self._function_events.export_stacks(path, metric)



    def toggle_collection_dynamic(

        self, enabled: bool, activities: Iterable[ProfilerActivity]

    ):

        

        return _toggle_collection_dynamic(enabled, set(activities))



    def key_averages(

        self,

        group_by_input_shape=False,

        group_by_stack_n=0,

        group_by_overload_name=False,

    ):

        self._ensure_function_events()

        assert self._function_events is not None, "Expected profiling results"

        return self._function_events.key_averages(

            group_by_input_shape, group_by_stack_n, group_by_overload_name

        )



    key_averages.__doc__ = EventList.key_averages.__doc__



    def total_average(self):

        self._ensure_function_events()

        assert self._function_events is not None, "Expected profiling results"

        return self._function_events.total_average()



    total_average.__doc__ = EventList.total_average.__doc__



    @property

    def self_cpu_time_total(self):

        

        self._ensure_function_events()

        assert self._function_events is not None

        return self._function_events.self_cpu_time_total



    def _parse_kineto_results(self, result: _ProfilerResult):

                                                                                           



        trace_start_ns = result.trace_start_ns()

        mem_records = [

            [evt, False] for evt in result.events() if evt.name() == MEMORY_EVENT_NAME

        ]

        oom_records = [

            evt for evt in result.events() if evt.name() == OUT_OF_MEMORY_EVENT_NAME

        ]

        mem_records_acc = MemRecordsAcc(mem_records)



        def _cpu_memory_usage(mem_record):

            return (

                mem_record.nbytes()

                if mem_record.device_type()

                in [DeviceType.CPU, DeviceType.MKLDNN, DeviceType.IDEEP]

                else 0

            )



        def _device_memory_usage(mem_record):

            return (

                mem_record.nbytes()

                if mem_record.device_type()

                in [

                    DeviceType.CUDA,

                    DeviceType.PrivateUse1,

                    DeviceType.HIP,

                    DeviceType.XPU,

                ]

                else 0

            )



                                                                                  

                                             

                                                                                               

        all_function_events = []

                                                                                       

                                   

        frontend_function_events = []

        device_corr_map: dict[int, list[FunctionEvent]] = {}

        max_evt_id = 0

        for kineto_event in result.events():

            if (

                _filter_name(kineto_event.name())

                or getattr(kineto_event, "is_hidden_event", lambda: False)()

            ):

                continue

            rel_start_ns = kineto_event.start_ns() - trace_start_ns

            rel_end_ns = kineto_event.end_ns() - trace_start_ns

            abs_end_ns = kineto_event.end_ns()



            cpu_memory_usage = 0

            device_memory_usage = 0

            if kineto_event.device_type() == DeviceType.CPU:

                                                                 

                for mem_record in mem_records_acc.in_interval(

                    kineto_event.start_ns() / 1000, abs_end_ns / 1000

                ):

                    cpu_memory_usage += _cpu_memory_usage(mem_record[0])

                    device_memory_usage += _device_memory_usage(mem_record[0])

                    mem_record[1] = True



            is_async = kineto_event.is_async() or (

                kineto_event.start_thread_id() != kineto_event.end_thread_id()

            )



            fe = FunctionEvent(

                id=kineto_event.correlation_id(),

                name=_rewrite_name(name=kineto_event.name(), with_wildcard=True),

                overload_name=kineto_event.overload_name(),

                trace_name=_rewrite_name(name=kineto_event.name(), with_wildcard=False),

                thread=kineto_event.start_thread_id(),

                start_us=rel_start_ns / 1000,

                end_us=rel_end_ns / 1000,

                fwd_thread=kineto_event.fwd_thread_id(),

                input_shapes=kineto_event.shapes(),

                concrete_inputs=kineto_event.concrete_inputs(),

                kwinputs=kineto_event.kwinputs(),

                stack=[

                    entry

                    for entry in kineto_event.stack()

                    if _filter_stack_entry(entry)

                ],

                scope=kineto_event.scope(),

                use_device=self.use_device,

                cpu_memory_usage=cpu_memory_usage,

                device_memory_usage=device_memory_usage,

                is_async=is_async,

                sequence_nr=kineto_event.sequence_nr(),

                device_type=kineto_event.device_type(),

                device_index=kineto_event.device_index(),

                device_resource_id=kineto_event.device_resource_id(),

                flops=kineto_event.flops(),

                is_user_annotation=kineto_event.is_user_annotation(),

            )

            max_evt_id = max(max_evt_id, fe.id)

            if fe.device_type == DeviceType.CPU and not fe.is_async:

                if self.use_device == _get_privateuse1_backend_name():

                    privateuse1_time = kineto_event.privateuse1_elapsed_us()

                    if privateuse1_time > 0:

                        fe.append_kernel(fe.name, fe.device_index, privateuse1_time)

                        fe.is_legacy = True

                elif self.use_device == "cuda":

                                                              

                    cuda_time = kineto_event.cuda_elapsed_us()

                    if cuda_time > 0:

                        fe.append_kernel(fe.name, fe.device_index, cuda_time)

                        fe.is_legacy = True

            all_function_events.append(fe)

            corr_id = kineto_event.linked_correlation_id()

            if corr_id > 0:

                if corr_id not in device_corr_map:

                    device_corr_map[corr_id] = []

                device_corr_map[corr_id].append(fe)

            elif corr_id == 0:

                frontend_function_events.append(fe)

            else:

                raise RuntimeError(

                    f"Got negative correlation id {corr_id} in profiler post processing"

                )



                                                                           

        for fe in frontend_function_events:

            if (

                fe.device_type == DeviceType.CPU

                and not fe.is_async

                and fe.id in device_corr_map

            ):

                for f_evt in device_corr_map[fe.id]:

                    if (

                        f_evt.device_type == DeviceType.CUDA

                        or f_evt.device_type == DeviceType.PrivateUse1

                    ):

                        fe.append_kernel(

                            f_evt.name,

                            f_evt.device_index,

                            f_evt.time_range.end - f_evt.time_range.start,

                        )

                    elif f_evt.device_type == DeviceType.CPU:

                                                                                                           

                                                                                                       

                                              

                        f_evt.thread = fe.thread



        def createFunctionEventForMemoryEvents(evt):

            rel_start_ns = evt.start_ns() - trace_start_ns

            fe = FunctionEvent(

                id=max_evt_id,

                name=evt.name(),

                overload_name="",

                trace_name=None,                               

                thread=evt.start_thread_id(),

                start_us=rel_start_ns / 1000,

                end_us=rel_start_ns / 1000,               

                fwd_thread=evt.start_thread_id(),

                input_shapes=[],

                stack=[],

                scope=0,                         

                use_device=self.use_device,

                cpu_memory_usage=_cpu_memory_usage(evt),

                device_memory_usage=_device_memory_usage(evt),

                is_async=False,

                sequence_nr=-1,

                device_type=DeviceType.CPU,

                device_index=0,

            )

            return fe



                                        

        for mem_record in mem_records:

            if not mem_record[1]:

                max_evt_id += 1

                fe = createFunctionEventForMemoryEvents(mem_record[0])

                all_function_events.append(fe)



        for oom_record in oom_records:

            max_evt_id += 1

            fe = createFunctionEventForMemoryEvents(oom_record)

            all_function_events.append(fe)



        all_function_events.sort(

            key=lambda evt: [evt.time_range.start, -evt.time_range.end]

        )

        return all_function_events





class record_function(_ContextDecorator):

    



    def __init__(self, name: str, args: Optional[str] = None):

        self.name: str = name

        self.args: Optional[str] = args

                                                                                    

        self.run_callbacks_on_exit: bool = True

                                                                 

                                                                                

        self.record = torch.jit.annotate(

            Optional["torch.classes.profiler._RecordFunction"], None

        )



    def __enter__(self):

        self.record = torch.ops.profiler._record_function_enter_new(

            self.name, self.args

        )

        return self



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any):

        if not self.run_callbacks_on_exit:

            return



                                                                            

        record = self.record

        assert record is not None



                                                                 

                                                             

        if not torch.jit.is_scripting():

            with torch._C.DisableTorchFunctionSubclass():

                torch.ops.profiler._record_function_exit._RecordFunction(record)

        else:

            torch.ops.profiler._record_function_exit(record)



    def _call_end_callbacks_on_future(self, fut: Future[Any]) -> Future[Any]:

        

                                                                       

        if not self.run_callbacks_on_exit:

            raise RuntimeError("_call_end_callbacks_on_future can only be called once.")



                                                                               

                                                                         

        self.run_callbacks_on_exit = False



                                                                            

        record = self.record

        assert record is not None



                                                                 

                                                             

        if not torch.jit.is_scripting():

            with torch._C.DisableTorchFunctionSubclass():

                profiled_future = (

                    torch.ops.profiler._call_end_callbacks_on_jit_fut._RecordFunction(

                        record, fut

                    )

                )

        else:

            profiled_future = torch.ops.profiler._call_end_callbacks_on_jit_fut(

                record, fut

            )

        return profiled_future





class emit_itt:

    



    def __init__(self, enabled=True, record_shapes=False):

        self.enabled = enabled

        self.entered = False

        self.record_shapes = record_shapes



    def __enter__(self):

        if not self.enabled:

            return

        if self.entered:

            raise RuntimeError("ITT annotation context manager is not reentrant")

        self.entered = True

        _run_on_profiler_start()

        _enable_profiler(

            ProfilerConfig(

                ProfilerState.ITT,

                self.record_shapes,

                False,

                False,

                False,

                False,

                _ExperimentalConfig(),

            ),

            set(),

        )

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        if not self.enabled:

            return

        _disable_profiler()

        _run_on_profiler_stop()

        return False





class emit_nvtx:

    



    def __init__(self, enabled=True, record_shapes=False):

        self.enabled = enabled

        self.entered = False

        self.record_shapes = record_shapes



    def __enter__(self):

        if not self.enabled:

            return

        if self.entered:

            raise RuntimeError("NVTX annotation context manager is not reentrant")

        self.entered = True

        torch.cuda.synchronize()

        _run_on_profiler_start()

        _enable_profiler(

            ProfilerConfig(

                ProfilerState.NVTX,

                self.record_shapes,

                False,

                False,

                False,

                False,

                _ExperimentalConfig(),

            ),

            set(),

        )

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        if not self.enabled:

            return

        torch.cuda.synchronize()

        _disable_profiler()

        _run_on_profiler_stop()

        return False





def load_nvprof(path):

    

    return EventList(parse_nvprof_trace(path))





class EnforceUnique:

    



    def __init__(self):

        self.seen = set()



    def see(self, *key):

        

        if key in self.seen:

            raise RuntimeError("duplicate key: " + str(key))

        self.seen.add(key)





def parse_nvprof_trace(path):

    import sqlite3



    conn = sqlite3.connect(path)

    conn.row_factory = sqlite3.Row



                         

    strings = {}

    for r in conn.execute("SELECT _id_ as id, value FROM StringTable"):

        strings[r["id"]] = torch._C._demangle(r["value"])



                                                                  

    marker_query = """
    SELECT
        start.id AS marker_id, start.name, start.timestamp AS start_time, end.timestamp AS end_time
    FROM
        CUPTI_ACTIVITY_KIND_MARKER AS start INNER JOIN CUPTI_ACTIVITY_KIND_MARKER AS end
        ON start.id = end.id
    WHERE
        start.name != 0 AND end.name = 0
    """

    functions = []

    functions_map = {}

    unique = EnforceUnique()

    for row in conn.execute(marker_query):

        unique.see(row["marker_id"])

        evt = FunctionEvent(

            id=row["marker_id"],

            node_id=0,                                                                        

                                                                               

            name=strings[row["name"]],

            start_us=row["start_time"],

            end_us=row["end_time"],

            thread=0,

        )                                 

        functions.append(evt)

        functions_map[evt.id] = evt



                                                    

    kernel_query = """
    SELECT
        start.id AS marker_id, start.name, start.timestamp, end.timestamp,
        runtime._id_ AS runtime_id, runtime.cbid, runtime.start AS runtime_start, runtime.end AS runtime_end,
        kernel.start AS kernel_start, kernel.end AS kernel_end, kernel.name AS kernel_name
    FROM
        CUPTI_ACTIVITY_KIND_MARKER AS start
        INNER JOIN CUPTI_ACTIVITY_KIND_MARKER AS end
            ON start.id = end.id
        INNER JOIN CUPTI_ACTIVITY_KIND_RUNTIME as runtime
            ON (start.timestamp < runtime.start AND runtime.end < end.timestamp)
        INNER JOIN CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL AS kernel
            ON kernel.correlationId = runtime.correlationId
    """

    unique = EnforceUnique()

    for row in conn.execute(kernel_query):

        unique.see(row["marker_id"], row["runtime_id"])

                                                 

        assert row["cbid"] == 211

        evt = functions_map[row["marker_id"]]

        evt.append_kernel(

            row["kernel_name"], 0, row["kernel_end"] - row["kernel_start"]

        )



    functions.sort(key=lambda evt: evt.time_range.start)

    return functions





class KinetoStepTracker:

    



    _current_step = 0

    _step_dict: dict[str, int] = defaultdict(int)



    @classmethod

    def init_step_count(cls, requester: str):

        

        cls._step_dict[requester] = cls._current_step



    @classmethod

    def erase_step_count(cls, requester: str) -> bool:

        

        return cls._step_dict.pop(requester, None) is not None



    @classmethod

    def increment_step(cls, requester: str) -> int:

        

        if requester not in cls._step_dict:

            cls.init_step_count(requester)

        cls._step_dict[requester] += 1



        new_step = max(cls._step_dict.values())

        if new_step > cls._current_step:

            delta = new_step - cls._current_step

            if delta > 1:

                warn(

                    "Profiler step count has increased more than 1 - "

                    f"current_step = {cls._current_step} step dict =  {cls._step_dict}"

                )

            for _ in range(0, delta):

                _kineto_step()

            cls._current_step = new_step

        return cls._current_step



    @classmethod

    def current_step(cls) -> int:

        

        return cls._current_step

