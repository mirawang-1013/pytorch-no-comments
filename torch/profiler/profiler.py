                          

import gzip

import json

import os

import shutil

import tempfile

from abc import ABC, abstractmethod

from collections.abc import Iterable

from enum import Enum

from functools import partial

from typing import Any, Callable, Optional

from typing_extensions import Self

from warnings import warn



import torch

import torch.autograd.profiler as prof

from torch._C import _get_privateuse1_backend_name

from torch._C._profiler import (

    _add_execution_trace_observer,

    _disable_execution_trace_observer,

    _enable_execution_trace_observer,

    _ExperimentalConfig,

    _remove_execution_trace_observer,

)

from torch._environment import is_fbcode

from torch._utils_internal import profiler_allow_cudagraph_cupti_lazy_reinit_cuda12

from torch.autograd import kineto_available, ProfilerActivity

from torch.profiler._memory_profiler import MemoryProfile, MemoryProfileTimeline





__all__ = [

    "supported_activities",

    "ProfilerAction",

    "schedule",

    "tensorboard_trace_handler",

    "profile",

    "ExecutionTraceObserver",

]

PROFILER_STEP_NAME = "ProfilerStep"





class _NumpyEncoder(json.JSONEncoder):

    



    def default(self, obj):

        

        try:

            import numpy as np

        except ImportError:

            return json.JSONEncoder.default(self, obj)

        if isinstance(obj, np.integer):

            return int(obj)

        elif isinstance(obj, np.floating):

            return float(obj)

        elif isinstance(obj, np.ndarray):

            return obj.tolist()

        else:

            return json.JSONEncoder.default(self, obj)





def supported_activities():

    

    return torch.autograd._supported_activities()





class _ITraceObserver(ABC):

    



    @abstractmethod

    def start(self):

        pass



    @abstractmethod

    def stop(self):

        pass



    @abstractmethod

    def cleanup(self):

        pass





class _KinetoProfile:

    



    def __init__(

        self,

        *,

        activities: Optional[Iterable[ProfilerActivity]] = None,

        record_shapes: bool = False,

        profile_memory: bool = False,

        with_stack: bool = False,

        with_flops: bool = False,

        with_modules: bool = False,

        experimental_config: Optional[_ExperimentalConfig] = None,

        execution_trace_observer: Optional[_ITraceObserver] = None,

        acc_events: bool = False,

        custom_trace_id_callback: Optional[Callable[[], str]] = None,

    ) -> None:

        self.activities = set(activities) if activities else supported_activities()

        self.record_shapes = record_shapes

        self.with_flops = with_flops

        self.profile_memory = profile_memory

        self.with_stack = with_stack

        self.with_modules = with_modules

        self.experimental_config = experimental_config

        self.execution_trace_observer = execution_trace_observer

        self.acc_events = acc_events

        self.custom_trace_id_callback = custom_trace_id_callback

        self.profiler: Optional[prof.profile] = None

        self.has_cudagraphs = False

        self.mem_tl: Optional[MemoryProfileTimeline] = None

        self.use_device = None

        if ProfilerActivity.CUDA in self.activities:

            self.use_device = "cuda"

        elif ProfilerActivity.XPU in self.activities:

            self.use_device = "xpu"

        elif ProfilerActivity.MTIA in self.activities:

            self.use_device = "mtia"

        elif ProfilerActivity.HPU in self.activities:

            self.use_device = "hpu"

        elif ProfilerActivity.PrivateUse1 in self.activities:

            self.use_device = _get_privateuse1_backend_name()



                                                          

        self.preset_metadata: dict[str, str] = {}



    def start(self) -> None:

        self.prepare_trace()

        self.start_trace()



    def stop(self) -> None:

        self.stop_trace()



    def prepare_trace(self) -> None:

        if hasattr(torch, "_inductor"):

            import torch._inductor.config as inductor_config



            self.has_cudagraphs = inductor_config.triton.cudagraphs

        if (self.profiler is None) or (not self.acc_events):

            self.profiler = prof.profile(

                use_cpu=(ProfilerActivity.CPU in self.activities),

                use_device=self.use_device,

                record_shapes=self.record_shapes,

                with_flops=self.with_flops,

                profile_memory=self.profile_memory,

                with_stack=self.with_stack,

                with_modules=self.with_modules,

                use_kineto=True,

                experimental_config=self.experimental_config,

                acc_events=self.acc_events,

                custom_trace_id_callback=self.custom_trace_id_callback,

            )

        self.profiler._prepare_trace()



    def start_trace(self) -> None:

        if self.execution_trace_observer:

            self.execution_trace_observer.start()

        assert self.profiler is not None

        self.profiler._start_trace()



        if self.profile_memory:

            self.add_metadata_json("profile_memory", "1")

        if self.with_stack:

            self.add_metadata_json("with_stack", "1")

        if self.record_shapes:

            self.add_metadata_json("record_shapes", "1")

        if self.with_modules:

            self.add_metadata_json("with_modules", "1")

        if self.with_flops:

            self.add_metadata_json("with_flops", "1")



        if kineto_available():

            dist_info = self._get_distributed_info()

            if dist_info:

                self.add_metadata_json(

                    "distributedInfo", json.dumps(dist_info, cls=_NumpyEncoder)

                )



            cuda_version = None

            if hasattr(torch, "version"):

                from torch.torch_version import TorchVersion



                cuda_version = TorchVersion(getattr(torch.version, "cuda", "0.0"))



            if self.has_cudagraphs and (

                (cuda_version and cuda_version < "12.6")

                or not profiler_allow_cudagraph_cupti_lazy_reinit_cuda12()

            ):

                os.environ["DISABLE_CUPTI_LAZY_REINIT"] = "1"

                self.add_metadata_json("DISABLE_CUPTI_LAZY_REINIT", "1")

                                                                           

                                                                                 

                                                                                     

                                                                             

                os.environ["TEARDOWN_CUPTI"] = "0"



                                                          

            for k, v in self.preset_metadata.items():

                self.add_metadata_json(k, v)



    def stop_trace(self) -> None:

        if self.execution_trace_observer:

            self.execution_trace_observer.stop()

        assert self.profiler is not None

        self.profiler.__exit__(None, None, None)



    def export_chrome_trace(self, path: str):

        

        assert self.profiler

        if path.endswith(".gz"):

            fp = tempfile.NamedTemporaryFile("w+b", suffix=".json", delete=False)

            fp.close()

            retvalue = self.profiler.export_chrome_trace(fp.name)

            with open(fp.name, "rb") as fin:

                with gzip.open(path, "wb") as fout:

                    fout.writelines(fin)

            os.remove(fp.name)

            return retvalue

        else:

            return self.profiler.export_chrome_trace(path)



    def export_stacks(self, path: str, metric: str = "self_cpu_time_total"):

        

        assert self.profiler

        return self.profiler.export_stacks(path, metric)



    def toggle_collection_dynamic(

        self, enable: bool, activities: Iterable[ProfilerActivity]

    ) -> None:

        

        if not self.profiler:

            return

        self.profiler.toggle_collection_dynamic(enable, activities)



    def key_averages(

        self,

        group_by_input_shape: bool = False,

        group_by_stack_n: int = 0,

        group_by_overload_name: bool = False,

    ):

        

        assert self.profiler

        return self.profiler.key_averages(

            group_by_input_shape, group_by_stack_n, group_by_overload_name

        )



    def events(self):

        

        assert self.profiler

        return self.profiler.function_events



    def add_metadata(self, key: str, value: str) -> None:

        

        wrapped_value = '"' + value.replace('"', '\\"') + '"'

        torch.autograd._add_metadata_json(key, wrapped_value)



    def add_metadata_json(self, key: str, value: str) -> None:

        

        torch.autograd._add_metadata_json(key, value)



    def preset_metadata_json(self, key: str, value: str) -> None:

        

        self.preset_metadata[key] = value



    def _get_distributed_info(self):

        import torch.distributed as dist



        if not dist.is_available() or not dist.is_initialized():

            return None



        backend = dist.get_backend()

        dist_info = {

            "backend": backend,

            "rank": dist.get_rank(),

            "world_size": dist.get_world_size(),

            "pg_count": dist.get_pg_count(),

            "pg_config": dist.distributed_c10d._get_all_pg_configs(),

        }

        if backend == "nccl":

            nccl_version = torch.cuda.nccl.version()

            dist_info["nccl_version"] = ".".join(str(v) for v in nccl_version)

        return dist_info



    def _memory_profile(self) -> MemoryProfile:

        required = ("record_shapes", "profile_memory", "with_stack")

        missing = [f"{i}=True" for i in required if not getattr(self, i)]

        if missing:

            raise ValueError(f"{', '.join(missing)} required for memory profiling.")



        assert self.profiler is not None and self.profiler.kineto_results is not None

        return MemoryProfile(self.profiler.kineto_results)



    def export_memory_timeline(self, path: str, device: Optional[str] = None) -> None:

        

                                                         

        if device is None:

            if self.use_device and self.use_device != "cuda":

                device = self.use_device + ":0"

            else:

                device = "cuda:0" if torch.cuda.is_available() else "cpu"



                                                 

        self.mem_tl = MemoryProfileTimeline(self._memory_profile())



                                                                         

                                                             

        if path.endswith(".html"):

            self.mem_tl.export_memory_timeline_html(path, device)

        elif path.endswith(".gz"):

            fp = tempfile.NamedTemporaryFile("w+t", suffix=".json", delete=False)

            fp.close()

            if path.endswith("raw.json.gz"):

                self.mem_tl.export_memory_timeline_raw(fp.name, device)

            else:

                self.mem_tl.export_memory_timeline(fp.name, device)

            with open(fp.name) as fin:

                with gzip.open(path, "wt") as fout:

                    fout.writelines(fin)

            os.remove(fp.name)

        else:

            self.mem_tl.export_memory_timeline(path, device)





class ProfilerAction(Enum):

    



    NONE = 0

    WARMUP = 1

    RECORD = 2

    RECORD_AND_SAVE = 3





def schedule(

    *,

    wait: int,

    warmup: int,

    active: int,

    repeat: int = 0,

    skip_first: int = 0,

    skip_first_wait: int = 0,

) -> Callable:

    



    def schedule_fn(step: int) -> ProfilerAction:

        assert step >= 0

        if step < skip_first:

            return ProfilerAction.NONE

        else:

            step -= skip_first

                                                                                                                  

        if skip_first_wait != 0:

            step += wait

        num_steps = wait + warmup + active

        if repeat > 0 and step / num_steps >= repeat:

            return ProfilerAction.NONE

        mod_step = step % num_steps

        if mod_step < wait:

            return ProfilerAction.NONE

        elif mod_step < wait + warmup:

            return ProfilerAction.WARMUP

        else:

            return (

                ProfilerAction.RECORD

                if mod_step < num_steps - 1

                else ProfilerAction.RECORD_AND_SAVE

            )



    assert (

        wait >= 0 and warmup >= 0 and active > 0 and repeat >= 0 and skip_first >= 0

    ), "Invalid profiler schedule arguments"

    if warmup == 0:

        warn("Profiler won't be using warmup, this can skew profiler results")

    return schedule_fn





def _default_schedule_fn(_: int) -> ProfilerAction:

    

    return ProfilerAction.RECORD





def tensorboard_trace_handler(

    dir_name: str, worker_name: Optional[str] = None, use_gzip: bool = False

):

    

    import os

    import socket

    import time



    def handler_fn(prof) -> None:

        nonlocal worker_name

        if not os.path.isdir(dir_name):

            try:

                os.makedirs(dir_name, exist_ok=True)

            except Exception as e:

                raise RuntimeError("Can't create directory: " + dir_name) from e

        if not worker_name:

            worker_name = f"{socket.gethostname()}_{os.getpid()}"

                                                                            

        file_name = f"{worker_name}.{time.time_ns()}.pt.trace.json"

        if use_gzip:

            file_name = file_name + ".gz"

        prof.export_chrome_trace(os.path.join(dir_name, file_name))



    return handler_fn





class profile(_KinetoProfile):

    



    def __init__(

        self,

        *,

        activities: Optional[Iterable[ProfilerActivity]] = None,

        schedule: Optional[Callable[[int], ProfilerAction]] = None,

        on_trace_ready: Optional[Callable[..., Any]] = None,

        record_shapes: bool = False,

        profile_memory: bool = False,

        with_stack: bool = False,

        with_flops: bool = False,

        with_modules: bool = False,

        experimental_config: Optional[_ExperimentalConfig] = None,

        execution_trace_observer: Optional[_ITraceObserver] = None,

        acc_events: bool = False,

                     

        use_cuda: Optional[bool] = None,

        custom_trace_id_callback: Optional[Callable[[], str]] = None,

    ) -> None:

        activities_set = set(activities) if activities else supported_activities()

        if use_cuda is not None:

            warn(

                "`use_cuda` is deprecated, use `activities` argument instead",

                FutureWarning,

                stacklevel=2,

            )

            if use_cuda:

                activities_set.add(ProfilerActivity.CUDA)

            elif ProfilerActivity.CUDA in activities_set:

                activities_set.remove(ProfilerActivity.CUDA)

        assert len(activities_set) > 0, "No valid profiler activities found"



        super().__init__(

            activities=activities,

            record_shapes=record_shapes,

            profile_memory=profile_memory,

            with_stack=with_stack,

            with_flops=with_flops,

            with_modules=with_modules,

            experimental_config=experimental_config,

            execution_trace_observer=execution_trace_observer

            if execution_trace_observer

            else ExecutionTraceObserver.build_execution_trace_obs_from_env(),

            acc_events=acc_events,

            custom_trace_id_callback=custom_trace_id_callback,

        )



        if schedule:

            self.schedule = schedule

                                                            

            self.record_steps = True

        else:

            self.schedule = _default_schedule_fn

            self.record_steps = False

        self.on_trace_ready = on_trace_ready

        self.step_num = 0

        self.current_action = self.schedule(self.step_num)

        self.step_rec_fn: Optional[prof.record_function] = None



        self.action_map: dict[

            tuple[ProfilerAction, Optional[ProfilerAction]], list[Any]

        ] = {

                                                                                                         

            (ProfilerAction.NONE, ProfilerAction.NONE): [],

            (ProfilerAction.NONE, ProfilerAction.WARMUP): [self.prepare_trace],

            (ProfilerAction.NONE, ProfilerAction.RECORD): [

                self.prepare_trace,

                self.start_trace,

            ],

            (ProfilerAction.NONE, ProfilerAction.RECORD_AND_SAVE): [

                self.prepare_trace,

                self.start_trace,

            ],

            (ProfilerAction.WARMUP, ProfilerAction.NONE): [

                partial(warn, "Incorrect schedule: WARMUP followed by NONE"),

                self.start_trace,

                self.stop_trace,

            ],

            (ProfilerAction.WARMUP, ProfilerAction.WARMUP): [],

            (ProfilerAction.WARMUP, ProfilerAction.RECORD): [self.start_trace],

            (ProfilerAction.WARMUP, ProfilerAction.RECORD_AND_SAVE): [self.start_trace],

            (ProfilerAction.RECORD, ProfilerAction.NONE): [

                partial(warn, "Incorrect schedule: RECORD followed by NONE"),

                self.stop_trace,

            ],

            (ProfilerAction.RECORD, ProfilerAction.WARMUP): [

                partial(warn, "Incorrect schedule: RECORD followed by WARMUP"),

                self.stop_trace,

            ],

            (ProfilerAction.RECORD, ProfilerAction.RECORD): [],

            (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE): [],

            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.NONE): [

                self.stop_trace,

                self._trace_ready,

            ],

            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.WARMUP): [

                self.stop_trace,

                self._trace_ready,

                self.prepare_trace,

            ],

            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.RECORD): [

                self.stop_trace,

                self._trace_ready,

                self.prepare_trace,

                self.start_trace,

            ],

            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.RECORD_AND_SAVE): [

                self.stop_trace,

                self._trace_ready,

                self.prepare_trace,

                self.start_trace,

            ],

                                  

            (ProfilerAction.WARMUP, None): [self.start_trace, self.stop_trace],

            (ProfilerAction.RECORD, None): [self.stop_trace, self._trace_ready],

            (ProfilerAction.RECORD_AND_SAVE, None): [

                self.stop_trace,

                self._trace_ready,

            ],

        }

                                                                       

                   

        prof.KinetoStepTracker.init_step_count(PROFILER_STEP_NAME)



    def __enter__(self):

        self.start()

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        self.stop()

        prof.KinetoStepTracker.erase_step_count(PROFILER_STEP_NAME)

        if self.execution_trace_observer:

            self.execution_trace_observer.cleanup()



    def start(self) -> None:

        self._transit_action(ProfilerAction.NONE, self.current_action)

        if self.record_steps:

            self.step_rec_fn = prof.record_function(

                "ProfilerStep#" + str(self.step_num)

            )

            self.step_rec_fn.__enter__()



    def stop(self) -> None:

        if self.record_steps and self.step_rec_fn:

            self.step_rec_fn.__exit__(None, None, None)

        self._transit_action(self.current_action, None)



    def step(self) -> None:

        

        if self.record_steps and self.step_rec_fn:

            self.step_rec_fn.__exit__(None, None, None)

        prev_action = self.current_action

        self.step_num += 1

        self.current_action = self.schedule(self.step_num)



        self._transit_action(prev_action, self.current_action)

        if os.environ.get("KINETO_USE_DAEMON", "") or (

            is_fbcode() and os.environ.get("KINETO_FORCE_STEP_HOOK", "")

        ):

            prof.KinetoStepTracker.increment_step(PROFILER_STEP_NAME)



        if self.record_steps:

            self.step_rec_fn = prof.record_function(

                "ProfilerStep#" + str(self.step_num)

            )

            self.step_rec_fn.__enter__()



    def set_custom_trace_id_callback(self, callback) -> None:

        

        self.custom_trace_id_callback = callback



    def get_trace_id(self):

        

        if self.profiler is None:

            return None

        return self.profiler.trace_id



    def _trace_ready(self) -> None:

        if self.on_trace_ready:

            self.on_trace_ready(self)



    def _transit_action(self, prev_action, current_action) -> None:

        action_list = self.action_map.get((prev_action, current_action))

        if action_list:

            for action in action_list:

                action()



    def _stats(self) -> Optional[prof._ProfilerStats]:

        if self.profiler is None:

            return None

        return self.profiler._stats





class ExecutionTraceObserver(_ITraceObserver):

    



    def __init__(self) -> None:

        

        self._registered = False

        self._execution_trace_running = False

        self.extra_resources_collection = False

        self.resources_dir: str = ""

        self.output_file_path: str = ""

        self.output_file_path_observer: str = ""



    def __del__(self) -> None:

        

        self.unregister_callback()



    @staticmethod

    def build_execution_trace_obs_from_env() -> Optional["ExecutionTraceObserver"]:

        

        if os.environ.get("ENABLE_PYTORCH_EXECUTION_TRACE", "0") == "1":

            try:

                fp = tempfile.NamedTemporaryFile("w+t", suffix=".et.json", delete=False)

            except Exception as e:

                warn(

                    f"Execution trace will not be recorded. Exception on creating default temporary file: {e}"

                )

                return None

            fp.close()

            et = ExecutionTraceObserver()

            et.register_callback(fp.name)

                                                                                   

            if os.environ.get("ENABLE_PYTORCH_EXECUTION_TRACE_EXTRAS", "0") == "1":

                et.set_extra_resource_collection(True)

            else:

                et.set_extra_resource_collection(False)

            return et

        return None



    def set_extra_resource_collection(self, val) -> None:

        

        self.extra_resources_collection = val

        if self.extra_resources_collection:

            self.get_resources_dir(can_create=True)

        return



    def register_callback(self, output_file_path: str) -> Self:

        



        def get_temp_uncompressed_file() -> str:

            fp = tempfile.NamedTemporaryFile("w+b", suffix=".json", delete=False)

            fp.close()

            return fp.name



        if not self._registered:

            self.output_file_path = output_file_path

            if output_file_path.endswith(".gz"):

                output_file_path = get_temp_uncompressed_file()

            self.output_file_path_observer = output_file_path

            self._registered = _add_execution_trace_observer(output_file_path)

        return self



    def get_resources_dir(self, can_create=False) -> Optional[str]:

        

        if not self.extra_resources_collection:

            return None

        if self.resources_dir:

                             

            return self.resources_dir

        generated_path = ExecutionTraceObserver.get_resources_dir_for_et_path(

            self.output_file_path, create_dir=can_create

        )

        if not generated_path:

                                                        

            return None

        self.resources_dir = generated_path

        return self.resources_dir



    @staticmethod

    def get_resources_dir_for_et_path(

        trace_path, create_dir: bool = False

    ) -> Optional[str]:

        work_dir, file_name = os.path.split(trace_path)

        resource_dir = os.path.join(

            work_dir, os.path.splitext(file_name)[0] + "_resources"

        )

        if not os.path.exists(resource_dir):

            if create_dir:

                try:

                    os.mkdir(resource_dir)

                except Exception:

                    warn(f"Execution trace exception when creating {resource_dir}")

                    return None

            else:

                return None

        return resource_dir



    def unregister_callback(self) -> None:

        



        def _save_triton_kernels() -> None:

            try:

                resource_dir = self.get_resources_dir()

            except Exception as e:

                warn(

                    f"Execution trace exception when generating resource directory: {e}"

                )

                return

            if not resource_dir:

                return



                                                             

            from torch._inductor.codecache import PyCodeCache as PyCodeCache



            kernel_files = [

                v.__file__

                for v in PyCodeCache.modules

                if getattr(v, "__file__", None) is not None

            ]



            for kernel_file in kernel_files:

                if kernel_file is None:

                    continue

                name = os.path.basename(kernel_file)

                dst = os.path.join(resource_dir, name)

                shutil.copyfile(kernel_file, dst)



        def _save_gz_file(uncompressed_file: str, output_file: str) -> None:

            print(f"Execution Trace: compressing {uncompressed_file} to {output_file}")

            with open(uncompressed_file, "rb") as fin:

                with gzip.open(output_file, "wb") as fout:

                    fout.writelines(fin)

            os.remove(uncompressed_file)



        if self._registered:

            self.stop()



            try:

                _save_triton_kernels()

            except Exception as e:

                warn(f"Execution trace failed to save kernels: {e}")



            _remove_execution_trace_observer()

            if self.output_file_path.endswith("gz"):

                _save_gz_file(self.output_file_path_observer, self.output_file_path)



            self._registered = False



    @property

    def is_registered(self):

        

        return self._registered



    def is_running(self):

        

        return self._execution_trace_running



    def start(self) -> None:

        

        if self._registered and not self._execution_trace_running:

            _enable_execution_trace_observer()

            self._execution_trace_running = True

            self._record_pg_config()



    def stop(self) -> None:

        

        if self._execution_trace_running:

            _disable_execution_trace_observer()

            self._execution_trace_running = False



    def cleanup(self) -> None:

        

        self.unregister_callback()



    def get_output_file_path(self) -> Optional[str]:

        

        if self.output_file_path:

            return self.output_file_path

        else:

            return None



    def _record_pg_config(self) -> None:

                                                          

                                   

        if (

            self.is_registered

            and torch.distributed.is_available()

            and torch.distributed.is_initialized()

        ):

            pg_config_info = torch.distributed.distributed_c10d._world.pg_config_info

            torch.autograd._record_function_with_args_enter(

                "## process_group:init ##",

                json.dumps(pg_config_info, cls=_NumpyEncoder),

            )

