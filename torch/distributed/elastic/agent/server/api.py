                     



                                                  

                      

 

                                                                       

                                                         



import abc

import json

import os

import signal

import socket

import time

import traceback

import warnings

from collections import defaultdict

from contextlib import contextmanager

from dataclasses import dataclass, field

from enum import Enum

from typing import Any, Callable, Optional, Union



import torch.distributed.elastic.rendezvous as rdzv

import torch.distributed.elastic.utils.store as store_util

from torch.distributed.elastic.events import Event, EventSource, record

from torch.distributed.elastic.metrics import prof, put_metric

from torch.distributed.elastic.multiprocessing import ProcessFailure, SignalException

from torch.distributed.elastic.rendezvous import RendezvousGracefulExitError

from torch.distributed.elastic.utils.logging import get_logger

from torch.numa.binding import NumaOptions





__all__ = [

    "WorkerSpec",

    "Worker",

    "WorkerState",

    "WorkerGroup",

    "RunResult",

    "ElasticAgent",

    "SimpleElasticAgent",

]

_TERMINAL_STATE_SYNC_ID = "torchelastic/agent/terminal_state"



DEFAULT_ROLE = "default"

logger = get_logger(__name__)





@dataclass

class WorkerSpec:

    



    role: str

    local_world_size: int

    rdzv_handler: rdzv.RendezvousHandler

    fn: Optional[Callable] = None

                                                   

    entrypoint: Union[Callable, str, None] = None

    args: tuple = ()

    max_restarts: int = 3

    monitor_interval: float = 0.1

    master_port: Optional[int] = None

    master_addr: Optional[str] = None

    local_addr: Optional[str] = None

    event_log_handler: str = "null"

    numa_options: Optional[NumaOptions] = None



    def __post_init__(self):

        assert self.local_world_size > 0

        assert self.monitor_interval > 0



        if self.fn:

            warnings.warn(

                "WorkerSpec.fn will be deprecated,"

                " please use WorkerSpec.entrypoint instead",

                category=DeprecationWarning,

            )

            self.entrypoint = self.fn

        assert self.entrypoint



    def get_entrypoint_name(self):

        

        if isinstance(self.entrypoint, str):

            return os.path.basename(self.entrypoint)

        else:

            assert self.entrypoint is not None

            return self.entrypoint.__qualname__





class Worker:

    



    __slots__ = [

        "id",

        "local_rank",

        "global_rank",

        "role_rank",

        "world_size",

        "role_world_size",

    ]



    def __init__(

        self,

        local_rank: int,

        global_rank: int = -1,

        role_rank: int = -1,

        world_size: int = -1,

        role_world_size: int = -1,

    ):

                                           

        self.id: Any = None



                                                                             

                                         

        self.local_rank: int = local_rank



                                                                    

                                          

                                                           

        self.global_rank: int = global_rank



                                                                      

                                          

                                                         

        self.role_rank: int = role_rank



                                                               

                                                          

        self.world_size: int = world_size



                                                                             

                                                               

        self.role_world_size: int = role_world_size



    def __str__(self):

        return (

            f"local_rank={self.local_rank},global_rank={self.global_rank}"

            f",role_rank={self.role_rank},world_size={self.world_size}"

            f",role_world_size={self.role_world_size}"

        )



    def __repr__(self):

        return str(self)





class WorkerState(str, Enum):

    



    UNKNOWN = "UNKNOWN"

    INIT = "INIT"

    HEALTHY = "HEALTHY"

    UNHEALTHY = "UNHEALTHY"

    STOPPED = "STOPPED"

    SUCCEEDED = "SUCCEEDED"

    FAILED = "FAILED"



    @staticmethod

    def is_running(state: "WorkerState") -> bool:

        

        return state in {WorkerState.HEALTHY, WorkerState.UNHEALTHY}





class WorkerGroup:

    



    __slots__ = [

        "spec",

        "workers",

        "store",

        "group_rank",

        "group_world_size",

        "state",

        "master_addr",

        "master_port",

    ]



    def __init__(self, spec: WorkerSpec):

        self.spec = spec

        self.workers = [Worker(local_rank=i) for i in range(self.spec.local_world_size)]



                             

        self.store = None

        self.group_rank = None

        self.group_world_size = None

        self.master_addr = None

        self.master_port = None



        self.state = WorkerState.INIT





class _RoleInstanceInfo:

    



    __slots__ = ["role", "rank", "local_world_size"]



    def __init__(self, role: str, rank: int, local_world_size: int):

        

        self.role = role

        self.rank = rank

        self.local_world_size = local_world_size



    def serialize(self) -> bytes:

        dict_data = {

            "role": self.role,

            "rank": self.rank,

            "local_world_size": self.local_world_size,

        }

        return json.dumps(dict_data).encode(encoding="UTF-8")



    @staticmethod

    def deserialize(data: bytes):

        dict_data = json.loads(data.decode(encoding="UTF-8"))

        return _RoleInstanceInfo(

            dict_data["role"], dict_data["rank"], dict_data["local_world_size"]

        )



    @staticmethod

    def compare(obj1, obj2) -> int:

        if obj1.role == obj2.role:

            return obj1.rank - obj2.rank

        elif obj1.role > obj2.role:

            return 1

        else:

            return -1



    @staticmethod

    def find_role_boundaries(roles_infos: list, role: str) -> tuple[int, int]:

        start_idx, end_idx = -1, -1

        for idx, role_info in enumerate(roles_infos):

            if role_info.role == role:

                if start_idx == -1:

                    start_idx = idx

                end_idx = idx

        return (start_idx, end_idx)





@dataclass

class RunResult:

    



    state: WorkerState

    return_values: dict[int, Any] = field(default_factory=dict)

    failures: dict[int, ProcessFailure] = field(default_factory=dict)



    def is_failed(self) -> bool:

        return self.state == WorkerState.FAILED





def _get_fq_hostname() -> str:

    return socket.getfqdn(socket.gethostname())





class ElasticAgent(abc.ABC):

    



    @abc.abstractmethod

    def run(self, role: str = DEFAULT_ROLE) -> RunResult:

        

        raise NotImplementedError



    @abc.abstractmethod

    def get_worker_group(self, role: str = DEFAULT_ROLE) -> WorkerGroup:

        

        raise NotImplementedError





class SimpleElasticAgent(ElasticAgent):

    



    def __init__(self, spec: WorkerSpec, exit_barrier_timeout: float = 300):

        self._worker_group = WorkerGroup(spec)

        self._remaining_restarts = self._worker_group.spec.max_restarts

        self._store = None

        self._exit_barrier_timeout = exit_barrier_timeout

        self._total_execution_time = 0



    def get_worker_group(self, role: str = DEFAULT_ROLE) -> WorkerGroup:

        return self._worker_group



    @abc.abstractmethod

    def _start_workers(self, worker_group: WorkerGroup) -> dict[int, Any]:

        

        raise NotImplementedError



    @abc.abstractmethod

    def _stop_workers(self, worker_group: WorkerGroup) -> None:

        

        raise NotImplementedError



    @abc.abstractmethod

    def _monitor_workers(self, worker_group: WorkerGroup) -> RunResult:

        

        raise NotImplementedError



    @abc.abstractmethod

    def _shutdown(self, death_sig: signal.Signals = signal.SIGTERM) -> None:

        

        raise NotImplementedError



    @prof

    def _rendezvous(self, worker_group: WorkerGroup) -> None:

        

        spec = worker_group.spec



        with self.record_duration("RENDEZVOUS"):

            rdzv_info = spec.rdzv_handler.next_rendezvous()

        store = rdzv_info.store

        group_rank = rdzv_info.rank

        group_world_size = rdzv_info.world_size



                                                                

                                                                          

        master_addr = spec.master_addr or rdzv_info.bootstrap_store_info.master_addr

        master_port = spec.master_port or rdzv_info.bootstrap_store_info.master_port



        self._store = store



        with self.record_duration("ASSIGN_WORKER_RANKS"):

            workers = self._assign_worker_ranks(

                store, group_rank, group_world_size, spec

            )

        worker_group.workers = workers

        worker_group.store = store

        worker_group.group_rank = group_rank

        worker_group.group_world_size = group_world_size

        worker_group.master_addr = master_addr

        worker_group.master_port = master_port



        restart_count = spec.max_restarts - self._remaining_restarts



        logger.info(

            "[%(role)s] Rendezvous complete for workers. Result:\n"

            "  restart_count=%(restart_count)s\n"

            "  master_addr=%(master_addr)s\n"

            "  master_port=%(master_port)s\n"

            "  group_rank=%(group_rank)s\n"

            "  group_world_size=%(group_world_size)s\n"

            "  local_ranks=%(local_ranks)s\n"

            "  role_ranks=%(role_ranks)s\n"

            "  global_ranks=%(global_ranks)s\n"

            "  role_world_sizes=%(role_world_sizes)s\n"

            "  global_world_sizes=%(global_world_sizes)s\n"

            "  event_log_handler=%(event_log_handler)s\n",

            {

                "role": spec.role,

                "restart_count": restart_count,

                "master_addr": master_addr,

                "master_port": master_port,

                "group_rank": group_rank,

                "group_world_size": group_world_size,

                "local_ranks": [worker.local_rank for worker in workers],

                "role_ranks": [worker.role_rank for worker in workers],

                "global_ranks": [worker.global_rank for worker in workers],

                "role_world_sizes": [worker.role_world_size for worker in workers],

                "global_world_sizes": [worker.world_size for worker in workers],

                "event_log_handler": spec.event_log_handler,

            },

        )



                                                                          

                                                

    @prof

    def _assign_worker_ranks(

        self, store, group_rank: int, group_world_size: int, spec: WorkerSpec

    ) -> list[Worker]:

        



        if os.environ.get("TORCH_ELASTIC_WORKER_IDENTICAL", "0") == "1":

            global_world_size = group_world_size * spec.local_world_size

            base_global_rank = group_rank * spec.local_world_size

            base_role_rank = base_global_rank

            role_world_size = global_world_size

        else:

            ROLE_INFO_PREFIX = "torchelastic/role_info/"

            ASSIGNED_RANKS_PREFIX = "torchelastic/assigned_ranks/"



            agent_role_info = _RoleInstanceInfo(

                spec.role, group_rank, spec.local_world_size

            )

            store.set(f"{ROLE_INFO_PREFIX}{group_rank}", agent_role_info.serialize())



                                                                                                                         

            if group_rank == 0:

                role_infos_bytes = store.multi_get(

                    [f"torchelastic/role_info/{i}" for i in range(group_world_size)]

                )

                role_infos = [

                    _RoleInstanceInfo.deserialize(info_bytes)

                    for info_bytes in role_infos_bytes

                ]



                role_sizes = defaultdict(lambda: 0)

                global_size = 0

                for role_info in role_infos:

                    role_sizes[role_info.role] += role_info.local_world_size

                    global_size += role_info.local_world_size



                base_global_rank = 0

                role_ranks = defaultdict(lambda: 0)



                keys = []

                values = []

                for i, role_info in enumerate(role_infos):

                    keys.append(f"{ASSIGNED_RANKS_PREFIX}{i}")

                    values.append(

                        json.dumps(

                            [

                                base_global_rank,

                                global_size,

                                role_ranks[role_info.role],

                                role_sizes[role_info.role],

                            ]

                        )

                    )



                    base_global_rank += role_info.local_world_size

                    role_ranks[role_info.role] += role_info.local_world_size



                store.multi_set(keys, values)



                                                                      

            (

                base_global_rank,

                global_world_size,

                base_role_rank,

                role_world_size,

            ) = json.loads(store.get(f"{ASSIGNED_RANKS_PREFIX}{group_rank}"))



        workers = []

        for local_rank in range(spec.local_world_size):

            worker = Worker(

                local_rank=local_rank,

                global_rank=base_global_rank + local_rank,

                role_rank=base_role_rank + local_rank,

                world_size=global_world_size,

                role_world_size=role_world_size,

            )

            workers.append(worker)

        return workers



                                                                          

                                                

    @prof

    def _initialize_workers(self, worker_group: WorkerGroup) -> None:

        

        role = worker_group.spec.role

        logger.info("[%s] Rendezvous'ing worker group", role)



                                                                           

                                                                              

                                                                       

                                                                               

        self._rendezvous(worker_group)



        logger.info("[%s] Starting worker group", role)

        worker_ids = self._start_workers(worker_group)

        for local_rank, w_id in worker_ids.items():

            worker = worker_group.workers[local_rank]

            worker.id = w_id

            record(

                self._construct_event("START", EventSource.WORKER, worker),

                worker_group.spec.event_log_handler,

            )



        worker_group.state = WorkerState.HEALTHY



                                                                          

                                                

    @prof

    def _restart_workers(self, worker_group: WorkerGroup) -> None:

        

        role = worker_group.spec.role

        logger.info("[%s] Stopping worker group", role)

        self._stop_workers(worker_group)

        worker_group.state = WorkerState.STOPPED

        self._initialize_workers(worker_group)



                                                                          

                                                

    @prof

    def run(self, role: str = DEFAULT_ROLE) -> RunResult:

        start_time = time.monotonic()

        shutdown_called: bool = False

        try:

            result = self._invoke_run(role)

            self._total_execution_time = int(time.monotonic() - start_time)

            self._record_metrics(result)

            self._record_worker_events(result)

            return result

        except RendezvousGracefulExitError as e:

            logger.info("Rendezvous gracefully exited: %s", e)

        except SignalException as e:

            logger.warning("Received %s death signal, shutting down workers", e.sigval)

            self._shutdown(e.sigval)

            shutdown_called = True

            raise

        finally:

            if not shutdown_called:

                self._shutdown()

                                                                                     

            self._total_execution_time = int(time.monotonic() - start_time)



    def get_event_failed(self) -> Event:

        return self._construct_event(

            state="FAILED",

            source=EventSource.AGENT,

            raw_error=traceback.format_exc(),

        )



    def get_event_succeeded(self) -> Event:

        return self._construct_event(

            state="SUCCEEDED",

            source=EventSource.AGENT,

        )



    def _record_worker_events(self, result: RunResult) -> None:

        for worker in self._worker_group.workers:

            failure = result.failures.get(worker.global_rank)

            state: str = self._get_worker_state(worker, result)

            raw_error = json.dumps(failure.error_file_data) if failure else None

            record(

                self._construct_event(state, EventSource.WORKER, worker, raw_error),

                self._worker_group.spec.event_log_handler,

            )



    def _get_worker_state(self, worker: Worker, result: RunResult) -> str:

        failure = result.failures.get(worker.global_rank)

        if result.state in {WorkerState.UNHEALTHY, WorkerState.FAILED} and not failure:

                                                                                    

            return "TERMINATED"

        elif failure or worker.global_rank in result.return_values:

            return result.state.value

        else:

            raise ValueError(f"Unknown worker: {worker.global_rank}")



    @contextmanager

    def record_duration(self, state: str):

        start_time = time.perf_counter()

        try:

            yield

        finally:

            end_time = time.perf_counter()

            duration_ms = (end_time - start_time) * 1000

            record(

                self._construct_event(

                    state=state, source=EventSource.AGENT, duration_ms=duration_ms

                ),

                self._worker_group.spec.event_log_handler,

            )



    def _construct_event(

        self,

        state: str,

        source: EventSource,

        worker: Optional[Worker] = None,

        raw_error: Optional[str] = None,

        duration_ms: Optional[float] = None,

    ) -> Event:

        wg = self._worker_group

        spec = wg.spec

        md = {

            "group_world_size": wg.group_world_size,

            "entry_point": spec.get_entrypoint_name(),

        }

        if worker:

            md["local_rank"] = (worker.local_rank,)

            md["role_rank"] = (worker.role_rank,)

            md["role_world_size"] = (worker.role_world_size,)

            global_rank = worker.global_rank

            worker_id = str(worker.id)

        else:

            global_rank = None

            worker_id = None

        md_str = json.dumps(md)

        metadata = {

            "run_id": spec.rdzv_handler.get_run_id(),

            "global_rank": global_rank,

            "group_rank": wg.group_rank,

            "worker_id": worker_id,

            "role": spec.role,

            "hostname": _get_fq_hostname(),

            "state": state,

            "total_run_time": self._total_execution_time,

            "rdzv_backend": spec.rdzv_handler.get_backend(),

            "raw_error": raw_error,

            "metadata": md_str,

            "agent_restarts": spec.max_restarts - self._remaining_restarts,

            "duration_ms": duration_ms,

        }



        return Event(

            f"torchelastic.worker.status.{state}", source=source, metadata=metadata

        )



    def _record_metrics(self, group_results: RunResult):

        is_failed = group_results.is_failed()

        self._record_flakiness_metric(is_failed)

        spec = self._worker_group.spec

        restarts_happened = self._remaining_restarts != spec.max_restarts

        put_metric(f"workers.{spec.role}.run_total", 1)

        self._record_metric_with_condition(

            "run_success_with_retries", not is_failed and restarts_happened

        )

        self._record_metric_with_condition(

            "run_success_no_retries", not is_failed and not restarts_happened

        )

        self._record_metric_with_condition(

            "run_failed_with_retries", is_failed and restarts_happened

        )

        self._record_metric_with_condition(

            "run_failed_no_retries", is_failed and not restarts_happened

        )



    def _record_metric_with_condition(self, metric_name, condition):

        spec = self._worker_group.spec

        if condition:

            put_metric(f"workers.{spec.role}.{metric_name}", 1)

        else:

            put_metric(f"workers.{spec.role}.{metric_name}", 0)



    def _record_flakiness_metric(self, is_failed: bool = False):

        if is_failed:

            flakiness = 100.0

        else:

            spec = self._worker_group.spec

            flakiness = 100.0 - 100.0 * (self._remaining_restarts + 1) / (

                spec.max_restarts + 1

            )

        spec = self._worker_group.spec



        put_metric(f"workers.{spec.role}.flakiness", int(flakiness))



    def _invoke_run(self, role: str = DEFAULT_ROLE) -> RunResult:

                                                      



        spec = self._worker_group.spec

        role = spec.role



        logger.info(

            "[%s] starting workers for entrypoint: %s", role, spec.get_entrypoint_name()

        )



        self._initialize_workers(self._worker_group)

        monitor_interval = spec.monitor_interval

        rdzv_handler = spec.rdzv_handler



        while True:

            assert self._worker_group.state != WorkerState.INIT

            time.sleep(monitor_interval)

            run_result = self._monitor_workers(self._worker_group)

            state = run_result.state

            self._worker_group.state = state



            put_metric(f"workers.{role}.remaining_restarts", self._remaining_restarts)

            put_metric(f"workers.{role}.{state.name.lower()}", 1)



            if state == WorkerState.SUCCEEDED:

                logger.info(

                    "[%s] worker group successfully finished."

                    " Waiting %s seconds for other agents to finish.",

                    role,

                    self._exit_barrier_timeout,

                )

                self._exit_barrier()

                return run_result

            elif state in {WorkerState.UNHEALTHY, WorkerState.FAILED}:

                if self._remaining_restarts > 0:

                    logger.info(

                        "[%s] Worker group %s. "

                        "%s/%s attempts left;"

                        " will restart worker group",

                        role,

                        state.name,

                        self._remaining_restarts,

                        spec.max_restarts,

                    )

                    self._remaining_restarts -= 1

                    self._restart_workers(self._worker_group)

                else:

                    self._stop_workers(self._worker_group)

                    self._worker_group.state = WorkerState.FAILED

                    return run_result

            elif state == WorkerState.HEALTHY:

                                                            

                num_nodes_waiting = rdzv_handler.num_nodes_waiting()

                group_rank = self._worker_group.group_rank

                if num_nodes_waiting > 0:

                    logger.info(

                        "[%s] Detected %s "

                        "new nodes from group_rank=%s; "

                        "will restart worker group",

                        role,

                        num_nodes_waiting,

                        group_rank,

                    )

                    self._restart_workers(self._worker_group)

            else:

                raise Exception(                

                    f"[{role}] Worker group in {state.name} state"

                )



    def _exit_barrier(self):

        

        logger.info(

            "Local worker group finished (%s). "

            "Waiting %s seconds for other agents to finish",

            self._worker_group.state,

            self._exit_barrier_timeout,

        )

        start = time.time()

        try:

            store_util.barrier(

                store=self._store,

                world_size=self._worker_group.group_world_size,

                key_prefix=_TERMINAL_STATE_SYNC_ID,

                barrier_timeout=self._exit_barrier_timeout,

            )

            logger.info(

                "Done waiting for other agents. Elapsed: %s seconds",

                time.time() - start,

            )

        except SignalException as e:

            logger.warning("Got termination signal: %s", e.sigval)

            raise

        except Exception:

            logger.exception(

                "Error waiting on exit barrier. Elapsed: %s seconds",

                time.time() - start,

            )

