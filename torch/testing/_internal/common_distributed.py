                     



import faulthandler

import itertools

import logging

import multiprocessing

import operator

import os

import queue

import subprocess

import sys

import tempfile

import threading

import time

import traceback

import types

import unittest

from contextlib import contextmanager

from dataclasses import dataclass

from datetime import timedelta

from enum import Enum

from functools import partial, reduce, wraps

from io import StringIO

from typing import Any, Callable, NamedTuple, Optional, Union

from unittest.mock import patch



import torch

import torch._dynamo.test_case

import torch.cuda.nccl

import torch.distributed as c10d

import torch.nn as nn

from torch._C._autograd import DeviceType

from torch._C._distributed_c10d import _SymmetricMemory

from torch._logging._internal import trace_log

from torch.testing._internal.common_utils import (

    FILE_SCHEMA,

    find_free_port,

    IS_SANDCASTLE,

    retry_on_connect_failures,

    skip_but_pass_in_sandcastle,

    skip_but_pass_in_sandcastle_if,

    TEST_CUDA,

    TEST_HPU,

    TEST_WITH_ROCM,

    TEST_WITH_TSAN,

    TEST_XPU,

    TestCase,

)

from torch.testing._internal.distributed.multi_threaded_pg import (

    _install_threaded_pg,

    _uninstall_threaded_pg,

    ProcessLocalGroup,

)





logger = logging.getLogger(__name__)

logger.setLevel(logging.INFO)



ACCELERATOR_DIST_BACKENDS = ["nccl", "xccl", "hccl"]

DDP_RANK_DEVICES = ["cuda", "xpu"]

HAS_ACCELERATOR = TEST_CUDA or TEST_HPU or TEST_XPU





class TestSkip(NamedTuple):

    exit_code: int

    message: str





TEST_SKIPS = {

    "backend_unavailable": TestSkip(

        72, "Skipped because distributed backend is not available."

    ),

    "small_worldsize": TestSkip(73, "Skipped due to small world size."),

    "odd_worldsize": TestSkip(87, "Skipped due to odd world size."),

    "no_cuda": TestSkip(74, "CUDA is not available."),

    "multi-gpu-1": TestSkip(75, "Need at least 1 CUDA device"),

    "multi-gpu-2": TestSkip(77, "Need at least 2 CUDA devices"),

    "multi-gpu-3": TestSkip(80, "Need at least 3 CUDA devices"),

    "multi-gpu-4": TestSkip(81, "Need at least 4 CUDA devices"),

    "multi-gpu-5": TestSkip(82, "Need at least 5 CUDA devices"),

    "multi-gpu-6": TestSkip(83, "Need at least 6 CUDA devices"),

    "multi-gpu-7": TestSkip(84, "Need at least 7 CUDA devices"),

    "multi-gpu-8": TestSkip(85, "Need at least 8 CUDA devices"),

    "nccl": TestSkip(76, "c10d not compiled with NCCL support"),

    "skipIfRocm": TestSkip(78, "Test skipped for ROCm"),

    "no_peer_access": TestSkip(79, "Test skipped because no GPU peer access"),

    "generic": TestSkip(

        86, "Test skipped at subprocess level, look at subprocess log for skip reason"

    ),

    "importerror": TestSkip(88, "Test skipped due to missing import"),

    "no_accelerator": TestSkip(89, "accelerator is not available."),

}





@dataclass

class DistTestCases:

                                                        

    skip_collective = {}

    skip_collective["allgather_coalesced"] = {"nccl", "mpi", "ucc", "xccl"}

    skip_collective["reduce"] = set()

    skip_collective["sendrecv anysource"] = {"nccl", "ucc", "xccl"}

    skip_collective["cpu barrier"] = {"nccl", "ucc", "xccl"}



                                                

    backend_feature = {}

    backend_feature["gpu"] = {"nccl", "gloo", "ucc"}

    backend_feature["cuda"] = {"nccl", "gloo", "ucc"}

    backend_feature["ddp"] = {"nccl", "gloo", "ucc"}

    backend_feature["subgroup"] = {"nccl", "gloo", "ucc"}

    backend_feature["plugin"] = set()

    if TEST_HPU:

        backend_feature["hpu"] = {"hccl"}

    if TEST_XPU:

        backend_feature["xpu"] = {"xccl"}





def requires_ddp_rank(device):

    return device in DDP_RANK_DEVICES





def skip_if_no_gpu(func):

    



    @wraps(func)

    def wrapper(*args, **kwargs):

        if not (TEST_CUDA or TEST_HPU or TEST_XPU):

            sys.exit(TEST_SKIPS["no_cuda"].exit_code)

        world_size = int(os.environ["WORLD_SIZE"])

        if TEST_CUDA and torch.cuda.device_count() < world_size:

            sys.exit(TEST_SKIPS[f"multi-gpu-{world_size}"].exit_code)

        if TEST_HPU and torch.hpu.device_count() < world_size:

            sys.exit(TEST_SKIPS[f"multi-gpu-{world_size}"].exit_code)

        if TEST_XPU and torch.xpu.device_count() < world_size:

            sys.exit(TEST_SKIPS[f"multi-gpu-{world_size}"].exit_code)



        return func(*args, **kwargs)



    return wrapper





                                                                          

                                                                 

                                                                             

                                                                                

                                                                             

                      

def skip_if_small_worldsize(func):

    @wraps(func)

    def wrapper(*args, **kwargs):

        if (os.environ["BACKEND"] != "mpi") and int(os.environ["WORLD_SIZE"]) < 8:

            sys.exit(TEST_SKIPS["small_worldsize"].exit_code)



        return func(*args, **kwargs)



    return wrapper





def skip_if_odd_worldsize(func):

    @wraps(func)

    def wrapper(*args, **kwargs):

        if (os.environ["BACKEND"] != "mpi") and int(os.environ["WORLD_SIZE"]) % 2 == 1:

            sys.exit(TEST_SKIPS["odd_worldsize"].exit_code)



        return func(*args, **kwargs)



    return wrapper





def require_n_gpus_for_nccl_backend(n, backend):

    def decorator(func):

        @wraps(func)

        def wrapper(*args, **kwargs):

            if backend == "nccl" and torch.cuda.device_count() < n:

                sys.exit(TEST_SKIPS[f"multi-gpu-{n}"].exit_code)

            else:

                return func(*args, **kwargs)



        return wrapper



    return decorator





def import_transformers_or_skip():

    def decorator(func):

        @wraps(func)

        def wrapper(*args, **kwargs):

            try:

                from transformers import AutoModelForMaskedLM, BertConfig              



                return func(*args, **kwargs)

            except ImportError:

                sys.exit(TEST_SKIPS["importerror"].exit_code)



        return wrapper



    return decorator





def at_least_x_gpu(x):

    if TEST_CUDA and torch.cuda.device_count() >= x:

        return True

    if TEST_HPU and torch.hpu.device_count() >= x:

        return True

    if TEST_XPU and torch.xpu.device_count() >= x:

        return True

    return False





def skip_if_lt_x_gpu(x):

    def decorator(func):

        @wraps(func)

        def wrapper(*args, **kwargs):

            if torch.cuda.is_available() and torch.cuda.device_count() >= x:

                return func(*args, **kwargs)

            if TEST_HPU and torch.hpu.device_count() >= x:

                return func(*args, **kwargs)

            if TEST_XPU and torch.xpu.device_count() >= x:

                return func(*args, **kwargs)

            sys.exit(TEST_SKIPS[f"multi-gpu-{x}"].exit_code)



        return wrapper



    return decorator





                                                                              

def nccl_skip_if_lt_x_gpu(backend, x):

    def decorator(func):

        @wraps(func)

        def wrapper(*args, **kwargs):

            if backend != "nccl":

                return func(*args, **kwargs)

            if torch.cuda.is_available() and torch.cuda.device_count() >= x:

                return func(*args, **kwargs)

            sys.exit(TEST_SKIPS[f"multi-gpu-{x}"].exit_code)



        return wrapper



    return decorator





def verify_ddp_error_logged(model_DDP, err_substr):

                                                  

    ddp_logging_data = model_DDP._get_ddp_logging_data()

    assert "iteration" in ddp_logging_data

    assert "has_error" in ddp_logging_data

    assert "error" in ddp_logging_data

    logging_err = ddp_logging_data["error"]

                                      

    actual = (

        err_substr

        if err_substr.find("\nException raised from ") == -1

        else err_substr.split("\nException raised from ")[0]

    )

    assert actual in logging_err, (

        f"Did not find expected {actual} in ddp logging data error: {logging_err}"

    )





def with_nccl_blocking_wait(func):

    



    @wraps(func)

    def wrapper(*args, **kwargs):

                                                        

        try:

            cached_nccl_async_error_handling: Union[str, None] = os.environ[

                "TORCH_NCCL_ASYNC_ERROR_HANDLING"

            ]

            del os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"]

        except KeyError:

                                                       

            cached_nccl_async_error_handling = None



                                                          

        try:

            cached_nccl_blocking_wait: Union[str, None] = os.environ[

                "TORCH_NCCL_BLOCKING_WAIT"

            ]

        except KeyError:

            cached_nccl_blocking_wait = None

        finally:

            os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"



        try:

            ret = func(*args, **kwargs)

            return ret

        finally:

                                 

            if cached_nccl_async_error_handling is not None:

                os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = (

                    cached_nccl_async_error_handling

                )



            if cached_nccl_blocking_wait is not None:

                os.environ["TORCH_NCCL_BLOCKING_WAIT"] = cached_nccl_blocking_wait



    return wrapper





def with_dist_debug_levels(levels):

    



    def decorator(func):

        @wraps(func)

        def wrapper(*args, **kwargs):

            old_level = os.environ.get("TORCH_DISTRIBUTED_DEBUG", None)

            for level in levels:

                os.environ["TORCH_DISTRIBUTED_DEBUG"] = level

                c10d.set_debug_level_from_env()

                ret = func(*args, **kwargs)

                c10d.barrier()

                if old_level is not None:

                    os.environ["TORCH_DISTRIBUTED_DEBUG"] = old_level

                                                                         

                                                                             

                                              

            return ret



        return wrapper



    return decorator





def requires_gloo():

    return skip_but_pass_in_sandcastle_if(

        not c10d.is_gloo_available(),

        "c10d was not compiled with the Gloo backend",

    )





def requires_nccl_version(version, msg):

    if TEST_CUDA:

        if not c10d.is_nccl_available():

            return skip_but_pass_in_sandcastle(

                "c10d was not compiled with the NCCL backend",

            )

        else:

            return skip_but_pass_in_sandcastle_if(

                torch.cuda.nccl.version() < version,

                f"Requires NCCL version greater than or equal to: {version}, found: {torch.cuda.nccl.version()}, reason: {msg}",

            )

    else:



        def decorator(func):

            @wraps(func)

            def wrapper(*args, **kwargs):

                return func(*args, **kwargs)



            return wrapper



        return decorator





def requires_nccl():

    return skip_but_pass_in_sandcastle_if(

        not c10d.is_nccl_available(),

        "c10d was not compiled with the NCCL backend",

    )





def requires_ucc():

    return skip_but_pass_in_sandcastle_if(

        not c10d.is_ucc_available(),

        "c10d was not compiled with the UCC backend",

    )





def requires_mpi():

    return skip_but_pass_in_sandcastle_if(

        not c10d.is_mpi_available(),

        "c10d was not compiled with the MPI backend",

    )





def requires_accelerator_dist_backend(backends=None):

    

    if backends is None:

        backends = ACCELERATOR_DIST_BACKENDS



    backend_available = any(

        {

            "nccl": c10d.is_nccl_available,

            "xccl": c10d.is_xccl_available,

            "hccl": lambda: TEST_HPU,

        }.get(backend, lambda: False)()

        for backend in backends

    )



    return skip_but_pass_in_sandcastle_if(

        not backend_available,

        f"No accelerator communication backend available among {backends}",

    )





def requires_multicast_support():

    has_multicast_support = (

        torch.cuda.is_available()

        and _SymmetricMemory.has_multicast_support(DeviceType.CUDA, 0)

    )

    return skip_but_pass_in_sandcastle_if(

        not has_multicast_support,

        "multicast support is not available",

    )





def skip_if_rocm_multiprocess(func):

    

    func.skip_if_rocm_multiprocess = True



    @wraps(func)

    def wrapper(*args, **kwargs):

        if not TEST_WITH_ROCM:

            return func(*args, **kwargs)

        sys.exit(TEST_SKIPS["skipIfRocm"].exit_code)



    return wrapper





def skip_if_win32():

    return skip_but_pass_in_sandcastle_if(

        sys.platform == "win32",

        "This unit test case is not supported on Windows platform",

    )





def sm_is_or_higher_than(device: torch.device, major: int, minor: int) -> bool:

    

    if device.type != "cuda":

        return True



    if torch.version.hip is not None:

                                                                  

        return False



    return torch.cuda.get_device_capability(device) >= (major, minor)





@retry_on_connect_failures

def create_tcp_store(

    addr="localhost",

    world_size=1,

    is_master=True,

    timeout=timedelta(minutes=5),

    wait_for_workers=True,

    jit_class=False,

    use_libuv=True,

):

    

    port = find_free_port()

    if jit_class:

        timeout_millisecond = int(timeout / timedelta(milliseconds=1))

        return torch.classes.dist_c10d.TCPStore(

            addr, port, world_size, is_master, timeout_millisecond

        )

    else:

        return c10d.TCPStore(

            addr,

            port,

            world_size,

            is_master,

            wait_for_workers=wait_for_workers,

            use_libuv=use_libuv,

        )





if TEST_WITH_TSAN:

                            

    TIMEOUT_DEFAULT = 500

else:

    TIMEOUT_DEFAULT = int(os.getenv("DISTRIBUTED_TESTS_DEFAULT_TIMEOUT", "300"))

TIMEOUT_OVERRIDE = {"test_ddp_uneven_inputs": 400}





                                                 

if TEST_WITH_ROCM:

    TIMEOUT_OVERRIDE["test_join_kwargs"] = 200





def create_device(interface=None, lazy_init: bool = False):

    if sys.platform == "win32" or interface is None:

        return c10d.ProcessGroupGloo.create_device(

            hostname="127.0.0.1", lazy_init=lazy_init

        )

    else:

        return c10d.ProcessGroupGloo.create_device(

            interface=interface, lazy_init=lazy_init

        )





def get_timeout(test_id) -> int:

    return TIMEOUT_OVERRIDE.get(test_id.split(".")[-1], TIMEOUT_DEFAULT)





@contextmanager

def captured_output():

    new_out, new_err = StringIO(), StringIO()

    old_out, old_err = sys.stdout, sys.stderr

    try:

        sys.stdout, sys.stderr = new_out, new_err

        yield sys.stdout, sys.stderr

    finally:

        sys.stdout, sys.stderr = old_out, old_err





def simple_sparse_reduce_tests(rank: int, world_size: int, num_inputs: int = 1):

    



    def generate(rank: int, world_size: int, sparse_dims: int = 1, dense_dims: int = 0):

                                              

                                                                 

                                                                  

        indices = torch.reshape(torch.arange(rank + 1), (1, rank + 1))

        shape = [world_size] + [2 for _ in range(dense_dims)]

        for _ in range(sparse_dims - 1):

            indices = torch.cat((indices, torch.zeros(1, rank + 1)))

            shape.append(world_size)

        values = torch.ones([rank + 1] + [2 for _ in range(dense_dims)])

        return torch.sparse_coo_tensor(indices, values, shape)



    def compute_sum(fn, world_size: int):

        return reduce(

            operator.add, [fn(rank, world_size) for rank in range(world_size)]

        )



    return [

        (

            [

                fn(num_inputs * rank + i, num_inputs * world_size)

                for i in range(num_inputs)

            ],

            [compute_sum(fn, num_inputs * world_size) for i in range(num_inputs)],

        )

        for fn in [

            partial(generate, sparse_dims=1),

            partial(generate, sparse_dims=2),

            partial(generate, sparse_dims=3),

            partial(generate, dense_dims=1),

            partial(generate, dense_dims=2),

            partial(generate, dense_dims=3),

        ]

    ]





                           

def init_multigpu_helper(world_size: int, backend: str):

    

    nGPUs = torch.cuda.device_count()

    if TEST_HPU:

        nGPUs = torch.hpu.device_count()

    if TEST_XPU:

        nGPUs = torch.xpu.device_count()

    visible_devices = range(nGPUs)



                                                                

                                                        

    nGPUs_per_process = 1

    if world_size > nGPUs:

        nGPUs_per_process = nGPUs // world_size

    rank_to_GPU = {

        i: list(visible_devices[i * nGPUs_per_process : (i + 1) * nGPUs_per_process])

        for i in range(world_size)

    }

    return rank_to_GPU





tmp_dir: Optional[tempfile.TemporaryDirectory] = None





def initialize_temp_directories(init_method: Optional[str] = None) -> None:

    global tmp_dir

    tmp_dir = tempfile.TemporaryDirectory()

    os.environ["TEMP_DIR"] = tmp_dir.name

    os.mkdir(os.path.join(tmp_dir.name, "barrier"))

    os.mkdir(os.path.join(tmp_dir.name, "test_dir"))

    init_dir_path = os.path.join(tmp_dir.name, "init_dir")

    os.mkdir(init_dir_path)

                                   

    if init_method is not None:

        os.environ["INIT_METHOD"] = init_method

    else:

        os.environ["INIT_METHOD"] = FILE_SCHEMA + os.path.join(

            init_dir_path, "shared_init_file"

        )





def cleanup_temp_dir() -> None:

    if tmp_dir is not None:

        tmp_dir.cleanup()





                                        

DEFAULT_WORLD_SIZE = 4



                                       

                                                                          

                                                                        

                                                                          

                                                                       

                                                                          

                                                                         

                                                                             

                                                                          

                       





class MultiProcessTestCase(TestCase):

    MAIN_PROCESS_RANK = -1

                                                                            

                                                                             

                                                                            

                                                                      

    TEST_ERROR_EXIT_CODE = 10



                                                   

    def _should_stop_test_suite(self) -> bool:

        return False



                                                                                

                                                         

                                                                              

                                                                                

                     

    @property

    def destroy_pg_upon_exit(self) -> bool:

        return True



    @property

    def world_size(self) -> int:

        return DEFAULT_WORLD_SIZE



    def join_or_run(self, fn):

        @wraps(fn)

        def wrapper(self):

            if self.rank == self.MAIN_PROCESS_RANK:

                self._join_processes(fn)

            else:

                fn()



        return types.MethodType(wrapper, self)



                                                               

                                                         

                                                                    

                                          

    def __init__(

        self, method_name: str = "runTest", methodName: str = "runTest"

    ) -> None:

                                                                                            

                                                                              

        if methodName != "runTest":

            method_name = methodName

        super().__init__(method_name)

        try:

            fn = getattr(self, method_name)

            setattr(self, method_name, self.join_or_run(fn))

        except AttributeError as e:

            if methodName != "runTest":

                                                                     

                                                               

                raise ValueError(

                    f"no such test method in {self.__class__}: {methodName}"

                ) from e



    def setUp(self) -> None:

        super().setUp()



                                                                               

                                     

        self.special_return_code_checks: dict = {}



                                                                              

                                                

        self.skip_return_code_checks: list = []



        self.processes = []                               

        self.rank = self.MAIN_PROCESS_RANK

        self.file_name = tempfile.NamedTemporaryFile(delete=False).name

                                                               

        self.pid_to_pipe = {}                               



    def tearDown(self) -> None:

        super().tearDown()

        for p in self.processes:

            p.terminate()

                                                                               

                                                                               

                                                                            

                                                                 

        self.processes = []



    def _current_test_name(self) -> str:

                                                                                 

        return self.id().split(".")[-1]



    def _start_processes(self, proc) -> None:

        self.processes = []

        for rank in range(int(self.world_size)):

            parent_conn, child_conn = torch.multiprocessing.Pipe()

            process = proc(

                target=self.__class__._run,

                name="process " + str(rank),

                args=(rank, self._current_test_name(), self.file_name, child_conn),

                kwargs={

                    "fake_pg": getattr(self, "fake_pg", False),

                },

            )

            process.start()

            logger.info("Started process %s with pid %s", rank, process.pid)

            self.pid_to_pipe[process.pid] = parent_conn

            self.processes.append(process)



    def _spawn_processes(self) -> None:

        try:

            torch.multiprocessing.set_start_method("spawn")

        except RuntimeError:

            pass



        proc = torch.multiprocessing.get_context("spawn").Process

        self._start_processes(proc)



    class Event(Enum):

        GET_TRACEBACK = 1



    @staticmethod

    def _event_listener(parent_pipe, signal_pipe, rank: int):

        logger.debug("Starting event listener thread for rank %s", rank)

        while True:

            ready_pipes = multiprocessing.connection.wait([parent_pipe, signal_pipe])



            if parent_pipe in ready_pipes:

                if parent_pipe.closed:

                    logger.debug(

                        "Pipe closed for process %s, stopping event listener thread",

                        rank,

                    )

                    return



                event = parent_pipe.recv()

                logger.info("Received event %s on process %s", event, rank)



                if event == MultiProcessTestCase.Event.GET_TRACEBACK:

                                                             

                    with tempfile.NamedTemporaryFile(mode="r+") as tmp_file:

                        faulthandler.dump_traceback(tmp_file)

                                                                           

                        tmp_file.flush()

                        tmp_file.seek(0)

                        parent_pipe.send(tmp_file.read())



                        logger.info("Process %s sent traceback", rank)



            if signal_pipe in ready_pipes:

                return



    @classmethod

    def _run(

        cls, rank: int, test_name: str, file_name: str, parent_pipe, **kwargs

    ) -> None:

        self = cls(test_name)

        self.rank = rank

        self.file_name = file_name

        self.run_test(test_name, parent_pipe)



    def run_test(self, test_name: str, parent_pipe) -> None:

                                      

        signal_recv_pipe, signal_send_pipe = torch.multiprocessing.Pipe(duplex=False)

        event_listener_thread = threading.Thread(

            target=MultiProcessTestCase._event_listener,

            args=(parent_pipe, signal_recv_pipe, self.rank),

            daemon=True,

        )

        event_listener_thread.start()

        if sys.platform != "win32" and sys.platform != "darwin":

                                                                     

                                                                   

            torch._C._set_print_stack_traces_on_fatal_signal(True)

                                                                                       

        os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"



                                                                    

                                                                 

        try:

            getattr(self, test_name)()

        except unittest.SkipTest as se:

            logger.info(

                "Process %s skipping test %s for following reason: %s",

                self.rank,

                test_name,

                str(se),

            )

            sys.exit(TEST_SKIPS["generic"].exit_code)

        except Exception:

            logger.error(

                "Caught exception: \n%s exiting process %s with exit code: %s",

                traceback.format_exc(),

                self.rank,

                MultiProcessTestCase.TEST_ERROR_EXIT_CODE,

            )

                                           

            parent_pipe.send(traceback.format_exc())

            sys.exit(MultiProcessTestCase.TEST_ERROR_EXIT_CODE)

        finally:

            if signal_send_pipe is not None:

                signal_send_pipe.send(None)



            assert event_listener_thread is not None

            event_listener_thread.join()

                                              

            parent_pipe.close()



        if self.destroy_pg_upon_exit:

            try:

                                                                                   

                                                                              

                c10d.destroy_process_group()

            except (AssertionError, ValueError):

                pass



    def _get_timedout_process_traceback(self) -> None:

        pipes = []

        for i, process in enumerate(self.processes):

            if process.exitcode is None:

                pipe = self.pid_to_pipe[process.pid]

                try:

                    pipe.send(MultiProcessTestCase.Event.GET_TRACEBACK)

                    pipes.append((i, pipe))

                except ConnectionError as e:

                    logger.error(

                        "Encountered error while trying to get traceback for process %s: %s",

                        i,

                        e,

                    )



                           

        for rank, pipe in pipes:

            try:

                                    

                if pipe.poll(5):

                    if pipe.closed:

                        logger.info(

                            "Pipe closed for process %s, cannot retrieve traceback",

                            rank,

                        )

                        continue



                    traceback = pipe.recv()

                    logger.error(

                        "Process %s timed out with traceback: \n\n%s", rank, traceback

                    )

                else:

                    logger.error(

                        "Could not retrieve traceback for timed out process: %s", rank

                    )

            except ConnectionError as e:

                logger.error(

                    "Encountered error while trying to get traceback for process %s: %s",

                    rank,

                    e,

                )



    def _join_processes(self, fn) -> None:

        timeout = get_timeout(self.id())

        start_time = time.time()

        subprocess_error = False

        try:

            while True:

                                                                            

                for i, p in enumerate(self.processes):

                                                                       

                                               

                    if p.exitcode == MultiProcessTestCase.TEST_ERROR_EXIT_CODE:

                        print(

                            f"Process {i} terminated with exit code {p.exitcode}, terminating remaining processes."

                        )

                        active_children = torch.multiprocessing.active_children()

                        for ac in active_children:

                            ac.terminate()

                        subprocess_error = True

                        break

                if subprocess_error:

                    break

                                                                                

                if all(p.exitcode is not None for p in self.processes):

                    break

                                                                                         

                elapsed = time.time() - start_time

                if elapsed > timeout:

                    self._get_timedout_process_traceback()

                    print(

                        f"Timing out after {timeout} seconds and killing subprocesses."

                    )

                    for p in self.processes:

                        p.terminate()

                    break

                                                        

                time.sleep(0.1)



            elapsed_time = time.time() - start_time

            self._check_return_codes(fn, elapsed_time)

        finally:

                             

            for pipe in self.pid_to_pipe.values():

                pipe.close()



    def _check_return_codes(self, fn, elapsed_time) -> None:

        

                                                                 

        if not self.processes:

            logger.warning(

                "Note: no subprocesses were spawned, test was likely skipped."

            )

            return



        first_process = self.processes[0]

                                                                 

                                                                       

                                                                           

                                                       

                                                                           

                                                                           

        errored_processes = [

            (i, p)

            for i, p in enumerate(self.processes)

            if p.exitcode == MultiProcessTestCase.TEST_ERROR_EXIT_CODE

        ]

        if errored_processes:

            error = ""

            for i, process in errored_processes:

                                      

                error_message = self.pid_to_pipe[process.pid].recv()

                error += (

                    f"Process {i} exited with error code {MultiProcessTestCase.TEST_ERROR_EXIT_CODE} "

                    f"and exception:\n{error_message}\n"

                )



            raise RuntimeError(error)

                                                                                

                                      

        for i, p in enumerate(self.processes):

            if p.exitcode is None:

                raise RuntimeError(

                    f"Process {i} terminated or timed out after {elapsed_time} seconds"

                )



                                         

        if fn in self.skip_return_code_checks:

            return



        for skip in TEST_SKIPS.values():

            if first_process.exitcode == skip.exit_code:

                if IS_SANDCASTLE:

                                                                            

                                                                             

                                                                            

                                                  

                    logger.info(

                        "Skipping %s on sandcastle for the following reason: %s",

                        self.id(),

                        skip.message,

                    )

                    return

                else:

                    raise unittest.SkipTest(skip.message)



                                                                                    

        expected_return_code = 0

                                                                              

                                            

        if fn in self.special_return_code_checks:

            expected_return_code = self.special_return_code_checks[fn]



        self.assertEqual(

            first_process.exitcode,

            expected_return_code,

            msg=f"Expected exit code {expected_return_code} but got {first_process.exitcode} for pid: {first_process.pid}",

        )



    @property

    def is_master(self) -> bool:

        return self.rank == 0





                                                             

                                                                              

                                                                               

                                                  

                                                    

class DistributedTestBase(MultiProcessTestCase):

    def setUp(self):

        super().setUp()

        os.environ["WORLD_SIZE"] = str(self.world_size)

        self._spawn_processes()



    def tearDown(self):

        try:

            torch.distributed.destroy_process_group()

        except AssertionError:

            pass

        try:

            os.remove(self.file_name)

        except OSError:

            pass



    def backend(self, device) -> str:

        if "cuda" in device:

            return "nccl"

        elif "hpu" in device:               

            return "hccl"

        elif "xpu" in device:

            return "xccl"

        else:

            return "gloo"



    def create_pg(self, device, world_size=None):

        if world_size is None:

            world_size = self.world_size

        num_visible_devices = torch.get_device_module(device).device_count()

        store = torch.distributed.FileStore(self.file_name, num_visible_devices)

        torch.distributed.init_process_group(

            backend=self.backend(device),

            world_size=world_size,

            rank=self.rank,

            store=store,

        )

        if "nccl" in self.backend(device) or "xccl" in self.backend(device):

            torch.accelerator.set_device_index(self.rank)

        return torch.distributed.distributed_c10d._get_default_group()



    def rank_to_device(self, device):

        num_visible_devices = torch.get_device_module(device).device_count()

        return {i: [i % num_visible_devices] for i in range(self.world_size)}





def run_subtests(

    cls_inst,

    subtest_config: dict[str, list[Any]],

    test_fn: Callable,

    *test_args,

    **test_kwargs: Any,

):

    

                                                                

    subtest_config_items: list[tuple[str, list[Any]]] = list(subtest_config.items())

    subtest_config_keys: list[str] = [item[0] for item in subtest_config_items]

    subtest_config_values: list[list[Any]] = [item[1] for item in subtest_config_items]

    for values in itertools.product(*subtest_config_values):

                                     

        subtest_kwargs = dict(zip(subtest_config_keys, values))

        with cls_inst.subTest(**subtest_kwargs):

            torch._dynamo.reset()

            test_fn(*test_args, **test_kwargs, **subtest_kwargs)

            torch._dynamo.reset()

        c10d.barrier()





                                                      

EFA_PROBE_RESULT = None





def has_efa() -> bool:

    

    global EFA_PROBE_RESULT

    if EFA_PROBE_RESULT is not None:

        return EFA_PROBE_RESULT



    try:

        EFA_PROBE_RESULT = (

            subprocess.run(

                ["fi_info", "-p", "efa", "-t", "FI_EP_RDM"], check=False

            ).returncode

            == 0

        )

    except FileNotFoundError:

        EFA_PROBE_RESULT = False

    return EFA_PROBE_RESULT





def tp_transports():

    

    return ["shm", "uv"] if has_efa() else None





def spawn_threads_and_init_comms(

    func=None, timeout=TIMEOUT_DEFAULT, world_size=DEFAULT_WORLD_SIZE

):

    

    if func is None:

        return partial(

            spawn_threads_and_init_comms, timeout=timeout, world_size=world_size

        )



    def _run_test_method_with_multi_threads(world_size, callback):

        world = _install_threaded_pg()

        global_store = c10d.HashStore()



        def world_is_valid():

            return world == c10d.distributed_c10d._world



        def worker(rank, world_pg, store):

            c10d.init_process_group(

                backend="threaded", rank=rank, world_size=world_size, store=store

            )

            try:

                callback()

            except BaseException as ex:              

                                                                 

                MultiThreadedTestCase.exception_queue.put((rank, sys.exc_info()))

                ProcessLocalGroup.exception_handle(

                    ex

                )                                                      

            finally:

                if world_is_valid():

                    c10d.destroy_process_group()



        threads = []

        for rank in range(world_size):

            t = threading.Thread(target=worker, args=(rank, world, global_store))

            t.start()

            threads.append(t)



        return threads



    @wraps(func)

    def wrapper(self, *args, **kwargs):

                                         

        torch._C._distributed_c10d._set_thread_isolation_mode(True)

        try:

            threads = _run_test_method_with_multi_threads(

                world_size, lambda: func(self, *args, **kwargs)

            )

                                     

            MultiThreadedTestCase._join_threads(threads, func)

        finally:

            torch._C._distributed_c10d._set_thread_isolation_mode(False)



    return wrapper





class MultiThreadedTestCase(TestCase):

    



    exception_queue = queue.Queue()



    MAIN_THREAD_RANK = -1



    def join_or_run(self, fn):

        @wraps(fn)

        def wrapper(self):

            if self.rank == self.MAIN_THREAD_RANK:

                self._join_threads(self.threads, fn)

            else:

                fn()



        return types.MethodType(wrapper, self)



    def __init__(

        self, method_name: str = "runTest", methodName: str = "runTest"

    ) -> None:

                                                                                            

                                                                              

        if methodName != "runTest":

            method_name = methodName

        super().__init__(method_name)

        try:

            fn = getattr(self, method_name)

            setattr(self, method_name, self.join_or_run(fn))

        except AttributeError as e:

            if methodName != "runTest":

                                                                     

                                                               

                raise ValueError(

                    f"no such test method in {self.__class__}: {methodName}"

                ) from e



    def perThreadSetUp(self):

                                                                       

        pass



    def perThreadTearDown(self):

        pass



    def setUp(self) -> None:

        

        super().setUp()

        self.rank = self.MAIN_THREAD_RANK

        self.threads = []

                                                                                       

        os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"



    def tearDown(self):

        

        super().tearDown()

        self.threads = []



    def _spawn_threads(self):

        

        torch._C._distributed_c10d._set_thread_isolation_mode(True)

        test_name = self._current_test_name

                                                                                      

        world = _install_threaded_pg()

        self.__class__.global_store = c10d.HashStore()



        def world_is_valid():

            return world == c10d.distributed_c10d._world



        if not world_is_valid():

            raise RuntimeError("Invalid world")



        for rank in range(self.world_size):

            t = threading.Thread(

                target=self.__class__._run, args=(test_name, rank, self.world_size)

            )

            t.start()

            self.threads.append(t)



    @classmethod

    def _run(cls, test_name, rank, world_size, **kwargs):

        self = cls(test_name)

        self.rank = rank



                                                                                                       

                                                                                                    

                                                                                 

                                                  

        if hasattr(self, "_tls"):

            self._tls = threading.local()

            self._tls.precision = TestCase._precision

            self._tls.rel_tol = TestCase._rel_tol



        self.run_test_with_threaded_pg(test_name, rank, world_size)



    def run_test_with_threaded_pg(self, test_name, rank, world_size):

        

        c10d.init_process_group(

            backend="threaded",

            rank=rank,

            world_size=world_size,

            store=self.__class__.global_store,

        )

        self.perThreadSetUp()



        try:

            getattr(self, test_name)()

        except BaseException as ex:              

            self.exception_queue.put((rank, sys.exc_info()))

            ProcessLocalGroup.exception_handle(

                ex

            )                                                      

        finally:

            c10d.destroy_process_group()

            self.perThreadTearDown()



    @classmethod

    def _join_threads(cls, threads, fn):

        timeout = TIMEOUT_DEFAULT

        try:

            for idx, thread in enumerate(threads):

                thread.join(max(0, timeout))

                if thread.is_alive():

                    MultiThreadedTestCase.exception_queue.put(

                        (

                            idx,

                            (

                                TimeoutError,

                                TimeoutError(

                                    f"Rank failed to join in under {timeout} seconds"

                                ),

                                None,

                            ),

                        )

                    )

            ProcessLocalGroup.reset()

            failed_ranks = []

            while not cls.exception_queue.empty():

                failure = cls.exception_queue.get()

                failed_ranks.append(failure)

        finally:

            _uninstall_threaded_pg()

            torch._C._distributed_c10d._set_thread_isolation_mode(False)



        cls._check_return_codes(failed_ranks, timeout, fn)



    @classmethod

    def _check_return_codes(cls, failed_ranks, timeout, fn):

                                                       

                                                

                                                                     

                                                                               

                                    

        error_msg = ""

        skip_code = -1

        for rank, exc_info in failed_ranks:

            exc = exc_info[1]

            if isinstance(exc, unittest.SkipTest):

                logger.info(

                    "Thread %s skipping test %s for following reason: %s",

                    rank,

                    fn,

                    str(exc),

                )

                if skip_code < 0:

                    skip_code = TEST_SKIPS["generic"].exit_code

            elif isinstance(exc, TimeoutError):

                msg = f"Thread {rank} terminated or timed out after {timeout} seconds\n"

                logger.error(msg)

                raise RuntimeError(msg)

            elif isinstance(exc, Exception):

                msg = "".join(traceback.format_exception(*exc_info))

                logger.error("Caught exception: \n%s exiting thread %s", msg, rank)

                error_msg += f"Thread {rank} exited with exception:\n{msg}\n"

            elif isinstance(exc, SystemExit):

                if type(exc.code) == int and skip_code < 0:

                    skip_code = exc.code



                          

        if len(error_msg) > 0:

            raise RuntimeError(error_msg)

                    

        if skip_code > 0:

            for skip in TEST_SKIPS.values():

                if skip_code == skip.exit_code:

                    if IS_SANDCASTLE:

                                                                      

                        logger.info(

                            "Skipping %s on sandcastle for the following reason: %s",

                            fn,

                            skip.message,

                        )

                        return

                    else:

                        raise unittest.SkipTest(skip.message)



    @property

    def world_size(self) -> int:

        return DEFAULT_WORLD_SIZE



    @property

    def _current_test_name(self) -> str:

                                                                                 

        return self.id().split(".")[-1]



    def assertEqualOnRank(self, x, y, msg=None, *, rank=0):

        

        if self.rank == rank:

            self.assertEqual(x, y, msg)



    def assertNotEqualOnRank(self, x, y, msg=None, *, rank=0):

        if self.rank == rank:

            self.assertNotEqual(x, y)





class SaveForwardInputsModule(nn.Module):

    def __init__(

        self,

        forward_inputs: dict[nn.Module, torch.Tensor],

        cast_forward_inputs: bool,

    ) -> None:

        super().__init__()

        self.l = nn.Linear(100, 100)

        self.forward_inputs = forward_inputs

        self.cast_forward_inputs = cast_forward_inputs



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        self.forward_inputs[self] = x

        return self.l(x.to(self.l.weight.dtype) if self.cast_forward_inputs else x)





class SaveForwardInputsModel(nn.Module):

    def __init__(

        self,

        forward_inputs: dict[nn.Module, torch.Tensor],

        cast_forward_inputs: bool,

    ) -> None:

        super().__init__()

        self.c1 = SaveForwardInputsModule(forward_inputs, cast_forward_inputs)

        self.c2 = SaveForwardInputsModule(forward_inputs, cast_forward_inputs)

        self.forward_inputs = forward_inputs



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        self.forward_inputs[self] = x

        return self.c2(self.c1(x))





@contextmanager

def _dynamo_dist_per_rank_init(

    rank, world_size, backend=None, init_pg=True, fake_pg=False

):

                                                                                             

                                                                                            

    if not fake_pg:

        torch.accelerator.set_device_index(rank)



    device_type = (

        acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"

    )

    if backend is None:

        backend = c10d.get_default_backend_for_device(device_type)



    os.environ["MASTER_ADDR"] = "localhost"

    os.environ["MASTER_PORT"] = "6789"

    if init_pg:

        if fake_pg:

            store = torch.testing._internal.distributed.fake_pg.FakeStore()

            c10d.init_process_group(

                backend="fake",

                world_size=world_size,

                rank=rank,

                store=store,

            )

        else:

            c10d.init_process_group(backend=backend, rank=rank, world_size=world_size)

    torch._dynamo.reset()

    torch._dynamo.utils.counters.clear()

    try:

        yield

    finally:

        torch._dynamo.reset()

        torch._dynamo.utils.counters.clear()

        if init_pg:

            c10d.destroy_process_group()





class DynamoDistributedSingleProcTestCase(torch._dynamo.test_case.TestCase):

    



    @classmethod

    def setUpClass(cls):

        super().setUpClass()

                                           

        cls._exit_stack.enter_context(

            patch.dict(

                os.environ,

                {

                    "MASTER_ADDR": "localhost",

                    "MASTER_PORT": "12355",

                },

            )

        )

        cls.rank = 0

        device = torch.accelerator.current_accelerator().type

        cls.device = f"{device}:{cls.rank}"

        cls.device_ids = None if device in cls.device else [cls.rank]

        c10d.init_process_group(

            c10d.get_default_backend_for_device(device), rank=cls.rank, world_size=1

        )



    @classmethod

    def tearDownClass(cls):

        c10d.destroy_process_group()

        super().tearDownClass()





class DynamoDistributedMultiProcTestCase(DistributedTestBase):

    



    @property

    def world_size(self) -> int:

        return torch.accelerator.device_count()



    @classmethod

    def _run(

        cls, rank: int, test_name: str, file_name: str, parent_pipe, **kwargs

    ) -> None:

        trace_log.addHandler(logging.NullHandler())



                                                              

        self = cls(test_name)

        self.rank = rank

        self.file_name = file_name

        self.run_test(test_name, parent_pipe)





class MultiProcContinuousTest(TestCase):

                      

    MAIN_PROCESS_RANK = -1

                              

    world_size: int = -2               

                                 

    rank: int = -2               

                     

    rdvz_file: Optional[str] = None

                                  

    timeout: timedelta = timedelta(seconds=120)

                                                        

    poison_pill: bool = False



    @classmethod

    def backend_str(cls) -> Optional[str]:

        

        return None



                                                                   

    @classmethod

    def device_type(cls) -> str:

        curr_device = torch.accelerator.current_accelerator()

        if curr_device is None:

            return "cpu"

        return curr_device.type



    @classmethod

    def opts(cls, high_priority_stream=False):

        

        return None



    @classmethod

    def _init_pg(cls, rank, world_size, rdvz_file):

        assert rdvz_file is not None

                                                                                                           

                                                                                                           

                           

        os.environ["LOCAL_RANK"] = str(rank)

        store = c10d.FileStore(rdvz_file, world_size)

                                            

        c10d.init_process_group(

            backend=cls.backend_str(),

            world_size=world_size,

            rank=rank,

            store=store,

            pg_options=cls.opts(),

            timeout=cls.timeout,

        )

        cls.pg = c10d.distributed_c10d._get_default_group()



    @classmethod

    def _run_test_given_id(cls, test_id: str, **kwargs) -> None:

                                                                                 

        test_name = test_id.rsplit(".", maxsplit=1)[-1]

                                                   

        self = cls(test_name)

        self.rank = cls.rank

        self.world_size = cls.world_size

        test_fn = getattr(self, test_name)

                               

        test_fn(**kwargs)



    @classmethod

    def _worker_loop(cls, rank, world_size, rdvz_file, task_queue, completion_queue):

        raised_exception = False

                                                                 

        assert 0 <= rank < world_size

                                                

        cls.rank = rank

        cls.world_size = world_size



                                      

        cls._init_pg(rank, world_size, rdvz_file)



                          

        logger.debug("Setup complete")



                                                      

        while True:

            test_id = task_queue.get()

            logger.debug(f"Got test {test_id}")              

                             

            if test_id is None:

                break



                          

            try:

                cls._run_test_given_id(test_id)

                completion_queue.put(test_id)

            except BaseException as ex:              

                raised_exception = True

                                                                           

                exc_info = sys.exc_info()

                tb_str = "".join(traceback.format_exception(*exc_info))

                                                                                  

                enhanced_ex = RuntimeError(f"Exception in worker process:\n{tb_str}")

                enhanced_ex.__cause__ = ex

                completion_queue.put(enhanced_ex)



                     

        logger.debug("Terminating ...")

                                                                    

                                                                        

                                                      

                                             

        if not raised_exception:

            c10d.destroy_process_group()



    @classmethod

    def _spawn_processes(cls, world_size) -> None:

        cls.processes = []

        cls.task_queues = []

        cls.completion_queues = []

                                                                  

        cls.rdvz_file = tempfile.NamedTemporaryFile(delete=False).name



                                                                           

                                                      

        try:

            torch.multiprocessing.set_start_method("spawn")

        except RuntimeError:

                                                   

            pass



        for rank in range(int(world_size)):

            task_queue = torch.multiprocessing.Queue()

            completion_queue = torch.multiprocessing.Queue()

            process = torch.multiprocessing.Process(

                target=cls._worker_loop,

                name="process " + str(rank),

                daemon=True,                                                                    

                args=(rank, world_size, cls.rdvz_file, task_queue, completion_queue),

            )

            process.start()

            cls.processes.append(process)

            cls.task_queues.append(task_queue)

            cls.completion_queues.append(completion_queue)

            logger.debug("Started process %s with pid %s", rank, process.pid)               



    @classmethod

    def setUpClass(cls):

        

        super().setUpClass()



                                        

        device_type = cls.device_type()

                                                    

        if cls.world_size == -2:

            cls.world_size = torch.get_device_module(device_type).device_count()

            if cls.world_size == 0:

                raise unittest.SkipTest(f"No {device_type} devices available")



        logger.info(

            f"Testing class {cls.__name__} on {cls.world_size} {device_type}"              

        )



        cls._spawn_processes(cls.world_size)



    @classmethod

    def tearDownClass(cls):

        

        logger.debug(f"Joining {cls.world_size} workers")              

                                                            

        for task_queue in cls.task_queues:

            task_queue.put(None)



                                      

        for process in cls.processes:

            process.join()



                                      

        try:

            os.remove(cls.rdvz_file)

        except OSError:

            pass



        logger.info(f"Class {cls.__name__} finished")              

        super().tearDownClass()



    def setUp(self) -> None:

        

        super().setUp()



                             

        self.rank = self.MAIN_PROCESS_RANK



                                                                                  

        if self.__class__.poison_pill:

            raise unittest.SkipTest(f"Previous test failed, skipping {self.id()}")



                                               

        for i, task_queue in enumerate(self.task_queues):

            logger.debug(f"Sending Rank {i}: {self.id()}")              

            task_queue.put(self.id())



    def _worker_run_main_wait(self, fn):

        @wraps(fn)

        def wrapper(self):

            if self.rank == self.MAIN_PROCESS_RANK:

                logger.debug(f"Waiting for workers to finish {self.id()}")              

                                                         

                for i, completion_queue in enumerate(self.completion_queues):

                    rv = completion_queue.get()

                    if isinstance(rv, BaseException):

                                                                            

                        logger.warning(

                            f"Detected failure from Rank {i} in: {self.id()}, "              

                            f"skipping rest of tests in Test class: {self.__class__.__name__}"              

                        )

                                                                               

                                       

                        self.__class__.poison_pill = True

                        raise rv



                             

                    assert rv == self.id()

                    logger.debug(

                        f"Main proc detected rank {i} finished {self.id()}"              

                    )

            else:

                                           

                fn()



        return types.MethodType(wrapper, self)



                                                               

                                                         

                                                                    

                                          

    def __init__(

        self, method_name: str = "runTest", methodName: str = "runTest"

    ) -> None:

                                                                                            

                                                                              

        if methodName != "runTest":

            method_name = methodName

        super().__init__(method_name)

        try:

            fn = getattr(self, method_name)

            setattr(self, method_name, self._worker_run_main_wait(fn))

        except AttributeError as e:

            if methodName != "runTest":

                                                                     

                                                               

                raise ValueError(

                    f"no such test method in {self.__class__}: {methodName}"

                ) from e

