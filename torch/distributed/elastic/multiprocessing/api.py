                      

                          



                                                  

                      

 

                                                                       

                                                         



import abc

import logging

import os

import re

import shutil

import signal

import subprocess

import sys

import tempfile

import threading

import time

from abc import ABC, abstractmethod

from contextlib import nullcontext

from dataclasses import dataclass, field

from enum import IntFlag

from multiprocessing import synchronize

from types import FrameType

from typing import Any, Callable, Optional, Union



import torch.multiprocessing as mp

from torch.distributed.elastic.multiprocessing.errors import ProcessFailure, record

from torch.distributed.elastic.multiprocessing.redirects import (

    redirect_stderr,

    redirect_stdout,

)

from torch.distributed.elastic.multiprocessing.subprocess_handler import (

    get_subprocess_handler,

    SubprocessHandler,

)

from torch.distributed.elastic.multiprocessing.tail_log import TailLog

from torch.numa.binding import NumaOptions





IS_WINDOWS = sys.platform == "win32"

IS_MACOS = sys.platform == "darwin"





logger = logging.getLogger(__name__)



__all__ = [

    "DefaultLogsSpecs",

    "SignalException",

    "Std",

    "to_map",

    "RunProcsResult",

    "PContext",

    "get_std_cm",

    "MultiprocessContext",

    "SubprocessContext",

    "LogsDest",

    "LogsSpecs",

]





class SignalException(Exception):

    



    def __init__(self, msg: str, sigval: signal.Signals) -> None:

        super().__init__(msg)

        self.sigval = sigval





def _terminate_process_handler(signum: int, frame: Optional[FrameType]) -> None:

    

    sigval = signal.Signals(signum)

    raise SignalException(f"Process {os.getpid()} got signal: {sigval}", sigval=sigval)





def _get_kill_signal() -> signal.Signals:

    

    if IS_WINDOWS:

        return signal.CTRL_C_EVENT                                           

    else:

        return signal.SIGKILL





def _get_default_signal() -> signal.Signals:

    

    if IS_WINDOWS:

        return signal.CTRL_C_EVENT                                           

    else:

        return signal.SIGTERM





def _validate_full_rank(d: dict[int, Any], nprocs: int, what: str):

    actual_keys = set(d.keys())

    expected_keys = set(range(nprocs))



    if actual_keys != expected_keys:

        raise RuntimeError(

            f"{what}, local rank mapping mismatch,"

            f" expected: {expected_keys}, actual: {actual_keys}"

        )





_MAPPING_REGEX = r"^(\d:[0123],)*(\d:[0123])$"

_VALUE_REGEX = r"^[0123]$"





class Std(IntFlag):

    NONE = 0

    OUT = 1

    ERR = 2

    ALL = OUT | ERR



    @classmethod

    def from_str(cls, vm: str) -> Union["Std", dict[int, "Std"]]:

        



        def to_std(v: str) -> Std:                        

            s = Std(int(v))

            if s in Std:

                return s

                                                                               



        if re.match(_VALUE_REGEX, vm):                           

            return to_std(vm)

        elif re.match(_MAPPING_REGEX, vm):                                  

            d: dict[int, Std] = {}

            for m in vm.split(","):

                i, v = m.split(":")

                d[int(i)] = to_std(v)

            return d

        else:

            raise ValueError(

                f"{vm} does not match: <{_VALUE_REGEX}> or <{_MAPPING_REGEX}>"

            )





def to_map(

    val_or_map: Union[Std, dict[int, Std]], local_world_size: int

) -> dict[int, Std]:

    

    if isinstance(val_or_map, Std):

        return dict.fromkeys(range(local_world_size), val_or_map)

    else:

        map = {}

        for i in range(local_world_size):

            map[i] = val_or_map.get(i, Std.NONE)

        return map





@dataclass

class LogsDest:

    



    stdouts: dict[int, str] = field(default_factory=dict)

    stderrs: dict[int, str] = field(default_factory=dict)

    tee_stdouts: dict[int, str] = field(default_factory=dict)

    tee_stderrs: dict[int, str] = field(default_factory=dict)

    error_files: dict[int, str] = field(default_factory=dict)





class LogsSpecs(ABC):

    



    def __init__(

        self,

        log_dir: Optional[str] = None,

        redirects: Union[Std, dict[int, Std]] = Std.NONE,

        tee: Union[Std, dict[int, Std]] = Std.NONE,

        local_ranks_filter: Optional[set[int]] = None,

    ) -> None:

        self._root_log_dir = log_dir

        self._redirects = redirects

        self._tee = tee

        self._local_ranks_filter = local_ranks_filter



    @abstractmethod

    def reify(

        self,

        envs: dict[int, dict[str, str]],

    ) -> LogsDest:

        



    @property

    @abstractmethod

    def root_log_dir(self) -> str:

        pass





class DefaultLogsSpecs(LogsSpecs):

    



    def __init__(

        self,

        log_dir: Optional[str] = None,

        redirects: Union[Std, dict[int, Std]] = Std.NONE,

        tee: Union[Std, dict[int, Std]] = Std.NONE,

        local_ranks_filter: Optional[set[int]] = None,

    ) -> None:

        if log_dir != os.devnull:

            if not log_dir:

                log_dir = tempfile.mkdtemp(prefix="torchelastic_")

            elif not os.path.exists(log_dir):

                os.makedirs(log_dir, exist_ok=True)

            else:

                if os.path.isfile(log_dir):

                    raise NotADirectoryError(f"log_dir: {log_dir} is a file")

        super().__init__(log_dir, redirects, tee, local_ranks_filter)

                               

        self._run_log_dir = None



    @property

    def root_log_dir(self) -> str:

        return str(self._root_log_dir)



    def _make_log_dir(self, log_dir: Optional[str], rdzv_run_id: str):

        base_log_dir = log_dir or tempfile.mkdtemp(prefix="torchelastic_")

        os.makedirs(base_log_dir, exist_ok=True)

        dir = tempfile.mkdtemp(prefix=f"{rdzv_run_id}_", dir=base_log_dir)

        logger.info("log directory set to: %s", dir)

        return dir



    def reify(

        self,

        envs: dict[int, dict[str, str]],

    ) -> LogsDest:

        

        nprocs = len(envs)

        global_env = {}                                                                 

        if nprocs > 0:

            global_env = envs[0]

        else:

            logger.warning(

                "Empty envs map provided when defining logging destinations."

            )

                                                                          

        run_id = global_env.get("TORCHELASTIC_RUN_ID", "test_run_id")

        restart_count = global_env.get("TORCHELASTIC_RESTART_COUNT", "0")



        attempt_log_dir: str = ""

        if self._root_log_dir != os.devnull:

            if not self._run_log_dir:

                self._run_log_dir = self._make_log_dir(self._root_log_dir, run_id)



            attempt_log_dir = os.path.join(

                self._run_log_dir, f"attempt_{restart_count}"

            )                               

            shutil.rmtree(attempt_log_dir, ignore_errors=True)

            os.makedirs(attempt_log_dir)



        if self._root_log_dir == os.devnull:

            attempt_log_dir = os.devnull



                                                            

                  

                    

                                

                                

                                

                      

                             

        redirs = to_map(self._redirects, nprocs)

        ts = to_map(self._tee, nprocs)



                                                            

                                                                             

        for local_rank, tee_std in ts.items():

            redirect_std = redirs[local_rank]

            redirs[local_rank] = redirect_std | tee_std



        SYS_STREAM = ""                                                 

        stdouts = dict.fromkeys(range(nprocs), SYS_STREAM)

        stderrs = dict.fromkeys(range(nprocs), SYS_STREAM)

        tee_stdouts: dict[int, str] = {}

        tee_stderrs: dict[int, str] = {}

        error_files = {}



        for local_rank in range(nprocs):

            if attempt_log_dir == os.devnull:

                tee_stdouts[local_rank] = os.devnull

                tee_stderrs[local_rank] = os.devnull

                error_files[local_rank] = os.devnull

                envs[local_rank]["TORCHELASTIC_ERROR_FILE"] = ""

            else:

                clogdir = os.path.join(attempt_log_dir, str(local_rank))

                os.mkdir(clogdir)



                rd = redirs[local_rank]

                if (rd & Std.OUT) == Std.OUT:

                    stdouts[local_rank] = os.path.join(clogdir, "stdout.log")

                if (rd & Std.ERR) == Std.ERR:

                    stderrs[local_rank] = os.path.join(clogdir, "stderr.log")



                t = ts[local_rank]

                if t & Std.OUT == Std.OUT:

                    tee_stdouts[local_rank] = stdouts[local_rank]

                if t & Std.ERR == Std.ERR:

                    tee_stderrs[local_rank] = stderrs[local_rank]



                if (

                    self._local_ranks_filter

                    and local_rank not in self._local_ranks_filter

                ):

                                                                            

                    if local_rank in tee_stdouts:

                        tee_stdouts.pop(local_rank, None)

                    if local_rank in tee_stderrs:

                        tee_stderrs.pop(local_rank, None)



                                                              

                    if stdouts[local_rank] == SYS_STREAM:

                        stdouts[local_rank] = os.devnull

                    if stderrs[local_rank] == SYS_STREAM:

                        stderrs[local_rank] = os.devnull



                error_file = os.path.join(clogdir, "error.json")

                error_files[local_rank] = error_file

                logger.info(

                    "Setting worker%s reply file to: %s", local_rank, error_file

                )

                envs[local_rank]["TORCHELASTIC_ERROR_FILE"] = error_file



        return LogsDest(stdouts, stderrs, tee_stdouts, tee_stderrs, error_files)



    def __repr__(self) -> str:

        return (

            f"DefaultLogsSpecs(root_log_dir={self._root_log_dir}, redirects={self._redirects}, "

            f"tee={self._tee}, local_ranks_filter={self._local_ranks_filter})"

        )



    def __eq__(self, other: object) -> bool:

        if not isinstance(other, DefaultLogsSpecs):

            return False



        return (

            self._root_log_dir == other._root_log_dir

            and self._redirects == other._redirects

            and self._tee == other._tee

            and self._local_ranks_filter == other._local_ranks_filter

        )





@dataclass

class RunProcsResult:

    



    return_values: dict[int, Any] = field(default_factory=dict)

    failures: dict[int, ProcessFailure] = field(default_factory=dict)

    stdouts: dict[int, str] = field(default_factory=dict)

    stderrs: dict[int, str] = field(default_factory=dict)



    def is_failed(self) -> bool:

        return len(self.failures) > 0





class PContext(abc.ABC):

    



    def __init__(

        self,

        name: str,

        entrypoint: Union[Callable, str],

        args: dict[int, tuple],

        envs: dict[int, dict[str, str]],

        logs_specs: LogsSpecs,

        log_line_prefixes: Optional[dict[int, str]] = None,

    ):

        self.name = name

                                                                     

                                           

        nprocs = len(args)



                                                    

        logs_dest = logs_specs.reify(envs)



        _validate_full_rank(logs_dest.stdouts, nprocs, "stdouts")

        _validate_full_rank(logs_dest.stderrs, nprocs, "stderrs")



        self.entrypoint = entrypoint

        self.args = args

        self.envs = envs

        self.stdouts = logs_dest.stdouts

        self.stderrs = logs_dest.stderrs

        self.error_files = logs_dest.error_files

        self.nprocs = nprocs



        self._stdout_tail = TailLog(

            name, logs_dest.tee_stdouts, sys.stdout, log_line_prefixes

        )

        self._stderr_tail = TailLog(

            name, logs_dest.tee_stderrs, sys.stderr, log_line_prefixes

        )



    def start(self) -> None:

        

        if threading.current_thread() is threading.main_thread():

            signal.signal(signal.SIGTERM, _terminate_process_handler)

            signal.signal(signal.SIGINT, _terminate_process_handler)

            if not IS_WINDOWS:

                signal.signal(signal.SIGHUP, _terminate_process_handler)

                signal.signal(signal.SIGQUIT, _terminate_process_handler)

        else:

            logger.warning(

                "Failed to register signal handlers since torchelastic is running on a child thread. "

                "This could lead to orphaned worker processes if the torchrun is terminated."

            )

        self._start()

        self._stdout_tail.start()

        self._stderr_tail.start()



    @abc.abstractmethod

    def _start(self) -> None:

        

        raise NotImplementedError



    @abc.abstractmethod

    def _poll(self) -> Optional[RunProcsResult]:

        

        raise NotImplementedError



    def wait(self, timeout: float = -1, period: float = 1) -> Optional[RunProcsResult]:

        

        if timeout == 0:

            return self._poll()



        if timeout < 0:

            timeout = sys.maxsize



        expiry = time.time() + timeout

        while time.time() < expiry:

            pr = self._poll()

            if pr:

                return pr

            time.sleep(period)



        return None



    @abc.abstractmethod

    def pids(self) -> dict[int, int]:

        

        raise NotImplementedError



    @abc.abstractmethod

    def _close(self, death_sig: signal.Signals, timeout: int = 30) -> None:

        

        raise NotImplementedError



    def close(

        self, death_sig: Optional[signal.Signals] = None, timeout: int = 30

    ) -> None:

        

        if not death_sig:

            death_sig = _get_default_signal()

        self._close(death_sig=death_sig, timeout=timeout)

        if self._stdout_tail:

            self._stdout_tail.stop()

        if self._stderr_tail:

            self._stderr_tail.stop()





def get_std_cm(std_rd: str, redirect_fn):

    if IS_WINDOWS or IS_MACOS or not std_rd:

        return nullcontext()

    else:

        return redirect_fn(std_rd)





def _wrap(

    local_rank: int,

    fn: Callable,

    args: dict[int, tuple],

    envs: dict[int, dict[str, str]],

    stdout_redirects: dict[int, str],                                                 

    stderr_redirects: dict[int, str],                                                 

    ret_vals: dict[int, mp.SimpleQueue],

    queue_finished_reading_event: synchronize.Event,

) -> None:

                                                                             

    args_ = args[local_rank]

    env_ = envs[local_rank]

    ret_val_ = ret_vals[local_rank]



    stdout_rd = stdout_redirects[local_rank]

    stderr_rd = stderr_redirects[local_rank]



    stdout_cm = get_std_cm(stdout_rd, redirect_stdout)

    stderr_cm = get_std_cm(stderr_rd, redirect_stderr)



    for k, v in env_.items():

        os.environ[k] = v



    with stdout_cm, stderr_cm:

        ret = record(fn)(*args_)

    ret_val_.put(ret)

    queue_finished_reading_event.wait()





class MultiprocessContext(PContext):

    



    def __init__(

        self,

        name: str,

        entrypoint: Callable,

        args: dict[int, tuple],

        envs: dict[int, dict[str, str]],

        start_method: str,

        logs_specs: LogsSpecs,

        log_line_prefixes: Optional[dict[int, str]] = None,

        numa_options: Optional[NumaOptions] = None,

    ):

        super().__init__(

            name,

            entrypoint,

            args,

            envs,

            logs_specs,

            log_line_prefixes,

        )



        self.start_method = start_method

                                                                  

        self._ret_vals = {

            local_rank: mp.get_context(self.start_method).SimpleQueue()

            for local_rank in range(self.nprocs)

        }



                                                     

        self._return_values: dict[int, Any] = {}

        self._pc: Optional[mp.ProcessContext] = None

                                                                                              

                                                                                               

        self._worker_finished_event = mp.get_context(self.start_method).Event()



        self._numa_options: Optional[NumaOptions] = numa_options



    def _start(self):

        if self._pc:

            raise ValueError(

                "The process context already initialized."

                " Most likely the start method got called twice."

            )

        self._pc = mp.start_processes(

            fn=_wrap,

            args=(

                self.entrypoint,

                self.args,

                self.envs,

                self.stdouts,

                self.stderrs,

                self._ret_vals,

                self._worker_finished_event,

            ),

            nprocs=self.nprocs,

            join=False,

            daemon=False,

            start_method=self.start_method,

            numa_options=self._numa_options,

        )



    def _is_done(self) -> bool:

        return len(self._return_values) == self.nprocs



    def _poll(self) -> Optional[RunProcsResult]:

        assert self._pc is not None                                   



        try:

                                                                        

                                     

                                                                     

                                                                                   

                                          

            self._pc.join(-1)



                                                                                   

                                                                                 

                                                                                         

                                                                      

                                                                  

                                                                                       

            for local_rank in range(0, self.nprocs):

                return_queue = self._ret_vals[local_rank]

                if not return_queue.empty():

                                                                          

                    self._return_values[local_rank] = return_queue.get()



            if self._is_done():

                                                                                             

                self._worker_finished_event.set()



                                                                          

                                                                                   

                                                                                                

                while not self._pc.join():

                    logger.debug(

                        "entrypoint fn finished, waiting for all child procs to exit..."

                    )



                _validate_full_rank(

                    self._return_values, self.nprocs, "return_value queue"

                )

                self.close()

                return RunProcsResult(

                    return_values=self._return_values,

                    stdouts=self.stdouts,

                    stderrs=self.stderrs,

                )

            else:

                return None

        except (mp.ProcessRaisedException, mp.ProcessExitedException) as e:

            failed_local_rank = e.error_index



                                                                          

            fn_name = self.entrypoint.__qualname__                            

            failed_proc = self._pc.processes[failed_local_rank]

            error_filepath = self.error_files[failed_local_rank]



            logger.exception(

                "failed (exitcode: %s)"

                " local_rank: %s (pid: %s)"

                " of fn: %s (start_method: %s)",

                failed_proc.exitcode,

                failed_local_rank,

                e.pid,

                fn_name,

                self.start_method,

            )



            self.close()

            return RunProcsResult(

                failures={

                    failed_local_rank: ProcessFailure(

                        local_rank=failed_local_rank,

                        pid=e.pid,

                        exitcode=failed_proc.exitcode,

                        error_file=error_filepath,

                    )

                },

                stdouts=self.stdouts,

                stderrs=self.stderrs,

            )



    def pids(self) -> dict[int, int]:

        assert self._pc is not None                                    

        return dict(enumerate(self._pc.pids()))



    def _close(self, death_sig: signal.Signals, timeout: int = 30) -> None:

        if not self._pc:

            return

        for proc in self._pc.processes:

            if proc.is_alive():

                logger.warning(

                    "Closing process %s via signal %s", proc.pid, death_sig.name

                )

                try:

                    os.kill(proc.pid, death_sig)

                except ProcessLookupError:

                                                                   

                                                                                   

                    pass

        end = time.monotonic() + timeout

        for proc in self._pc.processes:

            time_to_wait = end - time.monotonic()

            if time_to_wait <= 0:

                break

            proc.join(time_to_wait)

        for proc in self._pc.processes:

            if proc.is_alive():

                logger.warning(

                    "Unable to shutdown process %s via %s, forcefully exiting via %s",

                    proc.pid,

                    death_sig,

                    _get_kill_signal(),

                )

                try:

                    os.kill(proc.pid, _get_kill_signal())

                except ProcessLookupError:

                                                                   

                                                                                   

                    pass

            proc.join()





class SubprocessContext(PContext):

    



    def __init__(

        self,

        name: str,

        entrypoint: str,

        args: dict[int, tuple],

        envs: dict[int, dict[str, str]],

        logs_specs: LogsSpecs,

        log_line_prefixes: Optional[dict[int, str]] = None,

        numa_options: Optional[NumaOptions] = None,

    ):

        super().__init__(

            name,

            entrypoint,

            args,

            envs,

            logs_specs,

            log_line_prefixes,

        )



                                                                           

        self._running_local_ranks: set[int] = set(range(self.nprocs))

        self._failures: dict[int, ProcessFailure] = {}

        self.subprocess_handlers: dict[int, SubprocessHandler] = {}

        self._numa_options: Optional[NumaOptions] = numa_options



    def _start(self):

        if self.subprocess_handlers:

            raise ValueError(

                "The subprocess handlers already initialized. Most likely the start method got called twice."

            )

        self.subprocess_handlers = {

            local_rank: get_subprocess_handler(

                entrypoint=self.entrypoint,                                                       

                args=self.args[local_rank],

                env=self.envs[local_rank],

                stdout=self.stdouts[local_rank],

                stderr=self.stderrs[local_rank],

                local_rank_id=local_rank,

                numa_options=self._numa_options,

            )

            for local_rank in range(self.nprocs)

        }



    def _poll(self) -> Optional[RunProcsResult]:

        done_local_ranks = set()

        for local_rank in self._running_local_ranks:

            handler = self.subprocess_handlers[local_rank]

            exitcode = handler.proc.poll()

            if exitcode is not None:

                done_local_ranks.add(local_rank)

                if exitcode != 0:                      

                    self._failures[local_rank] = ProcessFailure(

                        local_rank=local_rank,

                        pid=handler.proc.pid,

                        exitcode=exitcode,

                        error_file=self.error_files[local_rank],

                    )

                                                    



        self._running_local_ranks.difference_update(done_local_ranks)



                                                      

        if not self._running_local_ranks or self._failures:

            self.close()                               

            result = RunProcsResult(

                failures=self._failures,

                stdouts=self.stdouts,

                stderrs=self.stderrs,

            )

            if result.is_failed():

                first_failure = min(result.failures.values(), key=lambda f: f.timestamp)

                logger.error(

                    "failed (exitcode: %s) local_rank: %s (pid: %s) of binary: %s",

                    first_failure.exitcode,

                    first_failure.local_rank,

                    first_failure.pid,

                    self.entrypoint,

                )

            else:

                                                                                                          

                result.return_values = dict.fromkeys(range(self.nprocs))



            return result

        else:                                                 

            return None



    def pids(self) -> dict[int, int]:

        return {

            local_rank: sh.proc.pid

            for local_rank, sh in self.subprocess_handlers.items()

        }



    def _close(self, death_sig: signal.Signals, timeout: int = 30) -> None:

        if not self.subprocess_handlers:

            return

        for handler in self.subprocess_handlers.values():

            if handler.proc.poll() is None:

                logger.warning(

                    "Sending process %s closing signal %s",

                    handler.proc.pid,

                    death_sig.name,

                )

                handler.close(death_sig=death_sig)

        end = time.monotonic() + timeout

        for handler in self.subprocess_handlers.values():

            time_to_wait = end - time.monotonic()

            if time_to_wait <= 0:

                break

            try:

                handler.proc.wait(time_to_wait)

            except subprocess.TimeoutExpired:

                                                             

                                                                             

                pass

        for handler in self.subprocess_handlers.values():

            if handler.proc.poll() is None:

                logger.warning(

                    "Unable to shutdown process %s via %s, forcefully exiting via %s",

                    handler.proc.pid,

                    death_sig,

                    _get_kill_signal(),

                )

                handler.close(death_sig=_get_kill_signal())

                handler.proc.wait()

