import base64

import functools

import itertools

import logging

import multiprocessing

import os

import pickle

import struct

import subprocess

import sys

import threading

import traceback

import typing

from concurrent.futures import Future, ProcessPoolExecutor

from concurrent.futures.process import BrokenProcessPool

from enum import Enum, IntEnum

from typing import Any, Callable, IO, Optional, TypeVar

from typing_extensions import Never, ParamSpec



                                                                           

                                                                            

                                                                              

import torch._thread_safe_fork              

from torch._inductor import config

from torch._inductor.codecache import torch_key

from torch._inductor.compile_worker.tracked_process_pool import (

    TrackedProcessPoolExecutor,

)

from torch._inductor.compile_worker.utils import _async_compile_initializer

from torch._inductor.utils import get_ld_library_path, python_subprocess_env





log = logging.getLogger(__name__)



_P = ParamSpec("_P")

_T = TypeVar("_T")





class MsgHeader(IntEnum):

    ERROR = 0

    SHUTDOWN = 1

    QUIESCE = 2

    WAKEUP = 3

    JOB = 4





def _pack_msg(msg_header: MsgHeader, job_id: int, length: int) -> bytes:

    return struct.pack("nnn", int(msg_header), job_id, length)





def _unpack_msg(data: bytes) -> tuple[MsgHeader, int, int]:

    if not data:

        return MsgHeader.ERROR, -1, -1

    msg_header, job_id, length = struct.unpack("nnn", data)

    return MsgHeader(msg_header), job_id, length





msg_bytes = len(_pack_msg(MsgHeader.JOB, 0, 0))





def _send_msg(

    write_pipe: IO[bytes], msg_header: MsgHeader, job_id: int = -1, data: bytes = b""

) -> None:

    length = len(data)

    write_pipe.write(_pack_msg(msg_header, job_id, length))

    if length > 0:

        write_pipe.write(data)

    write_pipe.flush()





def _recv_msg(read_pipe: IO[bytes]) -> tuple[MsgHeader, int, bytes]:

    msg_header, job_id, length = _unpack_msg(read_pipe.read(msg_bytes))

    data = read_pipe.read(length) if length > 0 else b""

    return msg_header, job_id, data





class _SubprocExceptionInfo:

    



    def __init__(self, details: str) -> None:

        self.details = details





class SubprocException(Exception):

    



    def __init__(self, details: str, name: str = "<unknown>") -> None:

        self.details = details

        super().__init__(

            f"An exception occurred in a subprocess:\n\nName={name}\n{details}"

        )



    def with_name(self, name: str) -> "SubprocException":

        return SubprocException(self.details, name)





class SubprocPickler:

    



    def dumps(self, obj: object) -> bytes:

        return pickle.dumps(obj, pickle.HIGHEST_PROTOCOL)



    def loads(self, data: bytes) -> object:

        return pickle.loads(data)





class SubprocKind(Enum):

    FORK = "fork"

    SPAWN = "spawn"





class SubprocPool:

    



    def __init__(

        self,

        nprocs: int,

        pickler: Optional[SubprocPickler] = None,

        kind: SubprocKind = SubprocKind.FORK,

    ) -> None:

        entry = os.path.join(os.path.dirname(__file__), "__main__.py")

        self.pickler = pickler or SubprocPickler()

        self.kind = kind



        subproc_read_fd, write_fd = os.pipe()

        read_fd, subproc_write_fd = os.pipe()

        self.write_pipe = os.fdopen(write_fd, "wb")

        self.read_pipe = os.fdopen(read_fd, "rb")

        torch_key_str = base64.b64encode(torch_key()).decode("utf-8")



        cmd = [

            sys.executable,

            entry,

            f"--pickler={self.pickler.__class__.__module__}.{self.pickler.__class__.__name__}",

            f"--kind={self.kind.value}",

            f"--workers={nprocs}",

            f"--parent={os.getpid()}",

            f"--read-fd={str(subproc_read_fd)}",

            f"--write-fd={str(subproc_write_fd)}",

            f"--torch-key={torch_key_str}",

        ]

        log_path = None

        self.log_file = None



        if config.worker_suppress_logging:

            log_path = os.devnull

            log.info("Suppressing compile worker output due to config")

        else:

            log_path = config.torchinductor_worker_logpath

            if not log_path:

                log_path = config.get_worker_log_path()



        if log_path:

            self.log_file = open(log_path, "w")



        self.process = subprocess.Popen(

            cmd,

            env={

                **python_subprocess_env(),

                                                                             

                "TORCH_WARM_POOL": "0",

                                                                       

                "LD_LIBRARY_PATH": get_ld_library_path(),

            },

            pass_fds=(subproc_read_fd, subproc_write_fd),

            stdout=self.log_file,

            stderr=self.log_file,

        )

        self.write_lock = threading.Lock()

        self.read_thread = threading.Thread(

            target=self._read_thread, name="InductorSubproc", daemon=True

        )



        self.futures_lock = threading.Lock()

        self.pending_futures: dict[int, Future[Any]] = {}

        self.job_id_count = itertools.count()



        self.running = True



                                                                          

                            

        self.read_thread.start()



    def submit(

        self, job_fn: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs

    ) -> Future[_T]:

        if args or kwargs:

            job_fn = functools.partial(job_fn, *args, **kwargs)

        job_data = self.pickler.dumps(job_fn)

        future: Future[_T]

        with self.futures_lock:

            job_id = next(self.job_id_count)

            self.pending_futures[job_id] = future = Future()

        future.set_running_or_notify_cancel()

        self._send(MsgHeader.JOB, job_id, job_data)

        return future



    def _send(self, msg_header: MsgHeader, job_id: int = -1, data: bytes = b"") -> None:

        with self.write_lock:

            if not self.running:

                raise RuntimeError("Attempting to use a closed pool")

            _send_msg(self.write_pipe, msg_header, job_id, data)



    def _read_thread(self) -> None:

        while True:

            data = b""

            job_id = -1

            try:

                msg_header, job_id, data = _recv_msg(self.read_pipe)

            except Exception:

                                                                                

                            

                log.exception("failure in subproc_pool._recv_msg")

                msg_header = MsgHeader.ERROR



            if msg_header != MsgHeader.JOB:

                                                          

                if self.running:

                    log.warning("SubprocPool unclean exit")

                    self.running = False

                self.read_pipe.close()

                                                 

                self.shutdown()

                return



            try:

                result = self.pickler.loads(data)

            except Exception as e:

                                                                           

                                                                

                log.exception("unpickle failure in SubprocPool._read_thread")

                result = e



            with self.futures_lock:

                if not self.running:

                    return

                if isinstance(result, _SubprocExceptionInfo):

                                                                

                    self.pending_futures[job_id].set_exception(

                        SubprocException(result.details)

                    )

                elif isinstance(result, Exception):

                                                                                

                    self.pending_futures[job_id].set_exception(result)

                else:

                    self.pending_futures[job_id].set_result(result)

                del self.pending_futures[job_id]



    def quiesce(self) -> None:

        self._send(MsgHeader.QUIESCE)



    def wakeup(self) -> None:

        self._send(MsgHeader.WAKEUP)



    def shutdown(self) -> None:

        try:

            with self.write_lock:

                if not self.running:

                    return

                self.running = False

                _send_msg(self.write_pipe, MsgHeader.SHUTDOWN)

                self.write_pipe.close()

            self.process.wait(300)

            if self.log_file:

                self.log_file.close()

        except OSError as e:

            log.warning("Ignored OSError in pool shutdown:  %s", e)

        finally:

            with self.futures_lock:

                for future in self.pending_futures.values():

                    if not future.cancel():

                        future.set_exception(RuntimeError("SubprocPool closed"))

                self.pending_futures.clear()





class SubprocMain:

    



    def __init__(

        self,

        pickler: SubprocPickler,

        kind: SubprocKind,

        nprocs: int,

        read_pipe: IO[bytes],

        write_pipe: IO[bytes],

    ) -> None:

        self.pickler = pickler

        self.kind = kind

        self.read_pipe = read_pipe

        self.write_pipe = write_pipe

        self.write_lock = threading.Lock()

        self.nprocs = nprocs

        self.pool: Optional[ProcessPoolExecutor] = None

        self.running = True



    def main(self) -> None:

        while True:

            msg_header, job_id, data = _recv_msg(self.read_pipe)

            if msg_header == MsgHeader.JOB:

                self.submit(job_id, data)

            elif msg_header == MsgHeader.WAKEUP:

                self._start_pool()

            elif msg_header == MsgHeader.QUIESCE:

                self._quiesce()

            else:

                return self._shutdown()



    def _quiesce(self) -> None:

        if self.pool is not None:

            self.pool.shutdown(wait=False)

            self.pool = None



    def _shutdown(self) -> None:

        with self.write_lock:

            self.running = False

            try:

                _send_msg(self.write_pipe, MsgHeader.SHUTDOWN)

                self.write_pipe.close()

            except BrokenPipeError:

                pass                                   

            self.read_pipe.close()

        self._quiesce()



    def submit(self, job_id: int, data: bytes) -> None:

        while self.running:

            try:

                self._submit_inner(job_id, data)

                return

            except BrokenProcessPool:

                                                                                   

                                                                                  

                                                       

                self.pool = None



    def _submit_inner(self, job_id: int, data: bytes) -> None:

        def callback(fut: Future[Any]) -> None:

            if not self.running:

                return

            try:

                result = fut.result()

            except Exception as e:

                log.exception("Error in subprocess")

                result = self.pickler.dumps(e)

            assert isinstance(result, bytes)

            with self.write_lock:

                if self.running:

                    _send_msg(self.write_pipe, MsgHeader.JOB, job_id, result)

            return



        self._start_pool()

        assert self.pool is not None



        future = self.pool.submit(

            functools.partial(SubprocMain.do_job, self.pickler, data)

        )

        future.add_done_callback(callback)



    def _start_pool(self) -> None:

        if self.pool is not None:

            return



        self.pool = TrackedProcessPoolExecutor(

            self.nprocs,

            mp_context=multiprocessing.get_context(self.kind.value),

            initializer=functools.partial(_async_compile_initializer, os.getpid()),

        )

        multiprocessing.util.Finalize(

            None, self.pool.shutdown, exitpriority=sys.maxsize

        )

        _warm_process_pool(self.pool, self.nprocs)



    @staticmethod

    def do_job(pickler: SubprocPickler, data: bytes) -> bytes:

                                                   

        job = typing.cast(Callable[[], object], pickler.loads(data))



        try:

            result = job()

        except Exception:

            result = _SubprocExceptionInfo(traceback.format_exc())

        return pickler.dumps(result)





AnyPool = typing.Union[ProcessPoolExecutor, SubprocPool]





def _warm_process_pool(pool: ProcessPoolExecutor, n: int) -> None:

                                                                                                                  

                                                                                                                



               

                                                                                          

                                                                                       



                                                                                                        

                                         



                                                                                                                

                                                                                                                



                                                                            



    if hasattr(pool, "_start_queue_management_thread"):

        pool._start_queue_management_thread()

    else:

        for _ in range(n):

            pool._adjust_process_count()

        if hasattr(pool, "_start_executor_manager_thread"):

            pool._start_executor_manager_thread()





class TestException(RuntimeError):

    pass





def raise_testexc() -> Never:

    raise TestException

