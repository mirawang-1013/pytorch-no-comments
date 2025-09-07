                          

                                                        

                      

 

                                                                       

                                                         



import io

import json

import os

import select

import signal

import sys

import threading

import time

from typing import Callable, Optional, TypeVar

from typing_extensions import ParamSpec



from torch.distributed.elastic.timer.api import TimerClient, TimerRequest

from torch.distributed.elastic.timer.debug_info_logging import (

    log_debug_info_for_expired_timers,

)

from torch.distributed.elastic.utils.logging import get_logger





_P = ParamSpec("_P")

_R = TypeVar("_R")



__all__ = ["FileTimerClient", "FileTimerRequest", "FileTimerServer"]



logger = get_logger(__name__)





def _retry(max_retries: int, sleep_time: float) -> Callable:

    



    def wrapper(func: Callable[_P, _R]) -> Callable[_P, _R]:

        def wrapper(*args: _P.args, **kwargs: _P.kwargs):

            for i in range(max_retries):

                try:

                    return func(*args, **kwargs)

                except Exception:

                    logger.exception("Error running %s. Retrying...", func.__name__)

                    if i < max_retries - 1:

                        time.sleep(sleep_time)

                    else:

                        raise



        return wrapper



    return wrapper





class FileTimerRequest(TimerRequest):

    



    __slots__ = ["version", "worker_pid", "scope_id", "expiration_time", "signal"]



    def __init__(

        self, worker_pid: int, scope_id: str, expiration_time: float, signal: int = 0

    ) -> None:

        self.version = 1

        self.worker_pid = worker_pid

        self.scope_id = scope_id

        self.expiration_time = expiration_time

        self.signal = signal



    def __eq__(self, other) -> bool:

        if isinstance(other, FileTimerRequest):

            return (

                self.version == other.version

                and self.worker_pid == other.worker_pid

                and self.scope_id == other.scope_id

                and self.expiration_time == other.expiration_time

                and self.signal == other.signal

            )

        return False



    def to_json(self) -> str:

        return json.dumps(

            {

                "version": self.version,

                "pid": self.worker_pid,

                "scope_id": self.scope_id,

                "expiration_time": self.expiration_time,

                "signal": self.signal,

            },

        )





class FileTimerClient(TimerClient):

    



    def __init__(

        self,

        file_path: str,

        signal=(signal.SIGKILL if sys.platform != "win32" else signal.CTRL_C_EVENT),                              

    ) -> None:

        super().__init__()

        self._file_path = file_path

        self.signal = signal



    @_retry(max_retries=10, sleep_time=0.1)

    def _open_non_blocking(self) -> Optional[io.TextIOWrapper]:

                                                                 

                                                                           

                                                                                

                                               

        fd = os.open(self._file_path, os.O_WRONLY | os.O_NONBLOCK)

        return os.fdopen(fd, "wt")



    def _send_request(self, request: FileTimerRequest) -> None:

        try:

            file = self._open_non_blocking()

        except Exception as e:

            raise BrokenPipeError(

                "Could not send the FileTimerRequest because FileTimerServer is not available."

            ) from e

        with file:

            json_request = request.to_json()

                                                                                           

            if len(json_request) > select.PIPE_BUF:

                raise RuntimeError(

                    f"FileTimerRequest larger than {select.PIPE_BUF} bytes "

                    f"is not supported: {json_request}"

                )

            file.write(json_request + "\n")



    def acquire(self, scope_id: str, expiration_time: float) -> None:

        self._send_request(

            request=FileTimerRequest(

                worker_pid=os.getpid(),

                scope_id=scope_id,

                expiration_time=expiration_time,

                signal=self.signal,

            ),

        )



    def release(self, scope_id: str) -> None:

        self._send_request(

            request=FileTimerRequest(

                worker_pid=os.getpid(), scope_id=scope_id, expiration_time=-1, signal=0

            ),

        )





class FileTimerServer:

    



    def __init__(

        self,

        file_path: str,

        run_id: str,

        max_interval: float = 10,

        daemon: bool = True,

        log_event: Optional[Callable[[str, Optional[FileTimerRequest]], None]] = None,

    ) -> None:

        self._file_path = file_path

        self._run_id = run_id

        self._max_interval = max_interval

        self._daemon = daemon

        self._timers: dict[tuple[int, str], FileTimerRequest] = {}

        self._stop_signaled = False

        self._watchdog_thread: Optional[threading.Thread] = None



        self._is_client_started = False

        if os.path.exists(self._file_path):

            os.remove(self._file_path)

        os.mkfifo(self._file_path)

                                                               

        self._request_count = 0

                                                                  

        self._run_once = False

        self._log_event = (

            log_event if log_event is not None else lambda name, request: None

        )

        self._last_progress_time = int(time.time())



    def start(self) -> None:

        logger.info(

            "Starting %s... max_interval=%s, daemon=%s, file_path=%s",

            type(self).__name__,

            self._max_interval,

            self._daemon,

            self._file_path,

        )

        self._watchdog_thread = threading.Thread(

            target=self._watchdog_loop, daemon=self._daemon

        )

        logger.info("Starting watchdog thread...")

        self._watchdog_thread.start()

        self._log_event("watchdog started", None)



    def stop(self) -> None:

        logger.info("Stopping %s", type(self).__name__)

        self._stop_signaled = True

        if self._watchdog_thread:

            logger.info("Stopping watchdog thread...")

            self._watchdog_thread.join(self._max_interval)

            self._watchdog_thread = None

        else:

            logger.info("No watchdog thread running, doing nothing")

        if os.path.exists(self._file_path):

            os.remove(self._file_path)

        self._log_event("watchdog stopped", None)



    def run_once(self) -> None:

        self._run_once = True

        if self._watchdog_thread:

            logger.info("Stopping watchdog thread...")

            self._watchdog_thread.join()

            self._watchdog_thread = None

        else:

            logger.info("No watchdog thread running, doing nothing")

        if os.path.exists(self._file_path):

            os.remove(self._file_path)



    @staticmethod

    def is_process_running(pid: int):

        

        try:

                                                                       

            os.kill(pid, 0)

            return True

        except OSError:

            return False



    def _watchdog_loop(self) -> None:

                                                                  

                                                 

                                                     

                                                                   

                                                               

        try:

            fd = open(self._file_path)

        except Exception:

            logger.exception("Could not open the FileTimerServer pipe")

            raise



        with fd:

            self._is_client_started = True

            while not self._stop_signaled:

                try:

                    run_once = self._run_once

                    self._run_watchdog(fd)

                    if run_once:

                        break

                    self._last_progress_time = int(time.time())

                except Exception:

                    logger.exception("Error running watchdog")



    def _run_watchdog(self, fd: io.TextIOWrapper) -> None:

        timer_requests = self._get_requests(fd, self._max_interval)

        self.register_timers(timer_requests)

        now = time.time()

        reaped_worker_pids = set()

        kill_process = False

        reap_signal = 0



        all_expired_timers = self.get_expired_timers(now)

        log_debug_info_for_expired_timers(

            self._run_id,

            {

                pid: [expired_timer.to_json() for expired_timer in expired_timers]

                for pid, expired_timers in all_expired_timers.items()

            },

        )



        for worker_pid, expired_timers in all_expired_timers.items():

            logger.info(

                "Reaping worker_pid=[%s]. Expired timers: %s",

                worker_pid,

                self._get_scopes(expired_timers),

            )

            reaped_worker_pids.add(worker_pid)

                                                                              

                                                                    

            expired_timers.sort(key=lambda timer: timer.expiration_time)

            signal = 0

            expired_timer = None

            for timer in expired_timers:

                self._log_event("timer expired", timer)

                if timer.signal > 0:

                    signal = timer.signal

                    expired_timer = timer

                    break

            if signal <= 0:

                logger.info(

                    "No signal specified with worker=[%s]. Do not reap it.", worker_pid

                )

                continue

            if self._reap_worker(worker_pid, signal):

                logger.info(

                    "Successfully reaped worker=[%s] with signal=%s", worker_pid, signal

                )

                self._log_event("kill worker process", expired_timer)

                kill_process = True

                reap_signal = signal

            else:

                logger.error(

                    "Error reaping worker=[%s]. Will retry on next watchdog.",

                    worker_pid,

                )

        if kill_process and reap_signal > 0:

            logger.info(

                "Terminating the server process=[%s] because of expired timers",

                os.getpid(),

            )

            self._reap_worker(os.getpid(), reap_signal)



        self.clear_timers(reaped_worker_pids)



    def _get_scopes(self, timer_requests: list[FileTimerRequest]) -> list[str]:

        return [r.scope_id for r in timer_requests]



    def _get_requests(

        self, fd: io.TextIOWrapper, max_interval: float

    ) -> list[FileTimerRequest]:

        start = time.time()

        requests = []

        while not self._stop_signaled or self._run_once:

                                                                                    

                                                                        

                                                                       

                                                                       

                                                                      

                                                                                      

                                                                                       

            json_request = fd.readline()

            if len(json_request) == 0:

                if self._run_once:

                    break

                time.sleep(min(max_interval, 1))

            else:

                request = json.loads(json_request)

                pid = request["pid"]

                scope_id = request["scope_id"]

                expiration_time = request["expiration_time"]

                signal = request["signal"]

                requests.append(

                    FileTimerRequest(

                        worker_pid=pid,

                        scope_id=scope_id,

                        expiration_time=expiration_time,

                        signal=signal,

                    )

                )

            now = time.time()

            if now - start > max_interval:

                break

        return requests



    def register_timers(self, timer_requests: list[FileTimerRequest]) -> None:

        for request in timer_requests:

            pid = request.worker_pid

            scope_id = request.scope_id

            expiration_time = request.expiration_time

            self._request_count += 1



            key = (pid, scope_id)

                                                               

            if expiration_time < 0:

                if key in self._timers:

                    del self._timers[key]

            else:

                self._timers[key] = request



    def clear_timers(self, worker_pids: set[int]) -> None:

        for pid, scope_id in list(self._timers.keys()):

            if pid in worker_pids or not FileTimerServer.is_process_running(pid):

                del self._timers[(pid, scope_id)]



    def get_expired_timers(self, deadline: float) -> dict[int, list[FileTimerRequest]]:

                                    

        expired_timers: dict[int, list[FileTimerRequest]] = {}

        for request in self._timers.values():

            if request.expiration_time <= deadline:

                expired_scopes = expired_timers.setdefault(request.worker_pid, [])

                expired_scopes.append(request)

        return expired_timers



    def _reap_worker(self, worker_pid: int, signal: int) -> bool:

        try:

            os.kill(worker_pid, signal)

            return True

        except ProcessLookupError:

            logger.info("Process with pid=%s does not exist. Skipping", worker_pid)

            return True

        except Exception:

            logger.exception("Error terminating pid=%s", worker_pid)

        return False



    def get_last_progress_time(self) -> int:

        return self._last_progress_time if self._is_client_started else int(time.time())

