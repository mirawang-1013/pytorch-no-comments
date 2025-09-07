                          

                                                  

                      

 

                                                                       

                                                         

import abc

import logging

import threading

import time

from contextlib import contextmanager

from inspect import getframeinfo, stack

from typing import Any, Optional





__all__ = [

    "TimerRequest",

    "TimerClient",

    "RequestQueue",

    "TimerServer",

    "configure",

    "expires",

]



logger = logging.getLogger(__name__)





class TimerRequest:

    



    __slots__ = ["worker_id", "scope_id", "expiration_time"]



    def __init__(self, worker_id: Any, scope_id: str, expiration_time: float):

        self.worker_id = worker_id

        self.scope_id = scope_id

        self.expiration_time = expiration_time



    def __eq__(self, other):

        if isinstance(other, TimerRequest):

            return (

                self.worker_id == other.worker_id

                and self.scope_id == other.scope_id

                and self.expiration_time == other.expiration_time

            )

        return False





class TimerClient(abc.ABC):

    



    @abc.abstractmethod

    def acquire(self, scope_id: str, expiration_time: float) -> None:

        



    @abc.abstractmethod

    def release(self, scope_id: str):

        





class RequestQueue(abc.ABC):

    



    @abc.abstractmethod

    def size(self) -> int:

        



    @abc.abstractmethod

    def get(self, size: int, timeout: float) -> list[TimerRequest]:

        





class TimerServer(abc.ABC):

    



    def __init__(

        self, request_queue: RequestQueue, max_interval: float, daemon: bool = True

    ):

        

        super().__init__()

        self._request_queue = request_queue

        self._max_interval = max_interval

        self._daemon = daemon

        self._watchdog_thread: Optional[threading.Thread] = None

        self._stop_signaled = False



    @abc.abstractmethod

    def register_timers(self, timer_requests: list[TimerRequest]) -> None:

        



    @abc.abstractmethod

    def clear_timers(self, worker_ids: set[Any]) -> None:

        



    @abc.abstractmethod

    def get_expired_timers(self, deadline: float) -> dict[str, list[TimerRequest]]:

        



    @abc.abstractmethod

    def _reap_worker(self, worker_id: Any) -> bool:

        



    def _reap_worker_no_throw(self, worker_id: Any) -> bool:

        

        try:

            return self._reap_worker(worker_id)

        except Exception:

            logger.exception(

                "Uncaught exception thrown from _reap_worker(), "

                "check that the implementation correctly catches exceptions",

            )

            return True



    def _watchdog_loop(self):

        while not self._stop_signaled:

            try:

                self._run_watchdog()

            except Exception:

                logger.exception("Error running watchdog")



    def _run_watchdog(self):

        batch_size = max(1, self._request_queue.size())

        timer_requests = self._request_queue.get(batch_size, self._max_interval)

        self.register_timers(timer_requests)

        now = time.time()

        reaped_worker_ids = set()

        for worker_id, expired_timers in self.get_expired_timers(now).items():

            logger.info(

                "Reaping worker_id=[%s]. Expired timers: %s",

                worker_id,

                self._get_scopes(expired_timers),

            )

            if self._reap_worker_no_throw(worker_id):

                logger.info("Successfully reaped worker=[%s]", worker_id)

                reaped_worker_ids.add(worker_id)

            else:

                logger.error(

                    "Error reaping worker=[%s]. Will retry on next watchdog.", worker_id

                )

        self.clear_timers(reaped_worker_ids)



    def _get_scopes(self, timer_requests):

        return [r.scope_id for r in timer_requests]



    def start(self) -> None:

        logger.info(

            "Starting %s... max_interval=%s, daemon=%s",

            type(self).__name__,

            self._max_interval,

            self._daemon,

        )

        self._watchdog_thread = threading.Thread(

            target=self._watchdog_loop, daemon=self._daemon

        )

        logger.info("Starting watchdog thread...")

        self._watchdog_thread.start()



    def stop(self) -> None:

        logger.info("Stopping %s", type(self).__name__)

        self._stop_signaled = True

        if self._watchdog_thread:

            logger.info("Stopping watchdog thread...")

            self._watchdog_thread.join(self._max_interval)

            self._watchdog_thread = None

        else:

            logger.info("No watchdog thread running, doing nothing")





_timer_client: Optional[TimerClient] = None





def configure(timer_client: TimerClient):

    

    global _timer_client

    _timer_client = timer_client

    logger.info("Timer client configured to: %s", type(_timer_client).__name__)





@contextmanager

def expires(

    after: float, scope: Optional[str] = None, client: Optional[TimerClient] = None

):

    

    if client is None:

        if _timer_client is None:

            raise RuntimeError("Configure timer client before using countdown timers.")

        client = _timer_client

    if scope is None:

                                       

        caller = getframeinfo(stack()[1][0])

        scope = f"{caller.filename}#{caller.lineno}"

    expiration = time.time() + after

    client.acquire(scope, expiration)

    try:

        yield

    finally:

        client.release(scope)

