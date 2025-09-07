                      

                          



                                                  

                      

 

                                                                       

                                                         



import logging

import os

import time

from concurrent.futures.thread import ThreadPoolExecutor

from threading import Event

from typing import Optional, TextIO, TYPE_CHECKING





if TYPE_CHECKING:

    from concurrent.futures._base import Future



__all__ = ["tail_logfile", "TailLog"]



logger = logging.getLogger(__name__)





def tail_logfile(

    header: str, file: str, dst: TextIO, finished: Event, interval_sec: float

):

    while not os.path.exists(file):

        if finished.is_set():

            return

        time.sleep(interval_sec)



    with open(file, errors="replace") as fp:

        while True:

            line = fp.readline()



            if line:

                dst.write(f"{header}{line}")

            else:               

                if finished.is_set():

                                                   

                    break

                else:

                                                      

                                                         

                    time.sleep(interval_sec)





class TailLog:

    



    def __init__(

        self,

        name: str,

        log_files: dict[int, str],

        dst: TextIO,

        log_line_prefixes: Optional[dict[int, str]] = None,

        interval_sec: float = 0.1,

    ):

        n = len(log_files)

        self._threadpool = None

        if n > 0:

            self._threadpool = ThreadPoolExecutor(

                max_workers=n,

                thread_name_prefix=f"{self.__class__.__qualname__}_{name}",

            )



        self._name = name

        self._dst = dst

        self._log_files = log_files

        self._log_line_prefixes = log_line_prefixes

        self._finished_events: dict[int, Event] = {

            local_rank: Event() for local_rank in log_files.keys()

        }

        self._futs: list[Future] = []

        self._interval_sec = interval_sec

        self._stopped = False



    def start(self) -> "TailLog":

        if not self._threadpool:

            return self



        for local_rank, file in self._log_files.items():

            header = f"[{self._name}{local_rank}]:"

            if self._log_line_prefixes and local_rank in self._log_line_prefixes:

                header = self._log_line_prefixes[local_rank]

            self._futs.append(

                self._threadpool.submit(

                    tail_logfile,

                    header=header,

                    file=file,

                    dst=self._dst,

                    finished=self._finished_events[local_rank],

                    interval_sec=self._interval_sec,

                )

            )

        return self



    def stop(self) -> None:

        for finished in self._finished_events.values():

            finished.set()



        for local_rank, f in enumerate(self._futs):

            try:

                f.result()

            except Exception as e:

                logger.error(

                    "error in log tailor for %s%s. %s: %s",

                    self._name,

                    local_rank,

                    e.__class__.__qualname__,

                    e,

                )



        if self._threadpool:

            self._threadpool.shutdown(wait=True)



        self._stopped = True



    def stopped(self) -> bool:

        return self._stopped

