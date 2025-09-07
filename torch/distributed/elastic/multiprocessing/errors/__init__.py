                      

                          



                                                  

                      

 

                                                                       

                                                         



"""
Each host in a distributed PyTorch job runs with a single TorchElastic agent,
and multiple workers (as children processes of the TorchElastic agent).
Since the workers are user-provided (your PyTorch script/job), TorchElastic
has a way to propagate errors on the trainers through the agent and up to the
scheduler, which ultimately informs the end-user about the state of the job
and applies any retry policies.

TorchElastic categorizes errors into 3 categories:

+----------------+----------------+--------------------------------------------------------------+
| Category       | Sub-Category   |  Description                                                 |
+================+================+==============================================================+
| User Error     | Input Error    | invalid inputs to TorchElastic APIs (e.g. min > max nodes)   |
|                +----------------+--------------------------------------------------------------+
|                | Worker Failure | any failures on the worker child process                     |
+----------------+----------------+--------------------------------------------------------------+
| Platform Error |      n/a       | failures caused by the agent                                 |
+----------------+----------------+--------------------------------------------------------------+
| Infra Error    |      n/a       | failures outside the domain of the agent and workers         |
|                |                | (e.g. host failures)                                         |
+----------------+----------------+--------------------------------------------------------------+

All errors other than "Worker Failure" are either raised canonically from the
agent process or implicitly or explicitly crash the agent process. So the
standard language (python) provided exception handling strategies apply.

Worker Failures are special because the exception/failure originates on a different
process from the agent so the error needs to be propagated inter-process
(e.g. the agent cannot simply ``try-catch`` an exception raised on the worker process).

TorchElastic agents use :func:`torch.distributed.elastic.multiprocessing.start_processes`
to launch the workers which has a simple file based inter-process error propagation
built-in.

Any function or binary entrypoint decorated with :func:`record`
will write uncaught exceptions (with the trace information) to a file specified by the
environment variable ``TORCHELASTIC_ERROR_FILE``. The parent process (e.g. agent)
sets this env var on each child it launches, then aggregates the error files for all
children, and propagates the one with the **smallest** timestamp (e.g. the **first** error).
"""



import json

import os

import signal

import socket

import time

from dataclasses import dataclass, field

from datetime import datetime

from functools import wraps

from string import Template

from typing import Any, Callable, Optional, TypeVar, Union

from typing_extensions import ParamSpec



from torch.distributed.elastic.utils.logging import get_logger



from .error_handler import ErrorHandler              

from .handlers import get_error_handler              





__all__ = [

    "ProcessFailure",

    "ChildFailedError",

    "record",

    "ErrorHandler",

    "get_error_handler",

]



logger = get_logger(__name__)





JSON = dict



_EMPTY_ERROR_DATA = {"message": "<NONE>"}

_NOT_AVAILABLE = "<N/A>"



_R = TypeVar("_R")

_P = ParamSpec("_P")





@dataclass

class ProcessFailure:

    



    local_rank: int

    pid: int

    exitcode: int

    error_file: str

    error_file_data: JSON = field(init=False)

    message: str = field(init=False)

    timestamp: int = field(init=False)



    def __post_init__(self):

        self.error_file_data = _EMPTY_ERROR_DATA

        if os.path.isfile(self.error_file):

            try:

                with open(self.error_file) as fp:

                    self.error_file_data = json.load(fp)

                    logger.debug(

                        "User process failed with error data: %s",

                        json.dumps(self.error_file_data, indent=2),

                    )

                    self.message, self.timestamp = self._get_error_data(

                        self.error_file_data

                    )

            except Exception:

                logger.exception("Failed to parse reply file: %s", self.error_file)

                raise

        else:

            self._set_no_reply_file()



                                                               

        if not self.message:

                                                                     

            if self.exitcode < 0:

                self.message = (

                    f"Signal {-self.exitcode} ({self.signal_name()})"

                    f" received by PID {self.pid}"

                )

            else:

                self.message = "To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html"



    def _get_error_data(self, error_file_data: dict[str, Any]) -> tuple[str, int]:

        message = error_file_data["message"]

        if isinstance(message, str):

            timestamp = int(error_file_data.get("timestamp", 0))

        else:

            timestamp = int(message["extraInfo"]["timestamp"])

        return (message, timestamp)



    def _set_no_reply_file(self):

        self.error_file = _NOT_AVAILABLE

        self.error_file_data = _EMPTY_ERROR_DATA

        self.message = ""

        self.timestamp = int(time.time())



    def signal_name(self) -> str:

        if self.exitcode < 0:

                                                                                      

                                                                           

            try:

                return signal.Signals(-self.exitcode).name

            except Exception:

                return _NOT_AVAILABLE

        else:

            return _NOT_AVAILABLE



    def timestamp_isoformat(self):

        

        return datetime.fromtimestamp(self.timestamp).isoformat(sep="_")





GlobalRank = int



_FAILURE_FORMAT_TEMPLATE = """[${idx}]:
  time      : ${time}
  host      : ${hostname}
  rank      : ${rank} (local_rank: ${local_rank})
  exitcode  : ${exitcode} (pid: ${pid})
  error_file: ${error_file}
  traceback : ${message}"""



                                                  

_MSG_FORMAT_TEMPLATE = """
${boarder}
${title}
${section}
Failures:
${other_failures}
${section}
Root Cause (first observed failure):
${root_failure}
${boarder}"""





class ChildFailedError(Exception):

    



    def __init__(self, name: str, failures: dict[GlobalRank, ProcessFailure]):

        self.name = name

        self.failures = failures

        assert (

            self.failures

        )                                                                    

        super().__init__(self.format_msg())



    def get_first_failure(self) -> tuple[GlobalRank, ProcessFailure]:

        rank = min(self.failures.keys(), key=lambda r: self.failures[r].timestamp)

        return rank, self.failures[rank]



    def format_msg(self, boarder_delim="=", section_delim="-"):

        title = f"{self.name} FAILED"

        root_rank, _root_failure = self.get_first_failure()



        root_failure_fmt: str = ""

        other_failures_fmt: list[str] = []

        width = len(title)

        for idx, (rank, failure) in enumerate(self.failures.items()):

            fmt, w = self._format_failure(idx, rank, failure)

            width = max(width, w)

            if rank == root_rank:

                root_failure_fmt = fmt

            else:

                other_failures_fmt.append(fmt)



                                 

        width = min(width, 60)



        return Template(_MSG_FORMAT_TEMPLATE).substitute(

            boarder=boarder_delim * width,

            title=title,

            section=section_delim * width,

            root_failure=root_failure_fmt,

            other_failures="\n".join(other_failures_fmt or ["  <NO_OTHER_FAILURES>"]),

        )



    def _format_failure(

        self, idx: int, rank: int, failure: ProcessFailure

    ) -> tuple[str, int]:

                                                                                                         

                                      

                                                                                            

                                  

                                                                              

                                                         

                                                                

                                                         

        msg = failure.message

        if isinstance(failure.message, dict):

            msg = (

                failure.message.get("extraInfo", {})

                .get("py_callstack", failure.message.get("message", "<N/A>"))

                .replace("\n", "\n  ")                                    

            )



        fmt = Template(_FAILURE_FORMAT_TEMPLATE).substitute(

            idx=idx,

            time=failure.timestamp_isoformat(),

            hostname=socket.getfqdn(),

            rank=rank,

            local_rank=failure.local_rank,

            exitcode=failure.exitcode,

            pid=failure.pid,

            error_file=failure.error_file,

            message=msg,

        )

        width = 0

        for line in fmt.split("\n"):

            width = max(width, len(line))

        return fmt, width





def record(

    fn: Callable[_P, _R], error_handler: Optional[ErrorHandler] = None

) -> Callable[_P, Union[_R, None]]:

    

    if not error_handler:

        error_handler = get_error_handler()



    def wrap(f: Callable[_P, _R]) -> Callable[_P, Union[_R, None]]:

        @wraps(f)

        def wrapper(*args: _P.args, **kwargs: _P.kwargs):

            assert error_handler is not None                                   

            error_handler.initialize()

            try:

                return f(*args, **kwargs)

            except SystemExit as se:

                                                                                           

                                                        

                if se.code == 0:

                    return None

                else:

                    raise

            except ChildFailedError as e:

                rank, failure = e.get_first_failure()

                if failure.error_file != _NOT_AVAILABLE:

                    error_handler.dump_error_file(failure.error_file, failure.exitcode)

                else:

                    logger.info(

                        (

                            "local_rank %s FAILED with no error file."

                            " Decorate your entrypoint fn with @record for traceback info."

                            " See: https://pytorch.org/docs/stable/elastic/errors.html",

                            rank,

                        )

                    )

                raise

            except Exception as e:

                error_handler.record_exception(e)

                raise



        return wrapper



    return wrap(fn)

