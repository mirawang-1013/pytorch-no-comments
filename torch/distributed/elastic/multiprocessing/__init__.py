                      



                                                  

                      

 

                                                                       

                                                         



"""
Library that launches and manages ``n`` copies of worker subprocesses either specified by a function or a binary.

For functions, it uses ``torch.multiprocessing`` (and therefore python
``multiprocessing``) to spawn/fork worker processes. For binaries it uses python
``subprocessing.Popen`` to create worker processes.


Usage 1: Launching two trainers as a function

::

 from torch.distributed.elastic.multiprocessing import Std, start_processes


 def trainer(a, b, c):
     pass  # train


 # runs two trainers
 # LOCAL_RANK=0 trainer(1,2,3)
 # LOCAL_RANK=1 trainer(4,5,6)
 ctx = start_processes(
     name="trainer",
     entrypoint=trainer,
     args={0: (1, 2, 3), 1: (4, 5, 6)},
     envs={0: {"LOCAL_RANK": 0}, 1: {"LOCAL_RANK": 1}},
     log_dir="/tmp/foobar",
     redirects=Std.ALL,  # write all worker stdout/stderr to a log file
     tee={0: Std.ERR},  # tee only local rank 0's stderr to console
 )

 # waits for all copies of trainer to finish
 ctx.wait()

Usage 2: Launching 2 echo workers as a binary

::

 # same as invoking
 # echo hello
 # echo world > stdout.log
 ctx = start_processes(
         name="echo"
         entrypoint="echo",
         log_dir="/tmp/foobar",
         args={0: "hello", 1: "world"},
         redirects={1: Std.OUT},
        )

Just like ``torch.multiprocessing``, the return value of the function
:func:`start_processes` is a process context (:class:`api.PContext`). If a function
was launched, a :class:`api.MultiprocessContext` is returned and if a binary
was launched a :class:`api.SubprocessContext` is returned. Both are specific
implementations of the parent :class:`api.PContext` class.
"""



from typing import Callable, Optional, Union



from torch.distributed.elastic.multiprocessing.api import (              

    _validate_full_rank,

    DefaultLogsSpecs,

    LogsDest,

    LogsSpecs,

    MultiprocessContext,

    PContext,

    ProcessFailure,

    RunProcsResult,

    SignalException,

    Std,

    SubprocessContext,

    to_map,

)

from torch.distributed.elastic.utils.logging import get_logger

from torch.numa.binding import NumaOptions





__all__ = [

    "start_processes",

    "MultiprocessContext",

    "PContext",

    "ProcessFailure",

    "RunProcsResult",

    "SignalException",

    "Std",

    "LogsDest",

    "LogsSpecs",

    "DefaultLogsSpecs",

    "SubprocessContext",

    "to_map",

]





def start_processes(

    name: str,

    entrypoint: Union[Callable, str],

    args: dict[int, tuple],

    envs: dict[int, dict[str, str]],

    logs_specs: LogsSpecs,

    log_line_prefixes: Optional[dict[int, str]] = None,

    start_method: str = "spawn",

    numa_options: Optional[NumaOptions] = None,

) -> PContext:

    



    nprocs = len(args)

    _validate_full_rank(args, nprocs, "args")

    _validate_full_rank(envs, nprocs, "envs")



    context: PContext

    if isinstance(entrypoint, str):

        context = SubprocessContext(

            name=name,

            entrypoint=entrypoint,

            args=args,

            envs=envs,

            logs_specs=logs_specs,

            log_line_prefixes=log_line_prefixes,

            numa_options=numa_options,

        )

    else:

        context = MultiprocessContext(

            name=name,

            entrypoint=entrypoint,

            args=args,

            envs=envs,

            log_line_prefixes=log_line_prefixes,

            start_method=start_method,

            logs_specs=logs_specs,

            numa_options=numa_options,

        )



    try:

        context.start()

        return context

    except Exception:

        context.close()

        raise

