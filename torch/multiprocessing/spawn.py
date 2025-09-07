                          

import logging

import multiprocessing

import multiprocessing.connection

import os

import pickle

import signal

import sys

import tempfile

import time

import warnings

from concurrent.futures import as_completed, ThreadPoolExecutor

from typing import Optional



from torch.numa.binding import (

    maybe_temporarily_apply_numa_binding_to_current_thread,

    NumaOptions,

)



from . import _prctl_pr_set_pdeathsig                              





ENV_VAR_PARALLEL_START = "TORCH_MP_PARALLEL_START"



log = logging.getLogger(__name__)



__all__ = [

    "ProcessContext",

    "ProcessException",

    "ProcessExitedException",

    "ProcessRaisedException",

    "spawn",

    "SpawnContext",

    "start_processes",

]





class ProcessException(Exception):

    __slots__ = ["error_index", "error_pid"]



    def __init__(self, msg: str, error_index: int, pid: int):

        super().__init__(msg)

        self.msg = msg

        self.error_index = error_index

        self.pid = pid



    def __reduce__(self):

        return type(self), (self.msg, self.error_index, self.pid)





class ProcessRaisedException(ProcessException):

    



    def __init__(

        self,

        msg: str,

        error_index: int,

        error_pid: int,

    ):

        super().__init__(msg, error_index, error_pid)





class ProcessExitedException(ProcessException):

    



    __slots__ = ["exit_code"]



    def __init__(

        self,

        msg: str,

        error_index: int,

        error_pid: int,

        exit_code: int,

        signal_name: Optional[str] = None,

    ):

        super().__init__(msg, error_index, error_pid)

        self.exit_code = exit_code

        self.signal_name = signal_name



    def __reduce__(self):

        return (

            type(self),

            (self.msg, self.error_index, self.pid, self.exit_code, self.signal_name),

        )





def _wrap(fn, i, args, error_file):

                                               

                                                                 

                                                                 

                                                          

    _prctl_pr_set_pdeathsig(signal.SIGINT)



    try:

        fn(i, *args)

    except KeyboardInterrupt:

        pass                                        

    except Exception:

                                                                           

        import traceback



        with open(error_file, "wb") as fh:

            pickle.dump(traceback.format_exc(), fh)

        sys.exit(1)





class ProcessContext:

    def __init__(self, processes, error_files):

        self.error_files = error_files

        self.processes = processes

        self.sentinels = {

            process.sentinel: index for index, process in enumerate(processes)

        }



    def pids(self):

        return [int(process.pid) for process in self.processes]



    def _join_procs_with_timeout(self, timeout: float):

        

        end = time.monotonic() + timeout

        for process in self.processes:

            time_to_wait = max(0, end - time.monotonic())

            process.join(time_to_wait)



    def join(

        self, timeout: Optional[float] = None, grace_period: Optional[float] = None

    ):

        

                                                                  

        if len(self.sentinels) == 0:

            return True



                                                                 

        ready = multiprocessing.connection.wait(

            self.sentinels.keys(),

            timeout=timeout,

        )



        error_index = None

        for sentinel in ready:

            index = self.sentinels.pop(sentinel)

            process = self.processes[index]

            process.join()

            if process.exitcode != 0:

                error_index = index

                break



                                       

        if error_index is None:

                                                                   

            return len(self.sentinels) == 0

                                                                     

                                                                           

        if grace_period is not None:

            self._join_procs_with_timeout(grace_period)

                                                                            

        for process in self.processes:

            if process.is_alive():

                log.warning("Terminating process %s via signal SIGTERM", process.pid)

                process.terminate()



                                                                                 

                                                                    

                                                                        

                                                                         

                                       

        self._join_procs_with_timeout(30 if grace_period is None else grace_period)

        for process in self.processes:

            if process.is_alive():

                log.warning(

                    "Unable to shutdown process %s via SIGTERM , forcefully exiting via SIGKILL",

                    process.pid,

                )

                process.kill()

            process.join()



                                                               

        failed_process = self.processes[error_index]

        if not os.access(self.error_files[error_index], os.R_OK):

            exitcode = self.processes[error_index].exitcode

            if exitcode < 0:

                try:

                    name = signal.Signals(-exitcode).name

                except ValueError:

                    name = f"<Unknown signal {-exitcode}>"

                raise ProcessExitedException(

                    f"process {error_index:d} terminated with signal {name}",

                    error_index=error_index,

                    error_pid=failed_process.pid,

                    exit_code=exitcode,

                    signal_name=name,

                )

            else:

                raise ProcessExitedException(

                    f"process {error_index:d} terminated with exit code {exitcode:d}",

                    error_index=error_index,

                    error_pid=failed_process.pid,

                    exit_code=exitcode,

                )



        with open(self.error_files[error_index], "rb") as fh:

            original_trace = pickle.load(fh)

        msg = f"\n\n-- Process {error_index:d} terminated with the following error:\n"

        msg += original_trace

        raise ProcessRaisedException(msg, error_index, failed_process.pid)





class SpawnContext(ProcessContext):

    def __init__(self, processes, error_files):

        warnings.warn("SpawnContext is renamed to ProcessContext since 1.4 release.")

        super().__init__(processes, error_files)





                         

                                                                                        

                                                                                     

                                                                                       

                                                                                    

                                                                                  

                                                                                     

                       

def start_processes(

    fn,

    args=(),

    nprocs=1,

    join=True,

    daemon=False,

    start_method="spawn",

    numa_options: Optional[NumaOptions] = None,

):

                                                                                                      

                                                                                 

                                                                                                

                                                                                 

    if (

        start_method == "forkserver"

        and os.environ.get(ENV_VAR_PARALLEL_START, "0") == "1"

    ):

        log.info("Starting processes in parallel.")

        start_parallel = True

    else:

                                                                            

        start_parallel = False



    mp = multiprocessing.get_context(start_method)

    error_files = [None] * nprocs

    processes = [None] * nprocs



    def start_process(i):

                                                                     

                                                               

                                                                    

                                                               

                                                                      

                                    

        tf = tempfile.NamedTemporaryFile(

            prefix="pytorch-errorfile-", suffix=".pickle", delete=False

        )

        tf.close()

        os.unlink(tf.name)



        process = mp.Process(

            target=_wrap,

            args=(fn, i, args, tf.name),

            daemon=daemon,

        )



                                                                               

                                                                                

                                         

                                                                

                

                                                                       

                                                                 

                                                   

                                                                  

                                                                     

                                                                     

                                                                       

                                                                       

        with maybe_temporarily_apply_numa_binding_to_current_thread(

            gpu_index=i, numa_options=numa_options

        ):

            process.start()

        return i, process, tf.name



    if not start_parallel:

        for i in range(nprocs):

            idx, process, tf_name = start_process(i)

            error_files[idx] = tf_name

            processes[idx] = process

    else:

        with ThreadPoolExecutor(max_workers=nprocs) as executor:

            futures = [executor.submit(start_process, i) for i in range(nprocs)]

            for fut in as_completed(futures):

                idx, process, tf_name = fut.result()

                                                            

                error_files[idx] = tf_name

                processes[idx] = process

    context = ProcessContext(processes, error_files)

    if not join:

        return context



                                                                

    while not context.join():

        pass





def spawn(fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"):

    

    if start_method != "spawn":

        msg = (

            f"This method only supports start_method=spawn (got: {start_method}).\n"

            "To use a different start_method use:\n\t\t"

            " torch.multiprocessing.start_processes(...)"

        )

        warnings.warn(msg, FutureWarning, stacklevel=2)

    return start_processes(fn, args, nprocs, join, daemon, start_method="spawn")

