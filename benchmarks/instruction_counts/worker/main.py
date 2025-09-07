



import argparse

import dataclasses

import io

import os

import pickle

import sys

import timeit

import traceback

from typing import Any, TYPE_CHECKING, Union





if TYPE_CHECKING:

                                                                               

                                                                      

                      

    from torch.utils.benchmark.utils.timer import Language, Timer

    from torch.utils.benchmark.utils.valgrind_wrapper.timer_interface import (

        CallgrindStats,

    )



else:

    from torch.utils.benchmark import CallgrindStats, Language, Timer





WORKER_PATH = os.path.abspath(__file__)





                                                                               

                                                                               

                                                                               



                                                                              

                                                                         

                                                                          

                                

MIN_RUN_TIME = 5



                                                                               

                                                                              

                                                

CALLGRIND_NUMBER = 100

CALLGRIND_REPEATS = 5





@dataclasses.dataclass(frozen=True)

class WorkerTimerArgs:

    



    stmt: str

    setup: str = "pass"

    global_setup: str = ""

    num_threads: int = 1

    language: Language = Language.PYTHON





@dataclasses.dataclass(frozen=True)

class WorkerOutput:

                                                                                  

    wall_times: tuple[float, ...]

    instructions: tuple[int, ...]





@dataclasses.dataclass(frozen=True)

class WorkerFailure:

                                                                       

                                                                            

                                                                         

                                                                            

    failure_trace: str





class WorkerUnpickler(pickle.Unpickler):

    def find_class(self, module: str, name: str) -> Any:

        

        symbol_map = {

                                                                             

            "WorkerTimerArgs": WorkerTimerArgs,

            "WorkerOutput": WorkerOutput,

            "WorkerFailure": WorkerFailure,

        }



        if name in symbol_map:

            return symbol_map[name]



        return super().find_class(module, name)



    def load_input(self) -> WorkerTimerArgs:

        result = self.load()

        assert isinstance(result, WorkerTimerArgs)

        return result



    def load_output(self) -> Union[WorkerTimerArgs, WorkerOutput, WorkerFailure]:

        

        result = self.load()

        assert isinstance(result, (WorkerTimerArgs, WorkerOutput, WorkerFailure))

        return result





                                                                               

                                                                               

                                                                               





def _run(timer_args: WorkerTimerArgs) -> WorkerOutput:

    timer = Timer(

        stmt=timer_args.stmt,

        setup=timer_args.setup or "pass",

        global_setup=timer_args.global_setup,

                                                                     

        timer=timeit.default_timer,

        num_threads=timer_args.num_threads,

        language=timer_args.language,

    )



    m = timer.blocked_autorange(min_run_time=MIN_RUN_TIME)



    stats: tuple[CallgrindStats, ...] = timer.collect_callgrind(

        number=CALLGRIND_NUMBER,

        collect_baseline=False,

        repeats=CALLGRIND_REPEATS,

        retain_out_file=False,

    )



    return WorkerOutput(

        wall_times=tuple(m.times),

        instructions=tuple(s.counts(denoise=True) for s in stats),

    )





def main(communication_file: str) -> None:

    result: Union[WorkerOutput, WorkerFailure]

    try:

        with open(communication_file, "rb") as f:

            timer_args: WorkerTimerArgs = WorkerUnpickler(f).load_input()

            assert isinstance(timer_args, WorkerTimerArgs)

        result = _run(timer_args)



    except KeyboardInterrupt:

                                     

        sys.exit()



    except BaseException:              

        trace_f = io.StringIO()

        traceback.print_exc(file=trace_f)

        result = WorkerFailure(failure_trace=trace_f.getvalue())



    if not os.path.exists(os.path.split(communication_file)[0]):

                                                                             

                                                             

        print(f"Orphaned worker {os.getpid()} exiting.")

        return



    with open(communication_file, "wb") as f:

        pickle.dump(result, f)





if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--communication-file", "--communication_file", type=str)

    communication_file = parser.parse_args().communication_file

    main(communication_file)

