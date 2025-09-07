

import enum

import timeit

import textwrap

from typing import overload, Any, Callable, NoReturn, Optional, Union



import torch

from torch.utils.benchmark.utils import common, cpp_jit

from torch.utils.benchmark.utils._stubs import TimerClass, TimeitModuleType

from torch.utils.benchmark.utils.valgrind_wrapper import timer_interface as valgrind_timer_interface





__all__ = ["Timer", "timer", "Language"]





if torch.accelerator.is_available():

    def timer() -> float:

        torch.accelerator.synchronize()

        return timeit.default_timer()

else:

    timer = timeit.default_timer





class Language(enum.Enum):

    PYTHON = 0

    CPP = 1





class CPPTimer:

    def __init__(

        self,

        stmt: str,

        setup: str,

        global_setup: str,

        timer: Callable[[], float],

        globals: dict[str, Any],

    ) -> None:

        if timer is not timeit.default_timer:

            raise NotImplementedError(

                "PyTorch was built with accelerators and an accelerator is present; however "

                "Timer does not yet support accelerator measurements. If your "

                "code is CPU only, pass `timer=timeit.default_timer` to the "

                "Timer's constructor to indicate this. (Note that this will "

                "produce incorrect results if an accelerator is in fact used, as "

                "Timer will not synchronize the accelerator.)"

            )



        if globals:

            raise ValueError("C++ timing does not support globals.")



        self._stmt: str = textwrap.dedent(stmt)

        self._setup: str = textwrap.dedent(setup)

        self._global_setup: str = textwrap.dedent(global_setup)

        self._timeit_module: Optional[TimeitModuleType] = None



    def timeit(self, number: int) -> float:

        if self._timeit_module is None:

            self._timeit_module = cpp_jit.compile_timeit_template(

                stmt=self._stmt,

                setup=self._setup,

                global_setup=self._global_setup,

            )



        return self._timeit_module.timeit(number)





class Timer:

    



    _timer_cls: type[TimerClass] = timeit.Timer



    def __init__(

        self,

        stmt: str = "pass",

        setup: str = "pass",

        global_setup: str = "",

        timer: Callable[[], float] = timer,

        globals: Optional[dict[str, Any]] = None,

        label: Optional[str] = None,

        sub_label: Optional[str] = None,

        description: Optional[str] = None,

        env: Optional[str] = None,

        num_threads: int = 1,

        language: Union[Language, str] = Language.PYTHON,

    ):

        if not isinstance(stmt, str):

            raise ValueError("Currently only a `str` stmt is supported.")



                                                              

                                                            

        self._globals = dict(globals or {})



        timer_kwargs = {}

        if language in (Language.PYTHON, "py", "python"):

                                                                        

            self._globals.setdefault("torch", torch)

            self._language: Language = Language.PYTHON

            if global_setup:

                raise ValueError(

                    f"global_setup is C++ only, got `{global_setup}`. Most "

                    "likely this code can simply be moved to `setup`."

                )



        elif language in (Language.CPP, "cpp", "c++"):

            assert self._timer_cls is timeit.Timer, "_timer_cls has already been swapped."

            self._timer_cls = CPPTimer

            setup = ("" if setup == "pass" else setup)

            self._language = Language.CPP

            timer_kwargs["global_setup"] = global_setup



        else:

            raise ValueError(f"Invalid language `{language}`.")



                                                                            

                                                                           

                                                                              

                                               

                               

                                     

                

                                                 

         

                                                                         

                                                            

        stmt = textwrap.dedent(stmt)

        stmt = (stmt[1:] if stmt and stmt[0] == "\n" else stmt).rstrip()

        setup = textwrap.dedent(setup)

        setup = (setup[1:] if setup and setup[0] == "\n" else setup).rstrip()



        self._timer = self._timer_cls(

            stmt=stmt,

            setup=setup,

            timer=timer,

            globals=valgrind_timer_interface.CopyIfCallgrind.unwrap_all(self._globals),

            **timer_kwargs,

        )

        self._task_spec = common.TaskSpec(

            stmt=stmt,

            setup=setup,

            global_setup=global_setup,

            label=label,

            sub_label=sub_label,

            description=description,

            env=env,

            num_threads=num_threads,

        )



    def _timeit(self, number: int) -> float:

                                                                               

                                                                         

        return max(self._timer.timeit(number), 1e-9)



    def timeit(self, number: int = 1000000) -> common.Measurement:

        

        with common.set_torch_threads(self._task_spec.num_threads):

                    

            self._timeit(number=max(int(number // 100), 2))



            return common.Measurement(

                number_per_run=number,

                raw_times=[self._timeit(number=number)],

                task_spec=self._task_spec

            )



    def repeat(self, repeat: int = -1, number: int = -1) -> None:

        raise NotImplementedError("See `Timer.blocked_autorange.`")



    def autorange(self, callback: Optional[Callable[[int, float], NoReturn]] = None) -> None:

        raise NotImplementedError("See `Timer.blocked_autorange.`")



    def _threaded_measurement_loop(

        self,

        number: int,

        time_hook: Callable[[], float],

        stop_hook: Callable[[list[float]], bool],

        min_run_time: float,

        max_run_time: Optional[float] = None,

        callback: Optional[Callable[[int, float], NoReturn]] = None

    ) -> list[float]:

        total_time = 0.0

        can_stop = False

        times: list[float] = []

        with common.set_torch_threads(self._task_spec.num_threads):

            while (total_time < min_run_time) or (not can_stop):

                time_spent = time_hook()

                times.append(time_spent)

                total_time += time_spent

                if callback:

                    callback(number, time_spent)

                can_stop = stop_hook(times)

                if max_run_time and total_time > max_run_time:

                    break

        return times



    def _estimate_block_size(self, min_run_time: float) -> int:

        with common.set_torch_threads(self._task_spec.num_threads):

                                                                             

                                                                       

            overhead = torch.tensor([self._timeit(0) for _ in range(5)]).median().item()

            number = 1

            while True:

                time_taken = self._timeit(number)

                relative_overhead = overhead / time_taken

                if relative_overhead <= 1e-4 and time_taken >= min_run_time / 1000:

                    break

                if time_taken > min_run_time:

                    break

                                                          

                if number * 10 > 2147483647:

                    break

                number *= 10

        return number



    def blocked_autorange(

        self,

        callback: Optional[Callable[[int, float], NoReturn]] = None,

        min_run_time: float = 0.2,

    ) -> common.Measurement:

        

        number = self._estimate_block_size(min_run_time)



        def time_hook() -> float:

            return self._timeit(number)



        def stop_hook(times: list[float]) -> bool:

            return True



        times = self._threaded_measurement_loop(

            number, time_hook, stop_hook,

            min_run_time=min_run_time,

            callback=callback)



        return common.Measurement(

            number_per_run=number,

            raw_times=times,

            task_spec=self._task_spec

        )



    def adaptive_autorange(

            self,

            threshold: float = 0.1,

            *,

            min_run_time: float = 0.01,

            max_run_time: float = 10.0,

            callback: Optional[Callable[[int, float], NoReturn]] = None,

    ) -> common.Measurement:

        

        number = self._estimate_block_size(min_run_time=0.05)



        def time_hook() -> float:

            return self._timeit(number)



        def stop_hook(times: list[float]) -> bool:

            if len(times) > 3:

                return common.Measurement(

                    number_per_run=number,

                    raw_times=times,

                    task_spec=self._task_spec

                ).meets_confidence(threshold=threshold)

            return False

        times = self._threaded_measurement_loop(

            number, time_hook, stop_hook, min_run_time, max_run_time, callback=callback)



        return common.Measurement(

            number_per_run=number,

            raw_times=times,

            task_spec=self._task_spec

        )



    @overload

    def collect_callgrind(

        self,

        number: int,

        *,

        repeats: None,

        collect_baseline: bool,

        retain_out_file: bool,

    ) -> valgrind_timer_interface.CallgrindStats:

        ...



    @overload

    def collect_callgrind(

        self,

        number: int,

        *,

        repeats: int,

        collect_baseline: bool,

        retain_out_file: bool,

    ) -> tuple[valgrind_timer_interface.CallgrindStats, ...]:

        ...



    def collect_callgrind(

        self,

        number: int = 100,

        *,

        repeats: Optional[int] = None,

        collect_baseline: bool = True,

        retain_out_file: bool = False,

    ) -> Any:

        

        if not isinstance(self._task_spec.stmt, str):

            raise ValueError("`collect_callgrind` currently only supports string `stmt`")



        if repeats is not None and repeats < 1:

            raise ValueError("If specified, `repeats` must be >= 1")



                                                                                        

                                                                                     

                                                                 

        self._timeit(1)

        is_python = (self._language == Language.PYTHON)

        assert is_python or not self._globals

        result = valgrind_timer_interface.wrapper_singleton().collect_callgrind(

            task_spec=self._task_spec,

            globals=self._globals,

            number=number,

            repeats=repeats or 1,

            collect_baseline=collect_baseline and is_python,

            is_python=is_python,

            retain_out_file=retain_out_file,

        )



        return (result[0] if repeats is None else result)

