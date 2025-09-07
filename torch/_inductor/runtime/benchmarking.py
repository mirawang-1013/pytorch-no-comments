import inspect

import time

from functools import cached_property, wraps

from itertools import chain

from statistics import median

from typing import Any, Callable, Optional, Union

from typing_extensions import Concatenate, ParamSpec, Self, TypeVar



import torch

from torch._dynamo.utils import counters, dynamo_timed

from torch._inductor.config import use_experimental_benchmarker





logger = torch._logging.getArtifactLogger(__name__, "benchmarking")

use_experimental_benchmarker = (

    use_experimental_benchmarker and torch.cuda.is_available()

)





MILLISECONDS_PER_SECOND = 1000



P = ParamSpec("P")

T = TypeVar("T")





def time_and_count(

    fn: Callable[Concatenate[Any, P], T],

) -> Callable[Concatenate[Any, P], T]:

    



    @wraps(fn)

    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:

        fn_qual_name = f"{self.__class__.__name__}.{fn.__name__}"

        counters["inductor"][f"benchmarking.{fn_qual_name}"] += 1

        with dynamo_timed(fn_qual_name, log_pt2_compile_event=False):

            return fn(self, *args, **kwargs)



    return wrapper





class Benchmarker:

    def __init__(self: Self) -> None:

        pass



    @time_and_count

    def benchmark(

        self: Self,

        fn: Callable[..., Any],

        fn_args: tuple[Any, ...],

        fn_kwargs: dict[str, Any],

        **kwargs: Any,

    ) -> float:

        

        inferred_device = None

        for arg_or_kwarg in chain(fn_args, fn_kwargs.values()):

            if not isinstance(arg_or_kwarg, torch.Tensor):

                continue

            if inferred_device is None:

                inferred_device = arg_or_kwarg.device

            elif arg_or_kwarg.device != inferred_device:

                raise ValueError(

                    "Can't safely infer the device type of `fn` with multiple device types in `fn_args` and `fn_kwargs`!"

                )

        if inferred_device is None:

            raise ValueError(

                "Can't safely infer the device type of `fn` with no device types in `fn_args` or `fn_kwargs`! You should be calling `.benchmark_cpu` or `.benchmark_gpu` directly."              

            )

        _callable = lambda: fn(*fn_args, **fn_kwargs)              

        if inferred_device == torch.device("cpu"):

            return self.benchmark_cpu(_callable, **kwargs)

                                                                                                   

                                                                                                 

                                                                   

        return self.benchmark_gpu(_callable, **kwargs)



    @time_and_count

    def benchmark_cpu(

        self: Self, _callable: Callable[[], Any], warmup: int = 20, rep: int = 100

    ) -> float:

        



        def run_for(ms: int) -> list[float]:

            timings = []

            run_start_t = time.perf_counter()

            while True:

                start_t = time.perf_counter()

                _callable()

                end_t = time.perf_counter()

                timings.append((end_t - start_t) * MILLISECONDS_PER_SECOND)

                if ((end_t - run_start_t) * MILLISECONDS_PER_SECOND) > ms:

                    break

            return timings



        run_for(warmup)

        return median(run_for(rep))



    @time_and_count

    def benchmark_gpu(self: Self, *args: Any, **kwargs: Any) -> float:

        raise NotImplementedError





class TritonBenchmarker(Benchmarker):

    @cached_property

    def triton_do_bench(self: Self) -> Callable[..., Any]:

        

        try:

            from triton.testing import do_bench

        except ImportError as e:

            raise NotImplementedError("requires Triton") from e

        return do_bench



    @time_and_count

    def benchmark_gpu(self: Self, _callable: Callable[[], Any], **kwargs: Any) -> float:

        

        do_bench_params = inspect.signature(self.triton_do_bench).parameters

        for kwarg in list(kwargs.keys()):

            if kwarg not in do_bench_params:

                del kwargs[kwarg]

        if "quantiles" in kwargs:

            return self.triton_do_bench(_callable, **kwargs)[0]

        elif "return_mode" in kwargs:

            return self.triton_do_bench(_callable, **kwargs)

        return self.triton_do_bench(_callable, **kwargs, return_mode="median")





class InductorBenchmarker(TritonBenchmarker):                          

    @cached_property

    def L2_cache_size(self: Self) -> int:

        

        device = torch.cuda.current_device()

        props = torch.cuda.get_device_properties(device)

        return props.L2_cache_size



    def get_event_pairs(

        self: Self, iters: int

    ) -> list[tuple[torch.cuda.Event, torch.cuda.Event]]:

        

        return [

            (

                torch.cuda.Event(enable_timing=True),

                torch.cuda.Event(enable_timing=True),

            )

            for _ in range(iters)

        ]



    def get_event_pairs_min_timing(

        self: Self, event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]]

    ) -> float:

        

        return min(

            [

                start_event.elapsed_time(end_event)

                for start_event, end_event in event_pairs

            ]

        )



    @time_and_count

    def benchmark_gpu(                          

        self: Self,

        _callable: Callable[[], Any],

        estimation_iters: int = 5,

        memory_warmup_iters: int = 100,

        benchmark_iters: int = 100,

        max_benchmark_duration: int = 25,

        return_mode: str = "min",

        grad_to_none: Optional[list[torch.Tensor]] = None,

        **kwargs: Any,

    ) -> Union[float, list[float]]:

        

                                                                        

        torch.cuda.synchronize()



                                                                      

        _callable()

        torch.cuda.synchronize()



                                                                                      

        buffer = torch.empty(self.L2_cache_size // 4, dtype=torch.int, device="cuda")

        buffer.zero_()



                                             

        event_pairs = self.get_event_pairs(estimation_iters)

        for start_event, end_event in event_pairs:

                                                                             

            if grad_to_none is not None:

                for x in grad_to_none:

                    x.grad = None

            buffer.zero_()

            start_event.record()

            _callable()

            end_event.record()

        torch.cuda.synchronize()

        estimated_timing = self.get_event_pairs_min_timing(event_pairs)



                                                                              

        benchmark_iters = max(

            min(benchmark_iters, int(max_benchmark_duration // estimated_timing)), 1

        )



                              

        for _ in range(memory_warmup_iters):

            buffer.zero_()



                               

        event_pairs = self.get_event_pairs(benchmark_iters)

        for start_event, end_event in event_pairs:

                                                                             

            if grad_to_none is not None:

                for x in grad_to_none:

                    x.grad = None

            buffer.zero_()

            start_event.record()

            _callable()

            end_event.record()

        torch.cuda.synchronize()



                                                              

                                                                  

        del buffer



                                            

        if return_mode == "all":

                                              

            all_timings = [

                start_event.elapsed_time(end_event)

                for start_event, end_event in event_pairs

            ]

            return all_timings

        elif return_mode == "min":

            benchmarked_timing = self.get_event_pairs_min_timing(event_pairs)

                                                                                

                                                                                    

            return min(estimated_timing, benchmarked_timing)

        else:

            raise ValueError(

                f"Unsupported return_mode: {return_mode}. Use 'min' or 'all'."

            )





benchmarker = (

    InductorBenchmarker() if use_experimental_benchmarker else TritonBenchmarker()

)

