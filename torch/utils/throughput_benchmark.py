                          



import torch._C





def format_time(time_us=None, time_ms=None, time_s=None):

    

    assert sum([time_us is not None, time_ms is not None, time_s is not None]) == 1



    US_IN_SECOND = 1e6

    US_IN_MS = 1e3



    if time_us is None:

        if time_ms is not None:

            time_us = time_ms * US_IN_MS

        elif time_s is not None:

            time_us = time_s * US_IN_SECOND

        else:

            raise AssertionError("Shouldn't reach here :)")



    if time_us >= US_IN_SECOND:

        return f'{time_us / US_IN_SECOND:.3f}s'

    if time_us >= US_IN_MS:

        return f'{time_us / US_IN_MS:.3f}ms'

    return f'{time_us:.3f}us'





class ExecutionStats:

    def __init__(self, c_stats, benchmark_config):

        self._c_stats = c_stats

        self.benchmark_config = benchmark_config



    @property

    def latency_avg_ms(self):

        return self._c_stats.latency_avg_ms



    @property

    def num_iters(self):

        return self._c_stats.num_iters



    @property

    def iters_per_second(self):

        

        return self.num_iters / self.total_time_seconds



    @property

    def total_time_seconds(self):

        return self.num_iters * (

            self.latency_avg_ms / 1000.0) / self.benchmark_config.num_calling_threads



    def __str__(self):

        return '\n'.join([

            "Average latency per example: " + format_time(time_ms=self.latency_avg_ms),

            f"Total number of iterations: {self.num_iters}",

            f"Total number of iterations per second (across all threads): {self.iters_per_second:.2f}",

            "Total time: " + format_time(time_s=self.total_time_seconds)

        ])





class ThroughputBenchmark:

    



    def __init__(self, module):

        if isinstance(module, torch.jit.ScriptModule):

            self._benchmark = torch._C.ThroughputBenchmark(module._c)

        else:

            self._benchmark = torch._C.ThroughputBenchmark(module)



    def run_once(self, *args, **kwargs):

        

        return self._benchmark.run_once(*args, **kwargs)



    def add_input(self, *args, **kwargs):

        

        self._benchmark.add_input(*args, **kwargs)



    def benchmark(

            self,

            num_calling_threads=1,

            num_warmup_iters=10,

            num_iters=100,

            profiler_output_path=""):

        

        config = torch._C.BenchmarkConfig()

        config.num_calling_threads = num_calling_threads

        config.num_warmup_iters = num_warmup_iters

        config.num_iters = num_iters

        config.profiler_output_path = profiler_output_path

        c_stats = self._benchmark.benchmark(config)

        return ExecutionStats(c_stats, config)

