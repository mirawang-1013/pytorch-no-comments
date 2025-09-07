                  

                          



import itertools



import torch

from torch.autograd.profiler_legacy import profile



from . import (

    _disable_server_process_global_profiler,

    _enable_server_process_global_profiler,

)





__all__: list[str] = []





class _server_process_global_profile(profile):

    



    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)



    def __enter__(self):

        

        if not self.enabled:

            return



        if self.entered:                          

            raise RuntimeError("autograd profiler traces are not reentrant")

        self.entered = True



        profiler_kind = (

            torch.autograd.ProfilerState.CUDA

            if self.use_cuda

            else torch.autograd.ProfilerState.CPU

        )

        profiler_config = torch.autograd.ProfilerConfig(

            profiler_kind,

            self.record_shapes,

            self.profile_memory,

            False,

            False,

            False,

            torch.profiler._ExperimentalConfig(),

        )

        _enable_server_process_global_profiler(profiler_config)

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        

        if not self.enabled:

            return



        process_global_events = _disable_server_process_global_profiler()



                                                                                               

        process_global_function_events = []

        for thread_local_events in process_global_events:

                                                          

            thread_local_function_events = (

                torch.autograd.profiler_legacy._parse_legacy_records(

                    thread_local_events

                )

            )

            thread_local_function_events.sort(

                key=lambda function_event: [

                    function_event.time_range.start,

                    -(function_event.time_range.end),

                ]

            )

            process_global_function_events.append(thread_local_function_events)



        flattened_function_events = list(

            itertools.chain.from_iterable(process_global_function_events)

        )

        self.function_events = torch.autograd.profiler_util.EventList(

            flattened_function_events,

            use_device="cuda" if self.use_cuda else None,

            profile_memory=self.profile_memory,

        )

        self.function_events._build_tree()



        self.process_global_function_events = process_global_function_events



        return False

