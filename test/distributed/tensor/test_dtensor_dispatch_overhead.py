                                                   

                                   



import functools

import logging

import statistics

import time

from collections import namedtuple



import torch

from torch.distributed.device_mesh import init_device_mesh

from torch.distributed.tensor import distribute_tensor, DTensor, Shard

from torch.testing._internal.common_utils import run_tests

from torch.testing._internal.distributed._tensor.common_dtensor import (

    DTensorTestBase,

    with_comms,

)

from torch.utils._python_dispatch import TorchDispatchMode





logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)





class TimeCaptureMode(TorchDispatchMode):

    def __init__(self, repeat_count=10):

                                                  

        self.repeat_count = repeat_count

                                                  

        self.time_list = []

        self.op_to_time = {}



    def __torch_dispatch__(self, func, types, args=(), kwargs=None):

        self.time_list.clear()



        @functools.wraps(func)

        def repeated_func(*args, **kwargs):

            result = None

            for _ in range(self.repeat_count):

                start_time = time.perf_counter()

                result = func(*args, **kwargs)

                end_time = time.perf_counter()

                elapsed_time = end_time - start_time

                self.time_list.append(elapsed_time)

            return result



        res = repeated_func(*args, **(kwargs or {}))



        Timing = namedtuple(

            "Timing", ["dispatch_with_cache_miss", "dispatch_with_cache_hit"]

        )

        if func.__name__ not in self.op_to_time:

            self.op_to_time[func.__name__] = []

        self.op_to_time[func.__name__].append(

            Timing(

                round(self.time_list[0] * 1e6, 2),

                round(statistics.median(self.time_list) * 1e6, 2),

            )

        )

        return res





class DistOpDispatchOverHead(DTensorTestBase):

    @property

    def world_size(self) -> int:

        return 4



    @with_comms

    def test_dtensor_add_op_dispatch_overhead(self):

        if torch.cuda.is_available():

            device_props = torch.cuda.get_device_name(0)

            gpu_name = device_props

            logger.info("running on %s", gpu_name)

                                                                                                              

        else:

            self.skipTest("CUDA not available")

        expected_propagate_time = 880              

        expected_dispatch_time = 90              

        diff_percent_threshold = 0.20              

        propagator = DTensor._op_dispatcher.sharding_propagator

        device_mesh = init_device_mesh("cuda", (self.world_size,))

        input_data = torch.rand(512, 512, device="cuda")

        a = distribute_tensor(input_data, device_mesh, [Shard(0)])

                 

        with TimeCaptureMode() as tcm:

            for _ in range(100):

                propagator.propagate_op_sharding.cache.cache_clear()

                _ = a + a

                           

            propagator.propagate_op_sharding.cache.cache_clear()

            _ = a + a

            add_dispatch_cache_miss, add_dispatch_cache_hit = tcm.op_to_time[

                "add.Tensor"

            ][-1]



        all_miss_performance = [0] * self.world_size

        all_hit_performance = [0] * self.world_size

        torch.distributed.all_gather_object(

            all_miss_performance, add_dispatch_cache_miss

        )

        torch.distributed.all_gather_object(all_hit_performance, add_dispatch_cache_hit)

        if self.rank == 0:

            logger.info(

                "add op dispatch cache miss from %s ranks: %s us, \n"

                "add op dispatch cache hit from %s ranks: %s us",

                self.world_size,

                all_miss_performance,

                self.world_size,

                all_hit_performance,

            )

                                            

        miss_performance = statistics.median(all_miss_performance)

        hit_performance = statistics.median(all_hit_performance)

        extra_time_spend_on_strategy_propagate = miss_performance - hit_performance              

                                                                              

                          

                                                                                

                                       

                                       

                   

                                                                                                            

                                                                                                                           

                

           

                          

                                                                                 

                                       

                   

                                                                    

                                                                                      

                                                         

                

           





if __name__ == "__main__":

    run_tests()

