                          

import torch

from torch.utils._strobelight.cli_function_profiler import (

    strobelight,

    StrobelightCLIFunctionProfiler,

)





if __name__ == "__main__":



    def fn(x, y, z):

        return x * y + z



                                                                        

    @strobelight(sample_each=10000, stop_at_error=False)

    @torch.compile()

    def work():

        for _ in range(10):

            torch._dynamo.reset()

            for j in range(5):

                torch._dynamo.reset()

                fn(torch.rand(j, j), torch.rand(j, j), torch.rand(j, j))



    work()



                                  

    profiler = StrobelightCLIFunctionProfiler(stop_at_error=False)



    @strobelight(profiler, sample_tags=["something", "another"])

    def work2():

        sum = 0

        for _ in range(100000000):

            sum += 1                



    work2()

