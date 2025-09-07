                          

import torch

from torch._strobelight.compile_time_profiler import StrobelightCompileTimeProfiler





if __name__ == "__main__":

                                                          

    StrobelightCompileTimeProfiler.enable()



                                                                      

    StrobelightCompileTimeProfiler.frame_id_filter = "1/.*"

                                                           

                                                         

                                                                                       



    def fn(x, y, z):

        return x * y + z



    @torch.compile()

    def work(n):

        for _ in range(3):

            for _ in range(5):

                fn(torch.rand(n, n), torch.rand(n, n), torch.rand(n, n))



                                                                                   

                    

               

    for i in range(3):

        torch._dynamo.reset()

        work(i)



    @torch.compile(fullgraph=True)

    def func4(x):

        return x * x



               

    func4(torch.rand(10))

