                      

                           



                                                  

                      

 

                                                                       

                                                         

import logging

import multiprocessing as mp

import signal

import time



import torch.distributed.elastic.timer as timer

import torch.multiprocessing as torch_mp

from torch.testing._internal.common_utils import (

    IS_MACOS,

    IS_WINDOWS,

    run_tests,

    skip_but_pass_in_sandcastle_if,

    TEST_WITH_DEV_DBG_ASAN,

    TestCase,

)





logging.basicConfig(

    level=logging.INFO, format="[%(levelname)s] %(asctime)s %(module)s: %(message)s"

)





def _happy_function(rank, mp_queue):

    timer.configure(timer.LocalTimerClient(mp_queue))

    with timer.expires(after=1):

        time.sleep(0.5)





def _stuck_function(rank, mp_queue):

    timer.configure(timer.LocalTimerClient(mp_queue))

    with timer.expires(after=1):

        time.sleep(5)





                                            

if not (IS_WINDOWS or IS_MACOS):



    class LocalTimerExample(TestCase):

        



        @skip_but_pass_in_sandcastle_if(

            TEST_WITH_DEV_DBG_ASAN, "test is asan incompatible"

        )

        def test_torch_mp_example(self):

                                                                                  

            mp_queue = mp.get_context("spawn").Queue()

            server = timer.LocalTimerServer(mp_queue, max_interval=0.01)

            server.start()



            world_size = 8



                                                        

                                                                                 

                                                                

            torch_mp.spawn(

                fn=_happy_function, args=(mp_queue,), nprocs=world_size, join=True

            )



            with self.assertRaises(Exception):

                                                                 

                                            

                torch_mp.spawn(

                    fn=_stuck_function, args=(mp_queue,), nprocs=world_size, join=True

                )



            server.stop()



        @skip_but_pass_in_sandcastle_if(

            TEST_WITH_DEV_DBG_ASAN, "test is asan incompatible"

        )

        def test_example_start_method_spawn(self):

            self._run_example_with(start_method="spawn")



                                                                                              

                                                         

                                                               



        def _run_example_with(self, start_method):

            spawn_ctx = mp.get_context(start_method)

            mp_queue = spawn_ctx.Queue()

            server = timer.LocalTimerServer(mp_queue, max_interval=0.01)

            server.start()



            world_size = 8

            processes = []

            for i in range(0, world_size):

                if i % 2 == 0:

                    p = spawn_ctx.Process(target=_stuck_function, args=(i, mp_queue))

                else:

                    p = spawn_ctx.Process(target=_happy_function, args=(i, mp_queue))

                p.start()

                processes.append(p)



            for i in range(0, world_size):

                p = processes[i]

                p.join()

                if i % 2 == 0:

                    self.assertEqual(-signal.SIGKILL, p.exitcode)

                else:

                    self.assertEqual(0, p.exitcode)



            server.stop()





if __name__ == "__main__":

    run_tests()

