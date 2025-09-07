                                



import os



import subprocess

import unittest



from torch.testing._internal.common_utils import (

    IS_WINDOWS,

    run_tests,

    slowTest,

    TemporaryFileName,

    TestCase,

)



PYTORCH_COLLECT_COVERAGE = bool(os.environ.get("PYTORCH_COLLECT_COVERAGE"))





                                                                                   

class TestFunctionalAutogradBenchmark(TestCase):

    def _test_runner(self, model, disable_gpu=False):

                             

                                                                                      

                                                                                            

                                                                   

        with TemporaryFileName() as out_file:

            cmd = [

                "python3",

                "../benchmarks/functional_autograd_benchmark/functional_autograd_benchmark.py",

            ]

            if IS_WINDOWS:

                cmd[0] = "python"

                                 

            cmd += ["--num-iters", "0"]

                                                 

            cmd += ["--task-filter", "vjp"]

                                          

            cmd += ["--model-filter", model]

                         

            cmd += ["--output", out_file]

            if disable_gpu:

                cmd += ["--gpu", "-1"]



            res = subprocess.run(cmd, check=False)



            self.assertTrue(res.returncode == 0)

                                                          

            self.assertTrue(os.stat(out_file).st_size > 0)



    @unittest.skipIf(

        PYTORCH_COLLECT_COVERAGE,

        "Can deadlocks with gcov, see https://github.com/pytorch/pytorch/issues/49656",

    )

    def test_fast_tasks(self):

        fast_tasks = [

            "resnet18",

            "ppl_simple_reg",

            "ppl_robust_reg",

            "wav2letter",

            "transformer",

            "multiheadattn",

        ]



        for task in fast_tasks:

            self._test_runner(task)



    @slowTest

    @unittest.skipIf(

        IS_WINDOWS,

        "NamedTemporaryFile on windows does not have all the features we need.",

    )

    def test_slow_tasks(self):

        slow_tasks = ["fcn_resnet", "detr"]

                                                                                

                                                               



        for task in slow_tasks:

                                                                              

            self._test_runner(task, disable_gpu=True)





if __name__ == "__main__":

    run_tests()

