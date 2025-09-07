                          



 

                                                     

 



import contextlib

import importlib

import os

import sys

import time

import unittest

from unittest import mock

from unittest.mock import patch



import torch

import torch.library

from torch._inductor.compile_fx import _InProcessFxCompile, FxCompile, FxCompileMode

from torch._inductor.graph import GraphLowering

from torch._inductor.test_case import TestCase

from torch.testing._internal.common_utils import IS_CI, IS_WINDOWS, TEST_WITH_ASAN

from torch.testing._internal.inductor_utils import (

    GPU_TYPE,

    IS_BIG_GPU,

    requires_gpu,

    requires_triton,

    RUN_CPU,

    RUN_GPU,

)





if IS_WINDOWS and IS_CI:

                                                                   

    sys.stderr.write(

        "Almost UTs failed: pass_fds not supported on Windows, skip them on Windows.\n"

    )

    if __name__ == "__main__":

        sys.exit(0)

    raise unittest.SkipTest("pass_fds not supported on Windows")





                                           

pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

sys.path.append(pytorch_test_dir)

import inductor.test_torchinductor                                                              

from inductor.test_torchinductor import (                                                              

    check_model,

    check_model_gpu,

    copy_tests,

    TestFailure,

)





importlib.import_module("filelock")



                                            

test_failures = {

                                                 

    "test_layer_norm": TestFailure(("cpu", "cuda"), is_skip=True),

    "test_remove_noop_slice": TestFailure(("xpu"), is_skip=True),

    "test_remove_noop_slice1": TestFailure(("xpu"), is_skip=True),

    "test_remove_noop_slice_scatter": TestFailure(("xpu"), is_skip=True),

    "test_remove_noop_view_default": TestFailure(("xpu"), is_skip=True),

    "test_remove_noop_view_dtype": TestFailure(("xpu"), is_skip=True),

}





class TestSubprocess(TestCase):

    def setUp(self):

        torch._dynamo.reset()

        FxCompile._reset_stats()



        TestCase.setUp(self)



        self._stack = contextlib.ExitStack()

        self._stack.enter_context(

            patch(

                "torch._inductor.compile_fx.fx_compile_mode",

                FxCompileMode.SUBPROCESS,

            )

        )



    def tearDown(self):

                                                                            

                                                                              

                                                                               

                                 

        self.assertEqual(

            FxCompile._compile_stats[type(_InProcessFxCompile)].codegen_and_compile, 0

        )

        self._stack.close()

        TestCase.tearDown(self)

        torch._dynamo.reset()



    @requires_gpu()

    @requires_triton()

    @unittest.skipIf(

        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"

    )

    def test_progressive(self):

        from triton.testing import do_bench



        from torch._inductor.compile_fx_async import _ProgressiveFxCompile



        torch._inductor.compile_fx.fx_compile_progressive = True



        x = torch.randn(1152, 1024, device=GPU_TYPE, dtype=torch.bfloat16)

        y = torch.randn(1024, 1024, device=GPU_TYPE, dtype=torch.bfloat16)



        @torch.compile(fullgraph=True, backend="inductor")

        def optimized(x, y):

            return (x @ y).relu()



        _ProgressiveFxCompile._reset_stats()



        source_codes: list[str] = []



        def save_output_code(code: str) -> None:

            source_codes.append(code)



        with contextlib.ExitStack() as stack:

                                                                      

            assert torch._inductor.compile_fx_async.BUG_CACHES_DONT_WORK_WITH_ASYNC

            stack.enter_context(

                torch._inductor.config.patch(

                    autotune_local_cache=False, fx_graph_cache=False

                )

            )

            stack.enter_context(

                mock.patch.object(GraphLowering, "save_output_code", save_output_code)

            )

            stack.enter_context(

                torch._functorch.config.patch(enable_autograd_cache=False)

            )



                                                             

            TIMEOUT = 300

                                                                              

            TICK_REPORT = None



            start = time.time()

            last_report = start

            while _ProgressiveFxCompile._stat_optimized_runs < 4:

                time.sleep(0.25)



                optimized(x, y)



                now = time.time()

                if TICK_REPORT is not None and (now - last_report > TICK_REPORT):

                    print(f"*** TICK {int(now - start)}")

                    last_report = now



                if now - start > TIMEOUT:

                    raise RuntimeError(

                        "Test timed out before producing a progressively optimized compiled artifact."

                    )



            self.assertEqual(_ProgressiveFxCompile._stat_optimized_runs, 4)

            self.assertGreater(_ProgressiveFxCompile._stat_fast_runs, 0)

            self.assertGreaterEqual(_ProgressiveFxCompile._stat_bg_started, 1)

            self.assertGreaterEqual(_ProgressiveFxCompile._stat_bg_finished, 1)



        torch._inductor.compile_fx.fx_compile_progressive = False



        @torch.compile(fullgraph=True, backend="inductor")

        def baseline(x, y):

            return (x @ y).relu()



                

        baseline(x, y)



        self.assertGreater(

            do_bench(lambda: baseline(x, y)), do_bench(lambda: optimized(x, y))

        )

        self.assertTrue("'max_autotune': True" in source_codes[-1])



    @patch("torch._inductor.compile_fx.fx_compile_async", True)

    def test_async(self):

                                           

        from torch._inductor.compile_fx_async import _AsyncFxCompile



        @torch.compile(fullgraph=True, backend="inductor")

        def model_add(x, y):

            out = x

            for i in range(500):

                out = torch.add(out, y)

            return out



        _AsyncFxCompile._reset_stats()



        with contextlib.ExitStack() as stack:

            assert torch._inductor.compile_fx_async.BUG_CACHES_DONT_WORK_WITH_ASYNC

            stack.enter_context(

                torch._inductor.config.patch(

                    autotune_local_cache=False, fx_graph_cache=False

                )

            )

            stack.enter_context(

                torch._functorch.config.patch(enable_autograd_cache=False)

            )



                                                             

            TIMEOUT = 300

                                                                              

            TICK_REPORT = None



            start = time.time()

            last_report = start

            while _AsyncFxCompile._stat_compiled_runs < 4:

                                                                      

                time.sleep(0.25)



                x = torch.randn(100, 100, requires_grad=True)

                y = torch.randn(100, 100, requires_grad=True)



                              

                output = model_add(x, y)



                               

                output.sum().backward()



                                                                            

                            

                now = time.time()

                if TICK_REPORT is not None and (now - last_report > TICK_REPORT):

                    print(f"*** TICK {int(now - start)}")

                    last_report = now



                if now - start > TIMEOUT:

                    raise RuntimeError(

                        "Test timed out before producing a compiled artifact."

                    )



            self.assertEqual(_AsyncFxCompile._stat_compiled_runs, 4)

                                                                         

                                

            self.assertGreater(_AsyncFxCompile._stat_eager_runs, 0)

            self.assertEqual(_AsyncFxCompile._stat_bg_started, 1)

            self.assertEqual(_AsyncFxCompile._stat_bg_finished, 1)





if RUN_CPU:



    class CpuTests(TestSubprocess):

        common = check_model

        device = "cpu"



    copy_tests(

        inductor.test_torchinductor.CommonTemplate, CpuTests, "cpu", test_failures

    )



if RUN_GPU and not TEST_WITH_ASAN:



    class GPUTests(TestSubprocess):

        common = check_model_gpu

        device = GPU_TYPE



    copy_tests(

        inductor.test_torchinductor.CommonTemplate, GPUTests, GPU_TYPE, test_failures

    )





if __name__ == "__main__":

    from torch._inductor.test_case import run_tests



    if RUN_CPU or RUN_GPU:

        run_tests(needs="filelock")

