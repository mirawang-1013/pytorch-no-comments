                            



import sys

import unittest



import torch

from torch.testing._internal.common_cuda import (

    _get_torch_cuda_version,

    TEST_CUDA,

    TEST_MULTIGPU,

)

from torch.testing._internal.common_utils import NoTest, run_tests, TestCase





                                                   



if not TEST_CUDA:

    print("CUDA not available, skipping tests", file=sys.stderr)

    TestCase = NoTest              





@torch.testing._internal.common_utils.markDynamoStrictTest

class TestCudaPrimaryCtx(TestCase):

    CTX_ALREADY_CREATED_ERR_MSG = (

        "Tests defined in test_cuda_primary_ctx.py must be run in a process "

        "where CUDA contexts are never created. Use either run_test.py or add "

        "--subprocess to run each test in a different subprocess."

    )



    def setUp(self):

        for device in range(torch.cuda.device_count()):

                                                            

            self.assertFalse(

                torch._C._cuda_hasPrimaryContext(device),

                TestCudaPrimaryCtx.CTX_ALREADY_CREATED_ERR_MSG,

            )



    def test_set_device_0(self):

                                                                                                     

                                                                                                

                                                                

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        torch.cuda.set_device(0)

        if _get_torch_cuda_version() >= (12, 0):

                                                                                  

            self.assertTrue(torch._C._cuda_hasPrimaryContext(0))

        else:

                                                           

            self.assertFalse(torch._C._cuda_hasPrimaryContext(0))



    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")

    def test_str_repr(self):

        x = torch.randn(1, device="cuda:1")



                                                         

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        str(x)

        repr(x)



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")

    def test_copy(self):

        x = torch.randn(1, device="cuda:1")



                                                         

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        y = torch.randn(1, device="cpu")

        y.copy_(x)



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")

    def test_pin_memory(self):

        x = torch.randn(1, device="cuda:1")



                                                         

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        self.assertFalse(x.is_pinned())



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        x = torch.randn(3, device="cpu").pin_memory()



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        self.assertTrue(x.is_pinned())



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        x = torch.randn(3, device="cpu", pin_memory=True)



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        x = torch.zeros(3, device="cpu", pin_memory=True)



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        x = torch.empty(3, device="cpu", pin_memory=True)



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))



        x = x.pin_memory()



                                                               

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))





if __name__ == "__main__":

    run_tests()

