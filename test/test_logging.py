                               



import torch

from torch.testing._internal.common_utils import run_tests, TestCase





class LoggingTest(TestCase):

    def testApiUsage(self):

        

        s = TestCase.runWithPytorchAPIUsageStderr("import torch")

        self.assertRegex(s, "PYTORCH_API_USAGE.*import")

                                                                                                

        s = TestCase.runWithPytorchAPIUsageStderr(

            f"from ctypes import CDLL; CDLL('{torch._C.__file__}')"

        )

        self.assertNotRegex(s, "PYTORCH_API_USAGE")





if __name__ == "__main__":

    run_tests()

