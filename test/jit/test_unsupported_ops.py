                           



import os

import sys

import unittest



import torch





                                           

pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

sys.path.append(pytorch_test_dir)

from torch.testing._internal.common_utils import raise_on_run_directly

from torch.testing._internal.jit_utils import JitTestCase





                            

                                                                         

                                                                                  

                                                                                  

                            





class TestUnsupportedOps(JitTestCase):

    def test_factory_ops_requires_grad_fail(self):

                                                                      

                                                                       



                                                                                          

                                                                    

        def ones():

            return torch.ones([2], requires_grad=True)



        with self.assertRaisesRegexWithHighlight(

            Exception, "Keyword argument requires_grad unknown", "torch.ones"

        ):

            torch.jit.script(ones)



        def randn():

            return torch.randn([2], requires_grad=True)



        with self.assertRaisesRegexWithHighlight(

            Exception, "Keyword argument requires_grad unknown", "torch.randn"

        ):

            torch.jit.script(randn)



        def zeros():

            return torch.zeros([2], requires_grad=True)



        with self.assertRaisesRegexWithHighlight(

            Exception, "Keyword argument requires_grad unknown", "torch.zeros"

        ):

            torch.jit.script(zeros)



    @unittest.skipIf(not torch._C.has_lapack, "PyTorch compiled without Lapack")

    def test_init_ops(self):

        def calculate_gain():

            return torch.nn.init.calculate_gain("leaky_relu", 0.2)



        def eye_():

            return torch.nn.init.eye_(torch.zeros([2, 2]))



        def dirac_():

            return torch.nn.init.dirac_(torch.empty(3, 16, 5, 5))



        def kaiming_uniform_():

            return torch.nn.init.kaiming_normal_(torch.empty(3, 5))



        def orthogonal_():

            return torch.nn.init.orthogonal_(torch.empty(3, 5))



        def sparse():

            return torch.nn.init.sparse_(torch.empty(3, 5), sparsity=0.1)



        for func in [

            calculate_gain,

            eye_,

            dirac_,

            kaiming_uniform_,

            orthogonal_,

            sparse,

        ]:

                                    

            func()

            with self.assertRaisesRegex(Exception, ""):

                torch.jit.script(func)





if __name__ == "__main__":

    raise_on_run_directly("test/test_jit.py")

