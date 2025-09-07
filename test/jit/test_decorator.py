                           





import torch

from jit.myfunction_a import my_function_a

from torch.testing._internal.jit_utils import JitTestCase





class TestDecorator(JitTestCase):

    def test_decorator(self):

                                                                       

                                                 

                

                                                          

                         

                       

                                                 

                                                     

        fn = my_function_a

        fx = torch.jit.script(fn)

        self.assertEqual(fn(1.0), fx(1.0))





if __name__ == "__main__":

    raise RuntimeError(

        "This test is not currently used and should be "

        "enabled in discover_tests.py if required."

    )

