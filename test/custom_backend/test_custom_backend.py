                               



import os

import tempfile



from backend import get_custom_backend_library_path, Model, to_custom_backend



import torch

from torch.testing._internal.common_utils import run_tests, TestCase





class TestCustomBackend(TestCase):

    def setUp(self):

                                                         

        self.library_path = get_custom_backend_library_path()

        torch.ops.load_library(self.library_path)

                                                                

                             

        self.model = to_custom_backend(torch.jit.script(Model()))



    def test_execute(self):

        

        a = torch.randn(4)

        b = torch.randn(4)

                                                                              

        expected = (a + b, a - b)

        out = self.model(a, b)

        self.assertTrue(expected[0].allclose(out[0]))

        self.assertTrue(expected[1].allclose(out[1]))



    def test_save_load(self):

        

                                                               

                                                      

        self.test_execute()



                        

        f = tempfile.NamedTemporaryFile(delete=False)

        try:

            f.close()

            torch.jit.save(self.model, f.name)

            loaded = torch.jit.load(f.name)

        finally:

            os.unlink(f.name)

        self.model = loaded



                               

        self.test_execute()





if __name__ == "__main__":

    run_tests()

