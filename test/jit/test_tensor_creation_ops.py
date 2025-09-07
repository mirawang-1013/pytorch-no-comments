                           



import os

import sys



import torch





                                           

pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

sys.path.append(pytorch_test_dir)

from torch.testing._internal.common_utils import raise_on_run_directly

from torch.testing._internal.jit_utils import JitTestCase





class TestTensorCreationOps(JitTestCase):

    



    def test_randperm_default_dtype(self):

        def randperm(x: int):

            perm = torch.randperm(x)

                                                                               

                                                                              

            assert perm.dtype == torch.int64



        self.checkScript(randperm, (3,))



    def test_randperm_specifed_dtype(self):

        def randperm(x: int):

            perm = torch.randperm(x, dtype=torch.float)

                                                                               

                                                                              

            assert perm.dtype == torch.float



        self.checkScript(randperm, (3,))



    def test_triu_indices_default_dtype(self):

        def triu_indices(rows: int, cols: int):

            indices = torch.triu_indices(rows, cols)

                                                                               

                                                                              

            assert indices.dtype == torch.int64



        self.checkScript(triu_indices, (3, 3))



    def test_triu_indices_specified_dtype(self):

        def triu_indices(rows: int, cols: int):

            indices = torch.triu_indices(rows, cols, dtype=torch.int32)

                                                                               

                                                                              

            assert indices.dtype == torch.int32



        self.checkScript(triu_indices, (3, 3))



    def test_tril_indices_default_dtype(self):

        def tril_indices(rows: int, cols: int):

            indices = torch.tril_indices(rows, cols)

                                                                               

                                                                              

            assert indices.dtype == torch.int64



        self.checkScript(tril_indices, (3, 3))



    def test_tril_indices_specified_dtype(self):

        def tril_indices(rows: int, cols: int):

            indices = torch.tril_indices(rows, cols, dtype=torch.int32)

                                                                               

                                                                              

            assert indices.dtype == torch.int32



        self.checkScript(tril_indices, (3, 3))





if __name__ == "__main__":

    raise_on_run_directly("test/test_jit.py")

