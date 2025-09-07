                           



import os

import shutil

import subprocess

import sys

import unittest

from pathlib import Path



from torch.testing._internal.common_device_type import (

    instantiate_device_type_tests,

    onlyCUDA,

)

from torch.testing._internal.common_utils import IS_LINUX, run_tests, shell, TestCase





class TestPythonAgnostic(TestCase):

    @classmethod

    def setUpClass(cls):

                                        

        cls.extension_root = Path(__file__).parent.parent

        cls.dist_dir = os.path.join(cls.extension_root, "dist")

        if os.path.exists(cls.dist_dir):

            shutil.rmtree(cls.dist_dir)



                         

        wheel_cmd = [sys.executable, "setup.py", "bdist_wheel"]

        return_code = shell(wheel_cmd, cwd=cls.extension_root, env=os.environ)

        if return_code != 0:

            raise RuntimeError("python_agnostic bdist_wheel failed to build")



    @onlyCUDA

    @unittest.skipIf(not IS_LINUX, "test requires linux tools ldd and nm")

    def test_extension_is_python_agnostic(self, device):

                                                                                   

                                                                                  

                                                                               

                                                      

                                                                               

                                                                             

                                                                                

                                                   

                                                                               

                                                                                  



        matches = list(Path(self.dist_dir).glob("*.whl"))

        self.assertEqual(len(matches), 1, msg=str(matches))

        whl_file = matches[0]

        self.assertRegex(str(whl_file), r".*python_agnostic-0\.0-cp39-abi3-.*\.whl")



        build_dir = os.path.join(self.extension_root, "build")

        matches = list(Path(build_dir).glob("**/*.so"))

        self.assertEqual(len(matches), 1, msg=str(matches))

        so_file = matches[0]

        lddtree = subprocess.check_output(["ldd", so_file]).decode("utf-8")

        self.assertFalse("torch_python" in lddtree)



        missing_symbols = subprocess.check_output(["nm", "-u", so_file]).decode("utf-8")

        self.assertFalse("Py" in missing_symbols)





instantiate_device_type_tests(TestPythonAgnostic, globals(), only_for="cuda")



if __name__ == "__main__":

    run_tests()

