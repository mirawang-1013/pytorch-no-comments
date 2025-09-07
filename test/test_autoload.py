                                   



import os



from torch.testing._internal.common_utils import run_tests, TestCase





class TestDeviceBackendAutoload(TestCase):

    def test_autoload(self):

        switch = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")



                                                                                              

                                                                       

        is_imported = os.getenv("IS_CUSTOM_DEVICE_BACKEND_IMPORTED", "0")



                                     

        self.assertEqual(is_imported, switch)





if __name__ == "__main__":

    run_tests()

