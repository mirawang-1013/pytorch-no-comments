                          

                                                                                           



import os



from torch.testing._internal.common_utils import run_tests, slowTest, TestCase





class TestCISanityCheck(TestCase):

    def test_env_vars_exist(self):

                                                                                      

        self.assertTrue(os.environ.get("CI") is None)



    @slowTest

    def test_env_vars_exist_slow(self):

                                                   

        self.assertTrue(os.environ.get("CI") is None)





if __name__ == "__main__":

    run_tests()

