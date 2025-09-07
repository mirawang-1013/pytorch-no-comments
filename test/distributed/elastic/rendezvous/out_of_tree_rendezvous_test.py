                           



                                                  

                      

 

                                                                       

                                                         

import pathlib

import sys

import unittest



import torch.distributed.elastic.rendezvous as rdvz





BACKEND_NAME = "testbackend"

TEST_PACKAGE_PATH = "/out_of_tree_test_package/src"





class OutOfTreeRendezvousTest(unittest.TestCase):

    def test_out_of_tree_handler_loading(self):

        current_path = str(pathlib.Path(__file__).parent.resolve())

        rdvz._register_out_of_tree_handlers()

        registry_dict = rdvz.rendezvous_handler_registry._registry



                                                            

        self.assertFalse(BACKEND_NAME in registry_dict)



                                              

        sys.path.append(current_path + TEST_PACKAGE_PATH)



                                                    

        rdvz._register_out_of_tree_handlers()



                                                        

        self.assertTrue(BACKEND_NAME in registry_dict)



                                               

        sys.path.remove(current_path + TEST_PACKAGE_PATH)

