import os

import sys

from typing import Optional





                                                                                                   

no_data_dependent_graph_break = (

    os.environ.get("TORCHDYNAMO_NO_DATA_DEPENDENT_GRAPH_BREAK", "0") == "1"

)

                                                                                           

translation_validation = (

    os.environ.get("TORCHDYNAMO_TRANSLATION_VALIDATION", "0") == "1"

)

                                                      

                           

translation_validation_timeout = int(

    os.environ.get("TORCHDYNAMO_TRANSLATION_VALIDATION_TIMEOUT", "600000")

)

                                                

 

                                                                                   

                                                                                 

                                                                      

 

                                                         

                           

translation_validation_no_bisect = (

    os.environ.get("TORCHDYNAMO_TRANSLATION_NO_BISECT", "0") == "1"

)

                                                                              

                                                                          

check_shape_env_recorded_events = False



                                                                              

                                 



                                                                         

                                                                            

                                                            

                           

extended_debug_guard_added = os.environ.get(

    "TORCHDYNAMO_EXTENDED_DEBUG_GUARD_ADDED", None

)



                                                                             

                                                                       

                                        

                           

extended_debug_create_symbol = os.environ.get(

    "TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL", None

)



                                                                        

                                                                              

                                                                         

                           

extended_debug_cpp = os.environ.get("TORCHDYNAMO_EXTENDED_DEBUG_CPP", "") != ""



                                                                      

                                                                             

                                                                     

                           

extended_debug_current_loc = (

    os.environ.get("TORCHEXPORT_EXTENDED_DEBUG_CURRENT_LOC", "0") == "1"

)



                                                                   

print_specializations = False



                                                                              

                                                                                  

                                      

inject_EVALUATE_EXPR_flip_equality_TESTING_ONLY = False



                                                                                     

validate_shape_env_version_key = False



                                                                           

                                                                          

                                                                              

                                                                      

                                                                          

              

symbol_guard_limit_before_specialize: Optional[int] = None



                                                                                                                

use_duck_shape = True



                                                                  

                                                                           

                                      

                                                                             

meta_nonzero_assume_all_nonzero = False



                                                                                                              

                                                                                                      

                                              

backed_size_oblivious = False



                                                                                                 

skip_dtype_check_in_meta_registrations = False



from torch.utils._config_module import install_config_module





install_config_module(sys.modules[__name__])

