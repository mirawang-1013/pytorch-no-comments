                          

import contextlib



import torch





                                                          

                                                                  

                              





def wrapper_set_seed(op, *args, **kwargs):

    

    with freeze_rng_state():

        torch.manual_seed(42)

        output = op(*args, **kwargs)



        if isinstance(output, torch.Tensor) and output.device.type == "lazy":

                                                                                

                                   

            torch._lazy.mark_step()                              



        return output





@contextlib.contextmanager

def freeze_rng_state():

                                                      

                                                                

                                                                          

                                                       

    with torch.utils._mode_utils.no_dispatch(), torch._C._DisableFuncTorch():

        rng_state = torch.get_rng_state()

        if torch.cuda.is_available():

            cuda_rng_state = torch.cuda.get_rng_state()

    try:

        yield

    finally:

                                                           

                                                                             

                                                                              

         

                                                                     

                      

         

                                                                              

        with torch.utils._mode_utils.no_dispatch(), torch._C._DisableFuncTorch():

            if torch.cuda.is_available():

                torch.cuda.set_rng_state(cuda_rng_state)                                    

            torch.set_rng_state(rng_state)

