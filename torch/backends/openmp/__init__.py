                          

import torch





def is_available():

    

    return torch._C.has_openmp

