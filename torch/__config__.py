import torch





def show() -> str:

    

    return torch._C._show_config()





                                                                     

                                                               

            

def _cxx_flags() -> str:

    

    return torch._C._cxx_flags()





def parallel_info() -> str:

    

    return torch._C._parallel_info()

