                          

import torch._C._lazy





def dump(dot_file_name: str):

    

    return torch._C._lazy._dump_ir_cache(dot_file_name)





def reset():

    

    return torch._C._lazy._clear_ir_cache()

