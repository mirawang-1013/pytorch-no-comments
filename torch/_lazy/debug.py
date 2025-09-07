                          

import torch._C._lazy





def render_ir_graph(tensors):

    

    return torch._C._lazy._get_tensors_dot(tensors)





def dump_ir(tensors, ir_format):

    

    if ir_format == "text":

        return torch._C._lazy._get_tensors_text(tensors)

    elif ir_format == "backend":

        return torch._C._lazy._get_tensors_backend(tensors)

    else:

        raise RuntimeError(f"Unrecognized IR format: {ir_format}")

