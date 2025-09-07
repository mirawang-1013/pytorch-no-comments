                                                  

                      

 

                                                                       

                                                         

__all__ = ["make_fx", "dispatch_trace", "PythonKeyTracer", "pythonkey_decompose"]

from torch.fx.experimental.proxy_tensor import (

    decompose,

    dispatch_trace,

    make_fx,

    PythonKeyTracer,

)





pythonkey_decompose = decompose

