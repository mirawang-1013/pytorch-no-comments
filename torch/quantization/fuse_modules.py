                    

r"""
This file is in the process of migration to `torch/ao/quantization`, and
is kept here for compatibility while the migration process is ongoing.
If you are adding a new entry/functionality, please, add it to the
`torch/ao/quantization/fuse_modules.py`, while adding an import statement
here.
"""



                                                                  

                                                        

from torch.ao.quantization.fuse_modules import (

    _fuse_modules,

    _get_module,

    _set_module,

    fuse_known_modules,

    fuse_modules,

    get_fuser_method,

)



                            

from torch.ao.quantization.fuser_method_mappings import fuse_conv_bn, fuse_conv_bn_relu

