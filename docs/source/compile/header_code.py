import functools

import os



import torch





                                                               

torch.compile = functools.partial(torch.compile, backend="eager")



                            

os.environ["TORCH_LOGS_FORMAT"] = ""

torch._logging._internal.DEFAULT_FORMATTER = (

    torch._logging._internal._default_formatter()

)

torch._logging._internal._init_logs()

