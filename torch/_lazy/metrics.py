                          

import torch._C._lazy





def reset():

    

    torch._C._lazy._reset_metrics()





def counter_names():

    

    return torch._C._lazy._counter_names()





def counter_value(name: str):

    

    return torch._C._lazy._counter_value(name)





def metrics_report():

    

    return torch._C._lazy._metrics_report()

