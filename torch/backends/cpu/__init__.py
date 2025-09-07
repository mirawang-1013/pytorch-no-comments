import torch





__all__ = [

    "get_cpu_capability",

]





def get_cpu_capability() -> str:

    

    return torch._C._get_cpu_capability()

