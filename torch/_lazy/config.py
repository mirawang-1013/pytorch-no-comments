import torch._C._lazy





def get_force_fallback() -> str:

    

    return torch._C._lazy._get_force_fallback()





def set_force_fallback(configval: str) -> None:

    

    torch._C._lazy._set_force_fallback(configval)





def set_reuse_ir(val: bool) -> None:

    

    torch._C._lazy._set_reuse_ir(val)

