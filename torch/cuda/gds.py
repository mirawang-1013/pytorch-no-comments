import os

import sys

from typing import Callable, Optional



import torch

from torch.types import Storage





__all__: list[str] = [

    "gds_register_buffer",

    "gds_deregister_buffer",

    "GdsFile",

]





def _dummy_fn(name: str) -> Callable:

    def fn(*args, **kwargs):                                

        raise RuntimeError(f"torch._C.{name} is not supported on this platform")



    return fn





if not hasattr(torch._C, "_gds_register_buffer"):

    assert not hasattr(torch._C, "_gds_deregister_buffer")

    assert not hasattr(torch._C, "_gds_register_handle")

    assert not hasattr(torch._C, "_gds_deregister_handle")

    assert not hasattr(torch._C, "_gds_load_storage")

    assert not hasattr(torch._C, "_gds_save_storage")

                      

    torch._C.__dict__["_gds_register_buffer"] = _dummy_fn("_gds_register_buffer")

    torch._C.__dict__["_gds_deregister_buffer"] = _dummy_fn("_gds_deregister_buffer")

    torch._C.__dict__["_gds_register_handle"] = _dummy_fn("_gds_register_handle")

    torch._C.__dict__["_gds_deregister_handle"] = _dummy_fn("_gds_deregister_handle")

    torch._C.__dict__["_gds_load_storage"] = _dummy_fn("_gds_load_storage")

    torch._C.__dict__["_gds_save_storage"] = _dummy_fn("_gds_save_storage")





def gds_register_buffer(s: Storage) -> None:

    

    torch._C._gds_register_buffer(s)





def gds_deregister_buffer(s: Storage) -> None:

    

    torch._C._gds_deregister_buffer(s)





class GdsFile:

    



    def __init__(self, filename: str, flags: int):

        if sys.platform == "win32":

            raise RuntimeError("GdsFile is not supported on this platform.")

        self.filename = filename

        self.flags = flags

        self.fd = os.open(filename, flags | os.O_DIRECT)                              

        self.handle: Optional[int] = None

        self.register_handle()



    def __del__(self) -> None:

        if self.handle is not None:

            self.deregister_handle()

        os.close(self.fd)



    def register_handle(self) -> None:

        

        assert self.handle is None, (

            "Cannot register a handle that is already registered."

        )

        self.handle = torch._C._gds_register_handle(self.fd)



    def deregister_handle(self) -> None:

        

        assert self.handle is not None, (

            "Cannot deregister a handle that is not registered."

        )

        torch._C._gds_deregister_handle(self.handle)

        self.handle = None



    def load_storage(self, storage: Storage, offset: int = 0) -> None:

        

        assert self.handle is not None, (

            "Cannot load data from a file that is not registered."

        )

        torch._C._gds_load_storage(self.handle, storage, offset)



    def save_storage(self, storage: Storage, offset: int = 0) -> None:

        

        assert self.handle is not None, (

            "Cannot save data to a file that is not registered."

        )

        torch._C._gds_save_storage(self.handle, storage, offset)

