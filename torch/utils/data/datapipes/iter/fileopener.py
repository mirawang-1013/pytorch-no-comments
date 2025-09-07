                          

from collections.abc import Iterable

from io import IOBase

from typing import Optional



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.datapipe import IterDataPipe

from torch.utils.data.datapipes.utils.common import get_file_binaries_from_pathnames





__all__ = [

    "FileOpenerIterDataPipe",

]





@functional_datapipe("open_files")

class FileOpenerIterDataPipe(IterDataPipe[tuple[str, IOBase]]):

    



    def __init__(

        self,

        datapipe: Iterable[str],

        mode: str = "r",

        encoding: Optional[str] = None,

        length: int = -1,

    ):

        super().__init__()

        self.datapipe: Iterable = datapipe

        self.mode: str = mode

        self.encoding: Optional[str] = encoding



        if self.mode not in ("b", "t", "rb", "rt", "r"):

            raise ValueError(f"Invalid mode {mode}")

                                                                         

                                                                                  



        if "b" in mode and encoding is not None:

            raise ValueError("binary mode doesn't take an encoding argument")



        self.length: int = length



                                                                       

                                                                       

                                       

    def __iter__(self):

        yield from get_file_binaries_from_pathnames(

            self.datapipe, self.mode, self.encoding

        )



    def __len__(self):

        if self.length == -1:

            raise TypeError(f"{type(self).__name__} instance doesn't have valid length")

        return self.length

