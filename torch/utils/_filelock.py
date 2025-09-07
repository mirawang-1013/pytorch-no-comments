from types import TracebackType

from typing import Optional

from typing_extensions import Self



from filelock import FileLock as base_FileLock



from torch.monitor import _WaitCounter





class FileLock(base_FileLock):

    



    def __enter__(self) -> Self:

        self.region_counter = _WaitCounter("pytorch.filelock.region").guard()

        with _WaitCounter("pytorch.filelock.enter").guard():

            result = super().__enter__()

        self.region_counter.__enter__()

        return result



    def __exit__(

        self,

        exc_type: Optional[type[BaseException]],

        exc_value: Optional[BaseException],

        traceback: Optional[TracebackType],

    ) -> None:

        self.region_counter.__exit__()

        with _WaitCounter("pytorch.filelock.exit").guard():

                                 

                                                                                                                         

            super().__exit__(exc_type, exc_value, traceback)

                             

                                                                                                                                  

        return None

