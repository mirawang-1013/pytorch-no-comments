from typing import Callable, Generic, Optional, TypeVar





R = TypeVar("R")





class Thunk(Generic[R]):

    



    f: Optional[Callable[[], R]]

    r: Optional[R]



    __slots__ = ["f", "r"]



    def __init__(self, f: Callable[[], R]):

        self.f = f

        self.r = None



    def force(self) -> R:

        if self.f is None:

            return self.r                              

        self.r = self.f()

        self.f = None

        return self.r

