                          

from __future__ import annotations



from typing import Callable, cast, Generic, Optional, TypeVar, Union



import torch





__all__ = ["Future", "collect_all", "wait_all"]





T = TypeVar("T")

S = TypeVar("S")





class Future(torch._C.Future, Generic[T]):

    



    def __init__(

        self, *, devices: Optional[list[Union[int, str, torch.device]]] = None

    ):

        

        if devices is None:

            devices = []

        super().__init__([torch.device(d) for d in devices])



    def done(self) -> bool:

        

        return super().done()



    def wait(self) -> T:

        

        return super().wait()



    def value(self) -> T:

        

        return super().value()



    def then(self, callback: Callable[[Future[T]], S]) -> Future[S]:

        

        return cast(Future[S], super().then(callback))



    def add_done_callback(self, callback: Callable[[Future[T]], None]) -> None:

        

        super().add_done_callback(callback)



    def set_result(self, result: T) -> None:

        

        super().set_result(result)



    def set_exception(self, result: T) -> None:

        

        assert isinstance(result, Exception), (

            f"{result} is of type {type(result)}, not an Exception."

        )



        def raise_error(fut_result):

            raise fut_result



        super()._set_unwrap_func(raise_error)

        self.set_result(result)                          





def collect_all(futures: list[Future]) -> Future[list[Future]]:

    

    return cast(

        Future[list[Future]],

        torch._C._collect_all(cast(list[torch._C.Future], futures)),

    )





def wait_all(futures: list[Future]) -> list:

    

    return [

        fut.wait()

        for fut in torch._C._collect_all(cast(list[torch._C.Future], futures)).wait()

    ]

