



import enum

import threading

from collections.abc import Generator

from contextlib import contextmanager

from dataclasses import dataclass, field              

from typing import Any, Callable





class CallbackTrigger(enum.Enum):

                                                            

    DYNAMO = 1

                                                     

    LAZY_BACKWARD = 2

                                       

    TRITON_AUTOTUNING = 3                                    

                                  

    CUDAGRAPH_RECORDING = 4





@dataclass

class CallbackArgs:

    callback_trigger: CallbackTrigger

    compile_id: str





@dataclass

class CompilationCallbackHandler:

    start_callbacks: list[Callable[[CallbackArgs], None]] = field(default_factory=list)

    end_callbacks: list[Callable[[CallbackArgs], None]] = field(default_factory=list)



    __pending_callbacks_counter: int = field(default=0, init=False, repr=False)

    __pending_callbacks_counter_lock: threading.Lock = field(

        default_factory=threading.Lock, init=False, repr=False

    )



    def register_start_callback(

        self, callback: Callable[[CallbackArgs], None]

    ) -> Callable[[CallbackArgs], None]:

        

        self.start_callbacks.append(callback)

        return callback



    def register_end_callback(

        self, callback: Callable[[CallbackArgs], None]

    ) -> Callable[[CallbackArgs], None]:

        

        self.end_callbacks.append(callback)

        return callback



    def remove_start_callback(self, callback: Callable[[CallbackArgs], None]) -> None:

        

        self.start_callbacks.remove(callback)



    def remove_end_callback(self, callback: Callable[[CallbackArgs], None]) -> None:

        

        self.end_callbacks.remove(callback)



    def run_start_callbacks(self, args: CallbackArgs) -> None:

        

        for callback in self.start_callbacks:

            callback(args)



    def run_end_callbacks(self, args: CallbackArgs) -> None:

        

        for callback in self.end_callbacks:

            callback(args)



    @contextmanager

    def install_callbacks(

        self, trigger: CallbackTrigger, compile_id: str

    ) -> Generator[None, Any, Any]:

        

        args = CallbackArgs(trigger, compile_id)

        try:

            with self.__pending_callbacks_counter_lock:

                self.__pending_callbacks_counter += 1

                if self.__pending_callbacks_counter == 1:

                    self.run_start_callbacks(args)

            yield

        finally:

            with self.__pending_callbacks_counter_lock:

                assert self.__pending_callbacks_counter > 0, (

                    "Pending callbacks counter cannot become negative."

                )

                if self.__pending_callbacks_counter == 1:

                    self.run_end_callbacks(args)

                self.__pending_callbacks_counter -= 1



    def clear(self) -> None:

        

        self.start_callbacks.clear()

        self.end_callbacks.clear()

        assert self.__pending_callbacks_counter == 0





callback_handler = CompilationCallbackHandler()





def on_compile_start(

    callback: Callable[[CallbackArgs], None],

) -> Callable[[CallbackArgs], None]:

    

    callback_handler.register_start_callback(callback)

    return callback





def on_compile_end(

    callback: Callable[[CallbackArgs], None],

) -> Callable[[CallbackArgs], None]:

    

    callback_handler.register_end_callback(callback)

    return callback

