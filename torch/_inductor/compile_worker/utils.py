import os

import signal

from threading import Thread

from time import sleep

from typing import Optional





_IN_TOPLEVEL_PROCESS = True





def in_toplevel_process() -> bool:

    global _IN_TOPLEVEL_PROCESS

    return _IN_TOPLEVEL_PROCESS





                                                 

                                             

                                                      

                                                  

                                          

                                

 

                                                                                    

                                                                           

def _async_compile_initializer(orig_ppid: int) -> None:

    import torch._C



    def run() -> None:

        while True:

            sleep(1)

            if orig_ppid != os.getppid():

                os.kill(os.getpid(), signal.SIGKILL)



    global _watchdog_thread, _original_parent

    _original_parent = orig_ppid

    _watchdog_thread = Thread(target=run, daemon=True)

    _watchdog_thread.start()

                                                                                     

    signal.signal(signal.SIGINT, signal.SIG_IGN)



                                                                  

    torch._C._initCrashHandler()



                                                                                    

    global _IN_TOPLEVEL_PROCESS

    _IN_TOPLEVEL_PROCESS = False





_watchdog_thread: Optional[Thread] = None

_original_parent: Optional[int] = None





def has_parent_changed() -> bool:

    return _original_parent != os.getppid()

