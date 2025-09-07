                          

import contextlib



import torch





__all__ = [

    "start",

    "stop",

    "profile",

    "metal_capture",

    "is_metal_capture_enabled",

    "is_capturing_metal",

]





def start(mode: str = "interval", wait_until_completed: bool = False) -> None:

    

    mode_normalized = mode.lower().replace(" ", "")

    torch._C._mps_profilerStartTrace(mode_normalized, wait_until_completed)





def stop():

    

    torch._C._mps_profilerStopTrace()





@contextlib.contextmanager

def profile(mode: str = "interval", wait_until_completed: bool = False):

    

    try:

        start(mode, wait_until_completed)

        yield

    finally:

        stop()





def is_metal_capture_enabled() -> bool:

    

    return torch._C._mps_isCaptureEnabled()                              





def is_capturing_metal() -> bool:

    

    return torch._C._mps_isCapturing()                              





@contextlib.contextmanager

def metal_capture(fname: str):

    

    try:

        torch._C._mps_startCapture(fname)                              

        yield

                                                                       

        torch.mps.synchronize()

    finally:

        torch._C._mps_stopCapture()                              

