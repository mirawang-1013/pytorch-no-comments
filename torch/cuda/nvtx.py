                          

r"""This package adds support for NVIDIA Tools Extension (NVTX) used in profiling."""



from contextlib import contextmanager





try:

    from torch._C import _nvtx

except ImportError:



    class _NVTXStub:

        @staticmethod

        def _fail(*args, **kwargs):

            raise RuntimeError(

                "NVTX functions not installed. Are you sure you have a CUDA build?"

            )



        rangePushA = _fail

        rangePop = _fail

        markA = _fail



    _nvtx = _NVTXStub()                            



__all__ = ["range_push", "range_pop", "range_start", "range_end", "mark", "range"]





def range_push(msg):

    

    return _nvtx.rangePushA(msg)





def range_pop():

    

    return _nvtx.rangePop()





def range_start(msg) -> int:

    

    return _nvtx.rangeStartA(msg)





def range_end(range_id) -> None:

    

    _nvtx.rangeEnd(range_id)





def _device_range_start(msg: str, stream: int = 0) -> object:

    

    return _nvtx.deviceRangeStart(msg, stream)





def _device_range_end(range_handle: object, stream: int = 0) -> None:

    

    _nvtx.deviceRangeEnd(range_handle, stream)





def mark(msg):

    

    return _nvtx.markA(msg)





@contextmanager

def range(msg, *args, **kwargs):

    

    range_push(msg.format(*args, **kwargs))

    try:

        yield

    finally:

        range_pop()

