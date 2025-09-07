                          

from contextlib import contextmanager

from typing import NoReturn





try:

    from torch._C import _itt

except ImportError:



    class _ITTStub:

        @staticmethod

        def _fail(*args, **kwargs) -> NoReturn:

            raise RuntimeError(

                "ITT functions not installed. Are you sure you have a ITT build?"

            )



        @staticmethod

        def is_available() -> bool:

            return False



        rangePush = _fail

        rangePop = _fail

        mark = _fail



    _itt = _ITTStub()                            





__all__ = ["is_available", "range_push", "range_pop", "mark", "range"]





def is_available():

    

    return _itt.is_available()





def range_push(msg):

    

    return _itt.rangePush(msg)





def range_pop():

    

    return _itt.rangePop()





def mark(msg):

    

    return _itt.mark(msg)





@contextmanager

def range(msg, *args, **kwargs):

    

    range_push(msg.format(*args, **kwargs))

    try:

        yield

    finally:

        range_pop()

