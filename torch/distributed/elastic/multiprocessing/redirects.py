                          

                       



                                                  

                      

 

                                                                       

                                                         



                                          

                                                                               

import ctypes

import logging

import os

import sys

from contextlib import contextmanager

from functools import partial





IS_WINDOWS = sys.platform == "win32"

IS_MACOS = sys.platform == "darwin"





logger = logging.getLogger(__name__)





def get_libc():

    if IS_WINDOWS or IS_MACOS:

        logger.warning(

            "NOTE: Redirects are currently not supported in Windows or MacOs."

        )

        return None

    else:

        return ctypes.CDLL("libc.so.6")





libc = get_libc()





def _c_std(stream: str):

    return ctypes.c_void_p.in_dll(libc, stream)





def _python_std(stream: str):

    return {"stdout": sys.stdout, "stderr": sys.stderr}[stream]





_VALID_STD = {"stdout", "stderr"}





@contextmanager

def redirect(std: str, to_file: str):

    

    if std not in _VALID_STD:

        raise ValueError(

            f"unknown standard stream <{std}>, must be one of {_VALID_STD}"

        )



    c_std = _c_std(std)

    python_std = _python_std(std)

    std_fd = python_std.fileno()



    def _redirect(dst):

        libc.fflush(c_std)

        python_std.flush()

        os.dup2(dst.fileno(), std_fd)



    with os.fdopen(os.dup(std_fd)) as orig_std, open(to_file, mode="w+b") as dst:

        _redirect(dst)

        try:

            yield

        finally:

            _redirect(orig_std)





redirect_stdout = partial(redirect, "stdout")

redirect_stderr = partial(redirect, "stderr")

