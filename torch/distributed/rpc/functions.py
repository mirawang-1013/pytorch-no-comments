                          

import functools





def async_execution(fn):

    



    @functools.wraps(fn)

    def wrapper(*args, **kwargs):

        return fn(*args, **kwargs)



                                                                      

    wrapper._wrapped_async_rpc_function = fn                              

    return wrapper

