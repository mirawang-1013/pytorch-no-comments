



import functools





def my_decorator(func):

    



    @functools.wraps(func)

    def wrapped_func(*args, **kwargs):

        return func(*args, **kwargs)



                                                                            

    wrapped_func.__prepare_scriptable__ = lambda: func



    return wrapped_func

