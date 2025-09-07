                          

from contextlib import contextmanager



from .dispatch import dispatch

from .utils import hashable





_global_logic_variables = set()                               

_glv = _global_logic_variables





class Var:

    



    _id = 1



    def __new__(cls, *token):

        if len(token) == 0:

            token = f"_{Var._id}"                            

            Var._id += 1

        elif len(token) == 1:

            token = token[0]



        obj = object.__new__(cls)

        obj.token = token                              

        return obj



    def __str__(self):

        return "~" + str(self.token)                              



    __repr__ = __str__



    def __eq__(self, other):

        return type(self) == type(other) and self.token == other.token                              



    def __hash__(self):

        return hash((type(self), self.token))                              





def var():

    return lambda *args: Var(*args)





def vars():

    return lambda n: [var() for i in range(n)]





@dispatch(Var)

def isvar(v):

    return True





isvar





@dispatch(object)                          

def isvar(o):

    return not not _glv and hashable(o) and o in _glv





@contextmanager

def variables(*variables):

    

    old_global_logic_variables = _global_logic_variables.copy()

    _global_logic_variables.update(set(variables))

    try:

        yield

    finally:

        _global_logic_variables.clear()

        _global_logic_variables.update(old_global_logic_variables)

