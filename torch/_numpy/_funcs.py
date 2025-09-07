                     



import inspect

import itertools



from . import _funcs_impl, _reductions_impl

from ._normalizations import normalizer





                                                                              

                                            

                               

                                                                                 

                                                                                                                      

                                       

                                                                           

                                               

                                                       





def _public_functions(mod):

    def is_public_function(f):

        return inspect.isfunction(f) and not f.__name__.startswith("_")



    return inspect.getmembers(mod, is_public_function)





                                      

__all__ = []



                                                                                          

for name, func in itertools.chain(

    _public_functions(_funcs_impl), _public_functions(_reductions_impl)

):

    if name in ["percentile", "quantile", "median"]:

        decorated = normalizer(func, promote_scalar_result=True)

    elif name == "einsum":

                             

        decorated = func

    else:

        decorated = normalizer(func)



    decorated.__qualname__ = name

    decorated.__name__ = name

    vars()[name] = decorated

    __all__.append(name)





"""
Vendored objects from numpy.lib.index_tricks
"""





class IndexExpression:

    



    def __init__(self, maketuple):

        self.maketuple = maketuple



    def __getitem__(self, item):

        if self.maketuple and not isinstance(item, tuple):

            return (item,)

        else:

            return item





index_exp = IndexExpression(maketuple=True)

s_ = IndexExpression(maketuple=False)





__all__ += ["index_exp", "s_"]

