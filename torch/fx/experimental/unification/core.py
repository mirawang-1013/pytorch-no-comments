                          

from collections.abc import Iterator                        

from functools import partial



from .dispatch import dispatch

from .unification_tools import assoc                        

from .utils import transitive_get as walk

from .variable import isvar





__all__ = ["reify", "unify"]



               

               

               





@dispatch(Iterator, dict)

def _reify(t, s):

    return map(partial(reify, s=s), t)

                                         





_reify





@dispatch(tuple, dict)                          

def _reify(t, s):

    return tuple(reify(iter(t), s))





_reify





@dispatch(list, dict)                          

def _reify(t, s):

    return list(reify(iter(t), s))





_reify





@dispatch(dict, dict)                          

def _reify(d, s):

    return {k: reify(v, s) for k, v in d.items()}





_reify





@dispatch(object, dict)                          

def _reify(o, s):

    return o                                     





def reify(e, s):

    

    if isvar(e):

        return reify(s[e], s) if e in s else e

    return _reify(e, s)





               

               

               



seq = tuple, list, Iterator





@dispatch(seq, seq, dict)

def _unify(u, v, s):

    if len(u) != len(v):

        return False

    for uu, vv in zip(u, v):                      

        s = unify(uu, vv, s)

        if s is False:

            return False

    return s





 

                                                     

                      

               

               

               

                                            

 

 

                             

                      

                          

                      

                                    

                          

                          

                                    

                        

                          

              

 

 

                                 

                      

                               





@dispatch(object, object, dict)

def unify(u, v, s):                          

    

    u = walk(u, s)

    v = walk(v, s)

    if u == v:

        return s

    if isvar(u):

        return assoc(s, u, v)

    if isvar(v):

        return assoc(s, v, u)

    return _unify(u, v, s)





unify





@dispatch(object, object)                          

def unify(u, v):

    return unify(u, v, {})

