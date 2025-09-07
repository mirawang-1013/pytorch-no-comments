                          

from .core import reify, unify                              

from .dispatch import dispatch





def unifiable(cls):

    

    _unify.add((cls, cls, dict), unify_object)

    _reify.add((cls, dict), reify_object)



    return cls





         

         

         





def reify_object(o, s):

    

    if hasattr(o, "__slots__"):

        return _reify_object_slots(o, s)

    else:

        return _reify_object_dict(o, s)





def _reify_object_dict(o, s):

    obj = object.__new__(type(o))

    d = reify(o.__dict__, s)

    if d == o.__dict__:

        return o

    obj.__dict__.update(d)

    return obj





def _reify_object_slots(o, s):

    attrs = [getattr(o, attr) for attr in o.__slots__]

    new_attrs = reify(attrs, s)

    if attrs == new_attrs:

        return o

    else:

        newobj = object.__new__(type(o))

        for slot, attr in zip(o.__slots__, new_attrs):

            setattr(newobj, slot, attr)

        return newobj





@dispatch(slice, dict)

def _reify(o, s):

    

    return slice(*reify((o.start, o.stop, o.step), s))





         

         

         





def unify_object(u, v, s):

    

    if type(u) != type(v):

        return False

    if hasattr(u, "__slots__"):

        return unify(

            [getattr(u, slot) for slot in u.__slots__],

            [getattr(v, slot) for slot in v.__slots__],

            s,

        )

    else:

        return unify(u.__dict__, v.__dict__, s)





@dispatch(slice, slice, dict)

def _unify(u, v, s):

    

    return unify((u.start, u.stop, u.step), (v.start, v.stop, v.step), s)

