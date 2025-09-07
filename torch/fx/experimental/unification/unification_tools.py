                          

import collections

import operator

from collections.abc import Mapping

from functools import reduce





__all__ = [

    "merge",

    "merge_with",

    "valmap",

    "keymap",

    "itemmap",

    "valfilter",

    "keyfilter",

    "itemfilter",

    "assoc",

    "dissoc",

    "assoc_in",

    "update_in",

    "get_in",

]





def _get_factory(f, kwargs):

    factory = kwargs.pop("factory", dict)

    if kwargs:

        raise TypeError(

            f"{f.__name__}() got an unexpected keyword argument '{kwargs.popitem()[0]}'"

        )

    return factory





def merge(*dicts, **kwargs):

    

    if len(dicts) == 1 and not isinstance(dicts[0], Mapping):

        dicts = dicts[0]

    factory = _get_factory(merge, kwargs)



    rv = factory()

    for d in dicts:

        rv.update(d)

    return rv





def merge_with(func, *dicts, **kwargs):

    

    if len(dicts) == 1 and not isinstance(dicts[0], Mapping):

        dicts = dicts[0]

    factory = _get_factory(merge_with, kwargs)



    result = factory()

    for d in dicts:

        for k, v in d.items():

            if k not in result:

                result[k] = [v]

            else:

                result[k].append(v)

    return valmap(func, result, factory)





def valmap(func, d, factory=dict):

    

    rv = factory()

    rv.update(zip(d.keys(), map(func, d.values())))

    return rv





def keymap(func, d, factory=dict):

    

    rv = factory()

    rv.update(zip(map(func, d.keys()), d.values()))

    return rv





def itemmap(func, d, factory=dict):

    

    rv = factory()

    rv.update(map(func, d.items()))

    return rv





def valfilter(predicate, d, factory=dict):

    

    rv = factory()

    for k, v in d.items():

        if predicate(v):

            rv[k] = v

    return rv





def keyfilter(predicate, d, factory=dict):

    

    rv = factory()

    for k, v in d.items():

        if predicate(k):

            rv[k] = v

    return rv





def itemfilter(predicate, d, factory=dict):

    

    rv = factory()

    for item in d.items():

        if predicate(item):

            k, v = item

            rv[k] = v

    return rv





def assoc(d, key, value, factory=dict):

    

    d2 = factory()

    d2.update(d)

    d2[key] = value

    return d2





def dissoc(d, *keys, **kwargs):

    

    factory = _get_factory(dissoc, kwargs)

    d2 = factory()



    if len(keys) < len(d) * 0.6:

        d2.update(d)

        for key in keys:

            if key in d2:

                del d2[key]

    else:

        remaining = set(d)

        remaining.difference_update(keys)

        for k in remaining:

            d2[k] = d[k]

    return d2





def assoc_in(d, keys, value, factory=dict):

    

    return update_in(d, keys, lambda x: value, value, factory)





def update_in(d, keys, func, default=None, factory=dict):

    

    ks = iter(keys)

    k = next(ks)



    rv = inner = factory()

    rv.update(d)



    for key in ks:

        if k in d:

            d = d[k]

            dtemp = factory()

            dtemp.update(d)

        else:

            d = dtemp = factory()



        inner[k] = inner = dtemp

        k = key



    if k in d:

        inner[k] = func(d[k])

    else:

        inner[k] = func(default)

    return rv





def get_in(keys, coll, default=None, no_default=False):

    

    try:

        return reduce(operator.getitem, keys, coll)

    except (KeyError, IndexError, TypeError):

        if no_default:

            raise

        return default





def getter(index):

    if isinstance(index, list):

        if len(index) == 1:

            index = index[0]

            return lambda x: (x[index],)

        elif index:

            return operator.itemgetter(*index)

        else:

            return lambda x: ()

    else:

        return operator.itemgetter(index)





def groupby(key, seq):

    

    if not callable(key):

        key = getter(key)

    d = collections.defaultdict(lambda: [].append)                               

    for item in seq:

        d[key(item)](item)

    rv = {}

    for k, v in d.items():

        rv[k] = v.__self__                                             

    return rv





def first(seq):

    

    return next(iter(seq))

