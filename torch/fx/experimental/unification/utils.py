                          

__all__ = ["hashable", "transitive_get", "raises", "reverse_dict", "xfail", "freeze"]





def hashable(x):

    try:

        hash(x)

        return True

    except TypeError:

        return False





def transitive_get(key, d):

    

    while hashable(key) and key in d:

        key = d[key]

    return key





def raises(err, lamda):                          

    try:

        lamda()                          

        return False

    except err:

        return True





                                       

                                                                     

def _toposort(edges):

    

    incoming_edges = reverse_dict(edges)

    incoming_edges = {k: set(val) for k, val in incoming_edges.items()}

    S = {v for v in edges if v not in incoming_edges}

    L = []



    while S:

        n = S.pop()

        L.append(n)

        for m in edges.get(n, ()):

            assert n in incoming_edges[m]

            incoming_edges[m].remove(n)

            if not incoming_edges[m]:

                S.add(m)

    if any(incoming_edges.get(v, None) for v in edges):

        raise ValueError("Input has cycles")

    return L





def reverse_dict(d):

    

    result = {}                               

    for key in d:

        for val in d[key]:

            result[val] = result.get(val, ()) + (key,)

    return result





def xfail(func):

    try:

        func()

        raise Exception("XFailed test passed")                                  

    except Exception:

        pass





def freeze(d):

    

    if isinstance(d, dict):

        return frozenset(map(freeze, d.items()))

    if isinstance(d, set):

        return frozenset(map(freeze, d))

    if isinstance(d, (tuple, list)):

        return tuple(map(freeze, d))

    return d

